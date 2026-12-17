"""Ensemble shape generation: run Hunyuan3D-2mv several times (different seeds), align the runs on the
face, and fuse their decoded logit grids with a trimmed mean. Falls back gracefully for small N."""
import numpy as np
import torch
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from hy3dgen.shapegen.pipelines import export_to_trimesh

BOX = 1.01


def clean(m, frac=0.02):
    """drop floating fragments smaller than `frac` of the main body"""
    parts = m.split(only_watertight=False)
    big = max(len(p.faces) for p in parts)
    return trimesh.util.concatenate([p for p in parts if len(p.faces) >= frac * big])


def face_points(m, n=60000):
    """Hunyuan frame: +y up, +z toward the camera ("front" view). Face = top 42% of the bust, front half of the head."""
    lo, hi = m.bounds[:, 1]
    top = hi - 0.42 * (hi - lo)
    zc = np.median(m.vertices[m.vertices[:, 1] > top][:, 2])
    p = m.sample(n * 4)
    p = p[(p[:, 1] > top) & (p[:, 2] > zc)]
    return p[np.random.default_rng(0).permutation(len(p))[:n]]


def umeyama(src, dst):
    """similarity transform: dst ~= s * R @ src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(Y.T @ X / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((X ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def trimmed_icp(src, dst_tree, dst, iters=40, keep=0.75):
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    for _ in range(iters):
        d, j = dst_tree.query(s * src @ R.T + t)
        k = d <= np.quantile(d, keep)
        s, R, t = umeyama(src[k], dst[j[k]])
    d, _ = dst_tree.query(s * src @ R.T + t)
    return s, R, t, float(np.median(d))


def fill_band(grid):
    """FlashVDM only evaluates a band around the surface (NaN elsewhere). Give each NaN voxel the sign of its
    nearest evaluated voxel (outer band edge -> outside, inner -> inside) so runs can vote."""
    g = grid.float().cpu().numpy()
    nan = np.isnan(g)
    idx = distance_transform_edt(nan, return_distances=False, return_indices=True)
    g[nan] = np.sign(g[tuple(idx)][nan]) * 10.0
    return torch.from_numpy(g).cuda()


def resample(grid, s, R, t, res):
    """member grid -> reference frame: sample the member at p = R^T (p_ref - t) / s."""
    n = grid.shape
    ax = [torch.arange(k, device="cuda", dtype=torch.float32) for k in n]
    P = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1) * (2 * BOX / (res + 1)) - BOX
    Rt = torch.tensor(R, dtype=torch.float32, device="cuda")
    tt = torch.tensor(t, dtype=torch.float32, device="cuda")
    P = ((P - tt) @ Rt) / s
    idx = (P + BOX) * (res + 1) / (2 * BOX)
    u = idx / (torch.tensor(n, device="cuda") - 1) * 2 - 1
    u = u.flip(-1)[None].contiguous()                       # grid_sample wants (x, y, z) = (dim2, dim1, dim0)
    return torch.nn.functional.grid_sample(grid[None, None], u, mode="bilinear",
                                           padding_mode="border", align_corners=True)[0, 0]


def ensemble_mesh(pipe, views, n, steps, res, report=lambda frac, msg: None, smooth=0.6, clamp=4.0, seed0=1):
    """returns (mesh, info). `report(frac, msg)` gets progress in [0, 1] of this stage.
    `views` is one capture set ({front,left,right}) or a list of sets (aggregate): member i uses set i % len(sets),
    and the first set is the alignment reference."""
    vae = pipe.vae
    sets = views if isinstance(views, list) else [views]

    def decode(seed, i):
        with torch.inference_mode():
            lat = pipe(image=sets[i % len(sets)], num_inference_steps=steps, octree_resolution=res, num_chunks=20000,
                       generator=torch.manual_seed(seed), output_type="latent", enable_pbar=False)
            lat = vae(1.0 / vae.scale_factor * lat)
            return vae.volume_decoder(lat, vae.geo_decoder, bounds=BOX, num_chunks=20000,
                                      octree_resolution=res, mc_level=0.0, enable_pbar=False)[0]

    def mesh_of(g):
        o = vae.surface_extractor(g[None], bounds=BOX, octree_resolution=res, mc_level=0.0)
        return clean(export_to_trimesh(o)[0])

    grids = []
    for i in range(n):
        report(0.8 * i / n, f"Ensemble member {i + 1}/{n}")
        grids.append(fill_band(decode(seed0 + i, i)).cpu())      # RAM, not VRAM: aggregates can have 40 members
    models = (pipe.model, pipe.conditioner, vae.geo_decoder)
    try:
        for m in models:                                    # free VRAM for alignment + fusion
            m.cpu()
        torch.cuda.empty_cache()

        report(0.82, "Aligning members on the face")
        meshes = [mesh_of(g.cuda()) for g in grids]
        ref = face_points(meshes[0]); tree = cKDTree(ref)
        info = {"members": n, "sets": len(sets), "align": []}
        out = [grids[0]]                                    # all on CPU
        for i in range(1, n):
            f = face_points(meshes[i])
            before = float(np.median(tree.query(f)[0]))
            s, R, t, after = trimmed_icp(f, tree, ref)
            info["align"].append({"before": round(before, 4), "after": round(after, 4), "scale": round(float(s), 3)})
            out.append(resample(grids[i].cuda(), s, R, t, res).cpu())
        del grids

        report(0.9, "Fusing")
        fused = torch.empty_like(out[0])
        for a in range(0, fused.shape[0], 24):              # slabs keep the sort's VRAM flat however many members
            st = torch.stack([o[a:a + 24] for o in out]).cuda().clamp(-clamp, clamp)
            fused[a:a + 24] = (st.sort(dim=0).values[max(1, n // 8):-max(1, n // 8)].mean(0) if n >= 4 else st.median(dim=0).values).cpu()
            del st
        del out
        fused = fused.cuda()
        if smooth > 0:
            fused = torch.from_numpy(gaussian_filter(fused.cpu().numpy(), smooth)).cuda()
        mesh = mesh_of(fused)
    finally:
        for m in models:
            m.to("cuda")
        torch.cuda.empty_cache()
    report(1.0, "Ensemble done")
    return mesh, info
