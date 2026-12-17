"""Ensemble shape generation: run Hunyuan3D-2mv several times (different seeds), align the runs on the
face, and fuse their decoded logit grids with a trimmed mean. Falls back gracefully for small N."""
import numpy as np
import torch
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from hy3dgen.shapegen.pipelines import export_to_trimesh
from geom import BOX, clean, face_points, trimmed_icp, umeyama  # noqa: F401  (re-exported)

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


def ensemble_mesh(pipe, views, n, steps, res, report=lambda frac, msg: None, smooth=0.6, clamp=4.0, seed0=1, members_out=None):
    """returns (mesh, info). `report(frac, msg)` gets progress in [0, 1] of this stage.
    `views` is the capture set ({front,left,right}); the first run is the alignment reference."""
    vae = pipe.vae

    def decode(seed):
        with torch.inference_mode():
            lat = pipe(image=views, num_inference_steps=steps, octree_resolution=res, num_chunks=20000,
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
        grids.append(fill_band(decode(seed0 + i)).cpu())      # RAM, not VRAM: keeps VRAM flat however many runs there are
    models = (pipe.model, pipe.conditioner, vae.geo_decoder)
    try:
        for m in models:                                    # free VRAM for alignment + fusion
            m.cpu()
        torch.cuda.empty_cache()

        report(0.82, "Aligning members on the face")
        meshes = [mesh_of(g.cuda()) for g in grids]
        if members_out is not None:                          # each run's own model, kept so a later merge can pool them
            members_out.extend(meshes)
        ref = face_points(meshes[0]); tree = cKDTree(ref)
        info = {"members": n, "align": []}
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
