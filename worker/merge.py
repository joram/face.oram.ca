"""Merge several finished models of the same head into one.

Each input is the mesh a scan produced (Hunyuan frame: +y up, +z toward the camera).  Phases:
  1. repair + trim each model on its own  - degenerate faces, floating fragments (mesh level); internal cavities, thin
     spikes / sheets / stray blobs (a morphological opening on the solid)
  2. align on the face with trimmed similarity ICP onto the first model (the reference), voxelize in one common grid
  3. cross-check - drop models that are not the same head; cut away anything in a model that none of the others support
  4. fuse the signed-distance volumes with a trimmed mean, smooth, re-mesh
Independent captures make independent errors, so the fusion averages them out; it cannot fix what every input gets wrong.
Pure CPU: no diffusion model is run.  Prototype/rating: scripts/merge_proto.py."""
import numpy as np
import trimesh
from scipy.ndimage import (binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter,
                           label, map_coordinates)
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from geom import BOX, align_multistart, face_points, trimmed_icp


NATIVE_PITCH = 0.0079        # the coarsest native resolution we produce is 256 voxels over the 2.02 box


# ---------- member models: what a scan's ensemble was fused from ----------
def save_members(meshes, path):
    """the per-run models of one scan (Hunyuan frame, |coord| < ~1.01) in one compressed file; coordinates are
    quantised to 16 bit (error ~3e-5 of the box, far below a voxel)"""
    d = {"n": np.array(len(meshes))}
    for i, m in enumerate(meshes):
        d[f"v{i}"] = np.round(np.clip(np.asarray(m.vertices) / BOX, -1, 1) * 32767).astype(np.int16)
        d[f"f{i}"] = np.asarray(m.faces, np.int32)
    np.savez_compressed(path, **d)


def load_members(path):
    z = np.load(path)
    return [trimesh.Trimesh(z[f"v{i}"].astype(np.float64) / 32767 * BOX, z[f"f{i}"], process=False) for i in range(int(z["n"]))]


# ---------- phase 1: per-model trimming ----------
def repair_mesh(m, frag=0.10):
    """drop NaN / degenerate faces and every floating fragment smaller than `frag` of the main body"""
    m = m.copy()
    v = np.asarray(m.vertices)
    ok = np.isfinite(v).all(1)
    if not ok.all():
        m.update_vertices(ok)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    big = max(len(p.faces) for p in parts)
    kept = [p for p in parts if len(p.faces) >= frag * big]
    out = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    return out, {"fragments_dropped": len(parts) - len(kept)}


def ball(r):
    k = int(np.ceil(r))
    g = np.indices((2 * k + 1,) * 3) - k
    return (g ** 2).sum(0) <= r * r


def trim_solid(solid, open_r=1.5):
    """close internal cavities, cut off structures thinner than ~2*open_r voxels (spikes, sheets, whiskers) and keep only
    the main connected body.  returns (solid, stats as fractions of the input volume)"""
    vol = max(1, int(solid.sum()))
    s = binary_fill_holes(solid)                                   # internal shells / cavities
    cav = int(s.sum()) - vol
    se = ball(open_r)
    opened = binary_dilation(binary_erosion(s, se, border_value=1), se)
    s2 = s & opened
    lab, n = label(s2)
    if n > 1:                                                     # stray blobs the opening cut loose
        sizes = np.bincount(lab.ravel())[1:]
        s2 = lab == (1 + int(np.argmax(sizes)))
    return s2, {"cavity_filled": round(cav / vol, 4), "thin_removed": round(max(0, int(s.sum()) - int(s2.sum())) / vol, 4)}


def solid_local(mesh, origin, pitch, shape):
    """boolean occupancy of a (roughly closed) mesh on the axis-aligned grid origin + (i+.5, j+.5, k+.5)*pitch, size `shape`.
    Models are cut by their own volume boundary (the shoulders), leaving the mesh open there; in the mesh's native frame those
    cuts are axis-aligned, so the cross-sections can be capped at the grid faces before the interior is filled."""
    vg = trimesh.voxel.creation.voxelize_subdivide(mesh, pitch)
    pts = np.asarray(vg.points)
    off = (pts[0] - origin) / pitch - 0.5                         # trimesh's lattice has an arbitrary origin: snap it to ours
    idx = (np.round((pts - origin) / pitch - 0.5 - (off - np.round(off)))).astype(int)
    idx = idx[((idx >= 0) & (idx < np.array(shape))).all(1)]
    surf = np.zeros(shape, bool)
    surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    shell = binary_dilation(surf, iterations=1)                  # close diagonal leaks so the flood fill stays outside
    for ax in range(3):
        for side in (0, -1):
            n_ax = shape[ax]
            sl = [slice(None)] * 3; sl[ax] = slice(0, 4) if side == 0 else slice(n_ax - 4, n_ax)
            ring = shell[tuple(sl)].any(ax)
            if ring.sum() > 20:
                cap = [slice(None)] * 3; cap[ax] = 0 if side == 0 else n_ax - 1
                shell[tuple(cap)] |= binary_fill_holes(ring)
    solid = binary_fill_holes(shell)
    return binary_erosion(solid, iterations=1) | surf


def solid_aligned(mesh, sc, R, t, res, origin, pitch, trim=True, open_r=1.5):
    """occupancy, on the common res^3 grid, of `mesh` mapped by p -> sc*R@p + t.  The mesh is voxelized and trimmed in its own
    native frame at pitch/sc (so one native voxel = one common voxel after scaling), its signed distance is then sampled into
    the common grid through the transform.  returns (solid, trim stats)"""
    pn = max(pitch / sc, NATIVE_PITCH)      # no finer than the model's own resolution: cracks it has would leak at finer pitch
    lo, hi = mesh.bounds
    origin_n = lo - 3 * pn
    shape = tuple(np.ceil((hi - lo) / pn).astype(int) + 7)
    solid = solid_local(mesh, origin_n, pn, shape)
    stats = {}
    if trim:
        solid, stats = trim_solid(solid, open_r)
    sdf = signed_distance(solid)
    # common-grid voxels the transformed mesh can touch
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    wc = sc * corners @ R.T + t
    i0 = np.clip(np.floor((wc.min(0) - origin) / pitch).astype(int) - 2, 0, res)
    i1 = np.clip(np.ceil((wc.max(0) - origin) / pitch).astype(int) + 2, 0, res)
    out = np.zeros((res,) * 3, bool)
    if (i1 <= i0).any():
        return out, stats
    g = np.stack(np.meshgrid(*[np.arange(i0[k], i1[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    P = origin + (g + 0.5) * pitch
    q = (P - t) @ R / sc                                           # back into the mesh's native frame
    ix = (q - origin_n) / pn - 0.5
    v = map_coordinates(sdf, ix.T, order=1, mode="constant", cval=4.0)   # outside the native grid = outside the model
    out[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = (v < 0).reshape(i1 - i0)
    return out, stats


def signed_distance(solid):
    """voxel units, negative inside (sub-voxel error is smoothed away after fusion)"""
    return (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)


# ---------- phase 3: cross-model trimming ----------
def cross_trim(solids, margin=4, support=0.5):
    """remove from each model the parts that the other models do not support: a voxel survives if the majority of the
    others have solid within `margin` voxels of it.  Needs >= 3 models.  returns (solids, stats)"""
    n = len(solids)
    if n < 3:
        return solids, [{"unsupported_removed": 0.0} for _ in solids]
    votes = np.sum(solids, axis=0, dtype=np.int16)
    se = ball(1.0)
    out, stats = [], []
    for s in solids:
        others = (votes - s.astype(np.int16)) >= support * (n - 1)          # majority of the other models
        supported = binary_dilation(others, se, iterations=margin)
        keep = s & supported
        lab, k = label(keep)                                                # keep one body; sliver leftovers go
        if k > 1:
            keep = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
        stats.append({"unsupported_removed": round((int(s.sum()) - int(keep.sum())) / max(1, int(s.sum())), 4)})
        out.append(keep)
    return out, stats


def fuse_weighted(sdfs, weights, trim_frac=1 / 8, slab=16):
    """per-voxel fusion of signed-distance volumes.  >= 4 models: drop the k lowest and k highest values (k = n/8, >= 1),
    then the weighted mean of the rest; fewer: the weighted median (one wild model cannot drag the result)"""
    n = len(sdfs); w = np.asarray(weights, np.float32)
    k = max(1, int(n * trim_frac)) if n >= 4 else 0
    out = np.empty(sdfs[0].shape, np.float32)
    for a in range(0, out.shape[1], slab):
        v = np.stack([g[:, a:a + slab] for g in sdfs])                       # (n, x, slab, z)
        order = np.argsort(v, axis=0)
        v = np.take_along_axis(v, order, 0)
        ww = w[order]
        if k:
            v, ww = v[k:-k], ww[k:-k]
            out[:, a:a + slab] = (v * ww).sum(0) / ww.sum(0)
        else:
            cw = np.cumsum(ww, axis=0)
            pick = (cw >= 0.5 * cw[-1]).argmax(0)
            out[:, a:a + slab] = np.take_along_axis(v, pick[None], 0)[0]
    return out


def merge_meshes(meshes, res=320, smooth=0.8, clamp=4.0, level=-0.75, min_iou=0.6, open_r=1.5, trim=True,
                 ref=None, weights=None, scale_range=(0.2, 5.0), report=lambda f, m: None):
    """meshes: list of trimesh models; weights: how much each counts in the fusion (default 1).
    `ref`: an extra cleaner model used only to align on, to size the grid and to judge the others against (it is not fused);
    without it the reference is the heaviest model (ties: the one with the most typical volume), so the order of `meshes`
    does not matter.  returns (mesh, info)

    smooth, clamp, open_r and the cross-trim margin are given in voxels of a 320-voxel grid, i.e. as fractions of the head
    box, and are rescaled to `res`, so a different resolution changes the sampling, not how much gets smoothed or trimmed.
    (`level` is a property of the voxel lattice, not a length, and stays in voxels.)"""
    extra = ref is not None
    w_in = list(weights) if weights is not None else [1.0] * len(meshes)
    q = res / 320.0
    smooth, clamp, open_r, margin = smooth * q, clamp * q, open_r * q, max(1, round(4 * q))
    if not extra and len(meshes) > 1:
        vol = np.array([abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume) * 0.8 for m in meshes])
        typical = np.abs(vol - np.median(vol))
        first = min(range(len(meshes)), key=lambda i: (-w_in[i], typical[i], i))
        order = [first] + [i for i in range(len(meshes)) if i != first]
        meshes, w_in = [meshes[i] for i in order], [w_in[i] for i in order]
        back = order
    else:
        back = list(range(len(meshes)))
    if extra:
        meshes, w_in = [ref] + list(meshes), [0.0] + w_in
    n = len(meshes)
    if n < 2:
        raise ValueError("need at least 2 models to merge")
    info = {"members": n - extra, "res": res, "trim": [], "align": [], "order": back}

    # phase 1a: mesh-level repair + fragments
    prepared = []
    for i, m in enumerate(meshes):
        report(0.02 + 0.08 * i / n, f"Trimming artifacts: model {i + 1}/{n}")
        m, st = repair_mesh(m)
        prepared.append(m); info["trim"].append(st)

    # phase 2: align every model on the face onto the reference; the grid fits the reference (so the head fills it, whatever
    # frame or scale the models came in); alignments that need an absurd scale have failed: skip those models
    face_ref = face_points(prepared[0]); tree = cKDTree(face_ref)
    b = prepared[0].bounds; centre = b.mean(0); h = float((b[1] - b[0]).max()) / 2 * 1.08
    origin, pitch = centre - h, 2 * h / res
    info["pitch"] = round(pitch, 5)
    solids = []
    for i, m in enumerate(prepared):
        report(0.10 + 0.55 * i / n, f"Aligning and voxelizing model {i + 1}/{n}")
        sc, R, t = 1.0, np.eye(3), np.zeros(3)
        if i:
            f = face_points(m)
            before = float(np.median(tree.query(f)[0]))
            sc, R, t, after = align_multistart(f, tree, face_ref)
            info["align"].append({"before": round(before, 4), "after": round(after, 4), "scale": round(float(sc), 3)})
            if not scale_range[0] <= sc <= scale_range[1]:
                solids.append(None); continue
        sol, st = solid_aligned(m, sc, R, t, res, origin, pitch, trim, open_r)
        info["trim"][i].update(st)
        solids.append(sol)

    # phase 3a: models that are not the same head (wrong subject, failed scan, other framing) would wreck the fusion: drop them
    ref_in = solids[0]
    ys = np.where(ref_in.any((0, 2)))[0]
    head = np.zeros_like(ref_in); head[:, int(ys.max() - 0.45 * (ys.max() - ys.min())):, :] = True      # +y is up: compare the head
    iou = [None if sv is None else float((sv & ref_in & head).sum() / max(1, ((sv | ref_in) & head).sum())) for sv in solids]
    keep = [i for i, v in enumerate(iou) if i == 0 or (v is not None and v >= min_iou)]
    info["iou_vs_reference"] = [None if v is None else round(v, 3) for v in iou]
    info["dropped"] = [back[i - extra] if not extra else i - 1 for i in range(n) if i not in keep]   # indices into the models passed in
    if len(keep) < (3 if extra else 2):
        raise ValueError("the models do not describe the same head (overlap with the reference: "
                         + ", ".join("different framing" if v is None else f"{v:.0%}" for v in iou[1:]) + f"; need {min_iou:.0%})")
    solids = [solids[i] for i in keep]; wk = [w_in[i] for i in keep]
    info["trim"] = [info["trim"][i] for i in keep]

    # phase 3b: cut away what no other model supports
    if trim:
        report(0.70, "Cross-checking models for artifacts")
        solids, st = cross_trim(solids, margin=margin)
        for t, sv in zip(info["trim"], st):
            t.update(sv)

    if extra:                                         # the reference only aligned, sized the grid and judged
        solids, wk, info["trim"] = solids[1:], wk[1:], info["trim"][1:]
    n = len(solids)
    info["fused"] = n
    if n < 2:
        raise ValueError("fewer than 2 usable models to merge")
    report(0.78, "Fusing")
    sdfs = [np.clip(signed_distance(sv), -clamp, clamp) for sv in solids]
    fused = fuse_weighted(sdfs, wk)
    inside = fused < 0
    info["agree"] = round(float(np.mean([(g < 0)[inside].mean() for g in sdfs])), 3)   # 1.0 = the models are identical
    del sdfs
    if smooth > 0:
        fused = gaussian_filter(fused, smooth)
    report(0.92, "Extracting the surface")
    v, f, _, _ = marching_cubes(fused, level=level)    # -0.75 voxel: the filled solid sits ~0.75 voxel outside the true surface
    out = trimesh.Trimesh(origin + (v + 0.5) * pitch, f, process=True)
    trimesh.repair.fix_normals(out)
    parts = out.split(only_watertight=False)
    out = max(parts, key=lambda p: len(p.faces))
    info["vertices"] = len(out.vertices)
    if len(out.vertices) < 20000:
        raise ValueError("the merged surface collapsed; the models disagree too much to merge")
    return out, info
