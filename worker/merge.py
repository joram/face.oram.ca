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
                           label)
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from geom import BOX, face_points, trimmed_icp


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


def solid_grid(mesh, res):
    """boolean occupancy of a (roughly closed) mesh on the common res^3 grid covering [-BOX, BOX]^3"""
    pitch = 2 * BOX / res
    vg = trimesh.voxel.creation.voxelize_subdivide(mesh, pitch)
    pts = np.asarray(vg.points)
    off = (pts[0] + BOX) / pitch - 0.5                           # trimesh's lattice has an arbitrary origin: snap it to ours
    idx = (np.round((pts + BOX) / pitch - 0.5 - (off - np.round(off)))).astype(int)
    idx = idx[((idx >= 0) & (idx < res)).all(1)]
    surf = np.zeros((res,) * 3, bool)
    surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    shell = binary_dilation(surf, iterations=1)                  # close diagonal leaks so the flood fill stays outside
    # the shoulders are cut by the model's own volume boundary, leaving the mesh open there: cap those cross-sections
    for ax in range(3):
        for side in (0, -1):
            sl = [slice(None)] * 3; sl[ax] = slice(0, 3) if side == 0 else slice(res - 3, res)
            ring = shell[tuple(sl)].any(ax)
            if ring.sum() > 20:
                cap = [slice(None)] * 3; cap[ax] = 0 if side == 0 else res - 1
                shell[tuple(cap)] |= binary_fill_holes(ring)
    solid = binary_fill_holes(shell)
    return binary_erosion(solid, iterations=1) | surf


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


def merge_meshes(meshes, res=256, smooth=0.8, clamp=4.0, level=-0.75, min_iou=0.6, open_r=1.5, trim=True,
                 report=lambda f, m: None):
    """meshes: list of trimesh (reference first).  returns (mesh, info)"""
    n = len(meshes)
    if n < 2:
        raise ValueError("need at least 2 models to merge")
    info = {"members": n, "res": res, "trim": [], "align": []}

    # phase 1a: mesh-level repair + fragments
    prepared = []
    for i, m in enumerate(meshes):
        report(0.02 + 0.08 * i / n, f"Trimming artifacts: model {i + 1}/{n}")
        m, st = repair_mesh(m)
        prepared.append(m); info["trim"].append(st)

    # phase 2: align on the face, voxelize in the common grid; phase 1b (solid-level trimming) per model
    ref = face_points(prepared[0]); tree = cKDTree(ref)
    solids = []
    for i, m in enumerate(prepared):
        report(0.10 + 0.55 * i / n, f"Aligning and voxelizing model {i + 1}/{n}")
        if i:
            f = face_points(m)
            before = float(np.median(tree.query(f)[0]))
            s, R, t, after = trimmed_icp(f, tree, ref)
            m = trimesh.Trimesh(s * np.asarray(m.vertices) @ R.T + t, m.faces, process=False)
            info["align"].append({"before": round(before, 4), "after": round(after, 4), "scale": round(float(s), 3)})
        sol = solid_grid(m, res)
        if trim:
            sol, st = trim_solid(sol, open_r); info["trim"][i].update(st)
        solids.append(sol)

    # phase 3a: models that are not the same head (wrong subject, failed scan) would wreck the fusion: drop them
    ref_in = solids[0]
    ys = np.where(ref_in.any((0, 2)))[0]
    head = np.zeros_like(ref_in); head[:, int(ys.max() - 0.45 * (ys.max() - ys.min())):, :] = True      # +y is up: compare the head
    iou = [float((s & ref_in & head).sum() / max(1, ((s | ref_in) & head).sum())) for s in solids]
    keep = [i for i, v in enumerate(iou) if i == 0 or v >= min_iou]
    info["iou_vs_reference"] = [round(v, 3) for v in iou]
    info["dropped"] = [i for i in range(n) if i not in keep]
    if len(keep) < 2:
        raise ValueError(f"the models do not describe the same head (overlap with the reference: {', '.join(f'{v:.0%}' for v in iou[1:])}; need {min_iou:.0%})")
    solids = [solids[i] for i in keep]; n = len(solids)
    info["trim"] = [info["trim"][i] for i in keep]

    # phase 3b: cut away what no other model supports
    if trim:
        report(0.70, "Cross-checking models for artifacts")
        solids, st = cross_trim(solids)
        for t, s in zip(info["trim"], st):
            t.update(s)

    report(0.78, "Fusing")
    st = np.stack([np.clip(signed_distance(s), -clamp, clamp) for s in solids])
    k = max(1, n // 8)
    fused = np.sort(st, axis=0)[k:-k].mean(0) if n >= 4 else np.median(st, axis=0)
    inside = fused < 0
    info["agree"] = round(float(np.mean([(g < 0)[inside].mean() for g in st])), 3)   # 1.0 = the models are identical
    del st
    if smooth > 0:
        fused = gaussian_filter(fused, smooth)
    report(0.92, "Extracting the surface")
    v, f, _, _ = marching_cubes(fused, level=level)    # -0.75 voxel: the filled solid sits ~0.75 voxel outside the true surface
    pitch = 2 * BOX / res
    out = trimesh.Trimesh((v + 0.5) * pitch - BOX, f, process=True)
    trimesh.repair.fix_normals(out)
    parts = out.split(only_watertight=False)
    out = max(parts, key=lambda p: len(p.faces))
    info["vertices"] = len(out.vertices)
    if len(out.vertices) < 20000:
        raise ValueError("the merged surface collapsed; the models disagree too much to merge")
    return out, info
