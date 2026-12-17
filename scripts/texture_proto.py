"""Prototype: colour a Hunyuan face mesh by projecting the user's own capture photos onto it.

usage: texture_proto.py MESH.glb PHOTO_DIR OUT_DIR
 - orthographic cameras; each photo's (yaw, scale, shift) is fitted by matching the mesh silhouette to the photo's
   foreground mask; the left/right sign and mirror ambiguity is resolved by cross-view colour consistency
 - per-vertex colour = facing-weighted blend of the views that see the vertex (z-buffer visibility)
"""
import sys, itertools
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
from scipy import ndimage, optimize
from scipy.spatial import cKDTree

mesh_path, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
m = trimesh.load(str(mesh_path), force="mesh")
V, N = np.asarray(m.vertices, float), np.asarray(m.vertex_normals, float)
VIEWS = ["center", "turn_left", "turn_right"]
imgs, masks = {}, {}
for k in VIEWS:
    imgs[k] = np.asarray(Image.open(src / f"{k}.png").convert("RGB"), float) / 255
    cache = out / f"mask_{k}.npy"
    if cache.exists():
        masks[k] = np.load(cache)
    else:
        from rembg import remove, new_session
        a = np.asarray(remove(Image.open(src / f"{k}.png").convert("RGB"), session=new_session(), only_mask=True))
        masks[k] = a > 127; np.save(cache, masks[k])
H, W = imgs["center"].shape[:2]


def project(P, Nn, yaw, s, tx, ty, flip=1.0):
    c, sn = np.cos(yaw), np.sin(yaw)
    x = flip * P[:, 0]
    xr = x * c + P[:, 2] * sn
    zr = -x * sn + P[:, 2] * c
    nz = -(flip * Nn[:, 0]) * sn + Nn[:, 2] * c if Nn is not None else None
    return s * xr + tx, -s * P[:, 1] + ty, zr, nz


def silhouette(u, v):
    img = np.zeros((H, W), bool)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    img[vi[ok], ui[ok]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(img, iterations=2))


def head_rows(mask):
    top = np.argmax(mask.any(1))
    return top, int(top + 0.5 * H)


Vs, Ns = V[::5], N[::5]
bb = V.min(0), V.max(0)


def fit(view, yaw0, flip):
    mask = masks[view]; r0, r1 = head_rows(mask)
    cols = np.where(mask[r0:r1].any(0))[0]
    def cost(p):
        yaw, s, tx, ty = p
        u, v, _, _ = project(Vs, None, yaw, s, tx, ty, flip)
        sil = silhouette(u, v)[r0:r1]; mk = mask[r0:r1]
        return 1 - (sil & mk).sum() / max((sil | mk).sum(), 1)
    s0 = 0.9 * (r1 - r0) / ((bb[1][1] - bb[0][1]) * 0.55)
    best = None
    for dy in (-0.15, 0, 0.15):
        for dx in (-30, 0, 30):
            p0 = [yaw0, s0, cols.mean() + dx, r0 + s0 * bb[1][1] + dy * (r1 - r0) * 0.2]
            res = optimize.minimize(cost, p0, method="Nelder-Mead",
                                    options=dict(xatol=1e-3, fatol=1e-4, maxiter=250, initial_simplex=None))
            if best is None or res.fun < best.fun:
                best = res
    return best.x, 1 - best.fun


def sample(img, u, v):
    out = np.stack([ndimage.map_coordinates(img[..., c], [v, u], order=1, mode="nearest") for c in range(3)], 1)
    return out


def colours(params, flip):
    """per-vertex weighted colour candidates for every view: (C [V,3], w [V]) per view"""
    res = {}
    for k in VIEWS:
        yaw, s, tx, ty = params[k]
        u, v, z, nz = project(V, N, yaw, s, tx, ty, flip)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ins = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        zb = np.full((H, W), -np.inf)
        np.maximum.at(zb, (vi[ins], ui[ins]), z[ins])
        zb = ndimage.maximum_filter(zb, size=5)
        vis = ins & (z >= zb[np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)] - 0.02)
        edge = ndimage.distance_transform_edt(masks[k])
        w = np.where(vis, np.clip(nz, 0, 1) ** 2, 0.0)
        w = w * np.clip(edge[np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)] / 12, 0, 1)
        res[k] = (sample(imgs[k], np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)), w)
    return res


def consistency(res):
    """mean colour difference between views at vertices seen well by both"""
    d, n = 0.0, 0
    for a, b in itertools.combinations(VIEWS, 2):
        both = (res[a][1] > 0.15) & (res[b][1] > 0.15)
        if both.sum() > 200:
            d += np.abs(res[a][0][both] - res[b][0][both]).mean() * both.sum(); n += both.sum()
    return d / max(n, 1), n


results = []
for flip, sgn in itertools.product((1.0, -1.0), (1.0, -1.0)):
    params, ious = {}, {}
    params["center"], ious["center"] = fit("center", 0.0, flip)
    params["turn_left"], ious["turn_left"] = fit("turn_left", sgn * np.radians(50), flip)
    params["turn_right"], ious["turn_right"] = fit("turn_right", -sgn * np.radians(50), flip)
    res = colours(params, flip)
    d, n = consistency(res)
    results.append((d, flip, sgn, params, ious, res, n))
    print(f"flip={flip:+.0f} side-sign={sgn:+.0f}: colour diff {d:.4f} over {n} verts; "
          + "; ".join(f"{k}: yaw {np.degrees(params[k][0]):+.0f} IoU {ious[k]:.2f}" for k in VIEWS), flush=True)

d, flip, sgn, params, ious, res, n = min(results, key=lambda r: r[0])
print(f"chosen: flip={flip:+.0f} side-sign={sgn:+.0f}")

# per-view gain so exposure matches the centre view where they overlap
for k in VIEWS[1:]:
    both = (res["center"][1] > 0.15) & (res[k][1] > 0.15)
    if both.sum() > 200:
        g = res["center"][0][both].mean(0) / np.maximum(res[k][0][both].mean(0), 1e-3)
        res[k] = (np.clip(res[k][0] * g, 0, 1), res[k][1])
wsum = sum(res[k][1] for k in VIEWS)
col = sum(res[k][0] * res[k][1][:, None] for k in VIEWS) / np.maximum(wsum, 1e-6)[:, None]
have = wsum > 1e-3
print(f"vertices coloured directly: {have.mean():.1%}")
tree = cKDTree(V[have]); _, j = tree.query(V[~have]); col[~have] = col[have][j]
colored = trimesh.Trimesh(V, m.faces, vertex_colors=(np.clip(col, 0, 1) * 255).astype(np.uint8), process=False)
colored.export(str(out / "textured.ply"))

# debug overlays: mesh silhouette (red) over each photo
for k in VIEWS:
    yaw, s, tx, ty = params[k]
    u, v, _, _ = project(V[::3], None, yaw, s, tx, ty, flip)
    sil = silhouette(u, v)
    o = imgs[k].copy(); edge = sil ^ ndimage.binary_erosion(sil, iterations=2)
    o[edge] = [1, 0, 0]
    Image.fromarray((o * 255).astype(np.uint8)).save(out / f"overlay_{k}.png")
np.save(out / "params.npy", {"flip": flip, "params": params}, allow_pickle=True)
