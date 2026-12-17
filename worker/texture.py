"""Colour a Hunyuan face mesh by projecting the user's capture photos onto it (CPU only).

Mesh frame (Hunyuan): +y up, +z toward the camera ("front" view). Cameras are orthographic; a view's yaw is the
head turn in the person's frame (yaw > 0 = turned to THEIR left), the same sign convention as the capture UI.

  1. per view: fit (yaw, scale, shift) so the mesh silhouette matches the photo's foreground mask
  2. refine each view against its already-refined neighbour by minimising colour disagreement on the face
  3. per vertex: blend the views that see it (z-buffer visibility, facing^3, mask-edge falloff), match exposure to
     the centre view; fade out below the chin to the shirt colour; fill unseen head vertices from the nearest seen one
"""
import numpy as np
import trimesh
from scipy import ndimage, optimize
from scipy.spatial import cKDTree

DEFAULT_YAW = {"center": 0, "turn_left": 50, "turn_right": -50,
               "yaw_p20": 20, "yaw_p40": 40, "yaw_n20": -20, "yaw_n40": -40}
WORK = 480           # fitting resolution (longest image side)


class View:
    def __init__(self, name, rgb, mask, yaw_deg, trusted=False):
        self.name, self.yaw0, self.trusted = name, np.radians(yaw_deg), trusted   # trusted: yaw came from capture metadata
        self.img = np.asarray(rgb, np.float32)
        self.mask = np.asarray(mask, bool)
        self.H, self.W = self.mask.shape
        self.k = min(1.0, WORK / max(self.H, self.W))
        self._res = {}
        self.p = None                               # (yaw, scale, tx, ty) in full-res pixels

    def at(self, k):
        """(img, mask, edge distance) at scale k"""
        if k not in self._res:
            if k == 1.0:
                img, mask = self.img, self.mask
            else:
                img = np.stack([ndimage.zoom(self.img[..., c], k, order=1) for c in range(3)], -1)
                mask = ndimage.zoom(self.mask.astype(np.float32), k, order=1) > 0.5
            self._res[k] = (img, mask, ndimage.distance_transform_edt(mask))
        return self._res[k]


def project(P, Nn, yaw, s, tx, ty):
    c, sn = np.cos(yaw), np.sin(yaw)
    xr = P[:, 0] * c + P[:, 2] * sn
    zr = -P[:, 0] * sn + P[:, 2] * c
    nz = None if Nn is None else -Nn[:, 0] * sn + Nn[:, 2] * c
    return s * xr + tx, -s * P[:, 1] + ty, zr, nz


def silhouette(u, v, H, W):
    img = np.zeros((H, W), bool)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    img[vi[ok], ui[ok]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(img, iterations=2))


def fit_silhouette(view, Vs, ymin, ymax):
    """returns (params in full-res pixels, IoU)"""
    k = view.k
    _, mask, _ = view.at(k)
    H, W = mask.shape
    r0 = int(np.argmax(mask.any(1))); r1 = int(r0 + 0.5 * H)
    cols = np.where(mask[r0:r1].any(0))[0]

    def cost(p):
        yaw, s, tx, ty = p
        u, v, _, _ = project(Vs, None, yaw, s, tx, ty)
        sil = silhouette(u, v, H, W)[r0:r1]; mk = mask[r0:r1]
        return 1 - (sil & mk).sum() / max((sil | mk).sum(), 1)

    s0 = 0.9 * (r1 - r0) / ((ymax - ymin) * 0.55)
    best = None
    for dx in ((0,) if view.trusted else (-15, 0, 15)):
        p0 = [view.yaw0, s0, cols.mean() + dx, r0 + s0 * ymax]
        res = optimize.minimize(cost, p0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=160 if view.trusted else 250))
        if best is None or res.fun < best.fun:
            best = res
    yaw, s, tx, ty = best.x
    return (yaw, s / k, tx / k, ty / k), 1 - best.fun


def view_parts(view, p, P, Nn, k):
    """per-vertex colour, visibility*edge weight and facing cosine from one view, sampled at scale k"""
    img, mask, edge = view.at(k)
    H, W = mask.shape
    yaw, s, tx, ty = p
    u, v, z, nz = project(P, Nn, yaw, s * k, tx * k, ty * k)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ins = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    zb = np.full((H, W), -np.inf, np.float32)
    np.maximum.at(zb, (vi[ins], ui[ins]), z[ins].astype(np.float32))
    zb = ndimage.maximum_filter(zb, size=3 if k < 1 else 5)
    uc, vc = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1)
    vis = ins & (z >= zb[vc, uc] - 0.02)
    base = np.where(vis, 1.0, 0.0) * np.clip(edge[vc, uc] / (12 * k + 1e-6), 0, 1)
    uu, vv = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    col = np.stack([ndimage.map_coordinates(img[..., c], [vv, uu], order=1, mode="nearest") for c in range(3)], 1)
    return col, base, np.clip(nz, 0, 1)


def view_colours(view, p, P, Nn, k):
    """per-vertex colour and weight (visibility * facing^3 * edge falloff) from one view"""
    col, base, nz = view_parts(view, p, P, Nn, k)
    return col, base * nz ** 3


def colour_error(vA, pA, vB, pB, P, Nn, k):
    cA, wA = view_colours(vA, pA, P, Nn, k)
    cB, wB = view_colours(vB, pB, P, Nn, k)
    both = (wA > 0.05) & (wB > 0.05)
    if both.sum() < 300:
        return None, int(both.sum())
    g = cA[both].mean(0) / np.maximum(cB[both].mean(0), 1e-3)        # ignore overall exposure differences between views
    return float(np.abs(cA[both] - np.clip(cB[both] * g, 0, 1)).mean()), int(both.sum())


def refine(view, ref, Pf, Nf, k):
    """nudge a view's camera so its colours agree with an already-aligned neighbour on the face"""
    p0 = np.array(view.p, float)
    e0, n = colour_error(view, tuple(p0), ref, ref.p, Pf, Nf, k)
    if e0 is None:
        return None
    lim = np.array([np.radians(8), 0.03 * p0[1], 15.0, 15.0])

    def cost(d):
        d = np.clip(d, -lim, lim)
        e, _ = colour_error(view, tuple(p0 + d), ref, ref.p, Pf, Nf, k)
        return 1.0 if e is None else e + 0.002 * float(np.abs(d / lim).sum())

    res = optimize.minimize(cost, np.zeros(4), method="Nelder-Mead",
                            options=dict(xatol=1e-3, fatol=1e-5, maxiter=120, initial_simplex=None))
    d = np.clip(res.x, -lim, lim)
    e1, _ = colour_error(view, tuple(p0 + d), ref, ref.p, Pf, Nf, k)
    if e1 is not None and e1 < e0:
        view.p = tuple(p0 + d)
        return {"before": round(e0, 4), "after": round(e1, 4), "overlap": n}
    return {"before": round(e0, 4), "after": round(e0, 4), "overlap": n}


def texture_mesh(mesh, views, log=lambda m: None, head_frac=0.55, do_refine=True, sharp=0.0, variants=()):
    """mesh: trimesh in the Hunyuan frame. views: list of View. Returns (vertex-coloured Trimesh, info)."""
    V = np.asarray(mesh.vertices, float); N = np.asarray(mesh.vertex_normals, float)
    ymin, ymax = V[:, 1].min(), V[:, 1].max()
    cut = ymax - head_frac * (ymax - ymin)
    Vs = V[::5]
    info = {"views": {}}

    log("Texture: fitting cameras to silhouettes")
    for v in views:
        v.p, iou = fit_silhouette(v, Vs, ymin, ymax)
        info["views"][v.name] = {"yaw_init": round(float(np.degrees(v.yaw0)), 1),
                                 "yaw_fit": round(float(np.degrees(v.p[0])), 1), "iou": round(float(iou), 3)}
    views = sorted(views, key=lambda v: abs(v.p[0]))
    centre = views[0]

    if do_refine and len(views) > 1:
        log("Texture: refining alignment by colour agreement")
        head = np.where(V[:, 1] > cut)[0]
        sel = head[::max(1, len(head) // 60000)]
        Pf, Nf = V[sel], N[sel]
        done = [centre]
        for v in views[1:]:
            # reference = the already-refined view closest in yaw
            ref = min(done, key=lambda d: abs(d.p[0] - v.p[0]))
            r = refine(v, ref, Pf, Nf, views[0].k)
            if r:
                info["views"][v.name]["refine"] = r
            info["views"][v.name]["yaw_final"] = round(float(np.degrees(v.p[0])), 1)
            done.append(v)

    log("Texture: projecting photos")
    cols, ws = {}, {}
    for v in views:
        cols[v.name], ws[v.name] = view_colours(v, v.p, V, N, 1.0)
    # exposure: match each view's overall tone to the centre view where they overlap on the face
    headm = V[:, 1] > cut
    for v in views[1:]:
        both = headm & (ws[centre.name] > 0.15) & (ws[v.name] > 0.15)
        if both.sum() > 300:
            g = cols[centre.name][both].mean(0) / np.maximum(cols[v.name][both].mean(0), 1e-3)
            cols[v.name] = np.clip(cols[v.name] * g, 0, 1)
    fade = np.clip((V[:, 1] - (cut - 0.14 * (ymax - ymin))) / (0.14 * (ymax - ymin)), 0, 1)   # 1 on the head, 0 well below the chin
    # shirt colour: median of the centre photo's lower torso
    img, mask, _ = centre.at(1.0)
    H, W = mask.shape
    box = np.zeros_like(mask); box[int(.78 * H):int(.95 * H), int(.3 * W):int(.7 * W)] = True
    shirt = np.median(img[box & mask], axis=0) if (box & mask).sum() > 100 else np.array([0.55, 0.55, 0.55])
    Wm = np.stack([ws[v.name] * fade for v in views], 1)                # (n_vertices, n_views)
    Cm = np.stack([cols[v.name] for v in views], 1)                     # (n_vertices, n_views, 3)

    def blend(sh):
        w = Wm
        if sh > 0:                                                      # winner-take-most: the best-facing view dominates (sharper, less ghosting)
            w = Wm * (Wm / np.maximum(Wm.max(1, keepdims=True), 1e-9)) ** sh
        wsum = w.sum(1)
        col = (Cm * w[..., None]).sum(1) / np.maximum(wsum, 1e-9)[:, None]
        seen = (wsum > 1e-3) & headm
        out = np.tile(shirt, (len(V), 1))
        if seen.any():
            out[seen] = col[seen]
            unseen_head = headm & ~seen
            if unseen_head.any():
                _, j = cKDTree(V[seen]).query(V[unseen_head]); out[unseen_head] = col[seen][j]
            a = np.clip(wsum / 0.25, 0, 1)[:, None] * (~headm)[:, None]  # below the chin: photo colour only where well seen
            out = np.where((~headm)[:, None], a * col + (1 - a) * shirt, out)
        rgba = np.concatenate([np.clip(out, 0, 1) * 255, np.full((len(V), 1), 255)], 1).astype(np.uint8)
        return trimesh.Trimesh(V, mesh.faces, vertex_colors=rgba, process=False), float(seen.sum() / max(headm.sum(), 1))

    info["variants"] = {sh: blend(sh)[0] for sh in variants}
    out_mesh, seen_frac = blend(sharp)
    info["seen_head"] = round(seen_frac, 3)
    return out_mesh, info


def views_from_files(photos, meta=None):
    """photos: {name: path or PIL image}; meta: {name: {"yaw": deg, ...}}. Masks come from rembg."""
    from PIL import Image
    from rembg import remove, new_session
    sess = new_session()
    out = []
    for name, src in photos.items():
        if name not in DEFAULT_YAW:
            continue
        im = (Image.open(src) if isinstance(src, (str, bytes)) or hasattr(src, "__fspath__") else src).convert("RGB")
        mask = np.asarray(remove(im, session=sess, only_mask=True)) > 127
        yaw = (meta or {}).get(name, {}).get("yaw")
        out.append(View(name, np.asarray(im, np.float32) / 255, mask, DEFAULT_YAW[name] if yaw is None else yaw, trusted=yaw is not None))
    return out
