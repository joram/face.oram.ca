"""Rate texture-blend algorithms by predicting a held-out photo, and save each as vN_name.{stl,glb,md}.
Baseline (v1, plain facing-weighted average of all views) is pinned at 50/100.
usage: rate_texture.py MESH.glb PHOTO_DIR META.json OUT_DIR  name[:version] ...      (names from CANDIDATES)"""
import json, sys, time
from pathlib import Path
import numpy as np, trimesh
from scipy import ndimage, sparse
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import texture

mesh_path, photos, metaf, outdir = sys.argv[1:5]; outdir = Path(outdir); outdir.mkdir(exist_ok=True)
m0 = trimesh.load(mesh_path, force="mesh"); mesh = trimesh.Trimesh(m0.vertices, m0.faces, process=False)
V = np.asarray(mesh.vertices, float); Nn = np.asarray(mesh.vertex_normals, float); n = len(V)
ymin, ymax = V[:, 1].min(), V[:, 1].max(); HGT = ymax - ymin; cut = ymax - 0.55 * HGT; headm = V[:, 1] > cut
views = texture.views_from_files({k: Path(photos) / f"{k}.png" for k in texture.DEFAULT_YAW if (Path(photos) / f"{k}.png").exists()}, json.loads(Path(metaf).read_text()))
t0 = time.time(); texture.texture_mesh(mesh, views, log=lambda s: None)       # fits + refines cameras (sets view.p)
views.sort(key=lambda v: abs(v.p[0])); names = [v.name for v in views]; centre = views[0]
print(f"cameras fitted in {time.time()-t0:.0f}s: " + ", ".join(f"{v.name} {np.degrees(v.p[0]):+.0f}°" for v in views), flush=True)
parts = [texture.view_parts(v, v.p, V, Nn, 1.0) for v in views]
C = np.stack([p[0] for p in parts], 1); BASE = np.stack([p[1] for p in parts], 1); NZ = np.stack([p[2] for p in parts], 1)
W3 = BASE * NZ ** 3
GAIN = np.ones((len(views), 3))
for i in range(1, len(views)):                                                   # exposure: match each view's tone to the centre view
    both = headm & (W3[:, 0] > .15) & (W3[:, i] > .15)
    if both.sum() > 300: GAIN[i] = C[both, 0].mean(0) / np.maximum(C[both, i].mean(0), 1e-3); C[:, i] = np.clip(C[:, i] * GAIN[i], 0, 1)
fade = np.clip((V[:, 1] - (cut - 0.14 * HGT)) / (0.14 * HGT), 0, 1)
img, mk, _ = centre.at(1.0); Hh, Ww = mk.shape; box = np.zeros_like(mk); box[int(.78*Hh):int(.95*Hh), int(.3*Ww):int(.7*Ww)] = True
SHIRT = np.median(img[box & mk], axis=0)
A = sparse.coo_matrix((np.ones(len(mesh.edges)), (mesh.edges[:, 0], mesh.edges[:, 1])), shape=(n, n)).tocsr(); A = A + A.T + sparse.eye(n)

def msmooth(c, w, iters):                                                        # masked mesh smoothing (only over vertices that have data)
    cw = c * w[:, None]
    for _ in range(iters):
        cw = A @ cw; w = A @ w
        cw /= np.maximum(w, 1e-9)[:, None] * 1.0; cw = cw * w[:, None] if False else cw
        w = w / 1.0
    return cw
def smooth(c, w, iters):
    num, den = c * w[:, None], w.copy()
    for _ in range(iters): num, den = A @ num, A @ den
    return num / np.maximum(den, 1e-9)[:, None]

# ---- candidate algorithms: f(C, BASE, NZ) -> (colour (n,3), weight sum (n,)) on the given subset of views ----
def avg(C, BASE, NZ, p=3.0, sh=0.0):
    w = BASE * NZ ** p
    if sh > 0: w = w * (w / np.maximum(w.max(1, keepdims=True), 1e-9)) ** sh
    s = w.sum(1); return (C * w[..., None]).sum(1) / np.maximum(s, 1e-9)[:, None], s
def multiband(C, BASE, NZ, p=3.0, sh=8.0, it=12):
    """low frequencies: facing-weighted average of mesh-smoothed colours (consistent exposure, no ghost edges);
       high frequencies: detail (colour - its own smooth) from the best-facing view only"""
    w = BASE * NZ ** p; s = w.sum(1)
    LF = np.stack([smooth(C[:, i], BASE[:, i], it) for i in range(C.shape[1])], 1)
    low = (LF * w[..., None]).sum(1) / np.maximum(s, 1e-9)[:, None]
    ws = w * (w / np.maximum(w.max(1, keepdims=True), 1e-9)) ** sh
    hf = ((C - LF) * ws[..., None]).sum(1) / np.maximum(ws.sum(1), 1e-9)[:, None]
    return np.clip(low + hf, 0, 1), s
CANDIDATES = {
    "baseline_avg":   (lambda C, B, N, ix: avg(C, B, N), "Facing-weighted average of every view that sees a vertex: w = visible * edge_falloff * cos(facing)^3; colour = sum(w*c)/sum(w).", {}),
    "winner_sh4":     (lambda C, B, N, ix: avg(C, B, N, sh=4), "As baseline, but weights are multiplied by (w/w_max)^4 so the best-facing view dominates and others fade out (winner-take-most).", {"sh": 4}),
    "winner_sh10":    (lambda C, B, N, ix: avg(C, B, N, sh=10), "As baseline with winner-take-most exponent 10 (nearly one view per vertex).", {"sh": 10}),
    "winner_sh20":    (lambda C, B, N, ix: avg(C, B, N, sh=20), "As baseline with winner-take-most exponent 20 (hard view selection, soft only at ties).", {"sh": 20}),
    "winner_sh10_p6": (lambda C, B, N, ix: avg(C, B, N, p=6, sh=10), "Winner-take-most exponent 10 with a sharper facing term cos^6.", {"p": 6, "sh": 10}),
    "multiband":      (lambda C, B, N, ix: multiband(C, B, N), "Two-band blend: low frequencies = facing-weighted average of mesh-smoothed colours (12 smoothing passes); high frequencies = detail residual of the best-facing view only (exponent 8).", {}),
    "multiband_it25": (lambda C, B, N, ix: multiband(C, B, N, it=25), "Multiband with a wider low/high split (25 smoothing passes).", {"it": 25}),
    "multiband_sh20": (lambda C, B, N, ix: multiband(C, B, N, sh=20), "Multiband with stricter best-view selection for the detail band (exponent 20).", {"sh": 20}),
}

# ---- held-out-view evaluation ----
def splat(idx, col, view, k):
    img, mask, _ = view.at(k); H, W = mask.shape
    u, v, z, _ = texture.project(V[idx], None, view.p[0], view.p[1] * k, view.p[2] * k, view.p[3] * k)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int); ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    zb = np.full((H, W), -np.inf); np.maximum.at(zb, (vi[ok], ui[ok]), z[ok]); top = ok & (z >= zb[np.clip(vi, 0, H-1), np.clip(ui, 0, W-1)] - 0.01)
    acc = np.zeros((H, W, 3)); cnt = np.zeros((H, W))
    for c in range(3): np.add.at(acc[..., c], (vi[top], ui[top]), col[top, c])
    np.add.at(cnt, (vi[top], ui[top]), 1)
    cov = ndimage.binary_closing(cnt > 0, iterations=2); cov = ndimage.binary_fill_holes(cov)
    ind = ndimage.distance_transform_edt(cnt == 0, return_distances=False, return_indices=True)
    out = acc / np.maximum(cnt, 1)[..., None]; out = out[ind[0], ind[1]]
    return out, cov, img, mask
def grad(g): return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
HELD = [nm for nm in ("yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40", "center") if nm in names]
def evaluate(fn):
    errs, shs = [], []
    for h in HELD:
        hi = names.index(h); keep = [i for i in range(len(names)) if i != hi]
        col, ws = fn(C[:, keep], BASE[:, keep], NZ[:, keep], keep)
        seen = headm & (ws > 1e-3) & (BASE[:, hi] > .5) & (NZ[:, hi] > .5)
        idx = np.where(seen)[0]
        out, cov, img, mask = splat(idx, col[idx], views[hi], 0.5)
        reg = cov & mask & ndimage.binary_erosion(mask, iterations=6)
        if reg.sum() < 500: continue
        g = (img[reg].mean(0) / np.maximum(out[reg].mean(0), 1e-3)); out = np.clip(out * g, 0, 1)
        e = np.abs(ndimage.gaussian_filter(out, (1.5, 1.5, 0)) - ndimage.gaussian_filter(img, (1.5, 1.5, 0)))[reg].mean()
        go, gp = out.mean(2), img.mean(2)
        ho, hp = (go - ndimage.gaussian_filter(go, 2.0))[reg], (gp - ndimage.gaussian_filter(gp, 2.0))[reg]
        corr = float((ho * hp).sum() / np.sqrt((ho ** 2).sum() * (hp ** 2).sum() + 1e-12))     # does the render's fine detail match the photo's?
        errs.append(e); shs.append(max(corr, 1e-3))
    return float(np.mean(errs)), float(np.mean(shs))

def full_mesh(fn):
    col, ws = fn(C, BASE, NZ, list(range(len(views)))); w = ws * fade
    seen = (w > 1e-3) & headm; out = np.tile(SHIRT, (n, 1))
    from scipy.spatial import cKDTree
    out[seen] = col[seen]
    un = headm & ~seen
    if un.any(): _, j = cKDTree(V[seen]).query(V[un]); out[un] = col[seen][j]
    a = (np.clip(w / .25, 0, 1) * (~headm))[:, None]; out = np.where((~headm)[:, None], a * col + (1 - a) * SHIRT, out)
    return np.clip(out, 0, 1)

VIS = json.loads((outdir / "visual.json").read_text()) if (outdir / "visual.json").exists() else {}
def save(ver, name, desc, params, col, e, sh, score, parent, note):
    vis = VIS.get(name); note = (f"**Visual rating: {vis[0]} / 100** — {vis[1]}" if vis else note)
    lin = np.where(col <= .04045, col / 12.92, ((col + .055) / 1.055) ** 2.4)
    glb = trimesh.Trimesh(V, mesh.faces, vertex_colors=np.concatenate([lin * 255, np.full((n, 1), 255)], 1).round().astype(np.uint8), process=False)
    glb.export(str(outdir / f"v{ver}_{name}.glb"), include_normals=True)
    z = V[:, [0, 2, 1]].copy(); z[:, 1] *= -1; z *= 100 / HGT; z[:, :2] -= z[:, :2].mean(0); z[:, 2] -= z[:, 2].min()      # Y-up -> Z-up, 100 mm tall, on z=0
    trimesh.Trimesh(z, mesh.faces, process=False).export(str(outdir / f"v{ver}_{name}.stl"))
    (outdir / f"v{ver}_{name}.md").write_text(f"""# v{ver} {name}

**Score: {score:.1f} / 100** (v1 baseline = 50)  ·  parent: {parent}

## Algorithm
{desc}

Parameters: `{json.dumps(params)}`

## Pipeline (shared by every version)
1. Mesh = job `ede733bc` Hunyuan3D-2mv output (single run, resolution 320, 3 input views). Geometry is identical across texture versions, so the STLs match; the colour lives in the `.glb`.
2. Fit an orthographic camera per photo (yaw, scale, shift) to the rembg silhouette, seeded from the capture-time MediaPipe yaw; refine by colour agreement with the neighbouring view.
3. Project the 7 photos (1920x1080) onto the vertices with z-buffer visibility and a mask-edge falloff; match each view's tone to the centre view.
4. Blend per the algorithm above; below the chin fade to the shirt colour (median of the centre photo's torso).

## How it was rated
Leave-one-view-out: colours are built from six views, the mesh is rendered from the seventh view's fitted camera and compared to that real photo
(held-out views: {", ".join(HELD)}). Two numbers, averaged over views:
- error = mean |blur(render) - blur(photo)| on the face region after a per-channel gain (lower is better): **{e:.4f}**
- detail correlation = correlation between the high-frequency band (image minus its 2 px blur) of the render and of the photo (higher is better; seams and noise do not count): **{sh:.3f}**

score = 50 + 25 * log2(err_baseline / err) + 1500 * (corr - corr_baseline) (the correlation term limited to +-40), clipped to 0..100.

## Notes
{note}
""")

import cv2
class _V:                                                                        # a View whose image has been replaced (flow-warped)
    def __init__(self, v, img): self.img, self.mask, self.k = img, v.mask, v.k; self._res = {}
    at = texture.View.at
def flow_align_colours(idx, inner, max_px=10.0, passes=1):
    """for each view i in idx: warp its photo onto the consensus of the other views in idx (Farneback flow on the face), return re-sampled colours.
    passes > 1: later passes build the consensus from the already-warped colours of the other views."""
    cur = {j: C[:, j] for j in idx}
    for _ in range(passes):
        new = {}
        for i in idx:
            others = [j for j in idx if j != i]
            cons, ws = inner(np.stack([cur[j] for j in others], 1), BASE[:, others], NZ[:, others])
            sel = np.where(headm & (ws > 1e-3) & (BASE[:, i] > .5) & (NZ[:, i] > .4))[0]
            R, cov, img, mask = splat(sel, cons[sel], views[i], 0.5)
            g = img[cov & mask].mean(0) / np.maximum(R[cov & mask].mean(0), 1e-3); R = np.clip(R * g, 0, 1)
            gr = (R.mean(2) * 255).astype(np.uint8); gp = (img.mean(2) * 255).astype(np.uint8)
            flow = cv2.calcOpticalFlowFarneback(gr, gp, None, 0.5, 4, 25, 5, 7, 1.5, 0)
            reg = ndimage.gaussian_filter((cov & mask & ndimage.binary_erosion(mask, iterations=6)).astype(float), 6)
            flow = ndimage.gaussian_filter(flow, (6, 6, 0)) * reg[..., None]
            mag = np.hypot(flow[..., 0], flow[..., 1]); flow *= np.minimum(1, max_px / np.maximum(mag, 1e-6))[..., None]
            v = views[i]; Hf, Wf = v.mask.shape; kx, ky = Wf / flow.shape[1], Hf / flow.shape[0]
            fu = ndimage.zoom(flow[..., 0], (ky, kx), order=1) * kx; fv = ndimage.zoom(flow[..., 1], (ky, kx), order=1) * ky
            yy, xx = np.mgrid[0:Hf, 0:Wf].astype(np.float32)
            warped = np.stack([ndimage.map_coordinates(v.img[..., c], [yy + fv[:Hf, :Wf], xx + fu[:Hf, :Wf]], order=1, mode="nearest") for c in range(3)], -1)
            col, _, _ = texture.view_parts(_V(v, warped), v.p, V, Nn, 1.0)
            new[i] = np.clip(col * GAIN[i], 0, 1)
        cur = new
    return cur
def despeckle(col, thr=0.10):
    """vertices whose colour jumps away from their mesh neighbourhood (a view mis-sampled there) take the neighbourhood colour"""
    sm = smooth(col, np.ones(len(col)), 3); dev = np.abs(col - sm).max(1)
    out = col.copy(); m = headm & (dev > thr); out[m] = sm[m]; return out
def flow_candidate(inner_name, px=10.0, passes=1, clean=False):
    inner = lambda C_, B_, N_: CANDIDATES[inner_name][0](C_, B_, N_, None)
    def f(C_, B_, N_, ix):
        ix = list(ix); warped = flow_align_colours(ix, inner, px, passes)
        col, ws = CANDIDATES[inner_name][0](np.stack([warped[i] for i in ix], 1), B_, N_, ix)
        return (despeckle(col) if clean else col), ws
    return f
CANDIDATES["flow_multiband"] = (flow_candidate("multiband_sh20"), "Dense-flow registration then multiband: each photo is warped (Farneback optical flow at half resolution, smoothed, limited to 10 px) onto the consensus render of the OTHER views, inside the face region, so features such as eyes, brows and nose land on the same surface point in every view; then the multiband (v8) blend is applied to the warped colours.", {"flow_px_max": 10, "inner": "multiband_sh20"})
CANDIDATES["flow_mb_it2"] = (flow_candidate("multiband_sh20", passes=2), "flow_multiband with two flow passes: the second pass warps each photo onto a consensus built from the already-warped colours of the other views.", {"flow_px_max": 10, "passes": 2})
CANDIDATES["flow_mb_px16"] = (flow_candidate("multiband_sh20", px=16.0), "flow_multiband with the flow displacement limit raised from 10 to 16 px (half-resolution pixels), to catch larger misalignments.", {"flow_px_max": 16, "passes": 1})
CANDIDATES["flow_mb_clean"] = (flow_candidate("multiband_sh20", clean=True), "flow_multiband followed by an outlier despeckle: vertices whose colour differs by more than 0.10 (any channel) from their 3-ring mesh neighbourhood are replaced by the neighbourhood colour (fixes isolated mis-sampled spots such as the nose tip).", {"flow_px_max": 10, "despeckle_thr": 0.10})
CANDIDATES["flow_mb_it2_clean"] = (flow_candidate("multiband_sh20", passes=2, clean=True), "Two flow passes plus the outlier despeckle.", {"flow_px_max": 10, "passes": 2, "despeckle_thr": 0.10})
CANDIDATES["flow_avg"] = (flow_candidate("baseline_avg"), "Dense-flow registration (as flow_multiband) followed by the plain facing-weighted average of v1.", {"flow_px_max": 10, "inner": "baseline_avg"})

if __name__ == "__main__":
    base_e, base_sh = evaluate(CANDIDATES["baseline_avg"][0]); print(f"baseline: err {base_e:.4f} detail-corr {base_sh:.3f}", flush=True)
    results = {}
    for a in sys.argv[5:]:
        name, _, ver = a.partition(":"); fn, desc, params = CANDIDATES[name]
        e, sh = evaluate(fn); score = float(np.clip(50 + 25 * np.log2(base_e / e) + float(np.clip(1500 * (sh - base_sh), -40, 40)), 0, 100))
        print(f"v{ver} {name:16s} err {e:.4f} ({base_e/e:.2f}x)  corr {sh:.3f}  score {score:.1f}", flush=True)
        save(ver, name, desc, params, full_mesh(fn), e, sh, score, "v1 baseline" if name != "baseline_avg" else "-", "")
