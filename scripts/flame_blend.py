"""FLAME prior pipeline: (1) refit FLAME with photo landmarks, (2) pull the scan's face region onto it, (3) texture.
usage: flame_blend.py MESH.glb FLAME.npz PRIOR.npz(landmarks 3D) PHOTO_DIR META.json OUT_DIR"""
import json, sys, time
from pathlib import Path
import numpy as np, trimesh
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import texture

mesh_path, fl, priorf, photos, metaf, out = sys.argv[1:7]; out = Path(out); out.mkdir(parents=True, exist_ok=True)
OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
F = np.load(fl); T = F["v_template"]; B = F["shapedirs"][:, :, :100]; faces = F["f"]; K = B.shape[2]
m = trimesh.load(mesh_path, force="mesh"); V = np.asarray(m.vertices, float)
ymin, ymax = V[:, 1].min(), V[:, 1].max(); H = ymax - ymin
LM = np.load(priorf)["X"][:468]
pts, _ = trimesh.sample.sample_surface(m, 300000, seed=0)
head = pts[pts[:, 1] > ymax - 0.42 * H]; zc = np.median(head[:, 2]); face = head[head[:, 2] > zc]; tree = cKDTree(face)

def umeyama(A, Bp):
    ma, mb = A.mean(0), Bp.mean(0); A0, B0 = A - ma, Bp - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A)); d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    R = U @ D @ Vt; return (S * np.diag(D)).sum() / A0.var(0).sum(), R, mb - (S * np.diag(D)).sum() / A0.var(0).sum() * R @ ma

fv = (T[:, 2] > np.percentile(T[:, 2], 40)) & (T[:, 1] > np.percentile(T[:, 1], 8))
s = 0.6 * H / (T[fv, 1].max() - T[fv, 1].min()); R = np.eye(3); t = face.mean(0) - s * T[fv].mean(0)
beta = np.zeros(K); LAM, WL = 0.3, 15.0
fidx = np.where(fv)[0]
for it in range(30):
    Vf = T + B @ beta; X = s * Vf @ R.T + t
    d, j = tree.query(X[fv]); keep = d < np.percentile(d, 85)
    A_, tgt, Bk, Tk = Vf[fv][keep], face[j[keep]], B[fv][keep], T[fv][keep]
    rows_B, rows_r = [Bk], [tgt - (s * Tk @ R.T + t)]
    if it >= 8:                                           # landmark term: each landmark -> nearest current FLAME face vertex
        _, lj = cKDTree(X[fidx]).query(LM); lj = fidx[lj]
        rows_B += [B[lj] * np.sqrt(WL)]; rows_r += [(LM - (s * T[lj] @ R.T + t)) * np.sqrt(WL)]
        A_ = np.concatenate([A_, Vf[lj]]); tgt = np.concatenate([tgt, LM])
    s, R, t = umeyama(A_, tgt)
    M = np.concatenate([np.einsum("ij,njk->nik", s * R, b).reshape(-1, K) for b in rows_B])
    r = np.concatenate([(rr).reshape(-1) for rr in [ (tg - (s * tv @ R.T + t)) for tg, tv in
        [(tgt[:len(Bk)], Tk)] + ([(tgt[len(Bk):], T[lj])] if it >= 8 else [])]])
    if it >= 8: r[len(Bk) * 3:] *= np.sqrt(WL)
    MtM = M.T @ M; beta = np.linalg.solve(MtM + LAM * np.trace(MtM) / K * np.eye(K), M.T @ r)
Vf = T + B @ beta; XF = s * Vf @ R.T + t
dd, _ = tree.query(XF[fv]); print(f"[1] FLAME fit with landmarks: face->scan median {np.median(dd)/H*100:.2f}% p90 {np.percentile(dd,90)/H*100:.2f}%  |beta| {np.linalg.norm(beta):.1f}")
flame = trimesh.Trimesh(XF, faces, process=False); flame.export(str(out / "flame_fit.ply"))

# (2) pull the scan's face region onto the FLAME surface
poly = LM[OVAL][:, :2]; path = MPath(poly)
inside = path.contains_points(V[:, :2]) & (V[:, 2] > zc)
edge = np.concatenate([np.linspace(poly[i], poly[(i + 1) % len(poly)], 40) for i in range(len(poly))]); etree = cKDTree(edge)
de, _ = etree.query(V[:, :2])
w = np.where(inside, np.clip(de / (0.05 * H), 0, 1), 0.0); w = w * w * (3 - 2 * w)
q = trimesh.proximity.ProximityQuery(flame.subdivide().subdivide())
cp, dist, _ = q.on_surface(V[w > 0])
wk = w[w > 0] * np.clip((0.05 * H - dist) / (0.02 * H), 0, 1)           # skip where the scan is far from FLAME (beard, hair, folds)
Vn = V.copy(); Vn[w > 0] += wk[:, None] * (cp - V[w > 0]); mv = np.zeros(len(V)); mv[np.where(w > 0)[0]] = wk
# light smoothing, only where we moved things
adj = [set() for _ in range(len(V))]
for a, b_, c in m.faces:
    adj[a] |= {b_, c}; adj[b_] |= {a, c}; adj[c] |= {a, b_}
for _ in range(6):
    Vs = Vn.copy()
    for i in np.where(mv > 0.02)[0]:
        nb = list(adj[i]); Vs[i] = Vn[i] + 0.5 * mv[i] * (Vn[nb].mean(0) - Vn[i])
    Vn = Vs
moved = np.linalg.norm(Vn - V, axis=1) / H
print(f"[2] moved {(mv>0.02).sum()} of {len(V)} vertices; max move {moved.max()*100:.2f}% of height, mean {moved[mv>0.02].mean()*100:.2f}%")
blend = trimesh.Trimesh(Vn, m.faces, process=False); blend.export(str(out / "blend.glb")); blend.export(str(out / "blend.stl"))

# (3) colour from the photos
meta = json.loads(Path(metaf).read_text())
views = texture.views_from_files({n: Path(photos) / f"{n}.png" for n in texture.DEFAULT_YAW if (Path(photos) / f"{n}.png").exists()}, meta)
t0 = time.time(); tm, info = texture.texture_mesh(blend, views, log=lambda s_: print(f"   {time.time()-t0:4.0f}s {s_}", flush=True))
tm.export(str(out / "blend_textured.ply")); tm.export(str(out / "blend_textured.glb"))
print("[3] textured; seen_head", info["seen_head"])
