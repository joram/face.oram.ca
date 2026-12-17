"""Geometry-only FLAME prior: fit FLAME to the scan, then pull ONLY the eye and mouth regions onto it.
usage: flame_geo.py MESH.glb FLAME.npz PHOTO_DIR META.json LANDMARKS.npz OUT.glb [radius=0.035] [strength=1.0] [parts=eyes,mouth]"""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import texture

mesh_path, fl, photos, metaf, lmf, outp = sys.argv[1:7]
RAD = float(sys.argv[7]) if len(sys.argv) > 7 else 0.035; STR = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
PARTS = sys.argv[9] if len(sys.argv) > 9 else "eyes,mouth"
EYES = [33,7,163,144,145,153,154,155,133,246,161,160,159,158,157,173, 362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
MOUTH = [61,146,91,181,84,17,314,405,321,375,291,185,40,39,37,0,267,269,270,409,78,95,88,178,87,14,317,402,318,324,308,191,80,81,82,13,312,311,310,415]
F = np.load(fl); T = F["v_template"]; B = F["shapedirs"][:, :, :100]; faces = F["f"]; K = 100
m = trimesh.load(mesh_path, force="mesh"); V = np.asarray(m.vertices, float)
ymin, ymax = V[:, 1].min(), V[:, 1].max(); H = ymax - ymin
lm = np.load(lmf); meta = json.loads(Path(metaf).read_text())
views = [v for v in texture.views_from_files({k: Path(photos) / f"{k}.png" for k in texture.DEFAULT_YAW if (Path(photos) / f"{k}.png").exists()}, meta) if f"{v.name}_lm" in lm.files]
for v in views: v.p, _ = texture.fit_silhouette(v, V[::5], ymin, ymax)
LM = np.zeros((468, 3))
for i in range(468):
    A, b = [], []
    for v in views:
        yaw, s, tx, ty = v.p; W, Hh = lm[f"{v.name}_size"]; u, w = lm[f"{v.name}_lm"][i, 0] * W, lm[f"{v.name}_lm"][i, 1] * Hh
        A += [[s * np.cos(yaw), 0, s * np.sin(yaw)], [0, -s, 0]]; b += [u - tx, w - ty]
    LM[i] = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
pts, _ = trimesh.sample.sample_surface(m, 300000, seed=0)
head = pts[pts[:, 1] > ymax - 0.42 * H]; zc = np.median(head[:, 2]); face = head[head[:, 2] > zc]; tree = cKDTree(face)

def umeyama(A, Bp):
    ma, mb = A.mean(0), Bp.mean(0); A0, B0 = A - ma, Bp - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A)); d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    R = U @ D @ Vt; sc = (S * np.diag(D)).sum() / A0.var(0).sum(); return sc, R, mb - sc * R @ ma
fv = (T[:, 2] > np.percentile(T[:, 2], 40)) & (T[:, 1] > np.percentile(T[:, 1], 8)); fidx = np.where(fv)[0]
s = 0.6 * H / (T[fv, 1].max() - T[fv, 1].min()); R = np.eye(3); t = face.mean(0) - s * T[fv].mean(0); beta = np.zeros(K); LAM, WL = 0.3, 15.0
for it in range(30):
    Vf = T + B @ beta; X = s * Vf @ R.T + t
    d, j = tree.query(X[fv]); keep = d < np.percentile(d, 85)
    Bk, Tk, tgt, A_ = B[fv][keep], T[fv][keep], face[j[keep]], Vf[fv][keep]
    rowsB, rowsR = [Bk], [tgt - (s * Tk @ R.T + t)]
    if it >= 8:
        _, lj = cKDTree(X[fidx]).query(LM); lj = fidx[lj]
        rowsB.append(B[lj] * np.sqrt(WL)); rowsR.append((LM - (s * T[lj] @ R.T + t)) * np.sqrt(WL))
        A_ = np.concatenate([A_, Vf[lj]]); tgt = np.concatenate([tgt, LM])
    s, R, t = umeyama(A_, tgt)
    M = np.concatenate([np.einsum("ij,njk->nik", s * R, b_).reshape(-1, K) for b_ in rowsB]); r = np.concatenate([x.reshape(-1) for x in rowsR])
    r[:len(Bk) * 3] = (tgt[:len(Bk)] - (s * Tk @ R.T + t)).reshape(-1)
    if it >= 8: r[len(Bk) * 3:] = ((LM - (s * T[lj] @ R.T + t)) * np.sqrt(WL)).reshape(-1)
    MtM = M.T @ M; beta = np.linalg.solve(MtM + LAM * np.trace(MtM) / K * np.eye(K), M.T @ r)
XF = s * (T + B @ beta) @ R.T + t; flame = trimesh.Trimesh(XF, faces, process=False)

# weight: near the eye / mouth landmarks (xy distance), front of the head only
def region(idx):
    dd, _ = cKDTree(LM[idx][:, :2]).query(V[:, :2]); return np.clip(1 - (dd - 0.4 * RAD * H) / (0.6 * RAD * H), 0, 1)
w = np.maximum(region(EYES) if "eyes" in PARTS else 0 * V[:, 0], region(MOUTH) if "mouth" in PARTS else 0 * V[:, 0]); w = np.where(V[:, 2] > zc, w, 0.0); w = w * w * (3 - 2 * w)
sel = np.where(w > 0)[0]
cp, dist, _ = trimesh.proximity.ProximityQuery(flame.subdivide().subdivide()).on_surface(V[sel])
wk = STR * w[sel] * np.clip((0.05 * H - dist) / (0.02 * H), 0, 1)
Vn = V.copy(); Vn[sel] += wk[:, None] * (cp - V[sel]); mv = np.zeros(len(V)); mv[sel] = wk
adj = [set() for _ in range(len(V))]
for a, b_, c in m.faces: adj[a] |= {b_, c}; adj[b_] |= {a, c}; adj[c] |= {a, b_}
for _ in range(6):
    Vs = Vn.copy()
    for i in np.where(mv > 0.02)[0]:
        nb = list(adj[i]); Vs[i] = Vn[i] + 0.5 * mv[i] * (Vn[nb].mean(0) - Vn[i])
    Vn = Vs
mv_ = np.linalg.norm(Vn - V, axis=1) / H
print(f"moved {(mv>0.02).sum()} vertices (eyes+mouth only); max {mv_.max()*100:.2f}% mean {mv_[mv>0.02].mean()*100:.2f}% of height")
trimesh.Trimesh(Vn, m.faces, process=False).export(outp)
