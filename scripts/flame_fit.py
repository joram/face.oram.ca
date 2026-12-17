"""Fit FLAME (shape + optional expression) to the face region of a Hunyuan bust by alternating
similarity-ICP and a ridge solve for the coefficients.
usage: flame_fit.py MESH.glb FLAME.npz OUT_DIR [n_shape=100] [n_expr=0]"""
import sys
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree

mesh_path, fl, out = sys.argv[1:4]; NS = int(sys.argv[4]) if len(sys.argv) > 4 else 100; NE = int(sys.argv[5]) if len(sys.argv) > 5 else 0
Path(out).mkdir(parents=True, exist_ok=True)
F = np.load(fl); T = F["v_template"]; SD = F["shapedirs"]; faces = F["f"]
B = np.concatenate([SD[:, :, :NS], SD[:, :, 300:300 + NE]], 2) if NE else SD[:, :, :NS]
K = B.shape[2]

m = trimesh.load(mesh_path, force="mesh"); V = np.asarray(m.vertices)
ymin, ymax = V[:, 1].min(), V[:, 1].max(); H = ymax - ymin
pts, fi = trimesh.sample.sample_surface(m, 300000, seed=0)
head = pts[pts[:, 1] > ymax - 0.42 * H]
zc = np.median(head[:, 2]); face = head[head[:, 2] > zc]           # front half of the head
tree = cKDTree(face)

def umeyama(A, Bp):
    ma, mb = A.mean(0), Bp.mean(0); A0, B0 = A - ma, Bp - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A)); d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / A0.var(0).sum(); return s, R, mb - s * R @ ma

# FLAME vertices that make up the face (front half, above the neck)
fv = T[:, 2] > np.percentile(T[:, 2], 40); fv &= T[:, 1] > np.percentile(T[:, 1], 8)
# init: scale so the FLAME front-face height matches the scan's head height
s = 0.6 * H / (T[fv, 1].max() - T[fv, 1].min()); R = np.eye(3)
t = np.array([face[:, 0].mean(), face[:, 1].mean(), face[:, 2].mean()]) - s * T[fv].mean(0)
beta = np.zeros(K); LAM = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
for it in range(25):
    Vf = T + B @ beta
    X = s * Vf[fv] @ R.T + t
    d, j = tree.query(X); keep = d < np.percentile(d, 85)
    A_ = Vf[fv][keep]; tgt = face[j[keep]]
    s, R, t = umeyama(A_, tgt)                       # similarity on current shape
    # ridge solve for beta: s*R*(T + B beta) + t ≈ tgt
    Bk = B[fv][keep]                                  # (n,3,K)
    M = np.einsum("ij,njk->nik", s * R, Bk).reshape(-1, K)
    r = (tgt - (s * T[fv][keep] @ R.T + t)).reshape(-1)
    MtM = M.T @ M
    beta = np.linalg.solve(MtM + LAM * np.trace(MtM) / K * np.eye(K), M.T @ r)
    if it % 6 == 5 or it == 24:
        print(f"iter {it+1:2d}  rms {np.sqrt((d[keep]**2).mean())/H*100:.2f}% of height  |beta| {np.linalg.norm(beta):.2f}")
Vf = (T + B @ beta) * 1.0
X = s * Vf @ R.T + t
d_all, _ = tree.query(X[fv]); print(f"FLAME face -> scan: median {np.median(d_all)/H*100:.2f}%  p90 {np.percentile(d_all,90)/H*100:.2f}%")
col = np.tile([200, 200, 205, 255], (len(X), 1)).astype(np.uint8)
trimesh.Trimesh(X, faces, vertex_colors=col, process=False).export(str(Path(out) / "flame_fit.ply"))
np.savez(Path(out) / "flame_fit.npz", X=X, beta=beta, s=s, R=R, t=t)
