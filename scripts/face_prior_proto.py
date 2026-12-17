"""Triangulate MediaPipe face landmarks into the Hunyuan mesh frame and measure where the scan disagrees.
usage: face_prior_proto.py MESH.glb PHOTO_DIR LANDMARKS.npz META.json OUT.npz"""
import json, sys
from pathlib import Path
import numpy as np, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import texture

mesh_path, src, lmf, metaf, out = sys.argv[1:6]
lm = np.load(lmf); meta = json.loads(Path(metaf).read_text())
m = trimesh.load(mesh_path, force="mesh"); V = np.asarray(m.vertices)
ymin, ymax = V[:, 1].min(), V[:, 1].max()
views = [v for v in texture.views_from_files({n: Path(src) / f"{n}.png" for n in texture.DEFAULT_YAW if (Path(src) / f"{n}.png").exists()}, meta)
         if f"{v.name}_lm" in lm.files]
for v in views:
    v.p, iou = texture.fit_silhouette(v, V[::5], ymin, ymax)
    print(v.name, "yaw", round(float(np.degrees(v.p[0])), 1), "iou", round(float(iou), 3))

n = lm["center_lm"].shape[0]; X = np.zeros((n, 3)); resid = np.zeros(n)
for i in range(n):
    A, b = [], []
    for v in views:
        yaw, s, tx, ty = v.p; W, H = lm[f"{v.name}_size"]
        u, w = lm[f"{v.name}_lm"][i, 0] * W, lm[f"{v.name}_lm"][i, 1] * H
        A += [[s * np.cos(yaw), 0, s * np.sin(yaw)], [0, -s, 0]]; b += [u - tx, w - ty]
    sol, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    X[i] = sol; resid[i] = np.linalg.norm(np.array(A) @ sol - np.array(b))
H = ymax - ymin
from scipy.spatial import cKDTree
pts, fi = trimesh.sample.sample_surface(m, 600000, seed=0)
nrm = m.face_normals[fi]
dd, j = cKDTree(pts).query(X)
d = dd
sd = -np.einsum("ij,ij->i", X - pts[j], nrm[j])      # + means the landmark is inside the scan surface
print(f"landmarks: {n}; reprojection resid median {np.median(resid):.1f}px; mesh height {H:.3f}")
print(f"distance landmark->Hunyuan surface: median {np.median(d)/H*100:.2f}% of height, p90 {np.percentile(d,90)/H*100:.2f}%")
print(f"signed (+ inside mesh): median {np.median(sd)/H*100:+.2f}%  (nose tip idx1: {sd[1]/H*100:+.2f}%)")
np.savez(out, X=X, resid=resid, dist=d, signed=sd, height=H)
