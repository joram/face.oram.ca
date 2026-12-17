"""Experiment 2: landmark-driven perspective poses (solvePnPRansac against the MediaPipe canonical face placed on the model) vs the
silhouette-only poses of experiment 1.  Poses/focal use NON-test landmarks only; the 21 STABLE landmarks are held out and used for the
same leave-one-out triangulation test as experiment 1 (% of face height).
usage: experiment_cameras2.py MESH.glb exp1.json OUT.json id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys, json
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import cameras, geom, observations as ob

mesh_path, exp1_path, out_path = sys.argv[1:4]
srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in sys.argv[4:]}
mesh = trimesh.load(mesh_path, force="mesh")
exp1 = json.loads(Path(exp1_path).read_text())
obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
assert [o.key for o in obs] == exp1["keys"]

canon_m = trimesh.load(str(ROOT / "experiments" / "canonical_face_model.obj"), process=False, force="mesh")
canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
fp = geom.face_points(mesh); tree = cKDTree(fp)
s, R, t, res = cameras.canonical_in_model_frame(tree, fp, canon)
print(f"canonical face -> model: scale {s:.3f}, residual {res:.4f}", flush=True)
X = s * canon @ R.T + t; N = cn @ R.T
TEST = np.array(ob.STABLE); FIT = np.setdiff1d(np.arange(468), TEST)

by_src = {sid: [i for i, o in enumerate(obs) if o.source == sid and o.lm is not None] for sid in srcs}
FAC = np.exp(np.linspace(np.log(0.5), np.log(4.0), 16))
best_f, cams = {}, {}
for sid, ids in by_src.items():
    best = None
    for fac in FAC:
        tot, got = [], {}
        for i in ids:
            v = obs[i].view; fh = np.ptp(obs[i].lm[:, 1])
            r = cameras.solve_pnp(X[FIT], obs[i].lm[FIT], fac * max(v.W, v.H), v.W / 2, v.H / 2, v.W, v.H, 0.01 * fh, N[FIT])
            if r is None: tot.append(1.0); continue
            got[i] = r[0]; tot.append(r[2] / fh)
        sc = float(np.mean(tot))
        if best is None or sc < best[0]: best = (sc, fac, got)
    best_f[sid] = float(best[1]); cams.update(best[2])
    print(f"source {sid}: {obs[ids[0]].view.W}x{obs[ids[0]].view.H}  best f = {best[1]:.2f} x long side, mean PnP residual {best[0]*100:.2f}% of face height, "
          f"{len(best[2])}/{len(ids)} photos solved", flush=True)

with_lm = [i for i in range(len(obs)) if i in cams]
def ortho_tri(ps, pts):
    A, b = [], []
    for (yaw, sc_, tx, ty), (u, w) in zip(ps, pts):
        A += [[sc_ * np.cos(yaw), 0, sc_ * np.sin(yaw)], [0, -sc_, 0]]; b += [u - tx, w - ty]
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
errs = {"ortho": {}, "pnp": {}, "canon": {}}
for i in with_lm:
    o = obs[i]; others = [j for j in with_lm if j != i]; fh = np.ptp(o.lm[:, 1]); eo, ep, ec = [], [], []
    yaw, sc_, tx, ty = exp1["fits"][i]["ortho"]
    for lmk in TEST:
        pts = [obs[j].lm[lmk] for j in others]
        Xo = ortho_tri([exp1["fits"][j]["ortho"] for j in others], pts)
        uo = np.array([sc_ * (Xo[0] * np.cos(yaw) + Xo[2] * np.sin(yaw)) + tx, -sc_ * Xo[1] + ty])
        Xp = cameras.triangulate([cams[j] for j in others], pts)
        eo.append(np.linalg.norm(uo - o.lm[lmk]) / fh * 100)
        ep.append(np.linalg.norm(cams[i].project(Xp[None])[0][0] - o.lm[lmk]) / fh * 100)
        ec.append(np.linalg.norm(cams[i].project(X[lmk][None])[0][0] - o.lm[lmk]) / fh * 100)    # no triangulation: the canonical point itself
    errs["ortho"][i], errs["pnp"][i], errs["canon"][i] = map(float, (np.median(eo), np.median(ep), np.median(ec)))
print("\nheld-out landmark error (% of face height, median over 21 stable landmarks)")
print(f"{'photo':22s} {'yaw hint':>8s} {'yaw PnP':>8s}  ortho(sil)  PnP+tri  PnP canon")
for i in with_lm:
    print(f"{obs[i].key[:22]:22s} {np.degrees(obs[i].view.yaw0):8.0f} {cams[i].yaw_deg():8.0f}  {errs['ortho'][i]:9.2f}  {errs['pnp'][i]:7.2f}  {errs['canon'][i]:8.2f}")
for sid in list(srcs) + ["ALL"]:
    ids = [i for i in with_lm if sid == "ALL" or obs[i].source == sid]
    print(f"{sid:6s} median  ortho(sil) {np.median([errs['ortho'][i] for i in ids]):.2f}   PnP+tri {np.median([errs['pnp'][i] for i in ids]):.2f}   "
          f"PnP canon {np.median([errs['canon'][i] for i in ids]):.2f}   | mean {np.mean([errs['ortho'][i] for i in ids]):.2f} / {np.mean([errs['pnp'][i] for i in ids]):.2f} / {np.mean([errs['canon'][i] for i in ids]):.2f}")
# silhouette agreement of the PnP cameras with the model (not used in the PnP fit). The model came from a different frame than the
# canonical face, so also fit ONE similarity placing the model among the (fixed) cameras, for all photos at once.
print()
from scipy import optimize
from scipy.spatial.transform import Rotation
Fs = np.asarray(mesh.faces)[np.random.default_rng(0).choice(len(mesh.faces), 30000, replace=False)]; Vm = np.asarray(mesh.vertices)
prep = []
for i in with_lm:
    v = obs[i].view; k = min(v.k, 0.18); mask = v.at(v.k)[1]
    import cv2
    mk = cv2.resize(mask.astype(np.uint8), (int(v.W * k), int(v.H * k)), interpolation=cv2.INTER_NEAREST).astype(bool)
    r0 = int(np.argmax(mk.any(1))); r1 = int(r0 + 0.5 * mk.shape[0])
    prep.append((i, k, mk, r0, r1))
def mean_iou(G, per=False):
    sc_, rv, tt = np.exp(G[0]), G[1:4], G[4:7]
    Vg = sc_ * Vm @ Rotation.from_rotvec(rv).as_matrix().T + tt
    out = {}
    for i, k, mk, r0, r1 in prep:
        c = cameras.PnPCamera(cams[i].f * k, cams[i].cx * k, cams[i].cy * k, mk.shape[1], mk.shape[0], cams[i].R, cams[i].t)
        sil = cameras.silhouette(c, Vg, Fs)[r0:r1]; m_ = mk[r0:r1]
        out[i] = (sil & m_).sum() / max((sil | m_).sum(), 1)
    return out if per else float(np.mean(list(out.values())))
G0 = np.zeros(7)
print(f"head-silhouette IoU with the model as placed by the canonical-face ICP: {mean_iou(G0):.3f}")
step = np.array([0.04, 0.03, 0.03, 0.03, 0.05, 0.05, 0.05]) * np.array([1, 1, 1, 1, np.ptp(Vm[:, 1]) / 2] * 1 + [np.ptp(Vm[:, 1]) / 2] * 2)[:7]
sim = np.vstack([G0] + [G0 + np.eye(7)[j] * step[j] for j in range(7)])
r = optimize.minimize(lambda g: 1 - mean_iou(g), G0, method="Nelder-Mead", options=dict(initial_simplex=sim, maxiter=350, xatol=1e-4, fatol=1e-5))
print(f"after one shared placement of the model among the cameras: mean IoU {1 - r.fun:.3f}  (scale x{np.exp(r.x[0]):.3f}, rot {np.degrees(np.linalg.norm(r.x[1:4])):.1f} deg)")
per = mean_iou(r.x, per=True)
for sid, ids in by_src.items():
    print(f"  source {sid}: mean IoU {np.mean([per[i] for i in ids if i in per]):.3f}   (silhouette-only ortho fit, per photo, earlier: {np.mean([exp1['fits'][i]['iou_ortho'] for i in ids]):.3f})")
Path(out_path).write_text(json.dumps({"best_f": best_f, "scale": float(s), "placement": list(map(float, r.x)), "err": {k: {str(i): v for i, v in d.items()} for k, d in errs.items()}}))
