"""Experiment 8: bundle-adjust the cameras on the LoFTR matches (epipolar / Sampson cost + landmark anchor), then redo the
triangulation + displacement of experiment 7 and score on the held-out photos.  Held-out photos keep their landmark-PnP cameras and
take no part in matching, adjustment, triangulation or displacement.
usage: experiment_ba.py MESH.glb OUT_PREFIX id=PHOTO_DIR:LANDMARKS.npz"""
import sys, json, itertools, time, os, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2, trimesh
from exp_common import setup_new, mv, cameras, ROOT, geom
sys.path.insert(0, str(ROOT / "worker"))
import refine_surface as rs

mesh_path, prefix = sys.argv[1:3]
srcs, obs, cams, best_f, placed = setup_new(mesh_path, sys.argv[3:])
V = np.asarray(placed.vertices); F = np.asarray(placed.faces); H = float(np.ptp(V[:, 1]))
ids = sorted(cams)
held = [i for n, i in enumerate(ids) if obs[i].name.startswith("px") and n % 5 == 0]
train = [i for i in ids if i not in held]


def rot_deg(i, j, C=cams):
    c = (np.trace(C[i].R @ C[j].R.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


mf = Path(prefix + "_matches.pkl")
if mf.exists():
    matches = pickle.load(open(mf, "rb")); print(f"reusing matches for {len(matches)} pairs", flush=True)
else:
    t0 = time.time(); matches = []
    for i, j in itertools.combinations(train, 2):
        if not 3 <= rot_deg(i, j) <= 30: continue
        a, b, nm = mv.loftr_match(obs[i], obs[j])
        if len(a) >= 15: matches.append((i, j, a, b))
    pickle.dump(matches, open(mf, "wb")); print(f"{len(matches)} pairs matched ({time.time()-t0:.0f}s)", flush=True)

hf = Path(prefix + "_matches_held.pkl")
if hf.exists():
    matches_h = pickle.load(open(hf, "rb"))
else:
    matches_h = []
    for i in held:
        for j in train:
            if not 3 <= rot_deg(i, j) <= 30: continue
            a, b, nm = mv.loftr_match(obs[i], obs[j])
            if len(a) >= 15: matches_h.append((i, j, a, b))
    pickle.dump(matches_h, open(hf, "wb"))
print(f"{len(matches_h)} held-out/training pairs matched (used to adjust the held-out cameras only)", flush=True)

# BA inputs: <=60 matches per pair, landmark anchor from the canonical face (as placed by the PnP step)
rng = np.random.default_rng(0)
sub = []
for i, j, a, b in matches + matches_h:
    k = rng.permutation(len(a))[:60]; sub.append((i, j, a[k], b[k]))
canon_m = trimesh.load(str(ROOT / "experiments" / "canonical_face_model.obj"), process=False, force="mesh")
canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
from scipy.spatial import cKDTree
fp = geom.face_points(trimesh.load(mesh_path, force="mesh"))
s_, R_, t_, _ = cameras.canonical_in_model_frame(cKDTree(fp), fp, canon)
X3, N3 = s_ * canon @ R_.T + t_, cn @ R_.T
sel = np.zeros(468, bool); sel[::4] = True
vis = {c: sel & ((N3 @ cams[c].R.T)[:, 2] < 0.15) for c in train + held}
lm_obs = {c: obs[c].lm for c in train + held}
t0 = time.time()
new_cams, info = cameras.refine_cameras(cams, train + held, sub, lm_obs, X3, vis)
print("  after:", {k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()}, f"({time.time()-t0:.0f}s)", flush=True)
cams_ba = dict(cams); cams_ba.update(new_cams)
sid_ = sorted(cams_ba)
np.savez(prefix + "_cams.npz", ids=sid_, keys=[obs[i].key for i in sid_], held=held, train=train, f=[cams_ba[i].f for i in sid_], cx=[cams_ba[i].cx for i in sid_],
         cy=[cams_ba[i].cy for i in sid_], R=np.array([cams_ba[i].R for i in sid_]), t=np.array([cams_ba[i].t for i in sid_]),
         f_pnp=[cams[i].f for i in sid_], R_pnp=np.array([cams[i].R for i in sid_]), t_pnp=np.array([cams[i].t for i in sid_]))
placed.export(prefix + "_placed.glb")
if os.environ.get("BA_ONLY"): sys.exit(0)

face_z = np.percentile(V[:, 2], 40); region = V[:, 2] > face_z


def cloud(C):
    pts = []
    for i, j, a, b in matches:
        X, err, ang = mv.triangulate_pair(C[i], C[j], a, b, min_angle=3.0)
        if len(X): pts.append(X)
    return np.concatenate(pts)


LONG = 1000.0


def prep(i, C):
    v = obs[i].view; k = LONG / max(v.W, v.H)
    g = cv2.resize(cv2.cvtColor((v.img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return g, mv.scaled(C[i], k, g.shape), k


def score(m, C, label):
    Vm, Fm = np.asarray(m.vertices), np.asarray(m.faces); errs = []
    for i in held:
        gi, ci, k = prep(i, C)
        D = mv.render_depth(ci, Vm, Fm)
        x0, y0 = obs[i].lm.min(0) * k; x1, y1 = obs[i].lm.max(0) * k
        box = np.zeros(D.shape, bool); box[int(y0):int(y1), int(x0):int(x1)] = True
        nbrs = sorted([j for j in train if 4 <= rot_deg(i, j, cams) <= 22], key=lambda j: rot_deg(i, j, cams))[:3]     # same neighbours for every variant
        for j in nbrs:
            gj, cj, _ = prep(j, C)
            w, valid = mv.warp_into(ci, D, cj, gj)
            m_ = valid & box
            if m_.sum() < 500: continue
            errs.append(float(np.abs(mv.local_norm(gi) - mv.local_norm(w))[m_].mean()))
    print(f"  {label:46s} mean error {np.mean(errs):.4f} (n={len(errs)})", flush=True)
    return errs


rows = {}
for name, C in (("PnP cameras", cams), ("bundle-adjusted cameras", cams_ba)):
    P = cloud(C)
    # point cloud agreement: how far the triangulated points scatter from the model (smaller = more self-consistent)
    smp, fi = trimesh.sample.sample_surface(placed, 300000, seed=0); sn = placed.face_normals[fi]
    d, j = cKDTree(smp).query(P[::5]); sd = ((P[::5] - smp[j]) * sn[j]).sum(1) / H * 100
    fz = P[::5][:, 2] > face_z
    print(f"\n[{name}] {len(P)} points; scatter around the model: |dist| median {np.median(np.abs(sd[fz])):.2f}%  MAD {np.median(np.abs(sd[fz]-np.median(sd[fz]))):.2f}%", flush=True)
    new, dinfo, dfield, sup = rs.displace(placed, P, H, region=region)
    print("  displacement:", {k: round(v, 3) for k, v in dinfo.items()}, flush=True)
    sv = np.where(sup > 0)[0]; shuf = dfield.copy(); shuf[sv] = np.random.default_rng(0).permutation(dfield[sv])
    ctrl = trimesh.Trimesh(V + np.asarray(placed.vertex_normals) * (shuf * H)[:, None], F, process=False)
    rows[name] = dict(prior=score(placed, C, "prior model"), disp=score(new, C, "displaced"), ctrl=score(ctrl, C, "shuffled control"))
    new.export(f"{prefix}_{'ba' if 'adjusted' in name else 'pnp'}_displaced.glb")
print("\nsummary (mean held-out prediction error, lower is better; neighbours evaluated with the cameras named in the row):")
for name, r in rows.items():
    n = min(map(len, r.values()))
    print(f"  {name:26s} prior {np.mean(r['prior']):.4f}  displaced {np.mean(r['disp']):.4f}  control {np.mean(r['ctrl']):.4f}   displaced beats prior in {np.mean(np.array(r['disp'][:n]) < np.array(r['prior'][:n])):.0%}, control in {np.mean(np.array(r['ctrl'][:n]) < np.array(r['prior'][:n])):.0%}")
a = rows["PnP cameras"]["prior"]; b = rows["bundle-adjusted cameras"]["prior"]; n = min(len(a), len(b))
print(f"  cameras alone (prior model): BA beats PnP in {np.mean(np.array(b[:n]) < np.array(a[:n])):.0%} of predictions ({np.mean(a):.4f} -> {np.mean(b):.4f})")
json.dump({"ba": info}, open(prefix + "_ba.json", "w"))
