"""Experiment 7: dense precision frames -> LoFTR triangulation -> confidence-weighted displacement of the model's face -> does it
predict HELD-OUT photos better?  Held-out: every 5th photo takes no part in matching/triangulation/displacement.  Score: for each
held-out photo, warp its two nearest (in pose) training photos into it through the model's depth and compare with local-contrast
normalised L1 over the face (same measure as experiment 4).  Controls: the displacement field shuffled over the supported vertices.
usage: experiment_precision.py MESH.glb OUT_PREFIX id=PHOTO_DIR:LANDMARKS.npz"""
import sys, json, itertools, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2, trimesh
from exp_common import setup_new, mv, cameras, ROOT
sys.path.insert(0, str(ROOT / "worker"))
import refine_surface as rs

mesh_path, prefix = sys.argv[1:3]
srcs, obs, cams, best_f, placed = setup_new(mesh_path, sys.argv[3:])
V = np.asarray(placed.vertices); F = np.asarray(placed.faces); H = float(np.ptp(V[:, 1]))
ids = sorted(cams)
held = [i for n, i in enumerate(ids) if obs[i].name.startswith("px") and n % 5 == 0]
train = [i for i in ids if i not in held]
print(f"{len(ids)} photos with cameras; {len(held)} held out, {len(train)} for matching", flush=True)


def rot_deg(i, j):
    c = (np.trace(cams[i].R @ cams[j].R.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


import os
if os.environ.get("REUSE") and Path(prefix + "_points.npz").exists():
    P = np.load(prefix + "_points.npz")["P"]; print(f"reusing {len(P)} saved points", flush=True)
else:
    t0 = time.time()
    pts, rows = [], []
    for i, j in itertools.combinations(train, 2):
        a_ = rot_deg(i, j)
        if not 3 <= a_ <= 30: continue
        a, b, nm = mv.loftr_match(obs[i], obs[j])
        X, err, ang = mv.triangulate_pair(cams[i], cams[j], a, b, min_angle=3.0)
        rows.append((i, j, nm, len(a), len(X)))
        if len(X): pts.append(X)
    P = np.concatenate(pts)
    print(f"{len(rows)} training pairs, {len(P)} triangulated points ({time.time()-t0:.0f}s); per pair: raw {np.median([r[2] for r in rows]):.0f}, verified {np.median([r[3] for r in rows]):.0f}, kept {np.median([r[4] for r in rows]):.0f}", flush=True)

face_z = np.percentile(V[:, 2], 40)
region = V[:, 2] > face_z
KW = json.loads(os.environ.get("KW", "{}"))
new, info, dfield, sup = rs.displace(placed, P, H, region=region, **KW)
print("params:", KW)
print("displacement:", info, flush=True)
# control: same field values shuffled among the supported vertices
rng = np.random.default_rng(0); sv = np.where(sup > 0)[0]; shuf = dfield.copy(); shuf[sv] = rng.permutation(dfield[sv])
ctrl = trimesh.Trimesh(V + np.asarray(placed.vertex_normals) * (shuf * H)[:, None], F, process=False)

LONG = 1000.0


def prep(i):
    v = obs[i].view; k = LONG / max(v.W, v.H)
    g = cv2.resize(cv2.cvtColor((v.img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return g, mv.scaled(cams[i], k, g.shape), k


def score(m, label):
    Vm, Fm = np.asarray(m.vertices), np.asarray(m.faces); errs = []
    for i in held:
        gi, ci, k = prep(i)
        D = mv.render_depth(ci, Vm, Fm)
        x0, y0 = obs[i].lm.min(0) * k; x1, y1 = obs[i].lm.max(0) * k
        box = np.zeros(D.shape, bool); box[int(y0):int(y1), int(x0):int(x1)] = True
        nbrs = sorted([j for j in train if 4 <= rot_deg(i, j) <= 22], key=lambda j: rot_deg(i, j))[:3]
        for j in nbrs:
            gj, cj, _ = prep(j)
            w, valid = mv.warp_into(ci, D, cj, gj)
            m_ = valid & box
            if m_.sum() < 500: continue
            errs.append(float(np.abs(mv.local_norm(gi) - mv.local_norm(w))[m_].mean()))
    print(f"  {label:34s} mean error {np.mean(errs):.4f}  (n={len(errs)})", flush=True)
    return errs


print("held-out photo prediction (lower is better):")
e0 = score(placed, "prior model"); e1 = score(new, "displaced from LoFTR points"); e2 = score(ctrl, "control: shuffled displacement")
n = min(len(e0), len(e1))
print(f"displaced beats prior in {np.mean(np.array(e1[:n]) < np.array(e0[:n])):.0%} of {n} predictions; control beats prior in {np.mean(np.array(e2[:n]) < np.array(e0[:n])):.0%}")
if not os.environ.get("REUSE"):
    new.export(prefix + "_displaced.glb"); placed.export(prefix + "_prior.glb"); np.savez(prefix + "_points.npz", P=P, d=dfield, sup=sup)
