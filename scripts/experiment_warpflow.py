"""Experiment 4: does a photo-driven residual (dense optical flow between a photo and another photo warped through the prior mesh)
describe REAL geometry?  Test: estimate a per-pixel depth correction for view i from the pair (i, j), then predict a third view k
(never used in the estimate) from view i with the prior depth, the corrected depth, and a smooth random perturbation of the
same size (control).  Local-contrast-normalised L1 error over the face, same session only (same lighting).
usage: experiment_warpflow.py MESH.glb exp3.json OUT.json id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2
from exp_common import setup, mv, cameras
mesh_path, exp3_path, out_path = sys.argv[1:4]
srcs, obs, cams, best_f, placed = setup(mesh_path, exp3_path, sys.argv[4:])
V = np.asarray(placed.vertices); F = np.asarray(placed.faces); H = np.ptp(V[:, 1])
LONG = 1000.0
yaw = {i: cams[i].yaw_deg() for i in cams}
by = {}
for i in cams: by.setdefault(obs[i].source, []).append(i)


def prep(i):
    o = obs[i]; v = o.view; k = LONG / max(v.W, v.H)
    g = cv2.resize(cv2.cvtColor((v.img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    c = mv.scaled(cams[i], k, g.shape)
    return g, c


def refine(i, j, ci, cj, gi, gj, D0, sigma=5.0, clamp_frac=0.04):
    """depth correction for view i from the pair (i, j).  returns (D1, reliability mask)"""
    wj, valid = mv.warp_into(ci, D0, cj, gj)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a, b = mv.local_norm(gi), mv.local_norm(wj)
    a8 = np.clip(a * 40 + 128, 0, 255).astype(np.uint8); b8 = np.clip(b * 40 + 128, 0, 255).astype(np.uint8)
    fl = dis.calc(a8, b8, None)                                   # p in i  <->  p + fl in warped j
    bl = dis.calc(b8, a8, None)
    h, w = gi.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = u + fl[..., 0], v + fl[..., 1]
    back = cv2.remap(bl, mx, my, cv2.INTER_LINEAR)
    fb = np.linalg.norm(fl + back, axis=-1)
    ok = valid & (fb < 1.0) & (mx > 1) & (my > 1) & (mx < w - 2) & (my < h - 2)
    # the match of p in j is proj_j(X0(p + flow)): read the prior's 3D point at the flow target
    X0 = mv.backproject(ci, D0)
    Xt = np.stack([cv2.remap(X0[..., c].astype(np.float32), mx, my, cv2.INTER_NEAREST) for c in range(3)], -1)
    dt = cv2.remap(D0, mx, my, cv2.INTER_NEAREST)
    ok &= dt > 0
    qj, _ = cj.project(Xt.reshape(-1, 3))
    idx = np.where(ok.ravel())[0]
    p_i = np.stack([u.ravel()[idx], v.ravel()[idx]], 1).astype(np.float64); q_j = qj[idx].astype(np.float64)
    hh = cv2.triangulatePoints(ci.P(), cj.P(), p_i.T, q_j.T)
    Xn = (hh[:3] / hh[3]).T
    zc = (Xn @ ci.R.T + ci.t)[:, 2]
    D1 = D0.copy().reshape(-1); d0 = D0.reshape(-1)[idx]
    delta = np.clip(zc - d0, -clamp_frac * H, clamp_frac * H)
    good = np.isfinite(delta)
    num = np.zeros(h * w, np.float32); den = np.zeros(h * w, np.float32)
    num[idx[good]] = delta[good]; den[idx[good]] = 1
    out = {}
    for name, sg in (("fine", sigma), ("coarse", 25.0)):
        nb = cv2.GaussianBlur(num.reshape(h, w), (0, 0), sg); db = cv2.GaussianBlur(den.reshape(h, w), (0, 0), sg)
        corr = np.where(db > 0.05, nb / np.maximum(db, 1e-6), 0)
        out[name] = (np.where(D0 > 0, D0 + corr, 0).astype(np.float32), corr)
    rel = cv2.GaussianBlur(den.reshape(h, w), (0, 0), sigma) > 0.15
    return out, rel


def err(gi, ci, D, ck, gk, mask):
    wk, valid = mv.warp_into(ci, D, ck, gk)
    m = valid & mask
    e = np.abs(mv.local_norm(gi) - mv.local_norm(wk))
    return float(e[m].mean()), int(m.sum())


rows = []
for sid, ids in by.items():
    ids = sorted(ids, key=lambda x: yaw[x])
    cen = min(ids, key=lambda x: abs(yaw[x]))
    for j in ids:
        for k_ in ids:
            if len({cen, j, k_}) < 3 or not (8 <= abs(yaw[j] - yaw[cen]) <= 30) or not (8 <= abs(yaw[k_] - yaw[cen]) <= 30) or yaw[j] * yaw[k_] > 0:
                continue
            gi, ci = prep(cen); gj, cj = prep(j); gk, ck = prep(k_)
            D0 = mv.render_depth(ci, V, F)
            R_, rel = refine(cen, j, ci, cj, gi, gj, D0)
            (D1, corr), (Dc, _) = R_["fine"], R_["coarse"]
            rng = np.random.default_rng(0)
            nz = cv2.GaussianBlur(rng.standard_normal(D0.shape).astype(np.float32), (0, 0), 5.0)
            nz *= (corr[rel].std() / max(nz[rel].std(), 1e-9)) if rel.any() else 0
            Dn = np.where(D0 > 0, D0 + nz, 0).astype(np.float32)
            face = (D0 > 0) & rel
            e0, n0 = err(gi, ci, D0, ck, gk, face); e1, _ = err(gi, ci, D1, ck, gk, face); en, _ = err(gi, ci, Dn, ck, gk, face)
            ec, _ = err(gi, ci, Dc, ck, gk, face)
            offs = np.linspace(-0.04, 0.04, 17) * H                       # control: ONE global depth offset, picked on the (i, j) pair
            best = min(offs, key=lambda c: err(gi, ci, np.where(D0 > 0, D0 + c, 0).astype(np.float32), cj, gj, face)[0])
            ek, _ = err(gi, ci, np.where(D0 > 0, D0 + best, 0).astype(np.float32), ck, gk, face)
            rows.append(dict(src=sid, i=obs[cen].key, j=obs[j].key, k=obs[k_].key, e_prior=e0, e_refined=e1, e_noise=en, e_coarse=ec, e_const=ek, n=n0,
                             corr_pct=float(np.abs(corr[rel]).mean() / H * 100), rel=float(rel[D0 > 0].mean())))
            r = rows[-1]
            print(f"{r['i'][:13]:14s} via {r['j'][5:20]:15s} predict {r['k'][5:20]:15s}  prior {e0:.4f}  fine {e1:.4f}  coarse(sigma 25) {ec:.4f}  const-offset {ek:.4f}  noise {en:.4f}   "
                  f"|corr| {r['corr_pct']:.2f}% of head  reliable {r['rel']:.0%}", flush=True)
a = lambda key: np.mean([r[key] for r in rows])
print(f"\n{len(rows)} triples: mean error  prior {a('e_prior'):.4f}   fine flow correction {a('e_refined'):.4f}   coarse (sigma 25) {a('e_coarse'):.4f}   single global offset {a('e_const'):.4f}   random perturbation {a('e_noise'):.4f}")
print(f"fine beats coarse in {np.mean([r['e_refined'] < r['e_coarse'] for r in rows]):.0%}; fine beats the global offset in {np.mean([r['e_refined'] < r['e_const'] for r in rows]):.0%}")
print(f"refined beats prior in {np.mean([r['e_refined'] < r['e_prior'] for r in rows]):.0%} of triples; "
      f"noise control beats prior in {np.mean([r['e_noise'] < r['e_prior'] for r in rows]):.0%}")
open(out_path, "w").write(json.dumps(rows))
