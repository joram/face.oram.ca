"""Experiment 9: multi-photo tracks instead of pairs, a second displacement pass, and close-range renders.
Uses the matches / bundle-adjusted cameras / placed model saved by experiment 8.
usage: experiment_tracks.py PREFIX(exp8) id=PHOTO_DIR:LANDMARKS.npz"""
import sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
from exp_common import mv, cameras, ROOT, ob
sys.path.insert(0, str(ROOT / "worker"))
import refine_surface as rs

prefix = sys.argv[1]
srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in sys.argv[2:]}
obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
z = np.load(prefix + "_cams.npz", allow_pickle=True)
key2i = {o.key: i for i, o in enumerate(obs)}
ids = [key2i[k] for k in z["keys"]]
cams = {i: cameras.PnPCamera(z["f"][n], z["cx"][n], z["cy"][n], obs[i].view.W, obs[i].view.H, z["R"][n], z["t"][n]) for n, i in enumerate(ids)}
pnp = {i: cameras.PnPCamera(z["f_pnp"][n], z["cx"][n], z["cy"][n], obs[i].view.W, obs[i].view.H, z["R_pnp"][n], z["t_pnp"][n]) for n, i in enumerate(ids)}
held, train = list(z["held"]), list(z["train"])
placed = trimesh.load(prefix + "_placed.glb", force="mesh")
V = np.asarray(placed.vertices); F = np.asarray(placed.faces); H = float(np.ptp(V[:, 1]))
matches = pickle.load(open(prefix + "_matches.pkl", "rb"))
face_z = np.percentile(V[:, 2], 40); region = V[:, 2] > face_z

t0 = time.time()
tracks = mv.build_tracks(matches, prox=2.0)
lens = np.array([len(t) for t in tracks])
print(f"{len(matches)} pairs -> {len(tracks)} tracks with >=3 photos ({time.time()-t0:.0f}s); photos per track: median {np.median(lens):.0f}, p90 {np.percentile(lens,90):.0f}, max {lens.max()}", flush=True)
res = [mv.triangulate_track(cams, t) for t in tracks]
ok = [r for r in res if r is not None]
PT = np.array([r[0] for r in ok]); RMS = np.array([r[1] for r in ok]); NV = np.array([r[2] for r in ok])
print(f"{len(ok)} tracks triangulated (reprojection rms median {np.median(RMS):.2f}px, views median {np.median(NV):.0f}, max {NV.max()})", flush=True)
# pair-based cloud for comparison
pts = []
for i, j, a, b in matches:
    X, err, ang = mv.triangulate_pair(cams[i], cams[j], a, b, min_angle=3.0)
    if len(X): pts.append(X)
PP = np.concatenate(pts)
smp, fi = trimesh.sample.sample_surface(placed, 300000, seed=0); sn = placed.face_normals[fi]; tree = cKDTree(smp)
def scatter(P):
    d, j = tree.query(P); sd = ((P - smp[j]) * sn[j]).sum(1) / H * 100; m = P[:, 2] > face_z
    return np.median(np.abs(sd[m])), np.median(np.abs(sd[m] - np.median(sd[m])))
print("scatter around the model (|dist| median, MAD, pct of head height):  pair points %.2f / %.2f   track points %.2f / %.2f" % (*scatter(PP[::5]), *scatter(PT)), flush=True)

LONG = 1000.0
def rot_deg(i, j, C=cams):
    return float(np.degrees(np.arccos(np.clip((np.trace(C[i].R @ C[j].R.T) - 1) / 2, -1, 1))))
def prep(i):
    v = obs[i].view; k = LONG / max(v.W, v.H)
    g = cv2.resize(cv2.cvtColor((v.img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return g, mv.scaled(cams[i], k, g.shape), k
cache = {}
def getp(i):
    if i not in cache: cache[i] = prep(i)
    return cache[i]
def score(m, label):
    Vm, Fm = np.asarray(m.vertices), np.asarray(m.faces); errs = []
    for i in held:
        gi, ci, k = getp(i)
        D = mv.render_depth(ci, Vm, Fm)
        x0, y0 = obs[i].lm.min(0) * k; x1, y1 = obs[i].lm.max(0) * k
        box = np.zeros(D.shape, bool); box[int(y0):int(y1), int(x0):int(x1)] = True
        for j in sorted([j for j in train if 4 <= rot_deg(i, j) <= 22], key=lambda j: rot_deg(i, j))[:3]:
            gj, cj, _ = getp(j)
            w, valid = mv.warp_into(ci, D, cj, gj); m_ = valid & box
            if m_.sum() >= 500: errs.append(float(np.abs(mv.local_norm(gi) - mv.local_norm(w))[m_].mean()))
    print(f"  {label:44s} mean error {np.mean(errs):.4f} (n={len(errs)})", flush=True)
    return errs

variants = {}
prior = score(placed, "prior model")
m_pair, i_pair, d_pair, s_pair = rs.displace(placed, PP, H, region=region)
variants["pairs (exp 8)"] = (m_pair, i_pair, score(m_pair, "displaced from pair points"))
m_trk, i_trk, d_trk, s_trk = rs.displace(placed, PT, H, region=region)
variants["tracks"] = (m_trk, i_trk, score(m_trk, "displaced from track points"))
m_t2, i_t2, d_t2, s_t2 = rs.displace(m_trk, PT, H, region=region)
variants["tracks, 2nd pass"] = (m_t2, i_t2, score(m_t2, "tracks, second pass"))
m_t3, i_t3, d_t3, s_t3 = rs.displace(m_trk, PT, H, region=region, radius=0.012, full_support=15, min_pts=6, max_mad=0.01)
variants["tracks, 2nd pass fine"] = (m_t3, i_t3, score(m_t3, "tracks, second pass, finer radius"))
sv = np.where(s_trk > 0)[0]; shuf = d_trk.copy(); shuf[sv] = np.random.default_rng(0).permutation(d_trk[sv])
ctrl = trimesh.Trimesh(V + np.asarray(placed.vertex_normals) * (shuf * H)[:, None], F, process=False)
c_err = score(ctrl, "control: shuffled track displacement")
n = len(prior)
print("\nsummary vs prior (lower error is better):")
print(f"  prior {np.mean(prior):.4f}")
for name, (m, info, e) in variants.items():
    print(f"  {name:26s} {np.mean(e):.4f} ({(np.mean(e)/np.mean(prior)-1)*100:+.1f}%)  beats prior in {np.mean(np.array(e[:n]) < np.array(prior)):.0%};  moves: median {info['median_move_pct']:.2f}%, p90 {info['p90_move_pct']:.2f}% of head height")
print(f"  {'control (shuffled)':26s} {np.mean(c_err):.4f} ({(np.mean(c_err)/np.mean(prior)-1)*100:+.1f}%)  beats prior in {np.mean(np.array(c_err[:n]) < np.array(prior)):.0%}")
m_trk.export(prefix + "_tracks_displaced.glb"); m_t2.export(prefix + "_tracks2_displaced.glb")
np.savez(prefix + "_tracks.npz", PT=PT, NV=NV, d=d_trk, d2=d_t2)

# ---- close-range renders: centre photo camera, face crop. shaded depth of prior / displaced / displacement x5, and the displacement map
ci_idx = [i for i in ids if obs[i].name == "center"][0]
v = obs[ci_idx].view; cam = cams[ci_idx]
x0, y0 = obs[ci_idx].lm.min(0); x1, y1 = obs[ci_idx].lm.max(0); pad = 0.1 * max(x1 - x0, y1 - y0)
cx0, cx1, cy0, cy1 = int(x0 - pad), int(x1 + pad), int(y0 - pad), int(y1 + pad)
def shade(m):
    D = mv.render_depth(cam, np.asarray(m.vertices), np.asarray(m.faces), nb=3000)
    Z = D.copy(); Z[Z == 0] = np.nan
    dzdu = cv2.Sobel(np.nan_to_num(D), cv2.CV_32F, 1, 0, ksize=3) / 8; dzdv = cv2.Sobel(np.nan_to_num(D), cv2.CV_32F, 0, 1, ksize=3) / 8
    s = np.where(D > 0, D / cam.f, 1)
    n = np.stack([-dzdu / s, -dzdv / s, np.ones_like(D)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array([-0.4, -0.5, 0.75]); L /= np.linalg.norm(L)
    img = np.clip(n @ L, 0, 1) * (D > 0)
    return (img * 255).astype(np.uint8), D
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N0 = np.asarray(placed.vertex_normals)
def disp_mesh(d, k): return trimesh.Trimesh(V + N0 * (d * H * k)[:, None], F, process=False)
imgs = {"prior": shade(placed), "displaced (tracks, x1)": shade(m_trk), "displacement x6 (shape detail the data adds)": shade(disp_mesh(d_trk, 6))}
D0 = imgs["prior"][1]
# per-pixel displacement (% head height) through the nearest vertex
ys, xs = np.nonzero(D0 > 0)
Xw = mv.backproject(cam, D0)[ys, xs]
dv = cKDTree(V[region]).query(Xw)[1]; dmap = np.full(D0.shape, np.nan, np.float32); dmap[ys, xs] = (d_trk[region][dv] * 100)
fig, ax = plt.subplots(1, 4, figsize=(22, 6.4))
for a_, (t, (im, _)) in zip(ax[:3], imgs.items()):
    a_.imshow(im[cy0:cy1, cx0:cx1], cmap="gray", vmin=0, vmax=255); a_.set_title(t); a_.axis("off")
h_ = ax[3].imshow(dmap[cy0:cy1, cx0:cx1], cmap="coolwarm", vmin=-0.8, vmax=0.8); ax[3].set_title("displacement along the normal, % of head height (+ outward)"); ax[3].axis("off")
plt.colorbar(h_, ax=ax[3], fraction=0.046); plt.tight_layout(); plt.savefig(prefix + "_closeup.png", dpi=70)
print("wrote", prefix + "_closeup.png")
