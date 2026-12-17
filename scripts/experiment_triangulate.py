"""Experiment 3: sparse skin-feature triangulation across all photos/sessions with the landmark-driven cameras, compared with the
model surface (placed among the cameras by experiment 2's shared similarity).
usage: experiment_triangulate.py MESH.glb exp3.json OUT_PREFIX id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys, json, itertools, time, os
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import cameras, geom, multiview as mv, observations as ob

mesh_path, exp3_path, prefix = sys.argv[1:4]
srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in sys.argv[4:]}
mesh = trimesh.load(mesh_path, force="mesh")
obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
canon_m = trimesh.load(str(ROOT / "experiments" / "canonical_face_model.obj"), process=False, force="mesh")
canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
fp = geom.face_points(mesh)
s, R, t, _ = cameras.canonical_in_model_frame(cKDTree(fp), fp, canon)
X, N = s * canon @ R.T + t, cn @ R.T
cams, best_f = mv.solve_cameras(obs, X, N)
G = np.array(json.loads(Path(exp3_path).read_text())["placement"])           # shared similarity: model -> camera world
Vg = np.exp(G[0]) * np.asarray(mesh.vertices) @ Rotation.from_rotvec(G[1:4]).as_matrix().T + G[4:7]
placed = trimesh.Trimesh(Vg, mesh.faces, process=False)
H = np.ptp(Vg[:, 1])
print(f"{len(cams)} cameras; focal factors {best_f}", flush=True)

t0 = time.time()
MATCHER = os.environ.get("MATCHER", "sift")
if MATCHER == "sift":
    feats = {i: mv.sift(obs[i]) for i in cams}
    print(f"features: {np.mean([len(f[0]) for f in feats.values()]):.0f} per photo ({time.time()-t0:.0f}s)", flush=True)
else:
    print("matcher: LoFTR", flush=True)
yaw = {i: cams[i].yaw_deg() for i in cams}
rows, pts_all = [], []
for i, j in itertools.combinations(sorted(cams), 2):
    dy = abs(yaw[i] - yaw[j])
    if not 6 <= dy <= 40: continue
    a, b, nm = mv.match(feats[i], feats[j]) if MATCHER == "sift" else mv.loftr_match(obs[i], obs[j])
    Xp, err, ang = mv.triangulate_pair(cams[i], cams[j], a, b)
    same = obs[i].source == obs[j].source
    rows.append(dict(i=i, j=j, same=same, dyaw=dy, cand=nm, ransac=len(a), kept=len(Xp), reproj=float(np.median(err)) if len(err) else None))
    if len(Xp): pts_all.append((Xp, np.full(len(Xp), same), np.full(len(Xp), i * 100 + j)))
print(f"{len(rows)} photo pairs ({time.time()-t0:.0f}s)")
for name, flt in (("same session", True), ("different sessions", False)):
    r = [x for x in rows if x["same"] == flt]
    if r: print(f"  {name:19s}: {len(r):3d} pairs, raw matches {np.median([x['cand'] for x in r]):.0f}, RANSAC inliers {np.median([x['ransac'] for x in r]):.0f}, "
                f"triangulated & kept {np.median([x['kept'] for x in r]):.0f} (median per pair), reprojection {np.median([x['reproj'] for x in r if x['reproj'] is not None]):.2f}px")
P = np.concatenate([p[0] for p in pts_all]); SAME = np.concatenate([p[1] for p in pts_all]); PID = np.concatenate([p[2] for p in pts_all])
print(f"{len(P)} triangulated points in total")

# compare with the model surface: signed distance via the nearest dense surface sample and its normal
smp, fi = trimesh.sample.sample_surface(placed, 400000, seed=0); sn = placed.face_normals[fi]
d, j = cKDTree(smp).query(P); sd = ((P - smp[j]) * sn[j]).sum(1) / H * 100
face = P[:, 2] > np.percentile(Vg[:, 2], 40)
print(f"\nmeasured points vs model surface (% of head height; + = outside the model):")
for name, m in (("all", np.ones(len(P), bool)), ("same-session pairs", SAME), ("cross-session pairs", ~SAME)):
    if m.sum() < 10: continue
    q = np.abs(sd[m])
    print(f"  {name:20s} n={m.sum():6d}  |dist| median {np.median(q):.2f}  p90 {np.percentile(q,90):.2f}   within 0.5%: {(q<0.5).mean():.0%}  1%: {(q<1).mean():.0%}  2%: {(q<2).mean():.0%}   signed median {np.median(sd[m]):+.2f}")
# keep the inliers (within 3% of the model) as 'measured' evidence and see how they disagree with the prior in detail
inl = np.abs(sd) < 3.0
print(f"\nwithin 3% of the model (plausible measurements): {inl.sum()} points; their signed offset: median {np.median(sd[inl]):+.2f}, std {np.std(sd[inl]):.2f}  (% of head height)")
trimesh.PointCloud(P[inl], colors=(np.clip(0.5 + sd[inl] / 3, 0, 1)[:, None] * [255, 0, 0] + (1 - np.clip(0.5 + sd[inl] / 3, 0, 1))[:, None] * [0, 0, 255]).astype(np.uint8)).export(prefix + "_points.ply")
placed.export(prefix + "_model.glb")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
Q = P[inl]; c = sd[inl]
for a_, (u, v, ttl) in zip(ax, ((0, 1, "front (x,y)"), (2, 1, "side (z,y)"), (0, 2, "top (x,z)"))):
    a_.scatter(Q[:, u], Q[:, v], c=c, s=1.5, cmap="coolwarm", vmin=-1.5, vmax=1.5); a_.set_aspect("equal"); a_.set_title(ttl)
plt.suptitle("triangulated skin features, colour = signed distance to model (% head height)"); plt.savefig(prefix + "_points.png", dpi=80)
Path(prefix + ".json").write_text(json.dumps({"pairs": rows, "n_points": int(len(P)), "n_plausible": int(inl.sum())}))

# split-half reliability: is the offset from the model a coherent, repeatable surface signal or noise?
pairs_u = np.unique(PID); rng = np.random.default_rng(0)
cors, gain = [], []
for rep in range(20):
    half = set(rng.choice(pairs_u, len(pairs_u) // 2, replace=False)); A = np.array([p in half for p in PID])
    good = np.abs(sd) < 3.0
    a, b = good & A, good & ~A
    if a.sum() < 50 or b.sum() < 50: continue
    ta = cKDTree(P[a]); dd, jj = ta.query(P[b], k=12)
    near = dd.max(1) < 0.06 * H * 1.0                                 # neighbourhood within 6% of head height
    pred = np.median(sd[a][jj], axis=1)
    cors.append(np.corrcoef(pred[near], sd[b][near])[0, 1])
    gain.append(1 - np.mean((sd[b][near] - pred[near]) ** 2) / np.mean(sd[b][near] ** 2))
print(f"\nsplit-half (disjoint photo pairs): correlation of offset predicted from half A with half B: {np.mean(cors):.2f} (+-{np.std(cors):.2f}); "
      f"variance of the offset explained: {np.mean(gain):.0%}   [0 = noise, 1 = fully repeatable]")
np.savez(prefix + "_pts.npz", P=P, sd=sd, pid=PID, H=H)
