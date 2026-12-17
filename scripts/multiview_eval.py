"""Stage 2: score the multi-view geometry model output (scripts/multiview_proto.py) against our landmark-driven cameras and the model.
1. camera rotations: relative rotation between every pair of photos, model vs our PnP cameras (geodesic error, degrees)
2. depth: unproject (confident, foreground) depth to a point cloud, similarity-align it to the placed mesh (camera-centre Umeyama, then
   trimmed ICP), report point-to-surface distance (% head height) like experiment 5
3. repeatability: offset-from-mesh field of laptop-session clouds predicts phone-session clouds (and back)
usage: multiview_eval.py MESH.glb exp3.json DA3_DIR id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, trimesh
from scipy.spatial import cKDTree
from exp_common import setup, geom, cameras, mv
mesh_path, exp3_path, da3 = sys.argv[1:4]
srcs, obs, cams, best_f, placed = setup(mesh_path, exp3_path, sys.argv[4:])
key2i = {o.key: i for i, o in enumerate(obs)}
H = float(np.ptp(placed.vertices[:, 1]))
smp, fi = trimesh.sample.sample_surface(placed, 300000, seed=0); sn = placed.face_normals[fi]; tree = cKDTree(smp)
face_z = np.percentile(np.asarray(placed.vertices)[:, 2], 40)


def rot_err(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def load(tag):
    z = np.load(f"{da3}/{tag}.npz", allow_pickle=True)
    E = z["E"]; E = E[:, :3, :] if E.shape[-2] >= 3 else E
    return z, E


def cloud(z, E, conf_pct=40, bgtol=0.02):
    """world points (DA3 frame) of all confident foreground pixels, with the view index of each"""
    D, Cf, K = z["depth"], z["conf"], z["K"]; P = z["processed"]
    pts, vid = [], []
    for v in range(len(D)):
        d = D[v]; c = Cf[v]
        img = P[v]
        if img.shape[0] == 3: img = np.moveaxis(img, 0, -1)
        img = img.astype(np.float32) / (255 if img.max() > 1.5 else 1)
        fg = (np.abs(img - 127 / 255).max(-1) > bgtol)
        import cv2
        fg = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ok = fg & (c >= np.percentile(c[fg], conf_pct)) & (d > 0)
        ys, xs = np.nonzero(ok)
        x = (xs - K[v][0, 2]) / K[v][0, 0] * d[ys, xs]; y = (ys - K[v][1, 1] * 0 - K[v][1, 2]) / K[v][1, 1] * d[ys, xs]
        pc = np.stack([x, y, d[ys, xs]], 1)
        R, t = E[v][:, :3], E[v][:, 3]
        pts.append((pc - t) @ R); vid.append(np.full(len(pc), v))
    return np.concatenate(pts), np.concatenate(vid)


def to_mesh_frame(z, E, P):
    """similarity: DA3 frame -> our frame. cameras first (Umeyama on camera centres), then trimmed ICP of the cloud onto the mesh face"""
    ks = [key2i[k] for k in z["keys"] if key2i.get(k) in cams]
    ours = np.array([mv.centre(cams[i]) for i in ks]); mine = np.array([(-E[j][:, :3].T @ E[j][:, 3]) for j, k in enumerate(z["keys"]) if key2i.get(k) in cams])
    s, R, t = geom.umeyama(mine, ours)
    Q0 = s * P @ R.T + t
    face = np.asarray(placed.vertices); face = face[face[:, 2] > face_z]; ftree = cKDTree(face)
    sub = Q0[:: max(1, len(Q0) // 30000)]
    best = None
    for sf in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):                 # scale is searched, not optimised: free-scale ICP shrinks the cloud onto the mesh
        c0 = sub.mean(0); X = (sub - c0) * sf + c0
        Rt, tt = np.eye(3), np.zeros(3)
        for _ in range(25):
            Y = X @ Rt.T + tt
            d, j = ftree.query(Y); k = d <= np.quantile(d, 0.8)
            A_, B_ = X[k], face[j[k]]; ma, mb = A_.mean(0), B_.mean(0)
            U, S_, Vt = np.linalg.svd((B_ - mb).T @ (A_ - ma)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); Rt = U @ D @ Vt; tt = mb - Rt @ ma
        Y = X @ Rt.T + tt
        sym = np.median(ftree.query(Y)[0]) + np.median(cKDTree(Y).query(face)[0])      # cloud->mesh AND mesh->cloud: no reward for shrinking
        if best is None or sym < best[0]: best = (sym, sf, c0, Rt, tt)
    _, sf, c0, Rt, tt = best
    return (((Q0 - c0) * sf + c0) @ Rt.T + tt)


def stats(Q):
    keep = Q[:, 2] > face_z
    d, j = tree.query(Q[keep]); sd = ((Q[keep] - smp[j]) * sn[j]).sum(1) / H * 100
    return Q[keep], sd


results = {}
for tag in list(srcs) + ["all"]:
    z, E = load(tag)
    ks = list(z["keys"]); idx = [key2i[k] for k in ks]
    errs = []
    for a, b in itertools.combinations(range(len(ks)), 2):
        if idx[a] in cams and idx[b] in cams:
            Rm = E[b][:, :3] @ E[a][:, :3].T; Ro = cams[idx[b]].R @ cams[idx[a]].R.T
            errs.append(rot_err(Rm, Ro))
    P, vid = cloud(z, E)
    Q = to_mesh_frame(z, E, P); Qf, sd = stats(Q)
    q = np.abs(sd)
    print(f"{tag:5s} {len(ks):2d} photos | relative rotation vs our PnP cameras: median {np.median(errs):.1f} deg  p90 {np.percentile(errs, 90):.1f} deg "
          f"| cloud {len(Qf):7d} pts: |dist to model| median {np.median(q):.2f}%  p90 {np.percentile(q, 90):.2f}%  within 1%: {(q < 1).mean():.0%}  signed median {np.median(sd):+.2f}%")
    results[tag] = (Qf, sd)
# repeatability between sessions of different cameras
def predict(A, B, k=12):
    (QA, sa), (QB, sb) = A, B
    good_a, good_b = np.abs(sa) < 3, np.abs(sb) < 3
    dd, jj = cKDTree(QA[good_a]).query(QB[good_b], k=k); near = dd.max(1) < 0.08 * H
    pred = np.median(sa[good_a][jj], 1)
    ssb = sb[good_b]
    return float(np.corrcoef(pred[near], ssb[near])[0, 1]), float(1 - np.mean((ssb[near] - pred[near]) ** 2) / np.mean(ssb[near] ** 2))
def merged(tags):
    return np.concatenate([results[t][0] for t in tags]), np.concatenate([results[t][1] for t in tags])
lap, ph = merged(["p703", "p7e5"]), merged(["p9b8", "p090"])
print("\nrepeatability (offset field from the model; laptop-session clouds vs phone-session clouds, disjoint photos/cameras):")
c, v = predict(lap, ph); print(f"  laptop -> phone: corr {c:.2f}, variance explained {v:.0%}")
c, v = predict(ph, lap); print(f"  phone -> laptop: corr {c:.2f}, variance explained {v:.0%}")
print("  (LoFTR triangulation, experiment 5: corr 0.88, 72 %)")
np.savez(f"{da3}/clouds.npz", **{f"{t}_P": results[t][0] for t in results}, **{f"{t}_sd": results[t][1] for t in results})
