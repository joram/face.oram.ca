"""Experiment 1 (face_scanner_improvement_plan.md): does a calibrated perspective camera with full 6-DoF pose, fitted per photo
across ALL sessions of one person, beat the orthographic yaw-only fit the texture stage uses?

Cameras are fitted on head silhouettes only; landmarks are then used as an independent test:
leave-one-out - triangulate each stable landmark from every OTHER photo's camera, reproject it into the held-out photo,
error as % of the face height in that photo.  Conditions: ortho (texture.fit_silhouette) vs perspective (cameras.py), with the
focal length chosen per source (camera) from a grid by silhouette fit only.
usage: experiment_cameras.py MESH.glb OUT.json  id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import texture, cameras, observations as ob

mesh_path, out_path = sys.argv[1:3]
srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in sys.argv[3:]}
mesh = trimesh.load(mesh_path, force="mesh")
V = np.asarray(mesh.vertices, float); F = np.asarray(mesh.faces)
ymin, ymax = V[:, 1].min(), V[:, 1].max()
Fs = F[np.random.default_rng(0).choice(len(F), 40000, replace=False)]      # triangles used for silhouettes (enough to fill)
t0 = time.time()
obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
print(f"{len(obs)} observations from {len(srcs)} sources, {sum(o.lm is not None for o in obs)} with landmarks ({time.time()-t0:.0f}s)", flush=True)
FACTORS = [0.8, 1.5, 3.0, 10.0]        # focal length as a multiple of the longer image side (10 ~ orthographic)


def head_rows(view):
    mask = view.at(view.k)[1]; H = mask.shape[0]
    r0 = int(np.argmax(mask.any(1))); return r0, int(r0 + 0.5 * H)


def fit_one(i):
    o = obs[i]; v = o.view
    p, iou_o = texture.fit_silhouette(v, V[::5], ymin, ymax)
    res = {"ortho": [float(x) for x in p], "iou_ortho": float(iou_o), "persp": {}}
    rows = head_rows(v); k = v.k; mask = v.at(k)[1]
    for fac in FACTORS:
        f = fac * max(v.W, v.H)
        cam0 = cameras.from_ortho(p, v.W, v.H, f)
        # the fit runs at scale k: scale the camera
        cs = cameras.Camera(f * k, cam0.cx * k, cam0.cy * k, int(round(v.W * k)), int(round(v.H * k)), cam0.pose)
        cs.W, cs.H = mask.shape[1], mask.shape[0]
        cam, iou = cameras.fit_pose(mask, V, Fs, cs, 1.0, rows)
        res["persp"][str(fac)] = {"pose": [float(x) for x in cam.pose], "iou": float(iou)}
    return res


def ortho_tri(cams_p, pts):
    A, b = [], []
    for (yaw, s, tx, ty), (u, w) in zip(cams_p, pts):
        A += [[s * np.cos(yaw), 0, s * np.sin(yaw)], [0, -s, 0]]; b += [u - tx, w - ty]
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]


if __name__ == "__main__":
    with Pool(8) as pool:
        fits = pool.map(fit_one, range(len(obs)))
    print(f"fitted ({time.time()-t0:.0f}s)", flush=True)
    # per-source focal choice: best mean silhouette IoU
    best_f = {}
    for sid in srcs:
        ids = [i for i, o in enumerate(obs) if o.source == sid]
        sc = {fac: np.mean([fits[i]["persp"][str(fac)]["iou"] for i in ids]) for fac in FACTORS}
        best_f[sid] = max(sc, key=sc.get)
        print(f"source {sid}: image {obs[ids[0]].view.W}x{obs[ids[0]].view.H}  ortho IoU {np.mean([fits[i]['iou_ortho'] for i in ids]):.4f}  "
              + "  ".join(f"f={fac}:{sc[fac]:.4f}" for fac in FACTORS) + f"  -> best f={best_f[sid]}")
    # leave-one-out landmark reprojection
    cams, orth = {}, {}
    for i, o in enumerate(obs):
        v = o.view; fac = best_f[o.source]; f = fac * max(v.W, v.H); pose = fits[i]["persp"][str(fac)]["pose"]
        cams[i] = cameras.Camera(f, v.W / 2, v.H / 2, v.W, v.H, pose); orth[i] = fits[i]["ortho"]
    with_lm = [i for i, o in enumerate(obs) if o.lm is not None]
    err = {"ortho": {}, "persp": {}}
    for i in with_lm:
        o = obs[i]; others = [j for j in with_lm if j != i]
        fh = np.ptp(o.lm[:, 1])
        eo, ep = [], []
        for lmk in ob.STABLE:
            pts = [obs[j].lm[lmk] for j in others]
            Xo = ortho_tri([orth[j] for j in others], pts)
            yaw, s, tx, ty = orth[i]
            uo = np.array([s * (Xo[0] * np.cos(yaw) + Xo[2] * np.sin(yaw)) + tx, -s * Xo[1] + ty])
            Xp = cameras.triangulate([cams[j] for j in others], pts)
            up = cams[i].project(Xp[None])[0][0]
            eo.append(np.linalg.norm(uo - o.lm[lmk]) / fh * 100); ep.append(np.linalg.norm(up - o.lm[lmk]) / fh * 100)
        err["ortho"][i] = float(np.median(eo)); err["persp"][i] = float(np.median(ep))
    print("\nleave-one-out landmark reprojection error (% of face height; median over stable landmarks), per photo:")
    print(f"{'photo':26s} {'yaw':>5s}  ortho  persp")
    for i in with_lm:
        print(f"{obs[i].key[:26]:26s} {np.degrees(orth[i][0]):5.0f}  {err['ortho'][i]:5.2f}  {err['persp'][i]:5.2f}")
    for sid in list(srcs) + ["ALL"]:
        ids = [i for i in with_lm if sid == "ALL" or obs[i].source == sid]
        print(f"{sid:10s} median  ortho {np.median([err['ortho'][i] for i in ids]):.2f}   persp {np.median([err['persp'][i] for i in ids]):.2f}   "
              f"mean  ortho {np.mean([err['ortho'][i] for i in ids]):.2f}   persp {np.mean([err['persp'][i] for i in ids]):.2f}")
    Path(out_path).write_text(json.dumps({"best_f": best_f, "fits": fits, "err": {k: {str(i): v for i, v in d.items()} for k, d in err.items()},
                                          "keys": [o.key for o in obs]}))
