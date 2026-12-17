"""shared setup for experiments 3-5: observations, landmark-driven cameras, model placed among the cameras"""
import sys, json
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import cameras, geom, multiview as mv, observations as ob


def setup(mesh_path, exp3_path, specs):
    srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in specs}
    mesh = trimesh.load(mesh_path, force="mesh")
    obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
    canon_m = trimesh.load(str(ROOT / "experiments" / "canonical_face_model.obj"), process=False, force="mesh")
    canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
    fp = geom.face_points(mesh)
    s, R, t, _ = cameras.canonical_in_model_frame(cKDTree(fp), fp, canon)
    cams, best_f = mv.solve_cameras(obs, s * canon @ R.T + t, cn @ R.T)
    G = np.array(json.loads(Path(exp3_path).read_text())["placement"])
    Vg = np.exp(G[0]) * np.asarray(mesh.vertices) @ Rotation.from_rotvec(G[1:4]).as_matrix().T + G[4:7]
    placed = trimesh.Trimesh(Vg, mesh.faces, process=False)
    return srcs, obs, cams, best_f, placed


def fit_placement(mesh, obs, cams, iters=350):
    """ONE similarity placing the model among the fixed cameras (all photos at once), by head-silhouette IoU. returns the placed mesh"""
    import cv2
    from scipy import optimize
    Fs = np.asarray(mesh.faces)[np.random.default_rng(0).choice(len(mesh.faces), 30000, replace=False)]; Vm = np.asarray(mesh.vertices)
    prep = []
    for i in sorted(cams):
        v = obs[i].view; k = min(v.k, 0.18); mask = v.at(v.k)[1]
        mk = cv2.resize(mask.astype(np.uint8), (int(v.W * k), int(v.H * k)), interpolation=cv2.INTER_NEAREST).astype(bool)
        r0 = int(np.argmax(mk.any(1))); prep.append((i, k, mk, r0, int(r0 + 0.5 * mk.shape[0])))

    def mean_iou(G):
        Vg = np.exp(G[0]) * Vm @ Rotation.from_rotvec(G[1:4]).as_matrix().T + G[4:7]; out = []
        for i, k, mk, r0, r1 in prep[::2]:                       # every other photo keeps the fit quick
            c = cameras.PnPCamera(cams[i].f * k, cams[i].cx * k, cams[i].cy * k, mk.shape[1], mk.shape[0], cams[i].R, cams[i].t)
            sil = cameras.silhouette(c, Vg, Fs)[r0:r1]; m_ = mk[r0:r1]
            out.append((sil & m_).sum() / max((sil | m_).sum(), 1))
        return float(np.mean(out))
    G0 = np.zeros(7); h = np.ptp(Vm[:, 1]) / 2
    step = np.array([0.04, 0.03, 0.03, 0.03, 0.05 * h, 0.05 * h, 0.05 * h])
    sim = np.vstack([G0] + [G0 + np.eye(7)[j] * step[j] for j in range(7)])
    r = optimize.minimize(lambda g: 1 - mean_iou(g), G0, method="Nelder-Mead", options=dict(initial_simplex=sim, maxiter=iters, xatol=1e-4, fatol=1e-5))
    G = r.x
    Vg = np.exp(G[0]) * Vm @ Rotation.from_rotvec(G[1:4]).as_matrix().T + G[4:7]
    return trimesh.Trimesh(Vg, mesh.faces, process=False), 1 - r.fun


def setup_new(mesh_path, specs):
    """like setup() but fits the model placement itself (for a mesh with no experiment-2 placement)"""
    srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in specs}
    mesh = trimesh.load(mesh_path, force="mesh")
    obs = ob.load({k: v[0] for k, v in srcs.items()}, {k: v[1] for k, v in srcs.items()})
    canon_m = trimesh.load(str(ROOT / "experiments" / "canonical_face_model.obj"), process=False, force="mesh")
    canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
    fp = geom.face_points(mesh)
    s, R, t, _ = cameras.canonical_in_model_frame(cKDTree(fp), fp, canon)
    cams, best_f = mv.solve_cameras(obs, s * canon @ R.T + t, cn @ R.T)
    placed, iou = fit_placement(mesh, obs, cams)
    print(f"{len(cams)} cameras, focal factors {best_f}, placement IoU {iou:.3f}", flush=True)
    return srcs, obs, cams, best_f, placed
