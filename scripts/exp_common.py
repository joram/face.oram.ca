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
