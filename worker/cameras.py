"""Perspective cameras for the rotating-head captures (experiment F03).

The head frame is the model frame (Hunyuan: +Y up, +Z toward the camera when facing it).  A photo is a pinhole camera
looking at the head: X_cv = C @ R(yaw, pitch, roll) @ X + (tx, ty, d) with C = diag(1, -1, -1) (model -> OpenCV: x right,
y down, z forward), u = f * x / z + cx.  Yaw follows texture.project(): with pitch = roll = 0 and a large f this is the same
orthographic yaw-only camera the texture stage fits.  Silhouettes are rasterized as filled triangles, not vertex splats.
Only numpy / scipy / OpenCV, so it runs outside the GPU image."""
import numpy as np, cv2
from scipy import optimize

C = np.diag([1.0, -1.0, -1.0])


def rotation(yaw, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


class Camera:
    """f in pixels; pose = (yaw, pitch, roll, tx, ty, d) in model units / radians"""
    def __init__(self, f, cx, cy, W, H, pose):
        self.f, self.cx, self.cy, self.W, self.H, self.pose = f, cx, cy, W, H, np.asarray(pose, float)

    def P(self):
        yaw, pitch, roll, tx, ty, d = self.pose
        Rt = np.hstack([C @ rotation(yaw, pitch, roll), [[tx], [ty], [d]]])
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        return K @ Rt

    def project(self, X):
        h = np.hstack([X, np.ones((len(X), 1))]) @ self.P().T
        return h[:, :2] / h[:, 2:3], h[:, 2]


def silhouette(cam, V, F, k=1.0, rows=None):
    """filled-triangle silhouette at scale k (rows: optional (r0, r1) band in scaled pixels)"""
    uv, z = cam.project(V)
    uv = uv * k
    ok = (z > 0)[F].all(1)
    tri = np.round(uv[F[ok]] * 16).astype(np.int32)            # 4 fractional bits
    H, W = int(round(cam.H * k)), int(round(cam.W * k))
    img = np.zeros((H, W), np.uint8)
    cv2.fillPoly(img, list(tri), 1, lineType=cv2.LINE_8, shift=4)
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)


def fit_pose(mask, V, F, cam0, k, rows, free=("yaw", "pitch", "roll", "tx", "ty", "d")):
    """refine cam0.pose against the head band of `mask` (scaled by k) by 1 - IoU.  returns (Camera, iou)"""
    r0, r1 = rows
    mk = mask[r0:r1]
    names = ["yaw", "pitch", "roll", "tx", "ty", "d"]
    idx = [names.index(n) for n in free]
    base = cam0.pose.copy()
    px = 6.0 * base[5] / cam0.f                  # 6 image pixels, in model units at this distance
    step = np.array([0.05, 0.04, 0.04, px, px, 0.02 * base[5]])

    def cost(x):
        p = base.copy(); p[idx] = x
        c = Camera(cam0.f, cam0.cx, cam0.cy, cam0.W, cam0.H, p)
        sil = silhouette(c, V, F, k)[r0:r1]
        return 1 - (sil & mk).sum() / max((sil | mk).sum(), 1)

    x0 = base[idx]
    simplex = np.vstack([x0] + [x0 + np.eye(len(idx))[i] * step[idx][i] for i in range(len(idx))])
    res = optimize.minimize(cost, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-5, maxiter=400))
    p = base.copy(); p[idx] = res.x
    return Camera(cam0.f, cam0.cx, cam0.cy, cam0.W, cam0.H, p), 1 - res.fun


def from_ortho(p, W, H, f, k_full=1.0):
    """texture.fit_silhouette params (yaw, s, tx, ty) [full-res px] -> perspective Camera with focal length f (px)"""
    yaw, s, tx, ty = p
    d = f / s
    cx, cy = W / 2, H / 2
    return Camera(f, cx, cy, W, H, [yaw, 0.0, 0.0, (tx - cx) * d / f, (ty - cy) * d / f, d])


def triangulate(cams, pts):
    """linear (DLT) triangulation of one point from >= 2 cameras; pts (n,2) pixels"""
    A = []
    for c, (u, v) in zip(cams, pts):
        P = c.P(); A += [u * P[2] - P[0], v * P[2] - P[1]]
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


# ---------------------------------------------------------------- landmark-driven poses (experiment 2)
class PnPCamera(Camera):
    """camera from an OpenCV rotation matrix / translation (model frame -> camera frame, y down, z forward)"""
    def __init__(self, f, cx, cy, W, H, R, t):
        self.f, self.cx, self.cy, self.W, self.H = f, cx, cy, W, H
        self.R, self.t = np.asarray(R, float), np.asarray(t, float).reshape(3)
        self.pose = None

    def P(self):
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        return K @ np.hstack([self.R, self.t[:, None]])

    def yaw_deg(self):
        """head yaw (deg) of this view, from the model's +Z axis seen in camera space; 0 = facing the camera"""
        z = self.R[:, 2]          # model +Z in camera coordinates (camera looks along +z; facing camera means z ~ -1)
        return float(np.degrees(np.arctan2(z[0], -z[2])))


def canonical_in_model_frame(mesh_pts_tree, mesh_pts, canon, normal_ref=None):
    """similarity that maps the MediaPipe canonical landmarks (cm) into the model frame by ICP on the face surface"""
    import geom
    s0 = np.ptp(mesh_pts[:, 1]) / max(np.ptp(canon[:, 1]), 1e-9) * 0.85
    c = canon.mean(0)
    best = None
    for dy in (0.0, 0.1, -0.1):
        init = (s0, np.eye(3), mesh_pts.mean(0) - s0 * c + [0, dy * np.ptp(mesh_pts[:, 1]), 0])
        s, R, t, res = geom.trimmed_icp(canon, mesh_pts_tree, mesh_pts, init=init)
        if best is None or res < best[3]:
            best = (s, R, t, res)
    return best


def solve_pnp(X, uv, f, cx, cy, W, H, thr_px, normals=None):
    """pose of one photo from 3D model-frame points X and their pixels uv; focal f (px).  Two passes: the second drops points that
    face away from the camera (self-occluded at large yaw).  returns (PnPCamera, inlier mask, median inlier error px) or None"""
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    use = np.ones(len(X), bool)
    cam = None
    for it in range(2):
        idx = np.where(use)[0]
        if len(idx) < 12:
            return None
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X[idx], uv[idx], K, None, iterationsCount=300, reprojectionError=thr_px,
                                                 flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 10:
            return None
        sel = idx[inl[:, 0]]
        rvec, tvec = cv2.solvePnPRefineLM(X[sel], uv[sel], K, None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        cam = PnPCamera(f, cx, cy, W, H, R, tvec)
        if normals is not None:
            use = (normals @ R.T)[:, 2] < 0.15          # normal pointing toward the camera (camera z forward => facing means z < 0)
    proj, z = cam.project(X)
    err = np.linalg.norm(proj - uv, axis=1)
    inl = use & (err < 3 * thr_px)
    return cam, inl, float(np.median(err[inl])) if inl.any() else 1e9
