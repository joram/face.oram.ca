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
