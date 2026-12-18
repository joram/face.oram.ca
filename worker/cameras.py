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


# ---------------------------------------------------------------- bundle adjustment on pairwise matches (experiment 8)
def refine_cameras(cams, ids, matches, lm_obs, X3, vis, fix=(), w_lm=0.25, f_scale=1.0, max_nfev=40, shared_f=True, log=print):
    """Refine the poses (and one shared focal length) of cameras `ids` so that verified pairwise matches satisfy the epipolar
    constraint (Sampson distance, pixels) while the model's landmarks stay put (anchor: keeps the frame and scale of the model).
    cams: {id: PnPCamera}; matches: list of (i, j, xi (n,2), xj (n,2)); lm_obs: {id: (468,2) pixels}; X3 (468,3) landmark positions in the
    model frame; vis: {id: bool (468,) landmarks to use}; fix: ids that stay as they are.  returns ({id: new camera}, info)"""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    free = [c for c in ids if c not in fix]
    pos = {c: k for k, c in enumerate(free)}
    f0 = float(cams[ids[0]].f); cx, cy = cams[ids[0]].cx, cams[ids[0]].cy
    rv0 = {c: Rotation.from_matrix(cams[c].R).as_rotvec() for c in ids}
    x0 = np.concatenate([np.concatenate([rv0[c], cams[c].t]) for c in free] + [[f0]])
    I = np.concatenate([np.full(len(m[2]), m[0]) for m in matches]); J = np.concatenate([np.full(len(m[2]), m[1]) for m in matches])
    XI = np.concatenate([m[2] for m in matches]); XJ = np.concatenate([m[3] for m in matches])
    lmc = [c for c in free if c in lm_obs]
    LI = np.concatenate([np.full(int(vis[c].sum()), c) for c in lmc]); LX = np.concatenate([X3[vis[c]] for c in lmc]); LU = np.concatenate([lm_obs[c][vis[c]] for c in lmc])
    n_ep, n_lm = len(I), len(LI)

    ix = {c: k for k, c in enumerate(ids)}
    Ii = np.array([ix[c] for c in I]); Ji = np.array([ix[c] for c in J]); Li = np.array([ix[c] for c in LI])
    Rfix = np.stack([cams[c].R for c in ids]); tfix = np.stack([cams[c].t for c in ids])
    fidx = np.array([ix[c] for c in free]); 
    ui0 = np.stack([(XI[:, 0] - cx), (XI[:, 1] - cy)], 1); uj0 = np.stack([(XJ[:, 0] - cx), (XJ[:, 1] - cy)], 1)

    def poses(x):
        Rall, tall = Rfix.copy(), tfix.copy()
        P = x[:-1].reshape(-1, 6)
        Rall[fidx] = Rotation.from_rotvec(P[:, :3]).as_matrix(); tall[fidx] = P[:, 3:]
        return Rall, tall

    def pose(x, c):
        Rall, tall = poses(x); return Rall[ix[c]], tall[ix[c]]

    def resid(x):
        f = x[-1]
        Rall, tall = poses(x)
        out = np.empty(n_ep + 2 * n_lm)
        Ri, Rj, ti, tj = Rall[Ii], Rall[Ji], tall[Ii], tall[Ji]
        R = np.einsum("nab,ncb->nac", Rj, Ri); t = tj - np.einsum("nab,nb->na", R, ti)
        ui = np.concatenate([ui0 / f, np.ones((n_ep, 1))], 1); uj = np.concatenate([uj0 / f, np.ones((n_ep, 1))], 1)
        tx = np.zeros((n_ep, 3, 3)); tx[:, 0, 1], tx[:, 0, 2], tx[:, 1, 0], tx[:, 1, 2], tx[:, 2, 0], tx[:, 2, 1] = -t[:, 2], t[:, 1], t[:, 2], -t[:, 0], -t[:, 1], t[:, 0]
        E = np.einsum("nab,nbc->nac", tx, R)
        Eu = np.einsum("nab,nb->na", E, ui); Etu = np.einsum("nba,nb->na", E, uj)
        out[:n_ep] = (uj * Eu).sum(1) / (np.sqrt(Eu[:, 0] ** 2 + Eu[:, 1] ** 2 + Etu[:, 0] ** 2 + Etu[:, 1] ** 2) + 1e-12) * f
        Xc = np.einsum("nab,nb->na", Rall[Li], LX) + tall[Li]
        u = f * Xc[:, 0] / Xc[:, 2] + cx; v = f * Xc[:, 1] / Xc[:, 2] + cy
        out[n_ep:n_ep + n_lm] = w_lm * (u - LU[:, 0]); out[n_ep + n_lm:] = w_lm * (v - LU[:, 1])
        return out

    rows, cols = [], []
    for side in (I, J):
        m = np.array([c in pos for c in side])
        base = np.array([6 * pos.get(c, 0) for c in side])
        for k in range(6):
            rows.append(np.where(m)[0]); cols.append((base + k)[m])
    rows.append(np.arange(n_ep)); cols.append(np.full(n_ep, len(x0) - 1))
    lrow = np.arange(n_lm); lbase = np.array([6 * pos[c] for c in LI])
    for off in (n_ep, n_ep + n_lm):
        for k in range(6):
            rows.append(off + lrow); cols.append(lbase + k)
        rows.append(off + lrow); cols.append(np.full(n_lm, len(x0) - 1))
    from scipy.sparse import coo_matrix
    rr, cc = np.concatenate(rows), np.concatenate(cols)
    S = coo_matrix((np.ones(len(rr), int), (rr, cc)), shape=(n_ep + 2 * n_lm, len(x0)))
    r0 = resid(x0)
    log(f"  BA: {len(free)} cameras, {n_ep} epipolar + {n_lm} landmark observations; Sampson median {np.median(np.abs(r0[:n_ep])):.3f}px  "
        f"mean {np.mean(np.abs(r0[:n_ep])):.3f}px; landmark median {np.median(np.abs(r0[n_ep:]) / w_lm):.2f}px")
    res = least_squares(resid, x0, jac_sparsity=S.tocsr(), loss="soft_l1", f_scale=f_scale, max_nfev=max_nfev, x_scale="jac")
    r1 = resid(res.x)
    out = {}
    for c in ids:
        R, t = pose(res.x, c)
        out[c] = PnPCamera(res.x[-1] if shared_f else cams[c].f, cams[c].cx, cams[c].cy, cams[c].W, cams[c].H, R, t)
    ang = [float(np.degrees(np.arccos(np.clip((np.trace(cams[c].R @ out[c].R.T) - 1) / 2, -1, 1)))) for c in free]
    info = {"sampson_median_before": float(np.median(np.abs(r0[:n_ep]))), "sampson_median_after": float(np.median(np.abs(r1[:n_ep]))),
            "sampson_mean_before": float(np.mean(np.abs(r0[:n_ep]))), "sampson_mean_after": float(np.mean(np.abs(r1[:n_ep]))),
            "landmark_median_before": float(np.median(np.abs(r0[n_ep:]) / w_lm)), "landmark_median_after": float(np.median(np.abs(r1[n_ep:]) / w_lm)),
            "focal_before": f0, "focal_after": float(res.x[-1]), "rot_change_median_deg": float(np.median(ang)), "rot_change_max_deg": float(np.max(ang)),
            "nfev": int(res.nfev)}
    return out, info
