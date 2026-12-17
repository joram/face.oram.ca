"""Sparse multi-view measurement of the face (experiment F05): solve one camera per photo from the landmarks, match skin features
between photos, triangulate them, and compare the measured points with the model.  numpy / scipy / OpenCV only."""
import numpy as np, cv2
import cameras


def solve_cameras(obs, X, N, grid=np.exp(np.linspace(np.log(0.5), np.log(4.0), 16)), idx=None):
    """one PnPCamera per observation that has landmarks; the focal length (in long-image-side units) is shared by all the photos
    of a source and chosen by the mean PnP residual.  X, N: the 468 canonical landmarks and their normals in the model frame.
    returns ({obs index: camera}, {source: focal factor})"""
    idx = np.arange(468) if idx is None else idx
    srcs = sorted({o.source for o in obs})
    cams, best_f = {}, {}
    for sid in srcs:
        ids = [i for i, o in enumerate(obs) if o.source == sid and o.lm is not None]
        best = None
        for fac in grid:
            tot, got = [], {}
            for i in ids:
                v = obs[i].view; fh = np.ptp(obs[i].lm[:, 1])
                r = cameras.solve_pnp(X[idx], obs[i].lm[idx], fac * max(v.W, v.H), v.W / 2, v.H / 2, v.W, v.H, 0.01 * fh, N[idx])
                if r is None: tot.append(1.0); continue
                got[i] = r[0]; tot.append(r[2] / fh)
            sc = float(np.mean(tot)) if tot else 1.0
            if best is None or sc < best[0]: best = (sc, fac, got)
        best_f[sid] = float(best[1]); cams.update(best[2])
    return cams, best_f


def face_gray(o, pad=0.12):
    """grayscale crop of the face (landmark box + pad, inside the head mask) with local contrast boosted, and its offset"""
    rgb = (o.view.img * 255).astype(np.uint8)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x0, y0 = o.lm.min(0); x1, y1 = o.lm.max(0); w, h = x1 - x0, y1 - y0
    x0, x1 = int(max(0, x0 - pad * w)), int(min(g.shape[1], x1 + pad * w)); y0, y1 = int(max(0, y0 - pad * h)), int(min(g.shape[0], y1 + pad * h))
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    roi = np.zeros(g.shape, np.uint8); roi[y0:y1, x0:x1] = 255
    roi[~o.view.mask] = 0
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8))
    return g, roi


def sift(o, n=12000, contrast=0.004, up=1.6):
    g, roi = face_gray(o)
    g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); roi = cv2.resize(roi, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    kp, d = cv2.SIFT_create(nfeatures=n, contrastThreshold=contrast, edgeThreshold=15).detectAndCompute(g, roi)
    kp = [cv2.KeyPoint(k.pt[0] / up, k.pt[1] / up, k.size / up) for k in kp]
    if d is None: return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-9); d = np.sqrt(d).astype(np.float32)       # RootSIFT
    return np.array([k.pt for k in kp], np.float32), d


def match(fa, fb, ratio=0.88, ransac_px=2.0):
    """mutual ratio-test matches, then RANSAC fundamental-matrix verification (no use of our cameras).  returns (pts a, pts b)"""
    (pa, da), (pb, db) = fa, fb
    if len(pa) < 20 or len(pb) < 20: return np.zeros((0, 2)), np.zeros((0, 2)), 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2); ba = bf.knnMatch(db, da, k=1)
    pairs = [(m.queryIdx, m.trainIdx) for m, n in ab if m.distance < ratio * n.distance and ba[m.trainIdx][0].trainIdx == m.queryIdx]
    if len(pairs) < 15: return np.zeros((0, 2)), np.zeros((0, 2)), len(pairs)
    a = pa[[p[0] for p in pairs]]; b = pb[[p[1] for p in pairs]]
    F, inl = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, ransac_px, 0.999, 10000)
    if F is None: return np.zeros((0, 2)), np.zeros((0, 2)), len(pairs)
    inl = inl.ravel().astype(bool)
    return a[inl], b[inl], len(pairs)


def centre(cam):
    return -cam.R.T @ cam.t


def triangulate_pair(ca, cb, a, b, max_reproj=2.5, min_angle=4.0):
    """3D points from matched pixels under two cameras; rejects negative depth, big reprojection error, near-parallel rays.
    returns (points, reprojection error px, angle deg) of the kept matches"""
    if len(a) == 0: return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    h = cv2.triangulatePoints(ca.P(), cb.P(), a.T.astype(np.float64), b.T.astype(np.float64))
    X = (h[:3] / h[3]).T
    pa, za = ca.project(X); pb, zb = cb.project(X)
    err = np.maximum(np.linalg.norm(pa - a, axis=1), np.linalg.norm(pb - b, axis=1))
    ra, rb = X - centre(ca), X - centre(cb)
    ang = np.degrees(np.arccos(np.clip((ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)), -1, 1)))
    ok = (za > 0) & (zb > 0) & (err < max_reproj) & (ang > min_angle)
    return X[ok], err[ok], ang[ok]


# ---------------------------------------------------------------- warp the prior mesh between photos, measure the residual (experiment 4)
def scaled(cam, k, shape):
    return cameras.PnPCamera(cam.f * k, cam.cx * k, cam.cy * k, shape[1], shape[0], cam.R, cam.t)


def render_depth(cam, V, F, nb=1500):
    """z-depth (camera z) of the mesh seen by `cam`, 0 where empty: far-to-near painter's algorithm over `nb` depth buckets"""
    uv, z = cam.project(V)
    ok = (z > 0)[F].all(1)
    Fk = F[ok]
    zt = z[Fk].mean(1)
    lo, hi = float(zt.min()), float(zt.max())
    b = np.minimum(((zt - lo) / max(hi - lo, 1e-9) * nb).astype(int), nb - 1)
    order = np.argsort(-b, kind="stable")                       # far first
    tri = np.round(uv[Fk[order]] * 16).astype(np.int32)
    img = np.zeros((cam.H, cam.W), np.float32)
    bo = b[order]
    cuts = np.searchsorted(-bo, -np.arange(nb - 1, -1, -1))     # start of each bucket in the far-first list
    edges = np.append(cuts, len(bo))
    for q in range(nb):
        s_, e_ = edges[q], edges[q + 1]
        if e_ > s_:
            cv2.fillPoly(img, list(tri[s_:e_]), float(lo + (nb - 1 - q + 0.5) * (hi - lo) / nb), lineType=cv2.LINE_8, shift=4)
    return img


def backproject(cam, depth):
    """world points (h, w, 3) for every pixel of a z-depth image (invalid where depth == 0)"""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
    x = (u - cam.cx) / cam.f * depth; y = (v - cam.cy) / cam.f * depth
    pc = np.stack([x, y, depth], -1)
    return (pc - cam.t) @ cam.R


def warp_into(cam_i, depth_i, cam_j, img_j):
    """img_j resampled into view i through the surface depth_i: warped[p] = img_j[proj_j(X_i(p))]; also the validity mask"""
    X = backproject(cam_i, depth_i)
    h, w = depth_i.shape
    uvj, zj = cam_j.project(X.reshape(-1, 3))
    mx, my = uvj[:, 0].reshape(h, w).astype(np.float32), uvj[:, 1].reshape(h, w).astype(np.float32)
    out = cv2.remap(img_j, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (depth_i > 0) & (mx >= 1) & (my >= 1) & (mx < cam_j.W - 1) & (my < cam_j.H - 1) & (zj.reshape(h, w) > 0)
    return out, valid


def local_norm(g, sigma=7.0):
    """grey image with local mean removed and local contrast normalised (robust to exposure / colour balance between photos)"""
    g = g.astype(np.float32)
    m = cv2.GaussianBlur(g, (0, 0), sigma)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur((g - m) ** 2, (0, 0), sigma), 1e-4))
    return (g - m) / (sd + 0.02)


# ---------------------------------------------------------------- learned dense matcher (experiment 5)
_loftr = None


def _crop(o, size=640, pad=1.25):
    """square face crop (landmark centre, side pad*max extent), resized to size x size grey; returns image and (x0, y0, scale)"""
    rgb = (o.view.img * 255).astype(np.uint8)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cx, cy = (o.lm.min(0) + o.lm.max(0)) / 2; side = pad * float(np.ptp(o.lm, axis=0).max())
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); n = int(round(side))
    M = np.float32([[size / n, 0, -x0 * size / n], [0, size / n, -y0 * size / n]])
    return cv2.warpAffine(g, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT), (x0, y0, n / size)


def loftr_match(oa, ob, conf=0.5, ransac_px=2.0, size=640):
    """LoFTR matches between two face crops, mapped back to full-resolution pixels, kept inside both head masks, then verified by a
    RANSAC fundamental matrix (no use of our cameras).  returns (pts a, pts b, number of raw matches)"""
    global _loftr
    import torch, kornia.feature as KF
    if _loftr is None:
        _loftr = KF.LoFTR(pretrained="outdoor").cuda().eval()
    (ga, (ax, ay, asc)), (gb, (bx, by, bsc)) = _crop(oa, size), _crop(ob, size)
    ta = torch.from_numpy(ga)[None, None].float().cuda() / 255; tb = torch.from_numpy(gb)[None, None].float().cuda() / 255
    with torch.no_grad():
        r = _loftr({"image0": ta, "image1": tb})
    c = r["confidence"].cpu().numpy(); k0 = r["keypoints0"].cpu().numpy(); k1 = r["keypoints1"].cpu().numpy()
    keep = c > conf
    a = k0[keep] * asc + [ax, ay]; b = k1[keep] * bsc + [bx, by]
    def inside(o, p):
        x, y = np.round(p).astype(int); m = o.view.mask
        return (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0]) & m[np.clip(y, 0, m.shape[0] - 1), np.clip(x, 0, m.shape[1] - 1)]
    ok = inside(oa, a.T) & inside(ob, b.T)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 15: return np.zeros((0, 2)), np.zeros((0, 2)), n
    Fm, inl = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.USAC_MAGSAC, ransac_px, 0.999, 10000)
    if Fm is None: return np.zeros((0, 2)), np.zeros((0, 2)), n
    inl = inl.ravel().astype(bool)
    return a[inl], b[inl], n
