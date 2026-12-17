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
