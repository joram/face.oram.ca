"""Mesh helpers shared by the ensemble and the merge job (numpy/scipy/trimesh only, no torch)."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree

BOX = 1.01


def clean(m, frac=0.02):
    """drop floating fragments smaller than `frac` of the main body"""
    parts = m.split(only_watertight=False)
    big = max(len(p.faces) for p in parts)
    return trimesh.util.concatenate([p for p in parts if len(p.faces) >= frac * big])


def face_points(m, n=60000):
    """Hunyuan frame: +y up, +z toward the camera ("front" view). Face = top 42% of the bust, front half of the head."""
    lo, hi = m.bounds[:, 1]
    top = hi - 0.42 * (hi - lo)
    zc = np.median(m.vertices[m.vertices[:, 1] > top][:, 2])
    p = m.sample(n * 4)
    p = p[(p[:, 1] > top) & (p[:, 2] > zc)]
    return p[np.random.default_rng(0).permutation(len(p))[:n]]


def umeyama(src, dst):
    """similarity transform: dst ~= s * R @ src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    X, Y = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(Y.T @ X / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((X ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def trimmed_icp(src, dst_tree, dst, iters=40, keep=0.75, init=None):
    s, R, t = init if init is not None else (1.0, np.eye(3), np.zeros(3))
    for _ in range(iters):
        d, j = dst_tree.query(s * src @ R.T + t)
        k = d <= np.quantile(d, keep)
        s, R, t = umeyama(src[k], dst[j[k]])
    d, _ = dst_tree.query(s * src @ R.T + t)
    return s, R, t, float(np.median(d))


def align_multistart(src, dst_tree, dst):
    """trimmed ICP from several starting scales (identity, and one that matches the point clouds' size and centre) so models
    framed at very different scales still find each other; returns the best (s, R, t, median residual)"""
    ms, md = src.mean(0), dst.mean(0)
    rs = float(np.sqrt(((src - ms) ** 2).sum(1).mean())); rd = float(np.sqrt(((dst - md) ** 2).sum(1).mean()))
    s0 = rd / max(rs, 1e-9)
    starts = [None, (s0, np.eye(3), md - s0 * ms)]
    runs = [trimmed_icp(src, dst_tree, dst, init=i) for i in starts]
    return min(runs, key=lambda r: r[3])
