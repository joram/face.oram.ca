"""Confidence-weighted normal displacement of a model's face region from measured 3D points (experiment F06).
Every measured point votes, for the vertices around it, on how far the surface sits along the vertex normal; a vertex moves only where
enough points agree (robust median, MAD gate), the move is clipped, tapered where support is thin and smoothed.  The prior is kept
elsewhere.  numpy / scipy / trimesh only."""
import numpy as np, trimesh
from scipy.spatial import cKDTree


def displace(mesh, pts, H, radius=0.02, min_pts=10, max_mad=0.008, clip=0.03, full_support=40, smooth=8, region=None):
    """mesh: trimesh; pts: (n,3) measured points in the mesh's frame; H: head height; radii/limits are fractions of H.
    returns (new mesh, info dict, per-vertex displacement in H units, per-vertex support count)"""
    V = np.asarray(mesh.vertices, float); N = np.asarray(mesh.vertex_normals, float)
    r = radius * H
    cand = np.ones(len(V), bool) if region is None else region
    vt = cKDTree(V[cand]); idx_c = np.where(cand)[0]
    nb = cKDTree(pts).query_ball_point(V[cand], r)                       # points near each candidate vertex
    off = np.zeros(len(V)); sup = np.zeros(len(V)); ok = np.zeros(len(V), bool)
    for k, ids in enumerate(nb):
        if len(ids) < min_pts: continue
        v = idx_c[k]; d = pts[ids] - V[v]; s = d @ N[v]
        perp = np.linalg.norm(d - s[:, None] * N[v], axis=1)
        w = np.exp(-(perp / r) ** 2); keep = perp < r
        if keep.sum() < min_pts: continue
        s, w = s[keep], w[keep]
        med = np.median(s); mad = np.median(np.abs(s - med))
        if mad > max_mad * H: continue                                   # the points disagree here: leave the prior alone
        inl = np.abs(s - med) < 3 * max(mad, 0.001 * H)
        off[v] = np.sum(w[inl] * s[inl]) / max(np.sum(w[inl]), 1e-9); sup[v] = inl.sum(); ok[v] = True
    off = np.clip(off, -clip * H, clip * H)
    alpha = np.clip(sup / full_support, 0, 1) * ok                       # taper where support is thin
    # smooth the displacement field over the mesh (weighted by support so unsupported vertices do not drag it to zero)
    adj = mesh.vertex_neighbors
    d_ = off * alpha; a_ = alpha.copy()
    for _ in range(smooth):
        nd, na = d_.copy(), a_.copy()
        for v in np.where(a_ > 0)[0]:
            nbv = adj[v]; nd[v] = 0.5 * d_[v] + 0.5 * d_[nbv].mean(); na[v] = 0.5 * a_[v] + 0.5 * a_[nbv].mean()
        d_, a_ = nd, na
    Vn = V + N * d_[:, None]
    info = {"vertices_moved": int((np.abs(d_) > 1e-6).sum()), "supported": int(ok.sum()), "median_move_pct": float(np.median(np.abs(d_[ok])) / H * 100) if ok.any() else 0.0,
            "p90_move_pct": float(np.percentile(np.abs(d_[ok]), 90) / H * 100) if ok.any() else 0.0}
    return trimesh.Trimesh(Vn, mesh.faces, process=False), info, d_ / H, sup
