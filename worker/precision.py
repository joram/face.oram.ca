"""Photo-refined texturing (experiment results: experiments/01_cameras.md).

For a scan with precision frames (px00..), solve a perspective camera per photo from the face landmarks, tighten all cameras with a
bundle adjustment on LoFTR matches (the big measured win: held-out photo prediction error -16 %), place the model among them, and texture
from the best-spread sharp frames through those cameras instead of the yaw-only orthographic silhouette fits.  The geometry is untouched.
Any failure raises Insufficient / an exception and the caller falls back to the normal texture path."""
import time, itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np, trimesh
from PIL import Image
from scipy.spatial import cKDTree
import cameras, geom, multiview as mv, texture

CANON = Path(__file__).with_name("canonical_face_model.obj")


class Insufficient(Exception):
    pass


class _View:
    """just enough of texture.View for the matcher / camera solver: size, no head mask, image read on demand"""
    def __init__(self, path, W, H):
        self.path, self.W, self.H, self.mask = path, W, H, None

    @property
    def img(self):
        return np.asarray(Image.open(self.path).convert("RGB"), np.float32) / 255


class Frame:
    def __init__(self, name, path, lm_norm):
        im = Image.open(path); W, H = im.size
        self.name, self.source, self.key = name, "s", name
        self.lm = lm_norm[:, :2] * [W, H]
        self.view = _View(path, W, H)
        self.sharp = _sharpness(path, self.lm)


def _sharpness(path, lm):
    import cv2
    g = cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")), cv2.COLOR_RGB2GRAY)
    x0, y0 = np.floor(lm.min(0)).astype(int); x1, y1 = np.ceil(lm.max(0)).astype(int)
    c = g[max(0, y0):y1, max(0, x0):x1]
    return float(cv2.Laplacian(c, cv2.CV_32F).var()) if c.size else 0.0


def pose_deg(cam):
    R = cam.R
    return float(cam.yaw_deg()), float(np.degrees(np.arctan2(-R[1, 2], np.hypot(R[0, 2], R[2, 2]))))


def select_views(frames, cams, n_max=14, min_sep=6.0):
    """sharp frames spread over yaw/pitch: farthest-point sampling from the most frontal one"""
    ids = list(cams)
    med = np.median([frames[i].sharp for i in ids])
    ok = [i for i in ids if frames[i].sharp >= 0.5 * med] or ids
    pose = {i: np.array(pose_deg(cams[i])) for i in ok}
    first = min(ok, key=lambda i: abs(pose[i][0]) + abs(pose[i][1]))
    chosen = [first]
    while len(chosen) < n_max:
        d = {i: min(np.hypot(*(pose[i] - pose[c])) for c in chosen) for i in ok if i not in chosen}
        if not d: break
        best = max(d, key=lambda i: d[i] * (0.5 + frames[i].sharp / (med + 1e-9)) ** 0.5)
        if d[best] < min_sep: break
        chosen.append(best)
    return chosen


def refine_and_texture(mesh, files, task_path, rembg, log=print, n_views=14, exclude=(), no_texture=(), max_pairs=500, loftr_conf=0.5, debug=None):
    """mesh: trimesh (model frame, e.g. after the eye prior); files: {photo name: png path}; rembg: PIL RGB -> PIL RGBA.
    exclude: photos ignored entirely; no_texture: photos used for camera solving/adjustment but never as texture sources (evaluation).
    debug (dict) receives frames, cameras, the placed mesh.  returns (mesh with vertex colours in the ORIGINAL frame, info)"""
    import flame_prior
    t0 = time.time()
    names = [n for n in files if n not in exclude]
    log("Precision: finding faces")
    lm = flame_prior.landmarks({n: files[n] for n in names}, task_path)
    frames = [Frame(n, files[n], lm[n]) for n in names if n in lm]
    if len(frames) < 12:
        raise Insufficient(f"faces found in only {len(frames)} photos")
    canon_m = trimesh.load(str(CANON), process=False, force="mesh")
    canon = np.asarray(canon_m.vertices, float); cn = np.asarray(canon_m.vertex_normals, float)
    fp = geom.face_points(mesh)
    s, R, t, _ = cameras.canonical_in_model_frame(cKDTree(fp), fp, canon)
    X3, N3 = s * canon @ R.T + t, cn @ R.T
    log("Precision: solving cameras from landmarks")
    cams, best_f = mv.solve_cameras(frames, X3, N3)
    if len(cams) < 12:
        raise Insufficient(f"cameras for only {len(cams)} photos")
    ids = sorted(cams)

    log("Precision: matching photos")
    pairs = [(i, j) for i, j in itertools.combinations(ids, 2)
             if 3 <= np.degrees(np.arccos(np.clip((np.trace(cams[i].R @ cams[j].R.T) - 1) / 2, -1, 1))) <= 30]
    if len(pairs) > max_pairs:
        pairs = [pairs[k] for k in np.random.default_rng(0).choice(len(pairs), max_pairs, replace=False)]
    matches = []
    for i, j in pairs:
        a, b, nm = mv.loftr_match(frames[i], frames[j], conf=loftr_conf)
        if len(a) >= 15:
            k = np.random.default_rng(i * 1000 + j).permutation(len(a))[:60]; matches.append((i, j, a[k], b[k]))
    info = {"photos_with_faces": len(frames), "cameras": len(cams), "focal_x_long_side": {k: round(v, 3) for k, v in best_f.items()}, "pairs_matched": len(matches)}
    if len(matches) >= 20:
        log("Precision: bundle adjustment")
        sel = np.zeros(468, bool); sel[::4] = True
        vis = {c: sel & ((N3 @ cams[c].R.T)[:, 2] < 0.15) for c in ids}
        new, ba = cameras.refine_cameras(cams, ids, matches, {c: frames[c].lm for c in ids}, X3, vis, log=lambda m: None)
        info["ba"] = {k: round(v, 3) for k, v in ba.items()}
        cams = new
    else:
        info["ba"] = "skipped (too few matches)"

    avail = [i for i in cams if frames[i].name not in no_texture]
    chosen = select_views({i: frames[i] for i in avail}, {i: cams[i] for i in avail}, n_max=n_views)
    log(f"Precision: masks for {len(chosen)} photos")
    masks, views = {}, []
    for i in chosen:
        im = Image.open(frames[i].view.path).convert("RGB")
        m = np.asarray(rembg(im).convert("RGBA"))[..., 3] > 127
        masks[i] = m
        v = texture.View(frames[i].name, np.asarray(im, np.float32) / 255, m, 0.0)
        views.append(v)
    log("Precision: placing the model among the cameras")
    placed, iou = mv.fit_placement(mesh, cams, masks)
    info["placement_iou"] = round(float(iou), 3)
    for i, v in zip(chosen, views):
        v.cam = cams[i]
    tm, tinfo = texture.texture_mesh(placed, views, log=log, do_refine=False)
    info["texture"] = tinfo
    info["views_used"] = [frames[i].name for i in chosen]
    if debug is not None:
        debug.update(frames=frames, cams=cams, placed=placed, chosen=chosen)
    info["seconds"] = round(time.time() - t0)
    colored = trimesh.Trimesh(np.asarray(mesh.vertices), mesh.faces, vertex_colors=tm.visual.vertex_colors, process=False)
    return colored, info
