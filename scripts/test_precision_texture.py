"""Offline test of worker/precision.py on a scan with precision frames: texture the scan the old way (7 photos, orthographic silhouette fits)
and the new way (calibrated perspective cameras, bundle-adjusted, best-spread sharp frames), then compare both on HELD-OUT precision
frames (they take part in camera solving but never supply texture).
usage: test_precision_texture.py MESH.glb PHOTO_DIR LANDMARKS.npz OUT_PREFIX"""
import sys, json, time
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import numpy as np, trimesh, cv2
from PIL import Image
from scipy import sparse
mesh_path, pdir, lmf, prefix = sys.argv[1:5]
lmz = np.load(lmf)
sys.modules["flame_prior"] = SimpleNamespace(landmarks=lambda files, task: {n: lmz[f"{n}_lm"] for n in files if f"{n}_lm" in lmz.files})
import texture, precision
mesh = trimesh.load(mesh_path, force="mesh")
pdir = Path(pdir)
files = {f.stem: f for f in sorted(pdir.glob("*.png"))}
held = [f"px{k:02d}" for k in range(0, 48, 5)]
import os
STD_ONLY = bool(os.environ.get("STD_ONLY"))          # ablation: calibrated cameras, but texture only from the standard photos
no_tex = held + ([n for n in [f"px{k:02d}" for k in range(48)]] if STD_ONLY else [])


def rembg(im):                                        # cached masks stand in for the worker's background remover
    for f in files.values():
        pass
    raise RuntimeError


def make_rembg():
    cache = {}
    def fn(im):
        key = im.tobytes()[:2000]
        return cache[key]
    return fn, cache


rb, cache = make_rembg()
for n, f in files.items():
    im = Image.open(f).convert("RGB"); mask = np.load(f.with_suffix(".mask.npy"))
    rgba = im.copy().convert("RGBA"); rgba.putalpha(Image.fromarray((mask * 255).astype(np.uint8))); cache[im.tobytes()[:2000]] = rgba

dbg = {}
t0 = time.time()
new_col, info = precision.refine_and_texture(mesh, files, None, rb, log=lambda m: print("  ", m, flush=True), exclude=(), no_texture=no_tex, debug=dbg)
print(f"precision texture done in {time.time()-t0:.0f}s; views used {info['views_used']}")
print({k: v for k, v in info.items() if k not in ("texture", "views_used")})

# baseline: the production path (seven standard photos, silhouette-fitted orthographic cameras)
std = ["center", "turn_left", "turn_right", "yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40"]
views = []
for n in std:
    if n not in files: continue
    im = Image.open(files[n]).convert("RGB"); views.append(texture.View(n, np.asarray(im, np.float32) / 255, np.load(files[n].with_suffix(".mask.npy")), texture.DEFAULT_YAW[n]))
old_tm, oinfo = texture.texture_mesh(mesh, views)
old_col = trimesh.Trimesh(np.asarray(mesh.vertices), mesh.faces, vertex_colors=old_tm.visual.vertex_colors, process=False)

# evaluation on held-out frames through their (bundle-adjusted) cameras in the placed frame
placed = dbg["placed"]; frames, cams = dbg["frames"], dbg["cams"]
Vp, Np = np.asarray(placed.vertices), np.asarray(placed.vertex_normals)
face = Vp[:, 2] > np.percentile(Vp[:, 2], 40)
e = placed.edges; A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(Vp), len(Vp))).tocsr(); A = A + A.T + sparse.eye(len(Vp))
deg = np.asarray(A.sum(1)).ravel()
def hp(c, it=4):
    out = c.copy()
    for _ in range(it): out = (A @ out) / deg[:, None]
    return c - out
res = {"new": [], "old": []}
rows = []
for i in sorted(cams):
    if frames[i].name not in held: continue
    im = Image.open(frames[i].view.path).convert("RGB")
    v = texture.View(frames[i].name, np.asarray(im, np.float32) / 255, np.ones((im.size[1], im.size[0]), bool), 0.0); v.cam = cams[i]
    col, base, nz = texture.view_parts(v, None, Vp, Np, 0.5 if False else 1.0)
    # restrict to the face box of this photo, well-seen vertices
    u, vv, z, _ = texture.project_view(v, Vp, None, 1.0)
    lo, hi = frames[i].lm.min(0), frames[i].lm.max(0)
    inbox = (u > lo[0]) & (u < hi[0]) & (vv > lo[1]) & (vv < hi[1])
    ok = face & inbox & (base > 0.5) & (nz > 0.5)
    if ok.sum() < 2000: continue
    row = {"photo": frames[i].name, "n": int(ok.sum())}
    for name, cm in (("new", new_col), ("old", old_col)):
        tc = np.asarray(cm.visual.vertex_colors)[:, :3].astype(np.float32) / 255
        g = col[ok].mean(0) / np.maximum(tc[ok].mean(0), 1e-3)
        row[f"l1_{name}"] = float(np.abs(col[ok] - np.clip(tc[ok] * g, 0, 1)).mean())
        a, b = hp(tc)[ok].mean(1), hp(col)[ok].mean(1)
        row[f"detail_corr_{name}"] = float(np.corrcoef(a, b)[0, 1])
        row[f"detail_amp_{name}"] = float(np.std(a) / max(np.std(b), 1e-9))
    rows.append(row)
    print(f"{row['photo']:6s} n={row['n']:6d}  colour L1 old {row['l1_old']:.4f} new {row['l1_new']:.4f}   detail corr old {row['detail_corr_old']:.3f} new {row['detail_corr_new']:.3f}   detail amplitude old {row['detail_amp_old']:.2f} new {row['detail_amp_new']:.2f}", flush=True)
m = lambda k: float(np.mean([r[k] for r in rows]))
print(f"\nmean over {len(rows)} held-out photos: colour L1 old {m('l1_old'):.4f} new {m('l1_new'):.4f} ({(m('l1_new')/m('l1_old')-1)*100:+.1f}%);  "
      f"detail correlation old {m('detail_corr_old'):.3f} new {m('detail_corr_new'):.3f};  detail amplitude (1 = as sharp as the photo) old {m('detail_amp_old'):.2f} new {m('detail_amp_new'):.2f}")
new_col.export(prefix + "_new.glb"); old_col.export(prefix + "_old.glb")
json.dump({"rows": rows, "info": {k: v for k, v in info.items() if k != "texture"}}, open(prefix + ".json", "w"))
# side-by-side render into the first held-out camera: photo | old | new
i0 = [i for i in sorted(cams) if frames[i].name == rows[0]["photo"]][0]
im = np.asarray(Image.open(frames[i0].view.path).convert("RGB"), np.float32) / 255
v = texture.View("h", im, np.ones(im.shape[:2], bool), 0.0); v.cam = cams[i0]
lo, hi = frames[i0].lm.min(0), frames[i0].lm.max(0); pad = 0.1 * (hi - lo).max(); x0, x1, y0, y1 = int(lo[0] - pad), int(hi[0] + pad), int(lo[1] - pad), int(hi[1] + pad)
panels = [im[y0:y1, x0:x1]]
for cm in (old_col, new_col):
    tc = np.asarray(cm.visual.vertex_colors)[:, :3].astype(np.float32) / 255
    sel = np.where(face | True)[0]
    R_, cov, _, _ = texture._splat(Vp, sel, tc[sel], v, 1.0)
    panels.append(np.where(cov[..., None], R_, 0.0)[y0:y1, x0:x1])
cv2.imwrite(prefix + "_compare.png", cv2.cvtColor((np.concatenate(panels, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
print("wrote", prefix + "_compare.png  (held-out photo | old texture | new texture, all seen from the same camera)")
