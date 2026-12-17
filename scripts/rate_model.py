"""Rate candidate geometries against the capture photos; the first mesh is the baseline and is pinned at 50/100.
Saves each as vN_name.{stl,glb,md} in OUT_DIR.
usage: rate_model.py PHOTO_DIR META.json LANDMARKS.npz OUT_DIR  name=mesh.glb[=description] ...     (first = baseline)"""
import json, sys, time
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import texture

photos, metaf, lmf, outdir = sys.argv[1:5]; outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
specs = [a.split("=", 2) for a in sys.argv[5:]]
lm = np.load(lmf); meta = json.loads(Path(metaf).read_text())
views = texture.views_from_files({k: Path(photos) / f"{k}.png" for k in texture.DEFAULT_YAW if (Path(photos) / f"{k}.png").exists()}, meta)
MODEL_VIEWS = {"center", "turn_left", "turn_right"}          # the only photos the shape model sees; the rest are held out
visual = json.loads((outdir / "visual.json").read_text()) if (outdir / "visual.json").exists() else {}

def measure(path):
    m = trimesh.load(path, force="mesh"); V = np.asarray(m.vertices, float)
    ymin, ymax = V[:, 1].min(), V[:, 1].max(); H = ymax - ymin
    ious = {}
    for v in views:
        v.p, iou = texture.fit_silhouette(v, V[::5], ymin, ymax); ious[v.name] = float(iou)
    held = [ious[n] for n in ious if n not in MODEL_VIEWS]; seen = [ious[n] for n in ious if n in MODEL_VIEWS]
    # landmarks triangulated with this mesh's cameras, then their distance to the surface
    X = np.zeros((468, 3))
    for i in range(468):
        A, b = [], []
        for v in views:
            if f"{v.name}_lm" not in lm.files: continue
            yaw, s, tx, ty = v.p; W, Hh = lm[f"{v.name}_size"]; u, w = lm[f"{v.name}_lm"][i, 0] * W, lm[f"{v.name}_lm"][i, 1] * Hh
            A += [[s * np.cos(yaw), 0, s * np.sin(yaw)], [0, -s, 0]]; b += [u - tx, w - ty]
        X[i] = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    pts, _ = trimesh.sample.sample_surface(m, 300000, seed=0)
    d, _ = cKDTree(pts).query(X); d = d / H
    comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    sizes = sorted((len(c) for c in comps), reverse=True)
    floaters = sum(1 for s_ in sizes[1:] if s_ > 20)
    return dict(iou_all=float(np.mean(list(ious.values()))), iou_held=float(np.mean(held)), iou_seen=float(np.mean(seen)), ious=ious,
                lm_med=float(np.median(d)), lm_p90=float(np.percentile(d, 90)), comps=len(sizes), floaters=int(floaters),
                big=sizes[0] / len(m.faces), verts=len(V), watertight=bool(m.is_watertight)), m

def score(r, b):
    s_iou = 400 * (0.6 * (r["iou_held"] - b["iou_held"]) + 0.4 * (r["iou_all"] - b["iou_all"]))
    s_lm = 8 * np.log2(b["lm_med"] / max(r["lm_med"], 1e-6))        # weak: landmarks swing +-30% with the seed alone
    s_hyg = 10 * (1 - r["floaters"] / max(b["floaters"], 1))          # +10 for no floating fragments, negative if there are more than v1
    return float(np.clip(50 + s_iou + s_lm + s_hyg, 0, 100)), s_iou, s_lm, s_hyg

def save(ver, name, desc, path, m, r, sc, parts, base):
    V = np.asarray(m.vertices, float); H = V[:, 1].max() - V[:, 1].min()
    z = V[:, [0, 2, 1]].copy(); z[:, 1] *= -1; z *= 100 / H; z[:, :2] -= z[:, :2].mean(0); z[:, 2] -= z[:, 2].min()
    trimesh.Trimesh(z, m.faces, process=False).export(str(outdir / f"v{ver}_{name}.stl")); m.export(str(outdir / f"v{ver}_{name}.glb"))
    vis = visual.get(name)
    final = (sc + vis[0]) / 2 if vis else None
    (outdir / f"v{ver}_{name}.md").write_text(f"""# v{ver} {name}

**Automatic score: {sc:.1f} / 100** (v1 = 50){f'  ·  **Visual rating: {vis[0]} / 100**  ·  **Overall: {final:.1f}**' if vis else ''}

## Algorithm
{desc}

Source mesh: `{path}` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | {r['iou_held']:.3f} | {base['iou_held']:.3f} | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | {r['iou_all']:.3f} | {base['iou_all']:.3f} | |
| landmark→surface distance, median | {r['lm_med']*100:.2f}% | {base['lm_med']*100:.2f}% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | {r['lm_p90']*100:.2f}% | {base['lm_p90']*100:.2f}% | |
| floating fragments (>20 faces) | {r['floaters']} | {base['floaters']} | |
| components / largest share | {r['comps']} / {r['big']:.3f} | {base['comps']} / {base['big']:.3f} | |
| vertices | {r['verts']} | {base['verts']} | |

Score terms: silhouette {parts[0]:+.1f}, landmarks {parts[1]:+.1f}, fragments {parts[2]:+.1f}.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).

{f'## Visual notes{chr(10)}{vis[1]}' if vis else ''}
""")

if __name__ == "__main__":
    base = None
    for ver, (name, path, *d) in enumerate(specs, 1):
        t0 = time.time(); r, m = measure(path)
        if base is None: base = r
        sc, *parts = score(r, base)
        print(f"v{ver} {name:12s} score {sc:5.1f} | IoU held {r['iou_held']:.3f} all {r['iou_all']:.3f} | lm med {r['lm_med']*100:.2f}% p90 {r['lm_p90']*100:.2f}% | floaters {r['floaters']} comps {r['comps']} wt {r['watertight']} | {time.time()-t0:.0f}s", flush=True)
        save(ver, name, d[0] if d else name, path, m, r, sc, parts, base)
