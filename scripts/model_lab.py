"""Generate candidate geometries from a folder of capture photos (run inside the worker image).
usage: model_lab.py PHOTO_DIR OUT_DIR name [name ...]"""
import os, sys, time
from pathlib import Path
os.environ.setdefault("WORKER_API_KEY", "lab"); os.environ.setdefault("API_URL", "http://localhost")
sys.path.insert(0, "/app")
import numpy as np, torch, cv2
from PIL import Image
import worker as w

CANDS = {
    "base":     dict(steps=5, res=320, seed=1234),                    # what the worker does today
    "seed2":    dict(steps=5, res=320, seed=2),                       # same settings, other seeds: the noise floor
    "seed3":    dict(steps=5, res=320, seed=3),
    "res384":   dict(steps=5, res=384, seed=1234),
    "steps8":   dict(steps=8, res=320, seed=1234),
    "ens5_320": dict(ens=5, steps=5, res=320),
    "ens5_384": dict(ens=5, steps=5, res=384),
    "ens9_320": dict(ens=9, steps=5, res=320),
    "ens5_alt": dict(ens=5, steps=5, res=320, seed0=11),             # different seeds: the ensemble's own noise floor
    "ens5_s09": dict(ens=5, steps=5, res=320, smooth=0.9),
    "ens5_s03": dict(ens=5, steps=5, res=320, smooth=0.3),
    "clahe":    dict(steps=5, res=320, seed=1234, pre="clahe"),
}
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
eng = w.Engine()
rgba = {k: eng.rembg(Image.open(src / f"{k}.png").convert("RGB")) for k in w.VIEW_OF}

def clahe(im):
    a = np.asarray(im.convert("RGBA")); lab = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    a = a.copy(); a[..., :3] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB); return Image.fromarray(a)

for name in sys.argv[3:]:
    c = CANDS[name]; t0 = time.time()
    views = {w.VIEW_OF[k]: (clahe(v) if c.get("pre") == "clahe" else v) for k, v in rgba.items()}
    if c.get("ens"):
        from ensemble import ensemble_mesh
        mesh, info = ensemble_mesh(eng.pipe, views, c["ens"], c["steps"], c["res"], lambda f, m: None,
                                   smooth=c.get("smooth", 0.6), seed0=c.get("seed0", 1))
    else:
        with torch.inference_mode():
            mesh = eng.pipe(image=views, num_inference_steps=c["steps"], octree_resolution=c["res"], num_chunks=20000,
                            generator=torch.manual_seed(c["seed"]), enable_pbar=False)[0]
    mesh.export(str(out / f"{name}.glb")); torch.cuda.empty_cache()
    print(f"{name}: {time.time()-t0:.0f}s, {len(mesh.vertices)} verts", flush=True)
