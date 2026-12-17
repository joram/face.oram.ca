"""Run the worker's ensemble on a folder of photos and write single + ensemble STLs for comparison.
usage: WORKER_API_KEY=x ensemble_proto.py PHOTO_DIR OUT_DIR [N_MEMBERS] [RESOLUTION]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "worker"), str(ROOT / "vendor" / "Hunyuan3D-2")]
import worker as w
from PIL import Image
import torch

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
res = int(sys.argv[4]) if len(sys.argv) > 4 else 320
eng = w.Engine()
views = {w.VIEW_OF[k]: eng.rembg(Image.open(src / f"{k}.png").convert("RGB")) for k in w.VIEW_OF}
t0 = time.time()
with torch.inference_mode():
    single = eng.pipe(image=views, num_inference_steps=5, octree_resolution=res, num_chunks=20000,
                      generator=torch.manual_seed(1), enable_pbar=False)[0]
w.write_stl(single, out / "single.stl"); print(f"single {time.time() - t0:.0f}s")
t0 = time.time()
mesh, info = eng.ensemble(views, n, 5, res, lambda f, m: print(f"  {f:4.0%} {m}", flush=True))
w.write_stl(mesh, out / "ensemble.stl"); print(f"ensemble {time.time() - t0:.0f}s", info)
