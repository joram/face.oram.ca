"""Stage 1 of the multi-view geometry model experiment (run in an env with depth_anything_3 + torch):
masked face crops of every photo -> DA3 depth / confidence / intrinsics / extrinsics, once per session and once for all sessions
together.  Saves one npz per run plus the crop geometry so scripts/multiview_eval.py can map everything back to the photos.
usage: [CAMS=cams.npz] multiview_proto.py OUT_DIR MODEL id=PHOTO_DIR:LANDMARKS.npz ...   (CAMS: condition DA3 on our cameras, scripts/dump_cameras.py)      (masks: <photo>.mask.npy from worker/observations.py)"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
model_name = sys.argv[2]
srcs = {a.split("=")[0]: a.split("=")[1].split(":") for a in sys.argv[3:]}
NAMES = ["center", "turn_left", "turn_right", "yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40"]
SIDE = 504
import os
CAMS = np.load(os.environ["CAMS"]) if os.environ.get("CAMS") else None


def crops(sid):
    d, lmf = srcs[sid]; lm = np.load(lmf); items = []
    for n in NAMES:
        f = Path(d) / f"{n}.png"
        if not f.exists() or f"{n}_lm" not in lm.files: continue
        im = np.asarray(Image.open(f).convert("RGB")); mask = np.load(Path(d) / f"{n}.mask.npy")
        W, H = lm[f"{n}_size"]; pts = lm[f"{n}_lm"][:, :2] * [W, H]
        cx, cy = (pts.min(0) + pts.max(0)) / 2; side = 1.5 * float(np.ptp(pts, axis=0).max())
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); s = int(round(side))
        bg = np.where(mask[..., None], im, np.uint8(127))                    # background out: only the rigid head remains
        pad = np.full((s, s, 3), 127, np.uint8)
        xs, ys = max(0, x0), max(0, y0); xe, ye = min(W, x0 + s), min(H, y0 + s)
        pad[ys - y0:ye - y0, xs - x0:xe - x0] = bg[ys:ye, xs:xe]
        items.append(dict(key=f"{sid}/{n}", img=Image.fromarray(pad).resize((SIDE, SIDE), Image.LANCZOS), x0=x0, y0=y0, scale=s / SIDE))
    return items


from depth_anything_3.api import DepthAnything3
t0 = time.time()
model = DepthAnything3.from_pretrained(model_name).to("cuda")
print(f"loaded {model_name} in {time.time()-t0:.0f}s", flush=True)


def run(tag, items):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    kw = {}
    if CAMS is not None:                                  # our cameras, adjusted for the crop and the resize to SIDE x SIDE
        ki = {k: i for i, k in enumerate(CAMS["keys"])}
        Ks, Es = [], []
        for it in items:
            i = ki[it["key"]]; sc = 1.0 / it["scale"]
            Ks.append([[CAMS["f"][i] * sc, 0, (CAMS["cx"][i] - it["x0"]) * sc], [0, CAMS["f"][i] * sc, (CAMS["cy"][i] - it["y0"]) * sc], [0, 0, 1]])
            Es.append(np.hstack([CAMS["R"][i], CAMS["t"][i][:, None]]))
        kw = dict(intrinsics=np.array(Ks, np.float32), extrinsics=np.array([np.vstack([e, [0, 0, 0, 1]]) for e in Es], np.float32))
    pred = model.inference([it["img"] for it in items], process_res=SIDE, process_res_method="upper_bound_resize", **kw)
    dt = time.time() - t; peak = torch.cuda.max_memory_allocated() / 2 ** 30
    np.savez_compressed(out / f"{tag}.npz", depth=pred.depth, conf=getattr(pred, "conf", np.zeros(1)), K=pred.intrinsics, E=pred.extrinsics,
                        keys=np.array([it["key"] for it in items]), x0=[it["x0"] for it in items], y0=[it["y0"] for it in items],
                        scale=[it["scale"] for it in items], processed=np.stack([np.asarray(p) for p in pred.processed_images]) if getattr(pred, "processed_images", None) is not None else np.zeros(1))
    print(f"{tag}: {len(items)} images, {dt:.1f}s, peak VRAM {peak:.2f} GiB, depth {pred.depth.shape}, conf {getattr(pred,'conf',None) is not None}", flush=True)


allitems = []
for sid in srcs:
    it = crops(sid); allitems += it
    run(f"{sid}", it)
run("all", allitems)
