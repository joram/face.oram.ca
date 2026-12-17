"""Colour a mesh from capture photos.  usage: texture_proto.py MESH.glb PHOTO_DIR OUT_DIR [meta.json] [--no-refine]"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "worker"))
import trimesh, texture
mesh_path, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
args = [a for a in sys.argv[4:] if not a.startswith("--")]
meta = json.loads(Path(args[0]).read_text()) if args else None
photos = {n: src / f"{n}.png" for n in texture.DEFAULT_YAW if (src / f"{n}.png").exists()}
m = trimesh.load(str(mesh_path), force="mesh")
t0 = time.time()
views = texture.views_from_files(photos, meta)
tm, info = texture.texture_mesh(m, views, log=lambda s: print(f"  {time.time()-t0:5.0f}s {s}", flush=True), do_refine="--no-refine" not in sys.argv)
print(json.dumps(info, indent=1))
tm.export(str(out / "textured.ply")); tm.export(str(out / "textured.glb"))
print(f"done {time.time()-t0:.0f}s")
