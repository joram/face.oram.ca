"""Merge finished models into one.  usage: merge_proto.py OUT.glb [--res N] [--no-trim] [--ref REF.glb] [--w w1,w2,..] MESH1 MESH2 ...   (first = reference)"""
import sys, time
from pathlib import Path
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import merge
a = sys.argv[1:]; res = 256
if "--res" in a: i = a.index("--res"); res = int(a[i + 1]); del a[i:i + 2]
ref = weights = None
if "--ref" in a: i = a.index("--ref"); ref = trimesh.load(a[i + 1], force="mesh"); del a[i:i + 2]
if "--w" in a: i = a.index("--w"); weights = [float(x) for x in a[i + 1].split(",")]; del a[i:i + 2]
trim = "--no-trim" not in a; a = [x for x in a if x != "--no-trim"]
out, paths = a[0], a[1:]
t = time.time()
m, info = merge.merge_meshes([trimesh.load(p, force="mesh") for p in paths], res=res, trim=trim, ref=ref, weights=weights, report=lambda f, s: print(f"  {time.time()-t:5.0f}s {s}", flush=True))
import json; print(json.dumps({k: v for k, v in info.items() if k != 'trim'})); [print(f'  model {i}: {t}') for i, t in enumerate(info['trim'])]; m.export(out); print(f"{len(m.vertices)} vertices, watertight={m.is_watertight}, {time.time()-t:.0f}s")
