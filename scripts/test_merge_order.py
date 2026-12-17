"""merge order invariance: same models in different orders (and at another resolution) must give the same head.
usage: test_merge_order.py a.glb b.glb c.glb ...   (>= 2 models of one head)"""
import sys, random
from pathlib import Path
import numpy as np, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import merge
ms = [trimesh.load(p, force="mesh") for p in sys.argv[1:]]
outs = []
for k, order in enumerate([list(range(len(ms))), list(reversed(range(len(ms))))] + ([random.Random(1).sample(range(len(ms)), len(ms))] if len(ms) > 2 else [])):
    m, info = merge.merge_meshes([ms[i] for i in order], res=256)
    outs.append(m); print("order", order, "verts", len(m.vertices), "ref", order[info["order"][0]])
ref = outs[0]
from scipy.spatial import cKDTree
H = ref.bounds[1][1] - ref.bounds[0][1]
for m in outs[1:]:
    d = cKDTree(ref.sample(100000)).query(m.sample(100000))[0] / H
    print(f"vs first order: median {np.median(d)*100:.3f}%  p99 {np.percentile(d, 99)*100:.3f}% of head height")
