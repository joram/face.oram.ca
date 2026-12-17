"""write our landmark-driven cameras (and the placed model) to an npz so other environments can use them.
usage: dump_cameras.py MESH.glb exp3.json OUT.npz id=PHOTO_DIR:LANDMARKS.npz ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from exp_common import setup
srcs, obs, cams, best_f, placed = setup(*sys.argv[1:3], sys.argv[4:])
keys = [obs[i].key for i in sorted(cams)]
np.savez(sys.argv[3], keys=keys, f=[cams[i].f for i in sorted(cams)], cx=[cams[i].cx for i in sorted(cams)], cy=[cams[i].cy for i in sorted(cams)],
         R=np.array([cams[i].R for i in sorted(cams)]), t=np.array([cams[i].t for i in sorted(cams)]))
print(len(keys), "cameras")
