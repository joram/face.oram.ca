"""flame2023.pkl -> flame.npz (plain arrays). Restricted unpickler: numpy/scipy + a chumpy stub only.
usage: flame_convert.py data/flame/FLAME2023/flame2023.pkl data/flame/flame2023.npz"""
import pickle, sys, numpy as np

class Ch:                                   # stand-in for chumpy.Ch: keep whatever array it wraps
    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {})
    def arr(self):
        for k in ("x", "_x", "r"):
            if k in self.__dict__: return np.asarray(self.__dict__[k])
        raise ValueError(f"unknown chumpy layout {list(self.__dict__)}")

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("chumpy"): return Ch
        if mod in ("builtins", "__builtin__") and name in ("set", "frozenset", "list", "dict", "tuple", "object", "int", "float", "complex", "slice"):
            return getattr(__import__("builtins"), name)
        if mod.split(".")[0] in ("numpy", "scipy") or (mod, name) in {("builtins", "object"), ("collections", "OrderedDict")}:
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")

src, dst = sys.argv[1:3]
d = U(open(src, "rb"), encoding="latin1").load()
out = {}
for k, v in d.items():
    if isinstance(v, Ch): v = v.arr()
    if hasattr(v, "toarray"): v = v.toarray()
    try:
        a = np.asarray(v)
        if a.dtype != object: out[k] = a
    except Exception: pass
    print(k, getattr(out.get(k), "shape", type(v).__name__))
np.savez(dst, **out)
