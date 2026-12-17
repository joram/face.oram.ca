"""All-source photo observations (experiment F02): every photo of every scan of a person, keyed by (source job, photo name),
with its own image size, head mask, landmarks and quality, so nothing is mixed up between sessions or cameras."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from texture import DEFAULT_YAW, View

# landmarks on rigid, always-visible skin: nose, eye corners, cheekbones, brow/forehead, chin (not lips, lids or face sides)
STABLE = [1, 2, 4, 5, 6, 168, 197, 195, 33, 133, 263, 362, 50, 280, 205, 425, 10, 151, 9, 8, 152]


@dataclass
class Observation:
    source: str                 # job id the photo belongs to
    name: str                   # photo slot
    view: View                  # image, head mask, yaw hint
    lm: np.ndarray | None       # (468, 2) landmark pixels, None if no face was found
    sharp: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def key(self):
        return f"{self.source}/{self.name}"


def sharpness(rgb, mask):
    import cv2
    g = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F)[mask].var()) if mask.any() else 0.0


def load(sources, lm_files, meta=None):
    """sources: {source id: photo dir}; lm_files: {source id: npz from scripts/extract_landmarks.py}.
    Photos without a face are kept (silhouette use) but flagged.  returns [Observation]"""
    from PIL import Image
    from rembg import remove, new_session
    sess = new_session()
    out = []
    for sid, d in sources.items():
        lm = np.load(lm_files[sid]) if lm_files.get(sid) else None
        names = list(DEFAULT_YAW.items()) + [(f.stem, 0.0) for f in sorted(Path(d).glob("px[0-9][0-9].png"))]    # + precision frames (yaw: unknown, from PnP)
        for name, yaw in names:
            f = Path(d) / f"{name}.png"
            if not f.exists():
                continue
            im = Image.open(f).convert("RGB")
            cache = f.with_suffix(".mask.npy")                    # rembg on CPU takes ~25 s a photo
            if cache.exists():
                mask = np.load(cache)
            else:
                mask = np.asarray(remove(im, session=sess, only_mask=True)) > 127
                try: np.save(cache, mask)
                except OSError: pass
            rgb = np.asarray(im, np.float32) / 255
            pts = None
            if lm is not None and f"{name}_lm" in lm.files:
                W, H = lm[f"{name}_size"]; pts = lm[f"{name}_lm"][:, :2] * [W, H]
            o = Observation(sid, name, View(name, rgb, mask, yaw), pts, sharpness(rgb, mask))
            if pts is None:
                o.notes.append("no face found")
            out.append(o)
    return out
