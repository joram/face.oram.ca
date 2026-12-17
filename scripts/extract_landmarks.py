"""MediaPipe FaceLandmarker on photos -> npz of 3D landmarks (needs the `mediapipe` package).
usage: extract_landmarks.py PHOTO_DIR OUT.npz   (photos: center, turn_left, turn_right, yaw_*)"""
import sys
from pathlib import Path
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = Path(__file__).resolve().parent.parent / "web" / "vendor" / "mediapipe" / "face_landmarker.task"
src, out = Path(sys.argv[1]), sys.argv[2]
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.IMAGE, num_faces=1,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True))
res = {}
for n in ["center", "turn_left", "turn_right", "yaw_p20", "yaw_p40", "yaw_n20", "yaw_n40"]:
    f = src / f"{n}.png"
    if not f.exists():
        continue
    img = mp.Image.create_from_file(str(f))
    r = lm.detect(img)
    if not r.face_landmarks:
        print(n, "no face"); continue
    pts = np.array([[p.x, p.y, p.z] for p in r.face_landmarks[0]], np.float32)
    res[f"{n}_lm"] = pts; res[f"{n}_size"] = np.array([img.width, img.height])
    res[f"{n}_mat"] = np.array(r.facial_transformation_matrixes[0], np.float32)
    print(n, pts.shape, "ok")
np.savez(out, **res)
