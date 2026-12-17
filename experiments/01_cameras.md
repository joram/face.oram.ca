# Experiment 1 — perspective cameras over all sessions (2026-12-17)

Plan: `face_scanner_improvement_plan.md`, stage B (F02 all-source observations + F03 perspective cameras).
Code: `worker/observations.py`, `worker/cameras.py`, `scripts/experiment_cameras.py` (offline; not wired into the worker).

Setup: one mesh (5-run ensemble of a phone scan) and 28 photos from 4 scans of the same person (2 laptop webcam 1920x1080,
2 phone 1440x2560), every photo keyed by (scan, slot). Cameras fitted to head silhouettes only; per-source focal length picked
from a grid by silhouette fit. Independent test: leave-one-out landmark reprojection (triangulate a landmark from all other
photos, project into the held-out one; % of face height, median over 21 stable landmarks).

| | ortho yaw-only (current) | perspective 6-DoF |
|---|---|---|
| head-silhouette IoU, laptop scans | 0.921 / 0.917 | 0.935 / 0.934 |
| head-silhouette IoU, phone scans | 0.946 / 0.903 | 0.923 / 0.906 |
| LOO landmark error, all photos (median) | 7.2 % | 8.8 % |

Result: **no accepted improvement.** The extra degrees of freedom raise silhouette IoU slightly on the laptop scans, but the
independent landmark test is not better (and both are far from the sub-1 % needed for detail work). A head silhouette barely
constrains yaw / pitch / focal length (an almost round object), so silhouette-only poses are not trustworthy enough to
triangulate with. Per-photo errors swing from 2 % to 39 %, i.e. individual poses are wrong.

Next (plan F03/F04): put the landmarks into the pose fit — solvePnPRansac of the MediaPipe landmarks against a stable 3D
landmark set (FLAME embedding), then joint bundle adjustment of poses + shared focal length per camera, with the silhouette as a
secondary term. Re-run this script unchanged for the comparison. Cost note: rembg masks on CPU are ~15 s/photo (cached as
`<photo>.mask.npy`); fits take ~10 min for 28 photos on 8 processes.
