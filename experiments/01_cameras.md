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

---

# Experiment 2 — landmark-driven poses (same data, same test)

Code: `worker/cameras.py` (`solve_pnp`, `PnPCamera`, `canonical_in_model_frame`), `scripts/experiment_cameras2.py`,
`experiments/canonical_face_model.obj` (MediaPipe canonical face, Apache-2.0).
Method: place MediaPipe's canonical 3D face on the model by ICP; per photo `solvePnPRansac` + LM refinement on the 447 landmarks that are
**not** in the test set (second pass drops self-occluded points); focal length per source from a grid (best 0.76–1.0 x the long image
side, mean PnP residual 0.8–0.9 % of face height). The 21 stable landmarks are held out and tested exactly as in experiment 1.

| held-out landmark error, % of face height (median) | ortho, silhouette-fit (current) | PnP, triangulated from the other photos | PnP, canonical point (no triangulation) |
|---|---|---|---|
| all 24 photos, 4 scans | 7.2 | **0.65–0.75** (RANSAC run-to-run +-0.1) | 1.05–1.15 |
| laptop scans / phone scans | 6.6, 7.1 / 7.2, 12.5 | 0.6 / 0.65–0.7 | |

All 24 photos solved. The canonical -> model placement leaves 0.64 head-silhouette IoU, but ONE shared rigid placement of the model
among the fixed cameras (7 parameters for all photos together, no per-photo fitting) reaches **0.84 mean IoU** (0.80–0.90 per scan),
against 0.90–0.95 for the old per-photo silhouette fit that has 4 free parameters per photo.

Reading: the cameras are now consistent across sessions and cameras (the cross-session triangulation works), which is the
precondition for the plan's multi-view stages. Caveats: (1) MediaPipe landmarks come from one regressor, so errors are correlated
across views and this test overstates absolute accuracy; it shows consistency, not millimetres. (2) The remaining 0.84 vs 0.92 IoU gap
is mesh-vs-photo disagreement; that is the signal a surface refinement (plan F05/F06) would use. (3) The nominal capture yaw hints
are poor (e.g. "50 deg" photos measure 28-47 deg), so yaw should come from PnP, not from the capture metadata.
Next: sparse triangulation of skin features (SIFT) with these cameras, then normal-displacement of the face region (F05/F06).
