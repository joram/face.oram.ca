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

---

# Experiment 3 — sparse skin-feature triangulation (plan F05)

Code: `worker/multiview.py`, `scripts/experiment_triangulate.py`. Same 24 photos / 4 scans / landmark-driven cameras as experiment 2
(all landmarks used for the poses this time). Face-ROI RootSIFT (CLAHE, 1.6x upsampled, contrast 0.004), mutual + ratio 0.88, MAGSAC
fundamental-matrix verification that does not use our cameras, triangulation under our cameras, reject negative depth / reprojection
> 2.5 px / ray angle < 4 deg. Pairs: relative yaw 6-40 deg (131 pairs: 25 same-session, 106 cross-session).

| | default settings | tuned (more features) |
|---|---|---|
| features per photo | 593 | 1291 |
| triangulated points (all pairs) | 114 | 219 |
| median per pair: same session / cross session | 2 / 0 | 1 / 0 |
| triangulated points vs model, median abs distance (% head height) | 2.3 | 2.4 |
| within 1 % of the model | 28 % | 19 % |

Result: **fails the plan's acceptance for F05.** A webcam face has too little matchable skin texture: most mutual matches are wrong
(RANSAC keeps ~14 of ~70), only ~200 points survive across 131 pairs, and their scatter (std ~1.7 % of head height) is larger than
the detail we want to add, so they cannot correct the prior. Cross-session pairs are worse (different lighting/expression, 3.6 % vs
2.1 %). The cameras themselves are fine (median reprojection of the verified matches ~1 px). Per the plan, we keep the prior and
do not manufacture detail from these.

Not tried yet (candidates, in order): (a) warp one photo into another through the current mesh and the cameras, then measure the
residual with dense optical flow (a photometric displacement of the prior, no feature matching); (b) a learned dense matcher
(RoMa / LoFTR; GPU, fits the worker image); (c) the plan's section 6 capture changes (25-50 sharp frames, +-20 deg pitch, 5 deg
spacing), which raise overlap; small baselines help matching a lot.

---

# Experiments 4 and 5 — dense measurement (same 24 photos, landmark-driven cameras)

**4. Warp through the prior + dense flow** (`scripts/experiment_warpflow.py`). Render the placed mesh's depth in the centre photo, warp
a second photo into it, measure the residual with DIS optical flow, convert to a depth correction, and use it to predict a THIRD photo
(never used in the estimate) from the centre photo. Local-contrast-normalised L1 over the face, same session. 10 triples (8 distinct;
two capture slots hold identical frames):

| prediction error of the held-out view | prior depth | fine correction | coarse (sigma 25) | one global offset | random same-size noise |
|---|---|---|---|---|---|
| mean | 0.940 | **0.856** | 0.873 | 0.902 | 0.948 |

Fine beats prior in 10/10, fine beats coarse and the global offset in 10/10, noise beats prior in 2/10. Most of the gain is low/mid-frequency
shape (coarse recovers ~80 % of it), fine detail adds the rest. The corrections are 2-3 % of head height where flow was reliable (25-75 % of
face pixels). Modest but real.

**5. Learned dense matcher** (LoFTR, kornia `outdoor`, `loftr_match` in `worker/multiview.py`, `MATCHER=loftr` in
`scripts/experiment_triangulate.py`). Same pairs/cameras/verification as experiment 3:

| | SIFT | LoFTR |
|---|---|---|
| triangulated points (126-131 pairs) | 219 | **9,469** |
| per pair, same session / cross session | 1 / 0 | 124 / 27 |
| median distance to model, % head height | 2.4 | 1.6 |
| split-half repeatability, disjoint photo pairs | n/a | corr 0.92, 85 % of variance |
| strict split: laptop-camera pairs -> phone-camera pairs | n/a | **corr 0.88, 72 %** |

The offset of the matched surface from the model is repeatable across cameras, sessions and photos, i.e. it is a real, coherent disagreement
(mean abs ~1.6 % of head height, signed median +0.5..0.7 %), not match noise. Caveat: cameras are anchored to the canonical landmark face,
so a shared bias from that anchor would also repeat; without a physical reference this cannot be separated from true shape error.

**6. Precision capture mode** (web/scan.html `precisionSweep`, API names `px00..px47`): optional 40 s sweep, sharpest frame per 5x5 deg
pose cell, up to 48 well-spread frames with pose/quality/size meta; worker ignores them for now; `observations.load` reads them.
Tested end to end with a fake camera (5 frames, limited motion in the clip).

Conclusion so far: warp+flow and LoFTR both give usable multi-view signal where SIFT did not; the next step is a confidence-weighted
displacement of the face region from LoFTR points (+ flow), judged on held-out photos, then precision frames to raise overlap.

---

# Experiment 6 — Depth Anything 3 Base (claude_multiview_model_suggestion.md)

Code: `scripts/multiview_proto.py` (stage 1, separate env with `depth_anything_3`, `DA3-BASE`), `scripts/multiview_eval.py` (stage 2),
`scripts/dump_cameras.py`. Input: the same 24 photos, background removed (grey), square face crops at 504 px. DA3 run per session and on all
24 at once; once unconditioned, once conditioned on our landmark-driven cameras (intrinsics adjusted for crop/resize).
Cost: 0.4-0.8 s per session, 1.7 s for 24 images; peak VRAM 1.9-2.4 GiB per session, **3.7 GiB for 24 images** (needs the worker's
Hunyuan unloaded on the 8 GB GPU; it does not fit beside it).
The cloud (confident foreground depth) is similarity-aligned to the model by a scale grid + rigid trimmed ICP with a *symmetric* residual.
(A first version used free-scale ICP, which shrank the cloud onto the mesh and reported a bogus 0.14 %; caught by a cloud-extent check and
replaced.)

| | cloud-to-model, median % head height | relative camera rotation vs our PnP cameras | repeatability laptop->phone / phone->laptop (corr, variance) |
|---|---|---|---|
| DA3 unconditioned, per session | 1.3 - 3.4 | 9 - 13 deg | 0.28 / 0.62 (-60 % / 30 %) |
| DA3 unconditioned, 24 photos at once | 2.1 | 9.8 deg | |
| DA3 conditioned on our cameras, per session | 1.9 - 3.2 | (given) | 0.67 / 0.72 (32 % / 46 %) |
| DA3 conditioned, 24 photos | 1.9 | | |
| LoFTR + our cameras (experiment 5) | **1.6** | | **0.88 (72 %)** |

Reading: unconditioned DA3 mis-estimates the head's relative rotations by ~10 deg on masked face crops (a lone rotating object with no
static background is the hard case), and its depth is 1.3-3.4 % from the model with weak cross-camera repeatability. Giving it our
cameras helps repeatability but the depth is still noisier than LoFTR triangulation. **Not competitive for facial geometry on this data;
no refinement stage was built on it.** (Metric scale is not established either way.) MapAnything / VGGT / Pi3X / DA3-Giant not run; they
share the same weakness (rotating object, low-texture skin), so a better use of effort is the LoFTR+flow refinement plus precision frames.

Not attempted: 2DGS / SuGaR / GOF / feed-forward splatting (second suggestion). They need a CUDA rasterizer build and a per-scene optimiser
on the 8 GB GPU with the worker unloaded, and would need many more well-spread views than 7 photos/session to constrain geometry; the
precision-capture mode is the prerequisite. Recommended order: precision-capture data -> LoFTR/flow displacement of the prior -> then 2DGS
initialised from it, if photorealistic rendering or a finer surface is still wanted.

---

# Experiment 7 — dense precision frames + displacement of the prior (scan fde5ef07, laptop webcam)

Data: one scan with the guided 7 photos + 48 precision frames (44 with a detectable face; yaw -31..+56, pitch -19..+29). 49 cameras by PnP
(focal 0.57 x long side), model placed by one shared similarity (head IoU 0.87). Code: `scripts/experiment_precision.py`,
`worker/refine_surface.py` (robust, support-tapered normal displacement of the face region), `scripts/exp_common.py`.
Test: every 5th precision frame (9 photos) is held out of matching/triangulation/displacement; its two-three nearest training photos are
warped into it through the model's depth, local-contrast L1 over the face box (26 predictions). Control: the same displacement values
shuffled among the supported vertices.

* LoFTR on 472 pose-near pairs (3-30 deg): raw 149 matches, 110 verified, 68 kept per pair; **64,619 triangulated points** (earlier 7-photo/4-scan data: 9,469).
* Displacement is tiny: median 0.15-0.31 %, p90 0.36-0.75 % of head height (about 0.4-0.8 mm and 0.9-1.9 mm for a 25 cm head) on 13-27 k vertices.

| displacement settings | prior error | displaced | shuffled control | displaced beats prior / control beats prior |
|---|---|---|---|---|
| radius 2 %, support 40, MAD gate 0.8 % | 0.5986 | **0.5885** | 0.6045 | 77 % / 19 % |
| radius 1.2 %, support 20, MAD 1.2 % | 0.6081 | 0.6017 | 0.6081 | 88 % / 50 % |
| radius 2 %, support 15, MAD 1.2 %, min 6 pts, smooth 3 | 0.5980 | 0.5916 | 0.6037 | 65 % / 27 % |
| radius 3 %, support 60, MAD 0.6 %, clip 2 % | 0.5945 | 0.5940 | 0.5978 | 50 % / 46 % |

(The prior's own error differs a little between rows because the model placement and PnP RANSAC are re-fit each run.)

Reading: with dense, well-spread frames the multi-view points are plentiful and the displacement predicts held-out photos better than the
prior in most settings (+ the shuffled control does not), so the signal is real, but the gain is about 1 % of the photometric error and the
moves are sub-millimetre to ~2 mm: **not a visible geometry improvement yet.** Weak spots: the cameras (landmark PnP, ~1 px) limit how fine
a displacement can be trusted; the photometric score is a coarse proxy; one subject, one session, no physical reference. Next levers, in
order: bundle-adjust the cameras on the LoFTR matches (tightens everything downstream), multi-view tracks instead of pairs, then repeat the
displacement and look at the result at close range; capture is no longer the bottleneck (the precision mode delivers).

---

# Experiment 8 — bundle adjustment of the cameras on the LoFTR matches (same scan fde5ef07)

Code: `cameras.refine_cameras` (worker/cameras.py), `scripts/experiment_ba.py`. Unknowns: pose of every camera + one shared focal length.
Cost: Sampson (epipolar) distance of 24.7 k verified LoFTR matches (<= 60 per pair, 465 pairs) with a soft-L1 loss, plus the face landmarks
reprojected from the model's landmark positions (weight 0.25, keeps the frame and scale of the model). No 3D points; sparse finite-difference
Jacobian, 40 evaluations. Held-out photos (every 5th precision frame) take no part in matching for triangulation/displacement; for the
camera adjustment they are matched against training photos (pose only, like a test-time pose fit) so all cameras share one frame.

* Sampson error (median / mean): 1.94 / 3.67 px -> **1.03 / 2.06 px**; focal 1103 -> 1091 px; cameras moved a median 2.7 deg (max 12.6 deg).
* Triangulated points: 64.5 k -> 77 k kept; scatter around the model: median 0.95 % -> 0.73 %, MAD 0.82 % -> 0.64 % of head height.
* Landmark anchor residual 1.8 -> 2.15 px (small price for the epipolar fit).

Held-out photo prediction (9 held-out photos, 25 predictions; mean local-contrast L1, lower is better):

| cameras | prior model | displaced from points | shuffled control | displaced beats prior (control) |
|---|---|---|---|---|
| landmark PnP | 0.6109 | 0.5987 | 0.6104 | 80 % (48 %) |
| **bundle-adjusted** | **0.5126** | **0.4909** | 0.5099 | **92 % (68 %)** |

Cameras alone (prior model, same photos): BA beats PnP in 84 % of predictions, mean error 0.6109 -> 0.5126 (-16 %). The displacement on
top of the better cameras adds another -4.2 % (-2 % for PnP cameras). An earlier version that left the held-out cameras on their PnP poses
showed no gain at all (0.6097 -> 0.6100): the training cameras had moved but the held-out ones had not, so they no longer shared a frame.

Reading: most of the available gain is in the cameras; surface displacement adds a smaller but consistent improvement on top, and now beats
the prior in 92 % of predictions. Still sub-millimetre to ~2 mm moves, one subject, proxy metric. Next: multi-photo tracks (one 3D point
per surface feature instead of per pair), displacement with the refined cameras iterated once, close-range inspection of the mesh.

---

# Experiment 9 — multi-photo tracks, second pass, close-range look (scan fde5ef07)

Code: `multiview.build_tracks / triangulate_track`, `scripts/experiment_tracks.py`. Close-up: `experiments/09_closeup.png`
(prior | displaced | displacement x6 | displacement map; the horizontal banding and grid texture in the shaded panels are depth-bucket
artefacts of my quick renderer, not of the mesh).

* Tracks: LoFTR points of different pairs rarely coincide (its keypoints are not repeatable), so linking within 2 px gave only 4.7 k
  tracks with >= 3 photos (median 3, max 17); 3.3 k triangulated (reprojection rms 1.3 px). The pair cloud has 77 k points.
* Held-out prediction error (same protocol, new placement so absolute values differ from experiment 8; prior 0.4669):

| displacement from | mean error | vs prior | beats prior | median / p90 move (% head height) |
|---|---|---|---|---|
| pair points (exp 8 method) | 0.4557 | -2.4 % | 81 % | 0.28 / 0.76 |
| track points | 0.4618 | -1.1 % | 93 % | 0.16 / 0.41 |
| track points, 2nd pass | 0.4601 | -1.5 % | 96 % | 0.07 / 0.21 |
| 2nd pass, finer radius | 0.4610 | -1.3 % | 96 % | 0.05 / 0.14 |
| control: shuffled | 0.4692 | +0.5 % | 33 % | |

Reading: tracks are cleaner (more consistent wins) but too few to carry the correction, so the mean gain is *smaller* than with pair
points; a second pass barely moves anything (the first already absorbed what the points support). **Neither tracks nor a second pass is
worth keeping.** Close-up: the displacement is a smooth, low-frequency reshaping of about +-0.5 % (about +-1.3 mm): brow ridges and
cheeks out, eye sockets and the area beside the nose in, which is anatomically sensible; no pore/wrinkle-scale detail appears, and
amplified x6 the field shows lumpy fold-over only at the edge of the supported area (so keep x1 and the taper).

Net result of the camera/geometry line of work on this scan: bundle-adjusted cameras -16 % held-out error (the big win); pair-point
displacement -2 to -4 % more; everything beyond that is noise-level with a webcam-quality input. The cameras are the reusable asset:
they would also fix the texture stage's orthographic, yaw-only alignment (plan F09), which is the more visible improvement.

---

# Experiment 10 — photo-refined texturing, built (worker/precision.py), scan fde5ef07

Pipeline (opt-in, only for scans with precision frames): landmarks -> PnP camera per photo -> LoFTR matches + bundle adjustment ->
one model placement by head-silhouette overlap -> texture from 14 sharp, well-spread frames through the perspective cameras
(`texture.project_view`; the old silhouette fit and colour-agreement refine are skipped).  The geometry is unchanged.
Evaluation: 10 precision frames are used for camera solving but never as texture; each result is splatted into those cameras and compared
with the photo on the face (colour L1 after exposure matching; high-pass correlation = whether skin detail lands in the right place).

| texture | colour L1 | detail correlation |
|---|---|---|
| production (7 photos, orthographic silhouette fits) | 0.1135 | 0.009 |
| calibrated cameras, same standard photos | 0.0862 (-24 %) | 0.190 |
| calibrated cameras + 14 best precision frames | 0.0747 (-34 %) | 0.259 |

Detail correlation of ~0 for the old path means its fine texture is effectively not registered to the face at all; with calibrated
cameras it is.  Takes ~4 min on the GPU box (matching dominates).  Job flag `photo_refine` (set by scan.html when precision frames
were uploaded); any failure falls back to the standard texture.  Test: `scripts/test_precision_texture.py`.
