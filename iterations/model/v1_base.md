# v1 base

**Automatic score: 50.0 / 100** (v1 = 50)

## Algorithm
Single Hunyuan3D-2mv run: 3 views (front/left/right), 5 diffusion steps, octree resolution 320, seed 1234, FlashVDM decoding. Exactly what the worker produced for the job; pinned at 50.

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/base.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.904 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.912 | 0.912 | |
| landmark→surface distance, median | 1.56% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 2.77% | 2.77% | |
| floating fragments (>20 faces) | 104 | 104 | |
| components / largest share | 133 / 0.972 | 133 / 0.972 | |
| vertices | 441620 | 441620 | |

Score terms: silhouette +0.0, landmarks +0.0, fragments +0.0.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).


