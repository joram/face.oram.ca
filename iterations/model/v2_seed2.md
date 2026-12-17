# v2 seed2

**Automatic score: 49.9 / 100** (v1 = 50)

## Algorithm
Same settings as v1 with seed 2: measures seed-to-seed noise.

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/seed2.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.896 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.902 | 0.912 | |
| landmark→surface distance, median | 1.21% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 2.95% | 2.77% | |
| floating fragments (>20 faces) | 98 | 104 | |
| components / largest share | 128 / 0.969 | 133 / 0.972 | |
| vertices | 484873 | 441620 | |

Score terms: silhouette -3.6, landmarks +2.9, fragments +0.6.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).


