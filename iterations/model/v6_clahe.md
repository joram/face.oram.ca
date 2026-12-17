# v6 clahe

**Automatic score: 44.7 / 100** (v1 = 50)

## Algorithm
As v1, but each cut-out photo gets CLAHE contrast equalisation on its lightness channel before it goes to the model.

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/clahe.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.894 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.902 | 0.912 | |
| landmark→surface distance, median | 1.81% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 3.22% | 2.77% | |
| floating fragments (>20 faces) | 99 | 104 | |
| components / largest share | 143 / 0.974 | 133 / 0.972 | |
| vertices | 447737 | 441620 | |

Score terms: silhouette -4.0, landmarks -1.7, fragments +0.5.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).


