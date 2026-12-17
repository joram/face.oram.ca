# v9 ens5_alt

**Automatic score: 72.8 / 100** (v1 = 50)

## Algorithm
Same as v7 with different seeds (11..15): the ensemble's own noise floor.

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/ens5_alt.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.923 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.928 | 0.912 | |
| landmark→surface distance, median | 0.94% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 2.40% | 2.77% | |
| floating fragments (>20 faces) | 0 | 104 | |
| components / largest share | 1 / 1.000 | 133 / 0.972 | |
| vertices | 327702 | 441620 | |

Score terms: silhouette +7.0, landmarks +5.9, fragments +10.0.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).


