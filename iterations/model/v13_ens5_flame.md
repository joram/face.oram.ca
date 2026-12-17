# v13 ens5_flame

**Automatic score: 68.8 / 100** (v1 = 50)  ·  **Visual rating: 58 / 100**  ·  **Overall: 63.4**

## Algorithm
v7 ensemble, then FLAME 2023 (fitted to the scan face and to photo landmarks, 100 shape coefficients, ridge-regularised) pulls the eye AND mouth regions onto the FLAME surface (feathered, capped at 5% of head height, then smoothed).

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/ens5_flame.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.921 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.924 | 0.912 | |
| landmark→surface distance, median | 1.23% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 3.19% | 2.77% | |
| floating fragments (>20 faces) | 0 | 104 | |
| components / largest share | 1 / 1.000 | 133 / 0.972 | |
| vertices | 289095 | 441620 | |

Score terms: silhouette +6.1, landmarks +2.7, fragments +10.0.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).

## Visual notes
Eyes gain lids, but the mouth becomes a flat detached patch proud of the beard: visibly broken. Worse overall than the plain ensemble.
