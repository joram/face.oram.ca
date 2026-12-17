# v14 ens5_flame_eyes

**Automatic score: 68.4 / 100** (v1 = 50)  ·  **Visual rating: 70 / 100**  ·  **Overall: 69.2**

## Algorithm
v7 ensemble, then the same FLAME fit pulls ONLY the eye regions (radius 3% of head height, strength 0.6, feathered, capped, smoothed) onto the FLAME surface; brows, nose bridge, mouth, hair and shoulders are untouched.

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/ens5_flame_eyes.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.921 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.924 | 0.912 | |
| landmark→surface distance, median | 1.28% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 3.06% | 2.77% | |
| floating fragments (>20 faces) | 0 | 104 | |
| components / largest share | 1 / 1.000 | 133 / 0.972 | |
| vertices | 289095 | 441620 | |

Score terms: silhouette +6.1, landmarks +2.3, fragments +10.0.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).

## Visual notes
Best so far: eyelids and brow definition appear, no mouth artifact, no tearing, rest identical to v7. Still generic (the FLAME shape is a smoothed average), but reads as a person with open-ish eyes.
