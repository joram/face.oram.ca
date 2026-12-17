# v5 steps8

**Automatic score: 55.4 / 100** (v1 = 50)  ·  **Visual rating: 52 / 100**  ·  **Overall: 53.7**

## Algorithm
As v1 with 8 diffusion steps instead of 5 (the turbo checkpoint is distilled for few steps).

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/steps8.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.902 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.910 | 0.912 | |
| landmark→surface distance, median | 1.37% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 2.70% | 2.77% | |
| floating fragments (>20 faces) | 53 | 104 | |
| components / largest share | 65 / 0.986 | 133 / 0.972 | |
| vertices | 410491 | 441620 | |

Score terms: silhouette -0.9, landmarks +1.5, fragments +4.9.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).

## Visual notes
Marginally cleaner forehead and fewer fragments; otherwise the same face as v1.
