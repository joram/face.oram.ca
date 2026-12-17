# v3 seed3

**Automatic score: 55.9 / 100** (v1 = 50)  ·  **Visual rating: 55 / 100**  ·  **Overall: 55.5**

## Algorithm
Same settings as v1 with seed 3 (second noise-floor sample).

Source mesh: `/tmp/claude-1000/s/820546103994/scratchpad/geo/seed3.glb` — Hunyuan3D-2mv shape model (turbo, fp16, FlashVDM) fed rembg-cut `front`/`left`/`right` views from capture photos `center`, `turn_right`, `turn_left` (1920x1080).

## Measurements (all relative to v1)
| metric | this | v1 | note |
|---|---|---|---|
| held-out silhouette IoU (4 photos the model never saw) | 0.901 | 0.904 | head silhouette vs rembg mask after fitting yaw/scale/shift per photo; higher is better |
| all-7 silhouette IoU | 0.907 | 0.912 | |
| landmark→surface distance, median | 0.98% | 1.56% of head height | MediaPipe landmarks triangulated with the fitted cameras; lower is better |
| landmark→surface distance, p90 | 2.10% | 2.77% | |
| floating fragments (>20 faces) | 80 | 104 | |
| components / largest share | 116 / 0.976 | 133 / 0.972 | |
| vertices | 479596 | 441620 | |

Score terms: silhouette -1.7, landmarks +5.4, fragments +2.3.
score = 50 + 400*(0.6*dIoU_held + 0.4*dIoU_all) + 8*log2(landmark_d_v1/landmark_d) + 10*(1 - fragments/fragments_v1).

## Visual notes
Smoother face and fewer hair fragments than v1, but eyes still closed and the identity drifts; this is mostly the luck of the seed (v2 and v3 differ from v1 by as much as any real change).
