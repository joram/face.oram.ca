# v4 flow_multiband

**Score: 75.2 / 100** (v1 baseline = 50)  ·  parent: v1 baseline

## Algorithm
Dense-flow registration then multiband: each photo is warped (Farneback optical flow at half resolution, smoothed, limited to 10 px) onto the consensus render of the OTHER views, inside the face region, so features such as eyes, brows and nose land on the same surface point in every view; then the multiband (v8) blend is applied to the warped colours.

Parameters: `{"flow_px_max": 10, "inner": "multiband_sh20"}`

## Pipeline (shared by every version)
1. Mesh = job `ede733bc` Hunyuan3D-2mv output (single run, resolution 320, 3 input views). Geometry is identical across texture versions, so the STLs match; the colour lives in the `.glb`.
2. Fit an orthographic camera per photo (yaw, scale, shift) to the rembg silhouette, seeded from the capture-time MediaPipe yaw; refine by colour agreement with the neighbouring view.
3. Project the 7 photos (1920x1080) onto the vertices with z-buffer visibility and a mask-edge falloff; match each view's tone to the centre view.
4. Blend per the algorithm above; below the chin fade to the shirt colour (median of the centre photo's torso).

## How it was rated
Leave-one-view-out: colours are built from six views, the mesh is rendered from the seventh view's fitted camera and compared to that real photo
(held-out views: yaw_p20, yaw_p40, yaw_n20, yaw_n40, center). Two numbers, averaged over views:
- error = mean |blur(render) - blur(photo)| on the face region after a per-channel gain (lower is better): **0.1181**
- detail correlation = correlation between the high-frequency band (image minus its 2 px blur) of the render and of the photo (higher is better; seams and noise do not count): **0.018**

score = 50 + 25 * log2(err_baseline / err) + 1500 * (corr - corr_baseline) (the correlation term limited to +-40), clipped to 0..100.

## Notes

