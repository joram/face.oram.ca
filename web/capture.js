// Face tracking for guided capture (MediaPipe FaceLandmarker, self-hosted under ./vendor/mediapipe).
// detect() -> null | {yaw, pitch, roll, blink, jaw, bbox:{x,y,w,h} (0-1), sharp, luma}
//   yaw   > 0: the person turned to THEIR left;  < 0: to their right   (degrees)
//   pitch > 0: head tilted up;                   < 0: down              (degrees)
import {FilesetResolver, FaceLandmarker} from "./vendor/mediapipe/vision_bundle.mjs";

export async function createTracker(video) {
  const fileset = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
  const make = delegate => FaceLandmarker.createFromOptions(fileset, {
    baseOptions: {modelAssetPath: "./vendor/mediapipe/face_landmarker.task", delegate},
    runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  let lm;
  try { lm = await make("GPU"); } catch { lm = await make("CPU"); }
  const crop = document.createElement("canvas"); crop.width = crop.height = 160;
  const cx = crop.getContext("2d", {willReadFrequently: true});
  let lastT = -1;

  function faceStats(b) {                       // sharpness (variance of the Laplacian) and brightness of the face crop
    const vw = video.videoWidth, vh = video.videoHeight;
    const side = Math.max(b.w * vw, b.h * vh) * 1.1;
    const sx = Math.max(0, (b.x + b.w / 2) * vw - side / 2), sy = Math.max(0, (b.y + b.h / 2) * vh - side / 2);
    cx.drawImage(video, sx, sy, Math.min(side, vw - sx), Math.min(side, vh - sy), 0, 0, 160, 160);
    const d = cx.getImageData(0, 0, 160, 160).data, g = new Float32Array(160 * 160);
    let sum = 0;
    for (let i = 0; i < g.length; i++) { g[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]; sum += g[i]; }
    let s1 = 0, s2 = 0, n = 0;
    for (let y = 1; y < 159; y++) for (let x = 1; x < 159; x++) {
      const i = y * 160 + x, l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - 160] - g[i + 160];
      s1 += l; s2 += l * l; n++;
    }
    return {sharp: s2 / n - (s1 / n) ** 2, luma: sum / g.length};
  }

  return {
    detect() {
      if (video.readyState < 2 || !video.videoWidth) return null;
      const t = performance.now();
      if (t <= lastT) return null;
      lastT = t;
      const r = lm.detectForVideo(video, t);
      if (!r.faceLandmarks.length || !r.facialTransformationMatrixes.length) return null;
      const m = r.facialTransformationMatrixes[0].data;            // column-major 4x4; column 2 = face "forward"
      const deg = 180 / Math.PI;
      const yaw = Math.atan2(m[8], m[10]) * deg;
      const pitch = Math.asin(Math.max(-1, Math.min(1, m[9]))) * deg;
      const roll = Math.atan2(m[4], m[5]) * deg;
      const lmk = r.faceLandmarks[0];
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
      for (const p of lmk) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
      const bbox = {x: x0, y: y0, w: x1 - x0, h: y1 - y0};
      const bs = Object.fromEntries(r.faceBlendshapes[0].categories.map(c => [c.categoryName, c.score]));
      return {yaw, pitch, roll, bbox, blink: (bs.eyeBlinkLeft + bs.eyeBlinkRight) / 2, jaw: bs.jawOpen, ...faceStats(bbox)};
    },
  };
}
