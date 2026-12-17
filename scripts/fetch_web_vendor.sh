#!/bin/sh
# Fetch the pinned MediaPipe face tracker assets into web/vendor/mediapipe (not committed: ~19 MB).
set -e
V=1.4.0
D="${1:-$(dirname "$0")/../web/vendor/mediapipe}"
mkdir -p "$D/wasm"
B=https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@$V
fetch() { [ -s "$2" ] || { echo "fetch $2"; wget -q -O "$2" "$1" || curl -fsSL -o "$2" "$1"; }; }
fetch $B/vision_bundle.mjs                    "$D/vision_bundle.mjs"
fetch $B/wasm/vision_wasm_internal.js         "$D/wasm/vision_wasm_internal.js"
fetch $B/wasm/vision_wasm_internal.wasm       "$D/wasm/vision_wasm_internal.wasm"
fetch https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task "$D/face_landmarker.task"
