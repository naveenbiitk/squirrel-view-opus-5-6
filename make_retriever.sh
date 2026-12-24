#!/usr/bin/env bash
# Build by default. The render mode must be selected explicitly.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
B="$ROOT/build_retriever"
BLENDER="${BLENDER:-blender}"
mode="${1:-build}"
mkdir -p "$B"

if [[ "$mode" == build ]]; then
  "$BLENDER" -b --factory-startup --python-exit-code 1 \
    -P "$ROOT/src/retriever.py" -- --build-only --output "$B/retriever.blend"
  echo "Scene saved to build_retriever/retriever.blend. No frames rendered."
elif [[ "$mode" == render ]]; then
  if [[ ! -f "$B/retriever.blend" ]]; then
    echo 'First run ./make_retriever.sh build' >&2
    exit 1
  fi
  # Independent frame directories for each saved scene.
  hash="$(python3 - "$B/retriever.blend" <<'PY'
import hashlib
import sys

digest = hashlib.sha256()
with open(sys.argv[1], "rb") as scene:
    for chunk in iter(lambda: scene.read(1048576), b""):
        digest.update(chunk)
print(digest.hexdigest()[:16])
PY
)"
  frames="$B/frames_$hash"
  mkdir -p "$frames"
  args=()
  if [[ -n "${RENDER_DEVICE:-}" ]]; then
    args+=(-- --cycles-device "$RENDER_DEVICE")
  fi
  "$BLENDER" -b "$B/retriever.blend" -o "$frames/f####" -s 0 -e 899 -a "${args[@]}"
  ffmpeg -y -framerate 30 -start_number 0 -i "$frames/f%04d.png" \
    -frames:v 900 -an -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' \
    -colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 \
    -c:v libx264 -preset slow -crf 15 -movflags +faststart "$ROOT/retriever_view.mp4"
else
  echo 'Usage: ./make_retriever.sh [build|render]' >&2
  exit 2
fi
