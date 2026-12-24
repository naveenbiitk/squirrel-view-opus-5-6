#!/usr/bin/env bash
# Separate entry point; default constructs/validates the scene without rendering.
# Set BLENDER to your Blender binary; RENDER_DEVICE=OPTIX/CUDA/METAL optional.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
B="$ROOT/build_retriever"
BLENDER="${BLENDER:-blender}"
mode="${1:-build}"
mkdir -p "$B"

if [[ "$mode" == build ]]; then
  "$BLENDER" -b --factory-startup --python-exit-code 1     -P "$ROOT/src/retriever.py" -- --build-only --output "$B/retriever.blend"
  echo "Scene saved to build_retriever/retriever.blend. No frames rendered."
elif [[ "$mode" == render ]]; then
  if [[ ! -f "$B/retriever.blend" ]]; then
    echo 'First run ./make_retriever.sh build' >&2; exit 1
  fi
  # A new scene gets a new frame directory, preventing old-frame contamination.
  hash="$(python3 -c 'import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda:f.read(1048576),b"")]; print(h.hexdigest()[:16])' "$B/retriever.blend")"
  frames="$B/frames_$hash"
  mkdir -p "$frames"
  args=()
  if [[ -n "${RENDER_DEVICE:-}" ]]; then
    args+=(-- --cycles-device "$RENDER_DEVICE")
  fi
  "$BLENDER" -b "$B/retriever.blend" -o "$frames/f####" -F PNG -s 0 -e 899 -a "${args[@]}"
  ffmpeg -y -framerate 30 -start_number 0 -i "$frames/f%04d.png"     -frames:v 900 -an -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p     -movflags +faststart "$ROOT/retriever_view.mp4"
else
  echo 'Usage: ./make_retriever.sh [build|render]' >&2; exit 2
fi
