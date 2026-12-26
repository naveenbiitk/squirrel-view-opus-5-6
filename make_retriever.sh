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
elif [[ "$mode" == render || "$mode" == check ]]; then
  if [[ ! -f "$B/retriever.blend" ]]; then
    echo 'First run ./make_retriever.sh build' >&2
    exit 1
  fi
  if [[ "$mode" == check ]]; then
    RETRIEVER_FRAMES="" "$BLENDER" -b "$B/retriever.blend" --python-exit-code 1 \
      -P "$ROOT/src/retriever_render.py"
    exit 0
  fi
  command -v ffmpeg >/dev/null || { echo 'Install ffmpeg before rendering.' >&2; exit 1; }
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
  RETRIEVER_FRAMES="$frames" "$BLENDER" -b "$B/retriever.blend" --python-exit-code 1 \
    -P "$ROOT/src/retriever_render.py" -a
  read -r layout quality < "$frames/profile.txt"
  suffix=""
  if [[ "$layout" == vertical ]]; then suffix="_vertical"; fi
  preset=fast
  case "$quality" in
    preview) suffix="${suffix}_preview"; preset=veryfast ;;
    cinematic) preset=slow ;;
  esac
  # Fail if the animation ended early instead of encoding a truncated film.
  for ((i=0; i<900; i++)); do
    printf -v image '%s/f%04d.png' "$frames" "$i"
    [[ -s "$image" ]] || { echo "Missing frame $image" >&2; exit 1; }
  done
  # Music (MUSIC=0 leaves the film silent) and captions (CAPTIONS=0 leaves them out). Both are made by Blender's own Python.
  inputs=(-framerate 30 -start_number 0 -i "$frames/f%04d.png"); graph='[0:v]null[v]'; out='[v]'; audio=(-an); next=1
  if [[ "${MUSIC:-1}" != 0 ]]; then
    "$BLENDER" -b --factory-startup --python-exit-code 1 -P "$ROOT/src/retriever_audio.py" -- "$frames/music.wav"
    inputs+=(-i "$frames/music.wav"); audio=(-map 1:a -c:a aac -b:a 192k -ar 48000); next=2
  fi
  if [[ "${CAPTIONS:-1}" != 0 ]]; then
    read -r width height < <(python3 -c "import struct,sys; f=open(sys.argv[1],'rb'); f.seek(16); print(*struct.unpack('>II', f.read(8)))" "$frames/f0000.png")
    "$BLENDER" -b --factory-startup --python-exit-code 1 -P "$ROOT/src/retriever_captions.py" -- "$frames" "$width" "$height"
    { read -r graph; read -r out; } < <(python3 "$ROOT/src/retriever_captions.py" "$next")
    for image in "$frames"/caption_[0-9]*.png; do inputs+=(-loop 1 -framerate 30 -t 30 -i "$image"); done
    cp "$frames/captions.srt" "$ROOT/retriever_view$suffix.srt"
  fi
  ffmpeg -y "${inputs[@]}" -filter_complex "$graph;${out}scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[film]" \
    -map '[film]' "${audio[@]}" -frames:v 900 -t 30 -r 30 \
    -colorspace bt709 -color_primaries bt709 -color_trc iec61966-2-1 \
    -c:v libx264 -preset "$preset" -crf 15 -movflags +faststart "$ROOT/retriever_view$suffix.mp4"
else
  echo 'Usage: ./make_retriever.sh [build|check|render]' >&2
  exit 2
fi
