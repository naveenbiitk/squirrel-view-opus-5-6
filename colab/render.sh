#!/usr/bin/env bash
# Runs on the Colab VM: renders all missing frames, 50 per Blender process like make.sh, and starts again after a crash or a black hole.
# usage: render.sh [FIRST LAST], with FILM_ASPECT, FILM_SCALE, FILM_QUALITY as for make.sh      log: build/log/render.log      ends with a line "RENDER DONE" or "RENDER FAILED"
set -uo pipefail
cd /content/cat/src; BL=/content/blender-5.1.2-linux-x64/blender; B=/content/cat/build; X=$(python3 frame.py | cut -d' ' -f1); [ "$X" = - ] && X=; E=$B/exr$X; mkdir -p $E $B/log
[ -s $B/skymap.npz ] || $BL -b --python-exit-code 9 -P skymap.py > $B/log/skymap.log 2>&1 || { echo "RENDER FAILED skymap"; exit 1; }
bad=0
for n in $(seq 60); do
  s=0; $BL -b --python-exit-code 9 -P render.py -- $E ${1:-0} ${2:-899} 0 0 2>&1 | grep --line-buffered -E '^@@|render device|Error|Traceback|error' ; s=${PIPESTATUS[0]}
  if [ $s = 0 ]; then echo "RENDER DONE $(ls $E | grep -c '^f....\.exr$') frames"; exit 0; fi
  if [ $s = 3 ]; then bad=0; else bad=$((bad + 1)); echo "blender ended with status $s ($bad in a row)"; [ $bad -lt 3 ] || break; fi
done
echo "RENDER FAILED status $s"; exit 1
