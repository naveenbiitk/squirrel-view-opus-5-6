#!/usr/bin/env bash
# Copies finished frames from a Colab session to build/exr until render.sh has ended there.  usage: pull.sh SESSION [SECONDS between passes], with FILM_ASPECT, FILM_SCALE, FILM_QUALITY as for the render
set -uo pipefail
cd "$(dirname "$0")/.."; S=$1; W=${2:-120}; . colab/ssh.sh; X=$(python3 src/frame.py | cut -d' ' -f1); [ "$X" = - ] && X=; E=exr$X; mkdir -p build/$E build/log; miss=0
while :; do
  end=$(remote "grep -hE '^RENDER (DONE|FAILED)' /content/cat/build/log/render.log | tail -1" 2>/dev/null); ok=$?
  if [ $ok -gt 1 ]; then miss=$((miss + 1)); echo "$(date -u +%T) no connection ($miss)"; [ $miss -lt 8 ] || { echo "PULL LOST $S"; exit 1; }; sleep 30; continue; fi; miss=0
  rsync -a --partial-dir=.part --exclude='*.part.exr' -e "$SSH" "root@$S:/content/cat/build/$E/" build/$E/ || echo "$(date -u +%T) rsync failed"
  rsync -a -e "$SSH" "root@$S:/content/cat/build/log/render.log" "build/log/render_$S.log" 2>/dev/null
  [ -s build/skymap.npz ] || rsync -a -e "$SSH" "root@$S:/content/cat/build/skymap.npz" build/ 2>/dev/null      # made there if step 4 was not run here; the finishing needs it
  echo "$(date -u +%T) $(ls build/$E | grep -c '^f....\.exr$') frames here"; [ -z "$end" ] || { echo "$end"; exit 0; }; sleep "$W"
done
