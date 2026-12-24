#!/usr/bin/env bash
# Rebuilds the film from nothing but the code in src/.  usage: make.sh [STEP], to start at one of the numbered steps when the earlier ones are done
# Needs: Blender 5.1 (as "blender", or its path in $BLENDER), ffmpeg, and a Python 3 with numpy scipy numba opencv-python OpenEXR scikit-image (path in $PY).
# FILM_ASPECT=vertical makes the 1080 x 1920 film for Shorts and Reels, FILM_SCALE=2 twice the pixels each way, FILM_QUALITY=draft|preview a quicker one, FILM_SPP=n fixes the samples:
# each combination has its own frames in build/ and its own film (cat_view_vertical.mp4, cat_view_2x.mp4, cat_view_draft.mp4 ...). JOBS: finishing processes (5), each needs about 1 GB, or 4 GB in 4K.
set -e
cd "$(dirname "$0")/src"; B=../build; PY=${PY:-python3}; BLENDER=${BLENDER:-blender}; export CYCLES_METAL_GROW_PERCENT=0
FROM=${1:-1}; read X WIDTH HEIGHT LEVEL < <($PY frame.py); [ "$X" = - ] && X=        # the format: folder suffix, size, H.264 level
mkdir -p $B/tex $B/geo $B/exr$X $B/frames$X
B=$(cd $B && pwd)

# 1. plants and frost: bare trees and spruces under snow, the shrubs before the porch, ice ferns for the window panes
if (( FROM <= 1 )); then
$PY geo_set.py $B/geo $B/tex
fi

# 2. the cat's forelimb with its fur, every Christmas light, the stolen ornaments in the cat bed (rigid bodies)
if (( FROM <= 2 )); then
$PY geo_paw.py $B/geo
$PY lights.py  $B
"$BLENDER" -b --python-exit-code 1 -P geo_hoard.py -- 3 7
fi

# 3. the cat: 30 s of eye path, gaze, focus, pupil, blinks, footfalls, prints, ornament and flap; then the bake is checked with numbers
if (( FROM <= 3 )); then $PY film.py $B; $PY check.py $B; fi

# 4. tone curve, and the map of what lies under a roof, which keeps the falling snow out of the house (neither needs a GPU)
if (( FROM <= 4 )); then
"$BLENDER" -b --factory-startup --python-exit-code 1 -P lut.py -- $B/agx.npz
"$BLENDER" -b --python-exit-code 1 -P skymap.py
fi

# 5. picture (hours; can be stopped and resumed)
#    Blender renders 50 frames per process and ends with status 3 while there is more to do
if (( FROM <= 5 )); then
for n in {1..60}; do s=0; "$BLENDER" -b --python-exit-code 1 -P render.py -- $B/exr$X 0 899 0 0 || s=$?; (( s == 3 )) || break; done
(( s == 0 ))
fi

# 6. finishing, sound, film
$PY post.py $B/exr$X $B/frames$X 0 899 1 ${JOBS:-5}
$PY audio.py $B/audio.wav $B
$PY check.py $B sound
ffmpeg -y -framerate 30 -i $B/frames$X/p%04d.png -i $B/audio.wav -frames:v 900 -t 30 \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" \
  -c:v libx264 -preset slow -crf 19 -profile:v high -level $LEVEL -r 30 -c:a aac -b:a 320k -ar 48000 -movflags +faststart ../cat_view$X.mp4
