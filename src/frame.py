"""The picture's format, read from the environment by every step (Blender and plain Python alike; no dependencies).
FILM_ASPECT=vertical   1080 x 1920 for Shorts and Reels instead of 1920 x 1080: a framing of its own, not a crop (see LENS)
FILM_SCALE=2           twice the pixels each way
FILM_QUALITY=draft | preview | final     see PRESET
FILM_SPP=n             samples per pixel for every frame, whatever the preset says
FILM_THUMB=w           test frames w pixels wide
python frame.py        prints: folder suffix, width, height, H.264 level  (for make.sh and the Colab scripts)"""
import os, math
VERTICAL = (os.environ.get('FILM_ASPECT') or '').lower() in ('vertical', 'v', 'portrait', '9:16', 'tall'); SCALE = int(os.environ.get('FILM_SCALE') or 1); QUALITY = (os.environ.get('FILM_QUALITY') or 'final').lower(); THUMB = int(os.environ.get('FILM_THUMB') or 0); SPP = int(os.environ.get('FILM_SPP') or 0)
PRESET = dict(draft=(.5, 0., 8), preview=(1., .5, 0), final=(1., 1., 0))      # size of the picture, share of the planned samples (never under 12), or a fixed number of samples
if QUALITY not in PRESET: raise SystemExit('FILM_QUALITY must be one of ' + ', '.join(PRESET))
# equisolid fisheye, r = 2 f sin(theta / 2). Wide: 21 mm on a 36 mm wide frame, 101 degrees across and 56 up and down, as in Squirrel View.
# Vertical: 17 mm on a 20.25 mm wide, 36 mm tall frame: 69 degrees across and 128 up and down. A cat's world is the ground before its paws and the lights overhead, so the
# tall frame is given more of both rather than a strip cut from the wide one; what the cat looks at is in the middle of either. TILT lowers the vertical camera's axis a
# little, so that what is looked at sits in the middle of the part of a Short or Reel that the apps leave free (they cover about the top tenth and the bottom fifth).
BASE, LENS, SENSOR, TILT = ((1080, 1920), 17., (20.25, 36.), math.radians(5.)) if VERTICAL else ((1920, 1080), 21., (36., 20.25), 0.)
RES, SHARE, FIXED = PRESET[QUALITY]; W = THUMB or round(BASE[0] * SCALE * RES / 2) * 2; H = round(W * BASE[1] / BASE[0] / 2) * 2
K = 2 * LENS / SENSOR[0] * W; Q = min(W, H) / 1080                     # pixels: r = K sin(theta / 2); size of a 1080p pixel in this picture (blur, glow, grain are given in 1080p pixels)
SUFFIX = ('_vertical' if VERTICAL else '') + (f'_{SCALE}x' if SCALE > 1 else '') + ('' if QUALITY == 'final' else '_' + QUALITY)
def samples(planned): return SPP or FIXED or max(12, round(planned * SHARE))
def tilt(R):
    """Camera matrices (..., 3, 3; columns right, up, back) with the axis lowered by TILT."""
    if not TILT: return R
    import numpy as np
    c, s = math.cos(TILT), math.sin(TILT); return R @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
if __name__ == '__main__': print(SUFFIX or '-', W, H, '5.1' if max(W, H) > 1920 else '4.2')
