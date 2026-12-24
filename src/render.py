"""blender -b -P render.py -- OUTDIR FIRST LAST STEP SPP
Renders frames to half-float EXR (beauty and mist = distance / 250 m). Finished frames are skipped, so the job can be stopped and resumed at any time.
FIRST may be a comma-separated list of frames. STEP = 0 renders every 4th frame first and then fills in. SPP = 0 takes the per-frame sample plan below.
One run makes at most LOT frames and leaves with status 3 while there is more to do: start it again until the status is 0, as make.sh does."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
LOT = 50

def plan(i):
    """Samples per pixel. The set is lit by thousands of small bulbs seen out of focus, so it needs more than daylight would; still or dark passages get most, behind strong motion blur the gain is invisible."""
    t = i / FPS
    if t < 3.1 or t > 27.0: return 64                                # in the hall and the bed
    if 16.9 < t < 21.3: return 56                                    # the ornament, close and still
    if 21.3 <= t < 23.6: return 40                                   # in the headlights
    if 3.1 <= t < 4.6 or 7.8 < t < 12.9: return 48                   # the porch, the end of the rail, the leap
    if 23.6 <= t < 26.0: return 32                                   # the sprint
    return 40

def passes(sc):
    vl = sc.view_layers[0]; vl.use_pass_z = False; vl.use_pass_mist = True; m = sc.world.mist_settings; m.start, m.depth, m.falloff = 0., 250., 'LINEAR'
    f = sc.render.image_settings
    if hasattr(f, 'media_type'): f.media_type = 'MULTI_LAYER_IMAGE'
    f.file_format = 'OPEN_EXR_MULTILAYER'; f.color_depth = '16'; f.exr_codec = 'DWAA'; f.color_mode = 'RGB'

def shot(F, i, path, spp):
    sc = F.sc; F.set(i); sc.cycles.samples = spp; sc.cycles.film_exposure = 2 ** float(TR['ev'][i, 1]); tmp = path + '.part.exr'; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, path)

def hole(path):
    """Share of exactly black pixels, next to none in a sound frame (even the darkest corner of the dusk has some light). In long runs Cycles can lose a limb's data on the GPU, and from then on its fur is a black hole."""
    import OpenImageIO as oiio
    f = oiio.ImageInput.open(path); n = f.spec().channelnames; a = f.read_image(0, 0, 0, len(n), 'float'); f.close(); return float((a[..., [j for j, c in enumerate(n) if c[-2:] in ('.R', '.G', '.B')]].max(-1) <= 0).mean())

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; out = a[0]; spp = int(a[4]); os.makedirs(out, exist_ok=True); F = Film(max(spp, 16)); passes(F.sc); F.sc.render.use_file_extension = False; t0 = time.time(); n = 0
    lo, hi, st = map(int, a[1:4]) if ',' not in a[1] else (0, 0, 1); seq = [int(v) for v in a[1].split(',')] if ',' in a[1] else [i for q in ((0,), (2,), (1, 3)) for i in range(lo, hi + 1) if (i - lo) % 4 in q] if st == 0 else range(lo, hi + 1, st)   # step 0: every 4th frame first, then the ones between
    todo = [i for i in seq if not os.path.exists(f'{out}/f{i:04d}.exr') and TR['lid'][i, 1] < .999]
    for i in todo[:LOT]:
        t1 = time.time(); shot(F, i, f'{out}/f{i:04d}.exr', spp or FR.samples(plan(i))); n += 1; print(f'@@ {i} {time.time() - t1:.1f}s  {n}/{len(todo)}  eta {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min', flush=True)
        if hole(f'{out}/f{i:04d}.exr') > 2e-5:
            for j in todo[:n]: os.remove(f'{out}/f{j:04d}.exr')
            print(f'@@ black hole in frame {i}: the {n} frames of this run are thrown away', flush=True); sys.exit(3)
    sys.exit(3 if len(todo) > LOT else 0)
