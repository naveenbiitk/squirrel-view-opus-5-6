"""The film set in motion: reads build/track.npz and drives the eye, the forelimbs, the cat's own body, the ornament, the flap, the car and the prints in the snow for any frame."""
from anim import *
import stage, decor, cat, air
from rig import Limb

def pose(n, i, j): return tuple(TR[k + n][i, j] for k in ('w', 'R', 'e', 'f', 's', 'h', 'c'))          # limb L / R, frame, shutter time
def drive_camera(cam): drive(cam, F3, TR['eye'].reshape(-1, 3), TR['quat'].reshape(-1, 4))
def flat(x): return [o for q in (x if isinstance(x, (list, tuple)) else [x]) for o in (flat(q) if isinstance(q, (list, tuple)) else [q]) if o is not None]

class Film:
    def __init__(s, spp=16, gpu=True):
        for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)          # Blender's start-up cube, lamp and camera
        s.sc = sc = device(spp, gpu=gpu); sc.render.fps = FPS; sc.frame_start = 0; sc.frame_end = NF - 1; stage.light(); s.S = stage.build_set(); s.cam = s.S['cam']; s.snow = s.S['snow']; s.D = decor.build_decor(); decor.snow_lanterns()      # the bulbs buried in the snow of rail and shrubs make it glow
        for o in bpy.data.objects: o.cycles.use_motion_blur = False
        sc.cycles_curves.shape = 'RIBBONS'; sc.cycles_curves.subdivisions = 2; s.P = {1: Limb(1), -1: Limb(-1)}; drive_camera(s.cam)
        for p in s.P.values(): p.sweep(F3, [[pose(p.n, i, j) for j in range(3)] for i in range(NF)], drive, quats)
        s.self = flat([cat.whiskers(), cat.body(), cat.chest(), cat.tail()])
        for o in flat(s.D.get('props', [])) + s.self: o.cycles.use_motion_blur = True
        for o in [q for p in s.P.values() for q in p.parts]: o.cycles.use_motion_blur = True; o.cycles.use_deform_motion = not o.name.startswith('fur')
        s.cam.cycles.use_motion_blur = True; air.haze(); r = sc.render; r.use_motion_blur = True; r.motion_blur_shutter = .42; r.motion_blur_position = 'CENTER'
    def set(s, i):
        """Bring everything to frame i."""
        sc = s.sc; sc.frame_set(i); d = s.cam.data.dof; d.focus_distance = float(TR['foc'][i, 1]); d.aperture_fstop = float(TR['fst'][i, 1]); s.snow.set(i / FPS)      # the pupil is the f-stop; its slit shape (TR['slit']) cannot be given to a fisheye camera, whose aperture ratio acts along the radius: post.py shows it in the flakes and the glare
        for f in (s.S.get('set'), s.D.get('set')):
            if f: f(i)
        for p in s.P.values(): p.set(pose(p.n, i, 1), pose(p.n, i, 2), .25 / FPS)
        sc.cycles.seed = i * 7 + 1
    def still(s, i, path, spp=None, ex=.35):
        """Preview through Blender's own view transform."""
        sc = s.sc; s.set(i); sc.cycles.samples = spp or sc.cycles.samples; sc.cycles.film_exposure = 2 ** float(TR['ev'][i, 1]); v = sc.view_settings; v.view_transform = 'AgX'; v.look = 'AgX - Medium High Contrast'; v.exposure = ex; r = sc.render; r.image_settings.file_format = 'PNG'; r.filepath = path; bpy.ops.render.render(write_still=True)
