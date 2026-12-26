"""Cameras of Retriever View: the cuts, the lenses, and where each camera stands and looks on every frame.
Also the small transform helpers the performance shares with it."""
import math

import bpy
from mathutils import Vector, Quaternion
from retriever_motion import FPS, route, smooth

UP = Vector((0, 0, 1))
FORWARD = Vector((1, 0, 0))
LEFT = Vector((0, 1, 0))


def qx(a):
    return Quaternion(FORWARD, a)


def qy(a):
    return Quaternion(LEFT, a)


def qz(a):
    return Quaternion(UP, a)


def key(o,frame,loc=None,quat=None,scale=None):
    if loc is not None:
        o.location=loc; o.keyframe_insert('location',frame=frame)
    if quat is not None:
        o.rotation_mode='QUATERNION'
        q=Quaternion(quat)
        # avoid opposite-sign quaternion discontinuities in component curves.
        if o.rotation_quaternion.dot(q)<0: q.negate()
        o.rotation_quaternion=q; o.keyframe_insert('rotation_quaternion',frame=frame)
    if scale is not None:
        o.scale=scale; o.keyframe_insert('scale',frame=frame)


CUTS = [(0,'porch establishing',36), (112,'trot POV',19),
        (258,'pumpkin close',52), (377,'ball POV',18),
        (450,'pickup close',46), (525,'tracking return',39),
        (686,'return POV',19), (770,'homecoming',48)]


# For 9:16, use a 36 mm tall film gate. The narrower width is 20.25 mm.
# Lenses are chosen per shot, independently of the landscape composition.
PORTRAIT_LENSES = {
    'porch establishing': 30, 'trot POV': 16, 'pumpkin close': 23,
    'ball POV': 16, 'pickup close': 36, 'tracking return': 22,
    'return POV': 17, 'homecoming': 32,
}


def camera_rig(sc, settings):
    cams = {}
    for start, name, lens in CUTS:
        d = bpy.data.cameras.new(name)
        portrait = settings.layout == 'vertical'
        d.sensor_fit = 'VERTICAL' if portrait else 'HORIZONTAL'
        d.sensor_width = d.sensor_height = 36
        d.lens = PORTRAIT_LENSES[name] if portrait else lens
        # Neighboring keys keep the sample cap flat through the last frame
        # of each shot, even when the other animated channels use linear keys.
        if settings.override is None and settings.preset.motion != settings.preset.detail:
            if start:
                sc.cycles.keyframe_insert('samples', frame=start-1)
            sc.cycles.samples = settings.samples(name)
            sc.cycles.keyframe_insert('samples', frame=start)
        d.clip_start, d.clip_end = .012, 150.
        d.dof.use_dof = settings.quality != 'preview'
        d.dof.aperture_blades = 9
        cam = bpy.data.objects.new(name, d)
        sc.collection.objects.link(cam)
        sc.timeline_markers.new(name, frame=start).camera = cam
        cams[name] = cam
    sc.camera = cams[CUTS[0][1]]
    return cams


def active_camera(f):
    return next(n for k,n,_ in reversed(CUTS) if f >= k)


def shoot(cams, f, body, yaw, head_pos, head_q, ball_pos):
    """Physical camera positions, independent optical focus and aiming points."""
    t = f/FPS
    cam = cams[active_camera(f)]
    center = body + UP*.48
    nose = head_pos + head_q @ Vector((.327,0,-.026))
    eye = head_pos + head_q @ Vector((.145,0,.097))
    if cam.name.endswith('POV'):
        pos = eye
        # Keep horizon stable. Anticipate the next turn with the gaze.
        future = route(t+.22)[2]
        forward = qz(.65*yaw+.35*future) @ FORWARD
        aim = eye + forward*2.1 - UP*.73
        focus = aim
        stop = 8.
        if f < 258:
            # A gentle rack onto the rind as it fills the lower frame.
            fruit = Vector((3.88,.6,.25))
            w = smooth(6.55,8.41,t)
            aim = aim.lerp(fruit+UP*.14, .84*w)
            focus = focus.lerp(fruit, w)
        elif f < 450:
            # Follow the actual rolling ball, then cut before the steep dive.
            w = smooth(12.57,13.43,t)
            aim = aim.lerp(ball_pos+UP*.10, w)
            focus = focus.lerp(ball_pos, w)
        else:
            aim = aim.lerp(Vector((-.78,3.15,.92)), .67*smooth(23.2,25.,t))
    elif f < 112:
        u = smooth(0,4,t)
        pos = Vector((-3.85+.74*u, -1.65+.58*u, 1.14-.49*u))
        aim = center + Vector((.48,0,.18))
        focus, stop = head_pos, 4.
    elif f < 377:
        u = smooth(8.35,12.9,t)
        pos = Vector((3.21+.48*u,-1.12+.28*u,.48-.21*u))
        aim = Vector((3.74,.6,.39)).lerp(nose, .29)
        focus, stop = nose.lerp(Vector((3.82,.59,.23)), .33), 5.6
    elif f < 525:
        u = smooth(15.,16.94,t)
        pos = Vector((4.98-.64*u,-1.90+.26*u,.38-.23*u))
        aim = nose.lerp(ball_pos,.51) + UP*(.03+.055*u)
        focus, stop = nose.lerp(ball_pos, .68), 6.3
    elif f < 686:
        # Track on the street side, avoiding a whip around the turning dog.
        u = smooth(17.5,22.8,t)
        pos = center + Vector((-1.62+1.94*u,-2.35-.44*u,.14+.24*u))
        aim = center.lerp(head_pos,.27)
        focus, stop = head_pos, 4.5
    else:
        u = smooth(25.6,30.,t)
        pos = Vector((-4.15+.91*u,-.62+.87*u,.61+.15*u))
        aim = center.lerp(head_pos,.54) + UP*.02
        focus, stop = eye, 4.
    if cam.data.sensor_fit == 'VERTICAL':
        # Compose in portrait at the source. Keep the muzzle and action off
        # the right edge and leave room below for captions in the close-ups.
        if f < 112:
            pos = Vector((-2.68+.64*u, -1.79+.75*u, .95-.41*u))
            aim = center.lerp(head_pos,.36) + UP*.07
        elif f < 258:
            aim = (eye + forward*1.84 - UP*.55).lerp(fruit+UP*.07,.93*w)
        elif f < 377:
            # Put the brow and pumpkin on opposite sides of their meeting point.
            pos += Vector((.12,-.16,.05))
            aim = head_pos.lerp(Vector((4.04,.60,.24)),.52) - UP*.025
        elif f < 450:
            turn = smooth(12.56,13.23,t)
            aim = (eye + forward*1.7 - UP*.66).lerp(ball_pos+UP*.055,turn)
            focus = focus.lerp(ball_pos,turn)
        elif f < 525:
            pos += Vector((.14,-.08,.075))
            aim = head_pos.lerp(ball_pos,.58) - UP*.025
        elif f < 686:
            # Keep a three-quarter view on the return so the dog fits the
            # narrow gate, even when a stride stretches the paws apart.
            pos = center + Vector((-1.96+.85*u,-2.59-.35*u,.035+.20*u))
            aim = center.lerp(head_pos,.18)
        elif f < 770:
            aim = (eye + forward*1.98-UP*.49).lerp(
                Vector((-1.03,3.14,1.04)), .74*smooth(23.05,25.,t))
        else:
            pos += Vector((-.16,-.18,.075))
            aim = head_pos.lerp(ball_pos,.30) - UP*.088
        # A small constant optical shift reserves the right-hand UI margin.
        cam.data.shift_x = .018
    rotation = (aim-pos).to_track_quat('-Z','Y')
    key(cam, f, pos, rotation)
    dof = cam.data.dof
    # Focus distance is measured down the optical axis, even off-centre.
    dof.focus_distance = max(.08,(focus-pos).dot((aim-pos).normalized()))
    dof.aperture_fstop = stop
    dof.keyframe_insert('focus_distance', frame=f)
