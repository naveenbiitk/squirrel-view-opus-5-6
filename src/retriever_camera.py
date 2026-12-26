"""Cameras of Retriever View: the cuts, the lenses, and where each camera stands and looks on every frame.
Also the small transform helpers the performance shares with it."""
import math

import bpy
import numpy as np
from mathutils import Vector, Quaternion
from retriever_motion import FPS, FRAMES, smooth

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
        (450,'pickup close',40), (525,'tracking return',39),
        (686,'return POV',19), (770,'homecoming',48)]


# For 9:16, use a 36 mm tall film gate. The narrower width is 20.25 mm.
# Lenses are chosen per shot, independently of the landscape composition.
PORTRAIT_LENSES = {
    'porch establishing': 30, 'trot POV': 16, 'pumpkin close': 23,
    'ball POV': 16, 'pickup close': 36, 'tracking return': 22,
    'return POV': 17, 'homecoming': 32,
}


# How closely the cameras follow the dog, in Hz (see steady). Its stride bounces
# the body at 4 Hz and sways it at 2 Hz, a breath takes two seconds.
OPERATOR = .45  # A dolly and a patient operator: about a third of a second.
POV_SEAT = 1.3  # The brow. Looser, and the lens meets the coat at a start or stop.
POV_GAZE = .9   # The dog's own gaze is quick, but its horizon as still as a real one's.
LIFE = .15      # Share of the head's bounce left in its point of view.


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


def shots():
    """Name and frames of every shot."""
    ends = [start for start,_,_ in CUTS[1:]] + [FRAMES]
    return [(name, np.arange(start,end)) for (start,name,_),end in zip(CUTS,ends)]


def steady(track, cutoff):
    """The calmest path through a shot that still follows `track` (frames first).

    Least squares, trading distance from the track against acceleration. This
    is a low-pass without delay: a swing at `cutoff` Hz is halved, at twice
    that it is down to 1/17 and at eight times to 1/4000, while travel at
    constant speed passes untouched. It only sees the frames it is given, so
    nothing leaks across a cut.
    """
    n = len(track)
    bend = np.diff(np.eye(n), 2, axis=0)
    weight = (2*math.sin(math.pi*cutoff/FPS))**-4
    return np.linalg.solve(np.eye(n)+weight*bend.T@bend, track)


def mix(a, b, w):
    return a+(b-a)*w


def bearing(v):
    """Heading and elevation of each direction, continuous over the shot."""
    x,y,z = v.T
    return np.stack((np.unwrap(np.arctan2(y,x)), np.arctan2(z,np.hypot(x,y))), 1)


def compose(name, portrait, t, yaw, lead, body, head, nose, eye, ball):
    """Blocking of one shot: camera position, viewing angles, focus point, f-stop.

    Works on the raw performance. shoot() takes the bounce out of it.
    """
    def ramp(a, b):
        return np.array([[smooth(a,b,s)] for s in t])

    def at(*p):
        return np.array(p)

    def turn(look, to, w):
        """From one pair of viewing angles to another, the short way round."""
        delta = to-look
        delta[:,0] = (delta[:,0]+math.pi) % math.tau - math.pi
        return look+delta*w

    center = body + at(0,0,.48)
    if name.endswith('POV'):
        # Anticipate the next turn with the gaze.
        heading = .65*yaw+.35*lead
        reach, drop = {'trot POV': (1.84,.55), 'ball POV': (1.7,.66),
                       'return POV': (1.98,.49)}[name] if portrait else (2.1,.73)
        look = np.stack((heading, np.full(len(t),-math.atan2(drop,reach))), 1)
        ahead = eye + np.stack((np.cos(heading),np.sin(heading),0*t), 1)*2.1 - at(0,0,.73)
        if name == 'trot POV':
            # A gentle rack onto the rind as it fills the lower frame, and a
            # slow tilt. Centring it would end in a dive onto the muzzle.
            fruit = at(3.88,.6,.25)
            down = bearing(fruit-eye)
            down[:,1] = -.77 if portrait else -.60
            look = turn(look, down, ramp(6.8,8.5))
            focus = mix(ahead, fruit, ramp(6.55,8.41))
        elif name == 'ball POV':
            # Already turning at the cut. Follow the actual rolling ball, and
            # let it come down the frame before the head has to dip after it.
            w = ramp(12.3,13.5)
            down = bearing(ball-eye)
            down[:,1] = np.minimum(look[:,1], down[:,1]+.37)
            look = turn(look, down, w)
            focus = mix(ahead, ball, w)
        else:
            porch, share = (at(-1.03,3.14,1.04),.74) if portrait else (at(-.78,3.15,.92),.67)
            w = share*ramp(23.05 if portrait else 23.2,25.)
            look = turn(look, bearing(porch-eye), w)
            focus = ahead
        return eye, look, focus, 8.
    if name == 'porch establishing':
        u = ramp(0,4)
        if portrait:
            pos = at(-2.68,-1.79,.95) + u*at(.64,.75,-.41)
            aim = mix(center,head,.36) + at(0,0,.07)
        else:
            pos = at(-3.85,-1.65,1.14) + u*at(.74,.58,-.49)
            aim = center + at(.48,0,.18)
        focus, stop = head, 4.
    elif name == 'pumpkin close':
        u = ramp(8.35,12.9)
        pos = at(3.21,-1.12,.48) + u*at(.48,.28,-.21)
        aim = mix(at(3.74,.6,.39), nose, .29)
        if portrait:
            # Put the brow and pumpkin on opposite sides of their meeting point.
            pos = pos + at(.12,-.16,.05)
            aim = mix(head, at(4.04,.60,.24), .52) - at(0,0,.025)
        focus, stop = mix(nose, at(3.82,.59,.23), .33), 5.6
    elif name == 'pickup close':
        u = ramp(15.,16.94)
        pos = at(4.98,-1.90,.38) + u*at(-.64,.26,-.23)
        aim = mix(nose,ball,.51) + at(0,0,.03) + u*at(0,0,.055)
        if portrait:
            pos = pos + at(.14,-.08,.075)
            aim = mix(head,ball,.58) - at(0,0,.025)
        # Let the head do part of the lift inside the frame.
        aim[:,2] = mix(aim[:,2], .28, .35 if portrait else .2)
        focus, stop = mix(nose,ball,.68), 6.3
    elif name == 'tracking return':
        # Track on the street side, avoiding a whip around the turning dog.
        u = ramp(17.5,22.8)
        pos = center + at(-1.62,-2.35,.14) + u*at(1.94,-.44,.24)
        aim = mix(center,head,.27)
        if portrait:
            # Keep a three-quarter view on the return so the dog fits the
            # narrow gate, even when a stride stretches the paws apart.
            pos = center + at(-1.96,-2.59,.035) + u*at(.85,-.35,.20)
            aim = mix(center,head,.18)
        focus, stop = head, 4.5
    else:
        u = ramp(25.6,30.)
        pos = at(-4.15,-.62,.61) + u*at(.91,.87,.15)
        aim = mix(center,head,.54) + at(0,0,.02)
        if portrait:
            pos = pos + at(-.16,-.18,.075)
            aim = mix(head,ball,.30) - at(0,0,.088)
        focus, stop = eye, 4.
    return pos, bearing(aim-pos), focus, stop


def shoot(cams, takes):
    """Solve and key every camera, once the whole performance is known.

    takes: one (body, yaw, head_pos, head_q, ball_pos) per film frame, all in
    world space: location of the body root, heading in radians, location and
    orientation of the head pivot, centre of the ball. The cameras follow
    whatever these tracks do and assume nothing else about the animation.

    The dog may bounce, the frame may not. So the camera's own path and its
    viewing angles both go through steady(), shot by shot.
    """
    body, yaw, head, tilt, ball = zip(*takes)
    nose = [p + q @ Vector((.327,0,-.026)) for p,q in zip(head,tilt)]
    eye = [p + q @ Vector((.155,0,.100)) for p,q in zip(head,tilt)]
    body, head, nose, eye, ball = (np.array(p) for p in (body,head,nose,eye,ball))
    yaw = np.unwrap(yaw)
    lead = yaw[np.minimum(np.arange(FRAMES)+round(.22*FPS), FRAMES-1)]
    for name, frames in shots():
        cam = cams[name]
        portrait = cam.data.sensor_fit == 'VERTICAL'
        pos, look, focus, stop = compose(name, portrait, frames/FPS, *(
            p[frames] for p in (yaw,lead,body,head,nose,eye,ball)))
        if name.endswith('POV'):
            pos = mix(steady(pos,POV_SEAT), pos, LIFE)
            look = steady(look, POV_GAZE)
        else:
            pos, look = steady(pos,OPERATOR), steady(look,OPERATOR)
        heading, pitch = look.T
        axis = np.stack((np.cos(heading)*np.cos(pitch), np.sin(heading)*np.cos(pitch),
                         np.sin(pitch)), 1)
        # Focus distance is measured down the optical axis, even off-centre.
        depth = steady(((focus-pos)*axis).sum(axis=1), POV_GAZE)
        # Run on for one frame beyond both cuts, so motion blur is whole there.
        move = np.column_stack((pos,axis,depth))
        move = np.vstack((2*move[0]-move[1], move, 2*move[-1]-move[-2]))
        dof = cam.data.dof
        dof.aperture_fstop = stop
        # A small constant optical shift reserves the right-hand UI margin.
        cam.data.shift_x = .018 if portrait else 0.
        for f, m in enumerate(move.tolist(), int(frames[0])-1):
            key(cam, f, m[:3], Vector(m[3:6]).to_track_quat('-Z','Y'))
            dof.focus_distance = max(.08,m[6])
            dof.keyframe_insert('focus_distance', frame=f)


# What the eye notices, at 1080p, whatever the build's resolution. Hung on the
# bouncing dog, the cameras scored up to 29 px of bounce, 9.5 mm/frame^2 of
# shake and 85 px/frame of tilt. In exterior shots nothing but the operator
# moves the frame; the dog's own eyes may ride a trace of its gait.
#                bounce px, jolt px/f^2, shake mm/f^2, swing deg/f^2
LIMITS = {'exterior': (.5, 1.2, 1.3, .06), 'POV': (1.8, 2.2, 3.4, .30)}
TILT = 26.        # px/frame up or down; the lawn passing below a POV takes 15
RACK = 3.5        # mm/frame^2 of focus pull
CLEARANCE = .026  # from the lens to the skin: near clip, coat and some air


def check_motion(cams, views, skin):
    """Follow fixed points of the yard through the picture, in every shot.

    views: camera matrix, focus distance and head matrix of every film frame,
    as Blender evaluates them. skin: vertices of the skull in the head's space.
    """
    half = 9
    offsets = np.arange(-half,half+1)
    # Local quadratic over .6 s. What it cannot follow is faster than about
    # 2 Hz: the sway of the stride by half, its bounce at 4 Hz in full.
    calm = np.linalg.pinv(np.vander(offsets,3))[2]
    wrong = []
    for name, frames in shots():
        lens = cams[name].data.lens/36*1920
        matrix, focus, head = (np.array([views[f][k] for f in frames]) for k in range(3))
        pos, right, up, axis = matrix[:,:3,3], matrix[:,:3,0], matrix[:,:3,1], -matrix[:,:3,2]
        level = axis*[1,1,0]
        level /= np.linalg.norm(level,axis=1)[:,None]
        picture = []
        for reach, height in ((2.,0.), (12.,None)):
            # The lawn two metres ahead, and the houses. Each point is tracked
            # from one frame to the next, then handed over: a POV passes it.
            fixed = pos+reach*level
            if height is not None:
                fixed[:,2] = height
            def see(k, points):
                v = points-pos[k]
                return lens*(v*up[k]).sum(axis=1)/(v*axis[k]).sum(axis=1)
            speed = see(slice(1,None),fixed[:-1]) - see(slice(None,-1),fixed[:-1])
            path = np.cumsum(np.r_[0.,speed])
            bounce = path[half:-half]-np.convolve(path,calm,'valid')
            picture.append((np.ptp(bounce), abs(np.diff(speed)).max(), abs(speed).max()))
        bounce, jolt, tilt = np.max(picture,axis=0)
        shake = np.linalg.norm(np.diff(pos,2,axis=0),axis=1).max()*1000
        swing = math.degrees(np.linalg.norm(np.diff(axis,2,axis=0),axis=1).max())
        rack = abs(np.diff(focus,2)).max()*1000
        found = [bounce,jolt,shake,swing,tilt,rack]
        pov = name.endswith('POV')
        limits = [*LIMITS['POV' if pov else 'exterior'],TILT,RACK]
        print(f'{name:19s} bounce {bounce:5.2f} px, jolt {jolt:5.2f} px/f2, shake {shake:5.2f} mm/f2, '
              f'swing {swing:6.3f} deg/f2, tilt {tilt:5.1f} px/f, focus {rack:5.2f} mm/f2', flush=True)
        if not all(a <= b for a,b in zip(found,limits)):
            wrong.append((name,found,limits))
        assert abs(right[:,2]).max() < 1e-4, (name,'horizon')
        if pov:
            lens_in_head = [np.linalg.solve(h,[*p,1.])[:3] for h,p in zip(head,pos)]
            gap = min(np.linalg.norm(skin-p,axis=1).min() for p in lens_in_head)
            assert gap > CLEARANCE, (name,'lens in the coat',gap)
    assert not wrong, ('camera motion',wrong)
