"""Retriever View: a procedural, 30-second domestic dog story.
Run inside Blender, e.g. blender -b -P src/retriever.py -- --build-only.
The original Squirrel View entry point and sources are intentionally untouched.
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector, Quaternion
from retriever_assets import build_yard, ellipsoid, joint, pipe, surface
from retriever_camera import (CUTS, FORWARD, LEFT, UP, active_camera, camera_rig,
                              key, qx, qy, qz, shoot)
from retriever_dog import dog
from retriever_settings import Settings
from retriever_motion import (CONTACT, FPS, FRAMES, GRIP, LEGS, PICK_HEIGHT,
                              PICK_PITCH, PICK_REACH, RADIUS, ROLL, foot, gait,
                              rolling_ball, route, smooth, window)

ROOT = Path(__file__).resolve().parent.parent


def setup(settings):
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 0, FRAMES-1
    r = sc.render
    r.fps = FPS
    preset = settings.preset
    r.resolution_x, r.resolution_y = settings.size
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.
    r.engine = 'CYCLES'
    r.use_persistent_data = settings.persistent
    sc['retriever_format'] = settings.layout
    sc['retriever_quality'] = settings.quality
    sc['retriever_caps'] = [settings.samples(name) for _,name,_ in CUTS]
    c = sc.cycles
    c.device = 'CPU'  # Choose a supported accelerator on the render host.
    c.samples = settings.samples(CUTS[0][1])
    c.use_adaptive_sampling = True
    c.adaptive_threshold = preset.threshold
    c.adaptive_min_samples = min(preset.minimum, c.samples)
    c.use_denoising = True
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = preset.bounces
    c.transparent_max_bounces = 12
    c.sample_clamp_indirect = 8.
    if settings.quality != 'cinematic':
        c.caustics_reflective = c.caustics_refractive = False
    r.use_motion_blur = settings.quality != 'preview'
    r.motion_blur_shutter = .38
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_depth = preset.depth
    r.image_settings.color_mode = 'RGB'
    r.image_settings.compression = 15
    sc.view_settings.view_transform = 'AgX'
    # A single finite solar disc supplies the key, reflections and penumbra.
    # Low warm backlight through the maple, cool open sky under the jaw.
    world = bpy.data.worlds.new('October afternoon')
    sc.world = world
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get('Background')
    sky = nt.nodes.new('ShaderNodeTexSky')
    models = sky.bl_rna.properties['sky_type'].enum_items.keys()
    sky.sky_type = next(m for m in ('MULTIPLE_SCATTERING', 'NISHITA', 'SINGLE_SCATTERING')
                        if m in models)
    sky.sun_elevation = math.radians(27)
    sky.sun_rotation = math.radians(-112)
    sky.sun_size = math.radians(.65)
    sky.sun_intensity = .85
    sky.sun_disc = True
    sky.altitude = 180.
    sky.air_density = 1.
    if hasattr(sky, 'aerosol_density'):
        sky.aerosol_density = 1.45
    else:
        sky.dust_density = 1.45
    nt.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs['Strength'].default_value = .24
    return sc


def ball_rig():
    felt = surface('chartreuse wool felt', (.53,.66,.046), (.24,.35,.012), .98, 150, .00075)
    seam = surface('cotton seam', (.78,.76,.52), (.54,.53,.35), .96, 210, .0004)
    ball = joint('lost tennis ball')
    ellipsoid('brushed felt', (RADIUS,)*3, felt, ball, seg=64, rings=40)
    # Continuous wavy seam on a sphere, with the long lobes on opposite sides.
    points = []
    for a in np.linspace(0, math.tau, 161):
        latitude = .89*math.cos(2*a)
        r = (RADIUS-.00068)*math.cos(latitude)
        points.append((r*math.cos(a), r*math.sin(a), (RADIUS-.00068)*math.sin(latitude)))
    pipe('inlaid ball seam', points, .00138, seam, ball)
    # Submillimetre nap breaks up the silhouette in the pickup shot.
    rng = np.random.default_rng(31)
    n = 13500
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    tangent = np.cross(d, rng.normal(size=d.shape))
    points = np.stack((d*(RADIUS-.0001), d*(RADIUS+.00036)+tangent*.00022,
                       d*(RADIUS+rng.uniform(.0003,.0009,(n,1)))+tangent*.00045), axis=1)
    data = bpy.data.hair_curves.new('felt nap')
    data.add_curves([3]*n)
    data.attributes['position'].data.foreach_set('vector', points.astype('f').ravel())
    radius = data.attributes.get('radius') or data.attributes.new('radius','FLOAT','POINT')
    radius.data.foreach_set('value', np.tile([.000057,.000042,.000013], n).astype('f'))
    data.materials.append(felt)
    nap = bpy.data.objects.new('felt fibres', data)
    bpy.context.scene.collection.objects.link(nap)
    nap.parent = ball
    return ball


def pose_leg(frame, index, bones, body, rotation, stride, amp):
    """Work in the dog's sagittal plane, allowing lateral reach in a turn."""
    upper, lower, pastern, paw = bones
    leg = LEGS[index]
    _, x, y, z, offset = leg
    px, py, pz, yaw, toe, _ = foot(frame/FPS, leg)
    front = index < 2
    ankle = Vector((px, py, pz))
    # Shoulder blade slides on the ribs. A rear hock extends back beyond the stifle.
    reach = math.sin(math.tau*(stride+offset-.05))*amp
    socket = body + rotation @ Vector((x+(.028 if front else .012)*reach, y, z))
    axis = rotation @ FORWARD
    hock = ankle + qz(yaw) @ qy(-toe*.7) @ Vector(
        (-.022, 0, .086) if front else (-.062, 0, .139))
    # Intersect the two bone-length spheres. Use a forward pole for the
    # stifle, a rear-facing one for the elbow, even as the animal turns.
    line = hock - socket
    dist = line.length
    line.normalize()
    pole = (axis - line*axis.dot(line)).normalized()
    a, b = (.214, .267) if front else (.219, .213)
    along = (a*a-b*b+dist*dist)/(2*dist)
    bend = math.sqrt(max(.0004, a*a-along*along))
    mid = socket + line*along + pole*(bend if not front else -bend)
    for bone, top, bottom in ((upper,socket,mid), (lower,mid,hock), (pastern,hock,ankle)):
        vec = top-bottom
        # A minimal swing on the local up axis avoids a twisting fur seam.
        q = UP.rotation_difference(vec.normalized()) @ rotation
        key(bone, frame, (top+bottom)*.5, q, (1,1,vec.length))
    key(paw, frame, ankle, qz(yaw) @ qy(toe))


def blink(t):
    return max(window(b-.061,b,b+.024,b+.127,t)
               for b in (1.13, 3.49, 8.87, 11.58, 15.93, 17.22, 21.58, 26.87, 29.45))


def performance(rig, ball, cams):
    root,neck,head,jaw,ears,tail,tailtip,legs,lids,tag = rig
    spin_axis = Vector((ROLL[1],-ROLL[0],0)).normalized()
    grip_q = qz(route(CONTACT)[2]) @ qy(PICK_PITCH)
    # Record the final orientation relative to the mouth so the seam cannot pop.
    hold = grip_q.inverted() @ Quaternion(spin_axis,rolling_ball(CONTACT)[1])
    for f in range(FRAMES):
        t = f/FPS
        x,y,yaw = route(t)
        stride, amp = gait(t)
        phase = math.tau*stride
        sniff = window(8.72,9.59,11.53,12.55,t)
        pick = smooth(15.47,CONTACT,t)*(1-smooth(CONTACT,17.68,t))
        settle = smooth(26.65,28.52,t)
        attentive = window(1.35,2.34,2.83,3.72,t)
        # Two pairs of short nasal draws with different amplitude, followed by a look up.
        draw = sum(a*math.exp(-((t-b)/.104)**2) for a,b in
                   ((.9,9.8),(1.,10.17),(.64,10.77),(.51,11.04)))
        breath = math.sin(3.24*t+.19*math.sin(t))
        bob = .013*amp*math.sin(2*phase-.39)
        shift = .012*amp*math.sin(phase+.3)
        root_z = bob+.0038*breath-.019*sniff-.047*pick
        facing = qz(yaw)
        body = Vector((x,y,root_z)) + facing @ (LEFT*shift)
        key(root,f,body,facing)
        # Look towards movement before the shoulders rotate. No procedural
        # offsets at grip closure: the pickup has a single solved pose.
        lead = route(t+.27)[2]-yaw
        search = window(12.5,13.95,15.48,16.83,t)
        head_yaw = (lead+.19*attentive+.047*sniff*math.sin(5.3*t)
                    +.13*search+.029*math.sin(2.25*t))*(1-pick)
        tilt = (.15*attentive+.13*window(27.31,28.08,28.84,29.59,t)
                +.028*amp*math.sin(phase-.55))*(1-pick)
        pitch = (.105+.028*breath+.024*amp*math.sin(2*phase-.92)
                 +.535*sniff+.025*draw+.47*search-.17*settle)
        pitch += (PICK_PITCH-pitch)*pick
        local_q = qz(head_yaw) @ qy(pitch) @ qx(tilt)
        hp = Vector((.373+.011*sniff+.009*draw, .036*math.sin(head_yaw),
                     .746-.282*sniff-.007*draw+.014*settle-.086*search-.55*bob))
        hp = hp.lerp(Vector((PICK_REACH,0,PICK_HEIGHT-root_z)), pick)
        key(head,f,hp,local_q)
        for lid in lids:
            lid.value = blink(t)
            lid.keyframe_insert('value',frame=f)
        opening = .043+.023*(1+math.sin(10.3*t))*amp
        opening *= 1-.9*sniff
        opening += (.414-opening)*smooth(15.59,16.71,t)
        opening -= .094*smooth(16.71,CONTACT,t)
        key(jaw,f,quat=qy(opening))
        base = Vector((.224,0,.542))
        delta = hp-base
        collar_pitch = math.atan2(delta.x,delta.z)
        neck_q = qy(collar_pitch) @ qx(-math.asin(delta.y/delta.length))
        key(neck,f,(base+hp)*.5,neck_q,(1,1,(delta.length+.149)/.42))
        key(tag,f,quat=qy(-collar_pitch+.18*amp*math.sin(2*phase-.35)) @
            qx(.17*amp*math.sin(phase-.25)+.031*breath))
        for j,ear in enumerate(ears):
            side = 2*j-1
            flick = .22*window(1.78+.09*j,1.92+.09*j,1.98+.09*j,2.18+.09*j,t)
            spread = .115+flick+.098*amp*(1+math.sin(2*phase-.9+.37*j))
            key(ear,f,quat=qx(side*spread) @ qy(-.66*pitch+.112*amp*math.sin(phase+.48*j)))
        wag_phase = 6.5*t+.58*math.sin(2.1*t)
        energy = .19+.29*attentive+.14*amp+.24*settle+.15*sniff
        key(tail,f,quat=qz(energy*math.sin(wag_phase)) @ qy(-.19+.18*amp+.20*settle+.08*breath))
        key(tailtip,f,quat=qz(.72*energy*math.sin(wag_phase-.92)) @ qy(.14*math.sin(wag_phase-.65)))
        for i,bones in enumerate(legs):
            pose_leg(f,i,bones,body,facing,stride,amp)
        head_pos = body + facing @ hp
        head_q = facing @ local_q
        if t < CONTACT:
            pos, spin = rolling_ball(t)
            ball_pos, ball_q = Vector(pos), Quaternion(spin_axis,spin)
        else:
            ball_pos = head_pos + head_q @ Vector(GRIP)
            ball_q = head_q @ hold
        key(ball,f,ball_pos,ball_q)
        shoot(cams,f,body,yaw,head_pos,head_q,ball_pos)


def loose_leaves():
    """A leaf catches the dog's eye. Later two paw strikes kick up litter."""
    from bl import mesh, obj
    from retriever_motion import ground

    leaf = surface('loose sugar maple',(.73,.18,.016),(.36,.055,.008),.63,52,.0005)
    vein = surface('maple ribs',(.55,.21,.038),(.29,.072,.012),.8,93,.0002)
    # Pointed lobes and a shallow fold along the midrib, in metres.
    half = [(-.043,0),(-.046,.022),(-.029,.017),(-.034,.043),
            (-.018,.035),(-.009,.054),(-.002,.03),(.016,.044),
            (.011,.015),(.037,.021),(.03,.009),(.062,0)]
    outline = half + [(x,-y) for x,y in reversed(half[1:-1])]
    pts = [(x,y,.002+.13*abs(y)+.003*math.sin(99*x)) for x,y in outline]
    pts.append((-.013,0,.001))
    faces = [(len(outline),(i+1)%len(outline),i) for i in range(len(outline))]
    blade = mesh('folded maple leaf',pts,faces,mat=leaf,smooth=False)

    def maple(name):
        o = obj(blade,name)
        pipe('petiole',[(-.078,.006,.003),(-.043,0,.005),pts[-1],(.054,0,.002)],
             [.0006,.001,.0008,.00016],vein,o,sides=6)
        for i in (3,5,7,-3,-5,-7):
            pipe('leaf vein',[pts[-1],pts[i]],[.00053,.00009],vein,o,sides=5)
        return o

    # Drift into the opening shot, then tip onto the lawn and come to rest.
    o = maple('first falling leaf')
    for f in range(100):
        t = f/FPS
        u = min(1., t/2.91)
        flutter = math.sin(t*8.9)
        damp = 1-smooth(.84,1.,u)
        p = (-2.99+2.08*u+.19*flutter*damp, -.72+1.81*u+.14*math.sin(t*5.8)*damp,
             .021+2.76*(1-u)+.031*flutter*damp)
        key(o,f,p,qz(8.3*u+1.2*math.sin(4*t)*damp) @ qy(.75*flutter*damp) @ qx(.42*math.cos(11*t)*damp))

    for event,leg in ((19.72,LEGS[0]),(21.52,LEGS[1])):
        # Use the actual lift-off frame, including the turn and stance width.
        start = next(f for f in range(round(event*FPS),round((event+.7)*FPS))
                     if foot((f-1)/FPS,leg)[-1] and not foot(f/FPS,leg)[-1])
        x,y,_,yaw,_,_ = foot((start-1)/FPS,leg)
        side = math.copysign(1.,leg[2])
        p = Vector((x,y,0)) + qz(yaw) @ Vector((.069,.071*side,0))
        travel = qz(yaw) @ Vector((-.205,.175*side,0))
        o = maple('leaf flicked by '+leg[0])
        for i in range(19):
            dt = min(i/FPS, .30)
            u = dt/.30
            slide = .09*(1-(1-(i-9)/9)**2) if i>9 else 0.
            loc = p + travel*(1.35*u-.35*u*u+slide)
            # Short ballistic hop, then friction on the turf.
            loc.z = .018+ground(loc.x,loc.y)+4.905*dt*(.30-dt)
            key(o,start+i,loc,qz(yaw+side*(2.2*u+slide)) @ qy(.97*math.sin(math.tau*u)))


def build(settings):
    sc = setup(settings)
    build_yard()
    loose_leaves()
    print('Yard built', flush=True)
    rig = dog(LEGS)
    print('Dog rig built', flush=True)
    performance(rig,ball_rig(),camera_rig(sc,settings))
    # Key interpolation linear between consecutive frames; no overshoot in feet.
    # Blender 4.3+ legacy actions API; 5.x layered action fallback.
    for action in bpy.data.actions:
        if hasattr(action,'fcurves'):
            curves=action.fcurves
        else:
            curves=[fc for layer in action.layers for strip in layer.strips
                    for bag in strip.channelbags for fc in bag.fcurves]
        for fc in curves:
            for k in fc.keyframe_points: k.interpolation='LINEAR'
    sc.frame_set(0)
    return sc


def frame_bounds(sc, cam, point, radius):
    """Conservative screen rectangle, using Blender's actual gate and shift."""
    p = cam.matrix_world.inverted() @ point
    assert -p.z-radius > cam.data.clip_start, (sc.frame_current, cam.name, p)
    corners = cam.data.view_frame(scene=sc)
    def interval(axis):
        v = [corner[axis]/-corner.z for corner in corners]
        lo, hi = min(v), max(v)
        # Bound all eight corners of a camera-aligned box around the subject.
        limits = [((p[axis]+dx)/(-p.z+dz)-lo)/(hi-lo)
                  for dx in (-radius,radius) for dz in (-radius,radius)]
        return min(limits), max(limits)
    return (*interval(0), *interval(1))


def check_composition(sc, cam, f, head, ball, portrait):
    def inside(label, point, radius, safe=False):
        bounds = frame_bounds(sc,cam,point,radius)
        x0,x1,y0,y1 = bounds
        left,right,bottom,top = (.07,.86,.18,.91) if safe else (.01,.99,.01,.99)
        assert left <= x0 and x1 <= right and bottom <= y0 and y1 <= top, (
            'framing',cam.name,f,label,bounds)
    if not portrait:
        if 450 <= f < 525:
            inside('tennis ball',ball,RADIUS)
        return
    nose = head @ Vector((.293,0,-.028))
    if f < 112 or 258 <= f < 377 or 450 <= f < 686 or f >= 770:
        inside('nose',nose,.054,True)
        inside('head',head.translation,.12)
    if 258 <= f < 377:
        inside('pumpkin',Vector((4.07,.6,.20)),.268)
    if 397 <= f < 686 or f >= 770:
        inside('tennis ball',ball,RADIUS,True)
    if 225 <= f < 258:
        inside('pumpkin rind',Vector((3.86,.6,.25)),.045,True)
    if 746 <= f < 770:
        inside('porch',Vector((-1.03,3.14,1.04)),.045)


def verify(sc, settings):
    """Inspect evaluated transforms on every frame, without invoking Cycles."""
    assert sc.frame_end-sc.frame_start+1 == FRAMES and sc.render.fps == FPS
    assert len(sc.timeline_markers) == len(CUTS)
    objects = bpy.data.objects
    assert sum(o.name.startswith('pumpkin ') and o.type == 'MESH'
               and not o.name.endswith('stem') for o in objects) >= 10
    strand_count = sum(len(o.data.curves) for o in objects if o.type == 'CURVES')
    assert strand_count >= 150000, strand_count
    head = objects['head pivot']
    ball = objects['lost tennis ball']
    last = None
    r = sc.render
    assert (r.resolution_x,r.resolution_y) == settings.size
    assert r.use_persistent_data == settings.persistent
    assert r.use_motion_blur == (settings.quality != 'preview')
    assert sc.cycles.use_denoising and sc.cycles.use_adaptive_sampling
    caps = set()
    framing_errors = {}
    for f in range(FRAMES):
        sc.frame_set(f)
        cam = sc.camera
        assert cam is not None and cam.name == active_camera(f), f
        assert np.all(np.isfinite(cam.matrix_world)) and cam.data.dof.focus_distance > .07, f
        for leg in LEGS:
            p = objects[leg[0]+' paw anchor'].matrix_world.translation
            expected = Vector(foot(f/FPS, leg)[:3])
            assert (p-expected).length < .0001, (f,leg[0],p,expected)
        p = ball.matrix_world.translation.copy()
        q = ball.matrix_world.to_quaternion()
        assert p.z >= RADIUS-.0001, (f,p.z)
        if f/FPS >= CONTACT:
            grip = head.matrix_world @ Vector(GRIP)
            assert (grip-p).length < .0001, (f,grip,p)
        if f == round(CONTACT*FPS):
            assert abs(p.z-RADIUS) < .0001
            assert (p-last[0]).length < .0001, 'ball jumped at pickup'
            assert abs(q.dot(last[1])) > .99999, 'seam jumped at pickup'
        last = (p,q)
        assert sc.cycles.samples == settings.samples(cam.name), (f,cam.name,sc.cycles.samples)
        caps.add(sc.cycles.samples)
        try:
            check_composition(sc,cam,f,head.matrix_world,p,settings.layout == 'vertical')
        except AssertionError as exc:
            framing_errors.setdefault(cam.name, []).append(str(exc))
    for shot, errors in framing_errors.items():
        print(shot, len(errors), 'first:', errors[0], 'last:', errors[-1], flush=True)
    assert not framing_errors, list(framing_errors)
    sc.frame_set(0)
    print(f'Checked {strand_count:,} strands, {len(sc.objects)} objects, '
          f'{len(CUTS)} shots and {FRAMES} frames. {settings.layout} {settings.quality} '
          f'{r.resolution_x}x{r.resolution_y} caps {sorted(caps)}. '
          'No render.',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--build-only',action='store_true',help='Save scene and validate without rendering.')
    ap.add_argument('--output',type=Path,default=ROOT/'build_retriever'/'retriever.blend')
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if not a.build_only:
        ap.error('Use --build-only to construct the film. Rendering is a separate explicit command.')
    settings = Settings.read(os.environ)
    sc = build(settings)
    verify(sc, settings)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.output.resolve()))

if __name__=='__main__': main()
