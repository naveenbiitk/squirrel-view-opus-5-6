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
from bl import material
from retriever_assets import build_yard, ellipsoid, pipe, joint, surface

FPS, FRAMES = 30, 900
ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(211)


def smooth(a,b,t):
    u=np.clip((t-a)/(b-a),0,1)
    return float(u*u*(3-2*u))


# Timed body position and heading in degrees; moves remain in front yard,
# across the walk, to the pumpkin and back. Never run through porch or patch.
# Root interpolation is C1; stop at sniff and pickup instead of sliding.
ROUTE = [
    (0.0,-1.58,1.80,-55),(2.3,-1.58,1.80,-55),(3.9,-1.58,1.80,-6),
    (6.2,.48,1.36,-8),(8.7,3.13,.60,0),(12.6,3.13,.60,0),
    (13.8,3.13,.60,-73),(15.7,3.18,-.74,-90),(17.3,3.18,-.74,-90),
    (19.0,3.18,-.74,-190),(22.0,.14,-.50,-210),
    (25.0,-1.58,1.80,-236),(27.1,-1.58,1.80,-290),
    (29.9667,-1.58,1.80,-290),
]

# Fore/hind leg positions (local +X forward); planted paws are broad and short.
LEGS=[('front L',.285,.15,.57,0.),('front R',.285,-.15,.57,.50),
      ('hind L',-.39,.145,.55,.50),('hind R',-.39,-.145,.55,0.)]


def route(t):
    for k in range(len(ROUTE)-1):
        a,b=ROUTE[k],ROUTE[k+1]
        if t<=b[0]:
            u=smooth(a[0],b[0],t)
            xy=(1-u)*np.array(a[1:3])+u*np.array(b[1:3])
            # tangent along path is used in running intervals but gaze may lead.
            return xy, math.radians((1-u)*a[3]+u*b[3])
    return np.array(ROUTE[-1][1:3]),math.radians(ROUTE[-1][3])


def rot(a):
    return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])


def gait(t):
    """World-space planting schedule: each pair of diagonal legs steps in turn.
    A constant stance foot follows terrain, not the animation's moving pelvis.
    Transitions fade stride excursion to zero outside move intervals."""
    spans=[(2.3,8.7,.48),(12.6,15.7,.48),(17.3,27.1,.48)]
    for a,b,cycle in spans:
        if a<=t<=b:
            amp=smooth(a,a+.45,t)*(1-smooth(b-.48,b,t))
            return a,b,cycle,amp
    return t,t,1.0,0.


def foot(t, leg):
    _,x,y,_,phase=leg
    a,b,cycle,amp=gait(t)
    xy,yaw=route(t)
    default=xy+rot(yaw)@np.array([x,y])
    if amp<=1e-6: return np.r_[default,.052]
    u=(t-a)/cycle+phase
    n=math.floor(u)
    frac=u-n
    # stance 0–.62; swing .62–1. Foot anchor is the nominal location at mid-stance.
    t0=np.clip(a+(n-phase+.31)*cycle,a,b)
    t1=np.clip(t0+cycle,a,b)
    p0,h0=route(t0); p1,h1=route(t1)
    f0=p0+rot(h0)@np.array([x,y])
    f1=p1+rot(h1)@np.array([x,y])
    f=(frac-.62)/.38
    if f<=0: p=f0; z=.052
    else:
        f=min(f,1.0); blend=f*f*(3-2*f)
        p=(1-blend)*f0+blend*f1; z=.052+.11*math.sin(math.pi*f)
    return np.r_[(1-amp)*default+amp*p,.052+amp*(z-.052)]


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


def align_z(a,b):
    v=Vector(b)-Vector(a)
    return (Vector(a)+Vector(b))*.5,v.to_track_quat('Z','Y'),v.length


def fur_color():
    mat,t=material('retriever golden coat fibres')
    if t is not None:
        p=t.n('ShaderNodeBsdfHairPrincipled',model='CHIANG',parametrization='COLOR')
        info=t.n('ShaderNodeHairInfo')
        c=t.ramp(info.outputs['Random'],[(0,(.27,.12,.029)),(.40,(.52,.27,.075)),(.8,(.74,.51,.23)),(1,(.92,.77,.47))])
        t.put(p.inputs['Color'],c)
        p.inputs['Roughness'].default_value=.42
        p.inputs['Radial Roughness'].default_value=.54
        t.n('ShaderNodeOutputMaterial',{0:p})
    return mat


def fur(o,r,n,length,flow=(-1,0,-.3),seed=8):
    """Real tapered hair curves follow the body, avoiding furry eyeballs/pads.
    Groom on each anatomical mass, local geometry parented to that mass."""
    g=np.random.default_rng(seed)
    u=g.normal(0,1,(n,3)); u/=np.linalg.norm(u,axis=1,keepdims=True)
    r=np.array(r); p=u*r
    normal=u/r; normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    v=np.array(flow)[None,:]-.12*g.normal(0,1,(n,3))
    v-=normal*(v*normal).sum(1,keepdims=True)
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
    l=g.uniform(.50,1.45,(n,1))*length
    P=np.stack([p-normal*.0006,p+normal*l*.28+v*l*.16,
                p+normal*l*.43+v*l*.48,p+normal*l*.30+v*l*.91],1)
    c=bpy.data.hair_curves.new(o.name+' groom'); c.add_curves([4]*n)
    c.attributes['position'].data.foreach_set('vector',np.asarray(P,np.float32).ravel())
    rad=c.attributes.get('radius') or c.attributes.new('radius','FLOAT','POINT')
    rad.data.foreach_set('value',np.tile([.00065,.00048,.00026,.00004],n).astype(np.float32))
    c.materials.append(fur_color())
    hair=bpy.data.objects.new(o.name+' hair',c)
    bpy.context.scene.collection.objects.link(hair); hair.parent=o
    return hair


def dog():
    gold=surface('golden retriever coat',(.72,.46,.18),(.36,.18,.044),.87,19,.007)
    pale=surface('cream feathering',(.78,.63,.34),(.46,.29,.105),.92,17,.007)
    dark=surface('darker ears',(.47,.23,.053),(.24,.102,.023),.9,28,.005)
    nose=surface('nose and lip leather',(.022,.016,.013),(.005,.004,.003),.35,55,.004)
    eye=surface('deep brown iris',(.08,.035,.011),None,.16,0,0)
    pupil=surface('black wet pupils',(.006,.004,.002),None,.09,0,0)
    red=surface('oxblood collar',(.28,.016,.012),(.14,.01,.008),.56,18,.003)
    metal=surface('brass identity tag',(.62,.36,.08),None,.31,0,0,.75)
    root=joint('Retriever body root')
    parts=[]
    def mass(name,r,p,mat,groom=0,ln=.025,par=root,flow=(-1,0,-.3)):
        o=ellipsoid(name,r,mat,par,p); parts.append(o)
        if groom: fur(o,r,groom,ln,flow,seed=len(parts)*71)
        return o
    mass('ribcage',(.365,.166,.235),(0,0,.52),gold,5200,.034)
    mass('deep chest',(.23,.175,.25),(.245,0,.505),pale,2500,.055,flow=(0,0,-1))
    mass('tapered loin',(.245,.138,.168),(-.30,0,.54),gold,2800,.035)
    mass('round croup',(.19,.155,.197),(-.43,0,.51),gold,1600,.033)
    # neck is steered from shoulder to head each frame.
    neck=mass('neck with ruff',(.145,.148,.21),(.33,0,.62),pale,2600,.062,flow=(0,0,-1))
    head=joint('head pivot',root,(.37,0,.755))
    mass('broad retriever skull',(.162,.113,.135),(0,0,0),gold,3000,.016,par=head)
    mass('brow stop',(.105,.102,.099),(.095,0,.015),gold,800,.014,par=head)
    mass('muzzle bridge',(.145,.079,.071),(.166,0,-.035),gold,1200,.012,par=head,flow=(1,0,-.1))
    jaw=joint('jaw hinge',head,(.053,0,-.072))
    mass('lower jaw',(.126,.067,.035),(.098,0,-.030),pale,350,.009,par=jaw)
    mass('black nose',(.052,.067,.042),(.292,0,-.031),nose,par=head)
    for s in [-1,1]:
        mass('lip line',(.105,.014,.018),(.171,s*.069,-.079),nose,par=head)
        mass('eye globe',(.038,.022,.032),(.060,s*.104,.054),eye,par=head)
        mass('pupil',(.020,.012,.021),(.083,s*.119,.056),pupil,par=head)
        # broad dropped ear with feathering, not upright squirrel ears.
    ears=[]
    for s in [-1,1]:
        ear=joint('floppy ear '+str(s),head,(-.055,s*.104,.06))
        o=mass('folded pinna '+str(s),(.085,.037,.151),(-.032,s*.023,-.096),dark,1700,.054,par=ear,flow=(0,0,-1))
        o.rotation_euler.y=.26
        ears.append(ear)
    collar=pipe('leather collar',[(.34,.127*math.cos(a),.66+.128*math.sin(a)) for a in np.linspace(0,2*math.pi,45)],.018,red,root)
    tag=mass('round brass tag',(.012,.041,.045),(.37,0,.51),metal,par=root)
    tail=joint('tail base',root,(-.55,0,.56))
    mass('tail plume base',(.18,.065,.085),(-.13,0,.065),gold,1300,.073,par=tail)
    tailtip=joint('tail plume articulation',tail,(-.23,0,.075))
    o=mass('tail plume taper',(.16,.054,.072),(-.10,0,.015),pale,1800,.075,par=tailtip)
    o.rotation_euler.y=.30
    tailmid=mass('tail tip',(.115,.037,.04),(-.235,0,.038),gold,570,.048,par=tailtip)
    legs=[]
    for i,(name,x,y,z,_) in enumerate(LEGS):
        upper=mass(name+' shoulder/thigh',(.083 if i<2 else .113,.08,.5),(0,0,0),gold,
                   1000,.029,par=None,flow=(0,0,-1))
        lower=mass(name+' shin',(.052,.048,.5),(0,0,0),gold,
                   700,.023,par=None,flow=(0,0,-1))
        paw=joint(name+' paw anchor')
        mass(name+' rounded paw',(.078,.055,.046),(.019,0,.0),gold,450,.014,par=paw)
        for k in range(4):
            mass(name+' toe '+str(k),(.029,.016,.025),(.068,(k-1.5)*.025,-.012),gold,60,.008,par=paw)
            mass(name+' nail '+str(k),(.015,.008,.009),(.089,(k-1.5)*.025,-.018),nose,par=paw)
        mass(name+' main pad',(.048,.039,.014),(.005,0,-.036),nose,par=paw)
        legs.append((upper,lower,paw))
    return root,neck,head,jaw,ears,tail,tailtip,legs


def setup():
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    sc=bpy.context.scene
    sc.frame_start,sc.frame_end=0,FRAMES-1
    sc.render.fps=FPS
    scale=int(os.getenv('FILM_SCALE','1'))
    sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1920*scale,1080*scale,100
    sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=64; sc.cycles.use_denoising=True
    sc.cycles.max_bounces=8; sc.cycles.diffuse_bounces=4; sc.cycles.glossy_bounces=4
    sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=.40
    sc.view_settings.view_transform='AgX'
    # Soft warm afternoon sun + physically motivated sky, not flat uniform light.
    world=bpy.data.worlds.new('suburban autumn sky'); sc.world=world; world.use_nodes=True
    nt=world.node_tree; bg=nt.nodes.get('Background')
    sky=nt.nodes.new('ShaderNodeTexSky'); sky.sky_type='NISHITA'
    sky.sun_elevation=math.radians(32); sky.sun_rotation=math.radians(-115)
    sky.sun_size=math.radians(1.9); sky.sun_intensity=1.0
    if hasattr(sky,'sun_disc'): sky.sun_disc=False
    sky.altitude=.18; sky.air_density=1.0; sky.dust_density=.65
    nt.links.new(sky.outputs[0],bg.inputs[0]); bg.inputs['Strength'].default_value=.45
    sun=bpy.data.lights.new('late afternoon sun','SUN'); sun.energy=1.6; sun.angle=.075
    o=bpy.data.objects.new('sunlight',sun); sc.collection.objects.link(o)
    o.rotation_euler=Vector((.55,.73,-.53)).to_track_quat('-Z','Y').to_euler()
    return sc


def camera(name,lens):
    d=bpy.data.cameras.new(name); d.lens=lens; d.sensor_width=36
    d.clip_start=.018; d.clip_end=100
    d.dof.use_dof=True; d.dof.aperture_fstop=5.6
    o=bpy.data.objects.new(name,d); bpy.context.scene.collection.objects.link(o)
    return o


def cam_key(cam,frame,position,look,fstop=None):
    if cam.name != active_camera(frame): return
    p=Vector(position); q=(Vector(look)-p).to_track_quat('-Z','Y')
    key(cam,frame,p,q); d=cam.data
    d.dof.focus_distance=max(.08,(Vector(look)-p).length)
    d.dof.keyframe_insert('focus_distance',frame=frame)
    if fstop:
        d.dof.aperture_fstop=fstop; d.dof.keyframe_insert('aperture_fstop',frame=frame)


CUTS=[(0,'porch establishing'),(112,'dog eye view'),(258,'pumpkin macro'),
      (377,'dog eye view'),(450,'pickup close'),(525,'tracking return'),
      (686,'dog eye view'),(770,'homecoming')]

def active_camera(f):
    return next(n for k,n in reversed(CUTS) if f>=k)

def build():
    sc=setup(); build_yard(); print('Yard built',flush=True)
    root,neck,head,jaw,ears,tail,tailtip,legs=dog(); print('Dog rig built',flush=True)
    tennis=surface('worn tennis ball felt',(.48,.60,.036),(.29,.37,.015),.98,90,.003)
    seam=surface('tennis ball cotton seam',(.84,.82,.60),None,.95,0,0)
    ball=joint('lost tennis ball')
    ellipsoid('fuzzy ball',(.034,.034,.034),tennis,ball)
    pipe('curved ball seam',[(.0345*math.sin(a)*math.cos(.55*math.sin(2*a)),
         .0345*math.sin(a)*math.sin(.55*math.sin(2*a)),.0345*math.cos(a))
         for a in np.linspace(0,2*math.pi,65)],.0015,seam,ball)
    cams={n:camera(n,l) for n,l in [('porch establishing',43),('dog eye view',22),
                                     ('pumpkin macro',43),('pickup close',46),('tracking return',39),('homecoming',50)]}
    # Cut on action and gaze. Eye camera remains behind nose, pitched at gaze,
    # so muzzle and paw glimpses sell physical POV, not a drone glide.
    cuts=CUTS
    for f,n in cuts:
        m=sc.timeline_markers.new(n,frame=f); m.camera=cams[n]
    sc.camera=cams[cuts[0][1]]
    qz=lambda a:Quaternion((0,0,1),a)
    qy=lambda a:Quaternion((0,1,0),a)
    qx=lambda a:Quaternion((1,0,0),a)
    contact=508/FPS
    # Sample every frame: no faceted camera/head motion at shutter midpoints.
    for f in range(FRAMES):
        if f%150==0: print('Baking frame',f,flush=True)
        t=f/FPS; xy,yaw=route(t); a,b,cycle,amp=gait(t)
        stride=(t-a)/cycle; bob=.013*amp*math.sin(4*math.pi*stride)
        sniff=smooth(8.76,9.45,t)*(1-smooth(11.5,12.55,t))
        pickup=smooth(15.75,contact,t)*(1-smooth(contact,17.55,t))
        settle=smooth(26.8,28.6,t)
        rootz=bob-.022*sniff-.034*pickup
        key(root,f,(xy[0],xy[1],rootz),qz(yaw))
        # Lower the neck for a genuine ground pickup. Mouth coordinate:
        # head + R_y(pitch) @ (.286, 0, -.108).
        pitch=.16+.55*sniff+.83*pickup-.25*settle
        hp=np.array([.37+.10*sniff+.115*pickup,0,
                     .755-.285*sniff-.444*pickup+.025*settle])
        # at contact, mouth centre is .034 m above grass (solve exactly)
        if pickup>0:
            aimed_pitch=.99
            z_at_contact=.034+.286*math.sin(aimed_pitch)+.108*math.cos(aimed_pitch)+.034
            hp[2]=(1-pickup)*(.755-.285*sniff+.025*settle)+pickup*z_at_contact
        key(head,f,hp,qy(pitch))
        # Active jaw opening as the ball approaches; holding angle thereafter.
        open_angle=.42*smooth(15.7,contact,t)-.15*smooth(contact,17.35,t)
        key(jaw,f,quat=qy(open_angle))
        # neck reaches down with head, not disconnected.
        nloc,nq,nlen=align_z((.235,0,.55),hp)
        key(neck,f,nloc,nq,(1,1,max(.34,nlen+.14)/.42))
        for j,ear in enumerate(ears):
            s=1 if j else -1
            k=.16*amp*math.sin(2*math.pi*stride+j*.7)+.05*math.sin(t*4+j)
            key(ear,f,quat=qx(s*(.15+k))@qy(.12*math.sin(2*math.pi*stride+j)*amp))
        wag=.37*math.sin(t*6.5)*(.45+.55*sniff+.4*settle)
        key(tail,f,quat=qz(wag)@qy(-.12+.16*math.sin(t*3.3)))
        key(tailtip,f,quat=qz(.28*math.sin(t*6.5-.8)))
        for i,((upper,lower,paw),leg) in enumerate(zip(legs,LEGS)):
            _,x,y,z,_=leg
            sh=np.r_[xy+rot(yaw)@np.array([x,y]),z+rootz]
            ft=foot(t,leg)
            # Knee/elbow bends opposite (front elbow rearward; hind knee forward).
            mid=(sh+ft)*.5
            mid[:2]+=rot(yaw)@np.array([(-.052 if i<2 else .105)*(.78+amp*.22),0])
            ul,uq,us=align_z(mid,sh); ll,lq,ls=align_z(ft,mid)
            key(upper,f,ul,uq,(1,1,us+.055)); key(lower,f,ll,lq,(1,1,ls+.045))
            key(paw,f,ft,qz(yaw))
        mouthlocal=hp+np.array(qy(pitch)@Vector((.286,0,-.108)))
        mxy=xy+rot(yaw)@mouthlocal[:2]
        carried=(mxy[0],mxy[1],rootz+mouthlocal[2])
        # Ball lies exactly below the final mouth position; rolls on turf
        # before the dog retrieves it. Subsequent movement is mouth-relative.
        atxy,atyaw=route(contact)
        pick_hp=np.array([.485,0,.034+.286*math.sin(.99)+.108*math.cos(.99)+.034])
        pick_m=pick_hp+np.array(qy(.99)@Vector((.286,0,-.108)))
        pickxy=atxy+rot(atyaw)@pick_m[:2]
        rolling=1-smooth(12.8,15.3,t)
        ballpos=(pickxy[0]+.68*rolling,pickxy[1]-.16*rolling,.034)
        if t>=contact: ballpos=carried
        if t<contact: key(ball,f,ballpos,qx(rolling*20))
        else: key(ball,f,ballpos,qz(yaw)@qy(pitch))
        # POV: camera between two canine eyes, just forward of brow.
        hlo=hp+np.array(qy(pitch)@Vector((.15,0,.108)))
        eye=np.r_[xy+rot(yaw)@hlo[:2],rootz+hlo[2]]
        ahead=np.r_[rot(yaw)@np.array([1.,0]),0.]
        side=np.r_[rot(yaw)@np.array([0,1.]),0.]
        look=eye+ahead*2.3+np.array([0,0,-.29-.90*sniff-.85*pickup+.60*settle])
        cam_key(cams['dog eye view'],f,eye,look,5.6)
        center=np.r_[xy,.55+rootz]
        cam_key(cams['porch establishing'],f,(-3.85+.22*t,-.85+.14*t,1.52-.12*t),center+[.45,0,.08],5.0)
        cam_key(cams['pumpkin macro'],f,(3.3+.18*(t-8.6),-1.20+.08*(t-8.6),.54+.025*(t-8.6)),(3.78,.61,.37),7.1)
        cam_key(cams['pickup close'],f,(4.65,-2.1+.055*(t-15),.48),(.19+xy[0],xy[1]-.27,.29),5.6)
        cam_key(cams['tracking return'],f,center-ahead*.35-side*2.12+[0,0,.36],center+ahead*.18,5.6)
        cam_key(cams['homecoming'],f,(-3.5,-.62+.065*(t-25.6),1.12),center+[.19,0,.13],5.0)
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


def verify(sc):
    """No-render structural checks at shot boundaries and representative frames."""
    assert sc.frame_end-sc.frame_start+1==900 and sc.render.fps==30
    assert len(sc.timeline_markers)==8
    assert bpy.data.objects.get('Retriever body root') and bpy.data.objects.get('lost tennis ball')
    assert len([x for x in bpy.data.objects if x.name.startswith('pumpkin ') and not x.name.endswith('stem')])>=10
    assert any(o.type=='CURVES' for o in bpy.data.objects)
    dogroot=bpy.data.objects['Retriever body root']
    for f in (0,112,177,258,315,377,450,508,525,686,770,899):
        sc.frame_set(f); bpy.context.view_layer.update()
        assert sc.camera is not None and sc.camera.name==active_camera(f), (f,sc.camera.name)
        assert np.all(np.isfinite(dogroot.matrix_world))
        for name in ('front L','front R','hind L','hind R'):
            p=bpy.data.objects[name+' paw anchor'].matrix_world.translation
            assert p.z>=.050-1e-5, (f,name,p.z)
        assert bpy.data.objects['lost tennis ball'].matrix_world.translation.z>=.024, f
    sc.frame_set(508); bpy.context.view_layer.update()
    mouth=bpy.data.objects['head pivot'].matrix_world @ Vector((.286,0,-.108))
    ball=bpy.data.objects['lost tennis ball'].matrix_world.translation
    assert (mouth-ball).length<.0001, ('ball pickup separation', (mouth-ball).length)
    assert abs(ball.z-.034)<.0001, ('ball pickup height',ball.z)
    # Confirm the ball did not teleport from a distant location to the mouth.
    sc.frame_set(507); bpy.context.view_layer.update()
    prior=bpy.data.objects['lost tennis ball'].matrix_world.translation
    assert (prior-ball).length < .005, ('pickup frame discontinuity',(prior-ball).length)
    sc.frame_set(0)
    print('BUILD-ONLY VALIDATED:',len(sc.objects),'objects;',len(bpy.data.actions),
          'animations;',len(sc.timeline_markers),'camera cuts; 900 frames at 30fps. No render.',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--build-only',action='store_true',help='Save scene and validate without rendering.')
    ap.add_argument('--output',type=Path,default=ROOT/'build_retriever'/'retriever.blend')
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if not a.build_only:
        ap.error('Use --build-only to construct the film. Rendering is a separate explicit command.')
    sc=build(); verify(sc)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.output.resolve()))

if __name__=='__main__': main()
