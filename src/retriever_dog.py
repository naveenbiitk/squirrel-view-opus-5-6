"""Anatomical meshes, skin details and curve grooms for the golden retriever.

All distances are metres. Body axes are +X forward, +Y left, +Z up.
Each anatomical loft carries its own groom, sampled from its actual skin.
"""
import math

import bpy
import numpy as np

from bl import material, mesh, obj
from retriever_assets import ellipsoid, joint, pipe, surface


# Dark guard hairs, midtones, sun-bleached tips, in linear RGB.
COATS = {
    'honey': ((.21,.079,.018), (.53,.265,.077), (.86,.61,.30)),
    'silk': ((.35,.18,.057), (.69,.46,.20), (.96,.81,.52)),
    'copper': ((.12,.037,.009), (.32,.125,.024), (.66,.355,.114)),
}


def hair_material(tone):
    mat, t = material('Retriever fibres / ' + tone)
    if t is None:
        return mat
    dark, mid, light = COATS[tone]
    info = t.n('ShaderNodeHairInfo')
    variation = t.ramp(info.outputs['Random'], [(0,dark), (.51,mid), (1,light)])
    # Darker at the follicle. Keep fibre-to-fibre variation along the length.
    shade = t.rng(info.outputs['Intercept'], 0., .55, .32, 1., smooth=True)
    hair = t.n('ShaderNodeBsdfHairPrincipled', model='CHIANG', parametrization='COLOR')
    t.put(hair.inputs['Color'], t.mix(shade, (*dark,1), variation))
    t.put(hair.inputs['Roughness'], .39)
    if hair.inputs.get('Radial Roughness') is not None:
        t.put(hair.inputs['Radial Roughness'], .49)
    t.n('ShaderNodeOutputMaterial', {0:hair})
    return mat


def groom(parent, points, triangles, count, length, flow, tone, seed, metric):
    """Area-weighted roots, interpolated normals and waves shared by nearby hairs.

    metric accounts for the nonuniform scaling of unit-length leg bones.
    Work in physical dimensions before converting curves back to bone space.
    """
    rng = np.random.default_rng(seed)
    verts = points * metric
    a,b,c = verts[triangles].transpose(1,0,2)
    fn = np.cross(b-a,c-a)
    area = np.linalg.norm(fn,axis=1)
    normals = np.zeros_like(verts)
    for column in triangles.T:
        np.add.at(normals,column,fn)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-10)

    idx = triangles[rng.choice(len(area),count,p=area/area.sum())]
    u,v = rng.random((2,count))
    u = np.sqrt(u)
    w = np.stack((1-u,u*(1-v),u*v),axis=1)[:,:,None]
    roots = (verts[idx]*w).sum(axis=1)
    normal = unit((unit(normals)[idx]*w).sum(axis=1))
    x,y,z = roots.T
    wave = np.sin(82*x + 61*z + 4*np.sin(36*y))[:,None]
    comb = np.broadcast_to(np.asarray(flow,float),roots.shape).copy()
    comb += .13*wave*np.array([.2,1,.48]) + rng.normal(0,.072,roots.shape)
    tangent = unit(comb - normal*(comb*normal).sum(axis=1,keepdims=True))
    side = np.cross(normal,tangent)
    # Longer furnishing under the tail, neck and chest. Short guard hairs on top.
    height = length * rng.uniform(.61,1.29,(count,1)) * (1+.13*wave)
    if length >= .028:
        height *= 1-.32*normal[:,2:3]
    curl = rng.normal(0,.046,(count,1)) + wave*.087
    strands = np.stack([
        roots-normal*.00038,
        roots+height*(.17*tangent+.19*normal),
        roots+height*(.44*tangent+.28*normal+curl*side),
        roots+height*(.72*tangent+.25*normal+curl*side*.46),
        roots+height*(.96*tangent+.14*normal-curl*side-.11*np.array([0,0,1])),
    ],axis=1) / metric
    data = bpy.data.hair_curves.new(parent.name+' coat')
    data.add_curves([5]*count)
    data.attributes['position'].data.foreach_set('vector',strands.astype(np.float32).ravel())
    radius = data.attributes.get('radius')
    if radius is None:
        radius = data.attributes.new('radius','FLOAT','POINT')
    widths = rng.uniform(.68,1.27,(count,1)) * (.00020 if length>.02 else .000115)
    radius.data.foreach_set('value',(widths*[1,.95,.76,.42,.06]).astype(np.float32).ravel())
    data.materials.append(hair_material(tone))
    hair = obj(data,parent.name+' fibres')
    hair.parent = parent


def loft(name, parent, profile, skin, count=0, length=.03, tone='honey',
         flow=(-1,0,-.45), vertical=False, rest=1., sides=36):
    """Smooth sections (axis, transverse center, radius A, radius B).

    Horizontal profiles vary in elevation, vertical ones in fore/aft position.
    Shared vertices across sections and end caps keep normals smooth.
    """
    knots = np.asarray(profile,float)
    # Catmull-Rom interpolation in section index keeps short transitions local.
    pad = np.vstack([knots[0],knots,knots[-1]])
    a,b,c,d = [pad[i:i+len(knots)-1] for i in range(4)]
    du = np.arange(4)[None,:,None]/4
    rings = (b[:,None,:] + .5*du*((c-a)[:,None,:] + du*(
        (2*a-5*b+4*c-d)[:,None,:] + du*(3*b-a-3*c+d)[:,None,:]))).reshape(-1,4)
    rings = np.vstack([rings,knots[-1]])
    axis,center,ra,rb = rings.T[:,:,None]
    theta = np.arange(sides)*math.tau/sides
    ca = np.maximum(ra,.0001)*np.cos(theta)
    cb = np.maximum(rb,.0001)*np.sin(theta)
    along = np.broadcast_to(axis,ca.shape)
    xyz = (center+ca,cb,along) if vertical else (along,ca,center+cb)
    points = np.stack(xyz,axis=2).reshape(-1,3)
    first = len(points)
    points = np.vstack([points,points[:sides].mean(axis=0),points[-sides:].mean(axis=0)])
    i = np.arange(first-sides)
    j = i//sides*sides+(i+1)%sides
    edge = np.arange(sides)
    nxt = (edge+1)%sides
    last = first-sides
    faces = np.vstack([np.c_[i,j,j+sides], np.c_[i,j+sides,i+sides],
                       np.c_[edge*0+first,nxt,edge],
                       np.c_[edge*0+first+1,last+edge,last+nxt]])
    part = obj(mesh(name,points,faces,mat=skin),name)
    part.parent = parent
    if count:
        seed = sum((k+1)*ord(ch) for k,ch in enumerate(name))
        groom(part,points,faces,count,length,flow,tone,seed,np.array([1.,1.,rest]))
    return part


def eyes(head, coat, leather):
    """Wet forward-facing eyes with arched, independently keyable eyelids."""
    iris = surface('warm umber iris',(.108,.041,.011),(.027,.009,.003),.16,180,.0001)
    globe = surface('limbal ring',(.012,.006,.003),None,.14,0,0)
    black = surface('wet pupil',(.002,.001,.0007),None,.065,0,0)
    controls = []
    for s in (-1,1):
        socket = joint('orbital socket',head,(.098,s*.073,.043))
        socket.rotation_euler.z = s*.70
        ellipsoid('corneal globe',(.024,.024,.024),globe,socket,seg=48,rings=32)
        ellipsoid('amber iris',(.0065,.0155,.0155),iris,socket,(.0188,0,0),seg=48)
        ellipsoid('pupil',(.0038,.0098,.0098),black,socket,(.0223,0,0),seg=48)
        for sign in (1,-1):
            def lid(blink):
                verts = []
                for row in range(10):
                    for col in range(33):
                        u = (col-16)/16
                        angle = math.asin(.97*u)
                        arch = (1-blink)*(.60 if sign>0 else -.46) - .045*blink
                        phi = arch+(sign*1.96-arch)*row/9
                        r = .0277
                        verts.append((r*math.cos(angle)*math.cos(phi),r*math.sin(angle),
                                      r*math.cos(angle)*math.sin(phi)))
                return verts
            faces = [(i,i+1,i+34,i+33) for i in range(9*33) if i%33!=32]
            if sign < 0:
                faces = [quad[::-1] for quad in faces]
            panel = obj(mesh('eyelid',lid(0),faces,mat=coat),'eyelid')
            panel.parent = socket
            panel.data.materials.append(leather)
            for poly in panel.data.polygons[:32]:
                poly.material_index = 1
            panel.shape_key_add(name='Open')
            block = panel.shape_key_add(name='Blink')
            for point,xyz in zip(block.data,lid(1)):
                point.co = xyz
            controls.append(block)
    return controls


def dog(legs_spec):
    gold = surface('sable undercoat',(.60,.329,.102),(.31,.13,.027),.86,18,.0015)
    pale = surface('cream undercoat',(.83,.63,.342),(.56,.33,.126),.91,23,.0012)
    dark = surface('auburn undercoat',(.42,.18,.044),(.191,.069,.014),.87,26,.0014)
    leather = surface('pigmented flew',(.028,.016,.010),(.007,.004,.003),.38,185,.0005)
    nose = surface('pebbled rhinarium',(.026,.021,.018),(.006,.004,.003),.28,390,.0013)
    black = surface('nostril recess',(.002,.001,.0006),None,.76,0,0)
    pink = surface('tongue',(.32,.065,.057),(.185,.032,.031),.39,96,.0006)
    root = joint('Retriever body root')
    # One skin from rump through waist to sternum; tuck under the abdomen.
    loft('thorax and hips',root,[
        (-.614,.536,.003,.004),(-.575,.527,.092,.098),
        (-.477,.517,.145,.168),(-.386,.526,.153,.179),
        (-.257,.55,.129,.149),(-.16,.537,.137,.162),
        (-.023,.503,.163,.201),(.126,.493,.17,.223),
        (.236,.490,.165,.228),(.318,.488,.137,.186),
        (.376,.490,.092,.130),(.412,.488,.002,.003)
    ],gold,72000,.046,sides=56)
    neck = loft('neck with ruff',root,[
        (-.21,.00,.056,.060),(-.149,.012,.141,.14),(-.069,.01,.168,.157),
        (.024,.01,.14,.145),(.101,0,.115,.111),(.176,0,.102,.097),(.21,0,.041,.04)
    ],pale,19400,.058,'silk',(.26,0,-1),vertical=True)
    collar = surface('oxblood leather',(.255,.019,.01),(.102,.006,.004),.48,73,.001)
    brass = surface('antique brass',(.63,.35,.086),None,.29,0,0,.84)
    for z,r,wire,mat in [(.044,.151,.017,collar),(.034,.164,.0016,pale),(.054,.164,.0016,pale)]:
        pipe('collar piping',[(.01+r*math.cos(a),r*math.sin(a),z)
                              for a in np.linspace(0,math.tau,81)],wire,mat,neck)
    tag = joint('tag swivel',neck,(.178,0,.044))
    pipe('tag ring',[(0,.013*math.cos(a),-.008+.013*math.sin(a))
                     for a in np.linspace(0,math.tau,33)],.0025,brass,tag)
    ellipsoid('brass ID disc',(.003,.024,.025),brass,tag,(0,0,-.043))
    head = joint('head pivot',root,(.37,0,.755))
    # Continuous forehead, pronounced stop and muzzle. Less hair at the eyes.
    loft('cranium and nasal bridge',head,[
        (-.157,.005,.002,.003),(-.132,.006,.077,.08),(-.077,.006,.112,.119),
        (-.014,.004,.118,.132),(.047,.001,.109,.126),(.086,-.002,.094,.11),
        (.111,-.003,.083,.092),(.139,-.013,.073,.067),(.168,-.022,.070,.057),
        (.213,-.024,.065,.054),(.257,-.032,.061,.05),(.284,-.032,.052,.045),
        (.304,-.028,.003,.003)
    ],gold,16300,.011,flow=(-1,0,-.22),sides=48)
    blink_controls = eyes(head,gold,leather)
    ellipsoid('nose',(.044,.054,.037),nose,head,(.293,0,-.028),seg=56,rings=32)
    pipe('philtrum',[(.331,0,-.042),(.317,0,-.061),(.294,0,-.074)],.0025,leather,head)
    jaw = joint('jaw hinge',head,(.053,0,-.072))
    # The rounded chin stays behind the ball when the mandible opens.
    loft('mandible',jaw,[
        (.001,-.012,.009,.006),(.04,-.021,.062,.033),(.109,-.027,.061,.03),
        (.161,-.028,.052,.025),(.192,-.022,.036,.019),(.208,-.014,.003,.003)
    ],pale,2400,.008,'silk')
    ellipsoid('lower lip',(.104,.058,.014),leather,jaw,(.111,0,-.006))
    ellipsoid('tongue',(.09,.043,.009),pink,jaw,(.116,0,.001))
    ellipsoid('mouth interior',(.087,.057,.025),leather,head,(.139,0,-.078))
    ears = []
    for s in (-1,1):
        nostril = ellipsoid('nostril',(.005,.013,.009),black,head,(.330,s*.025,-.026))
        nostril.rotation_euler.z = s*.37
        pipe('alar fold',[(.33,s*.016,-.021),(.329,s*.024,-.014),
                           (.322,s*.036,-.018),(.311,s*.046,-.029),
                           (.299,s*.05,-.037)],[.002,.0035,.004,.003,.0005],nose,head)
        pipe('lip margin',[(.091,s*.069,-.061),(.135,s*.068,-.084),
                            (.188,s*.065,-.088),(.239,s*.056,-.081),
                            (.276,s*.036,-.072),(.292,0,-.072)],
             [.003,.008,.01,.008,.006,.003],leather,head)
        ellipsoid('whisker pad',(.058,.034,.036),pale,head,(.224,s*.036,-.046))
        for k in range(8):
            x = .195+.017*(k%4)
            z = -.047+.013*(k//4)
            y = .036+.034*math.sqrt(1-((x-.224)/.058)**2-((z+.046)/.036)**2)
            ellipsoid('follicle',(.0017,.0018,.0017),dark,head,(x,s*y,z),seg=8,rings=6)
            pipe('vibrissa',[(x,s*y,z),(x+.005,s*(y+.022),z+.002),
                              (x-.005,s*(y+.054),z-.004),(x-.022,s*(y+.078-.005*(k%4)),z-.018)],
                 [.00051,.00039,.00026,.000045],pale,head,sides=6)
        ear = joint('floppy ear '+str(s),head,(-.054,s*.103,.071))
        panel = loft('dropped ear '+str(s),ear,[
            (-.231,-.074,.003,.003),(-.212,-.065,.044,.012),
            (-.167,-.051,.076,.018),(-.102,-.04,.081,.023),
            (-.038,-.026,.067,.034),(.006,-.018,.052,.026),(.024,-.017,.016,.008)
        ],dark,7400,.042,'copper',(-.28,0,-1),vertical=True)
        panel.location.y = s*.024
        ears.append(ear)
    tail = joint('tail base',root,(-.55,0,.56))
    loft('tail root',tail,[
        (-.286,.078,.027,.029),(-.24,.073,.047,.055),(-.14,.05,.057,.069),
        (-.04,.017,.069,.073),(.028,.001,.042,.053)
    ],gold,6900,.071,flow=(-1,0,-.95))
    tailtip = joint('tail plume articulation',tail,(-.23,0,.075))
    loft('tail feather',tailtip,[
        (-.363,.074,.001,.002),(-.305,.045,.022,.031),(-.234,.018,.032,.052),
        (-.141,-.001,.044,.067),(-.054,.002,.05,.06),(.039,0,.027,.034)
    ],pale,10600,.091,'silk',(-1,0,-1))
    legs = []
    for i,(name,*_) in enumerate(legs_spec):
        width = .086 if i<2 else .113
        upper = loft(name+' proximal muscle',None,[
            (-.62,0,.014,.015),(-.48,0,.054,.048),(-.25,0,width*.79,.057),
            (.14,0,width,.074),(.42,0,width*.93,.073),(.63,0,width*.68,.056),
            (.75,0,.017,.018)
        ],gold,4800,.033,'honey',(-.27,0,-1),vertical=True,rest=.245)
        lower = loft(name+' shank',None,[
            (-.63,0,.011,.012),(-.5,0,.037,.033),(-.22,0,.038,.037),
            (.16,0,.046,.04),(.399,0,.055,.048),(.54,0,.049,.044),(.64,0,.017,.018)
        ],gold,2600,.023,'honey',(-.54,0,-1),vertical=True,rest=.22)
        pastern = loft(name+' pastern',None,[
            (-.62,0,.032,.03),(-.32,0,.038,.034),(.11,0,.033,.033),
            (.48,0,.038,.034),(.66,0,.02,.021)
        ],pale,1150,.013,'silk',(-.2,0,-1),vertical=True,rest=.112)
        paw = joint(name+' paw anchor')
        loft(name+' metapodial pad',paw,[
            (-.048,-.001,.004,.004),(-.03,-.003,.041,.035),
            (.013,-.001,.052,.045),(.048,-.004,.049,.035),(.069,-.005,.008,.008)
        ],gold,1350,.012,flow=(1,0,-.43))
        ellipsoid(name+' main pad',(.044,.04,.012),leather,paw,(.001,0,-.038))
        for k in range(4):
            y = (k-1.5)*.026
            x = .065-.009*(k in (0,3))
            ellipsoid(name+' toe',(.031,.016,.026),gold,paw,(x,y,-.014))
            ellipsoid(name+' digital pad',(.02,.013,.009),leather,paw,(x-.006,y,-.041))
            nail = ellipsoid(name+' claw',(.013,.0065,.006),dark,paw,(x+.026,y,-.024))
            nail.rotation_euler.y = .36
        legs.append((upper,lower,pastern,paw))
    return root,neck,head,jaw,ears,tail,tailtip,legs,blink_controls,tag
