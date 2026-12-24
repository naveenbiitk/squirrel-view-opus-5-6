"""Procedural geometry for Retriever View. Metres, Z-up. No external assets."""
import math
import bpy
import numpy as np
from mathutils import Vector
from bl import mesh, obj, material

RNG = np.random.default_rng(83)


def surface(name, base, dark=None, rough=.7, grain=16, relief=.015,
            metallic=0, emission=0):
    """Layered colour variation and physical microtexture at world scale."""
    m, t = material(name)
    if t is None:
        return m
    tex = t.n('ShaderNodeTexCoord').outputs['Object']
    n = t.noise(tex, grain, 4, .65)
    c = t.mix(n, (*dark, 1), (*base, 1)) if dark else (*base, 1)
    b = t.bump(t.noise(tex, grain * 7, 2), relief, .24) if relief else None
    ins = {'Base Color': c, 'Roughness': rough, 'Metallic': metallic}
    if b is not None:
        ins['Normal'] = b
    if emission:
        ins['Emission Color'] = (*base, 1)
        ins['Emission Strength'] = emission
    p = t.n('ShaderNodeBsdfPrincipled', ins)
    t.n('ShaderNodeOutputMaterial', {0: p})
    m.diffuse_color = (*base, 1)
    return m


def box(name, p, d, mat, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    o = bpy.context.object
    o.name = name
    o.dimensions = d
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel:
        b = o.modifiers.new('soft construction edges', 'BEVEL')
        b.width = bevel
        b.segments = 2
        o.modifiers.new('weighted highlights', 'WEIGHTED_NORMAL')
    return o


def ellipsoid(name, r, mat, parent=None, p=(0,0,0), seg=32, rings=20):
    """Quads around poles; local dimensions are baked for fur root sampling."""
    v = []
    for j in range(rings+1):
        phi = math.pi*j/rings
        for i in range(seg):
            theta = 2*math.pi*i/seg
            v.append((r[0]*math.sin(phi)*math.cos(theta),
                      r[1]*math.sin(phi)*math.sin(theta), r[2]*math.cos(phi)))
    f = [(j*seg+i,j*seg+(i+1)%seg,(j+1)*seg+(i+1)%seg,(j+1)*seg+i)
         for j in range(rings) for i in range(seg)]
    # latitude goes top->bottom so flip face direction
    o = obj(mesh(name, v, np.array(f)[:,::-1], mat=mat), name)
    o.parent = parent
    o.location = p
    return o


def joint(name, parent=None, p=(0,0,0)):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    o.location = p
    o.empty_display_size = .04
    return o


def pipe(name, points, radii, mat, parent=None, sides=12):
    """Tapered bent tube, for stems, curved branches and dog tail."""
    pts = np.asarray(points,float)
    radii = np.broadcast_to(radii, len(pts))
    V = []
    for i,p in enumerate(pts):
        d = pts[min(len(pts)-1,i+1)]-pts[max(0,i-1)]
        d /= max(1e-9,np.linalg.norm(d))
        a = np.cross(d,(0,1,0))
        if np.linalg.norm(a) < .1:
            a = np.cross(d,(1,0,0))
        a /= np.linalg.norm(a)
        b = np.cross(d,a)
        V.extend(p + radii[i]*(math.cos(t)*a+math.sin(t)*b)
                 for t in np.arange(sides)*2*math.pi/sides)
    F = [(i*sides+j,i*sides+(j+1)%sides,(i+1)*sides+(j+1)%sides,(i+1)*sides+j)
         for i in range(len(pts)-1) for j in range(sides)]
    o = obj(mesh(name,V,F,mat=mat), name)
    o.parent = parent
    return o


def roof(name, cx, y, width, depth, eave, ridge, mat, trim):
    """Two extruded roof planes, ridge parallel to depth, front gable."""
    for side in [-1,1]:
        dx = width/2
        rise = ridge-eave
        o = box(name+' sloped shingles '+str(side),
                (cx+side*dx/2,y,(eave+ridge)/2),
                (math.hypot(dx,rise),depth,.095), mat, .01)
        o.rotation_euler.y = side*math.atan2(rise,dx)
        for yy in [y-depth/2+.015,y+depth/2-.015]:
            f = box(name+' sloping fascia',(cx+side*dx/2,yy,(eave+ridge)/2-.055),
                    (math.hypot(dx,rise),.09,.13),trim,.005)
            f.rotation_euler.y = side*math.atan2(rise,dx)
    box(name+' ridge',(cx,y,ridge+.055),(.15,depth,.10),mat,.025)


def gable(name,cx,y,half,base,top,mat):
    # triangle facing toward yard (-Y)
    me=bpy.data.meshes.new(name)
    me.from_pydata([(cx-half,y,base),(cx+half,y,base),(cx,y,top)],[],[(0,1,2)])
    me.materials.append(mat); me.update(); return obj(me,name)


def facade_window(x,y,z,w,h,trim,glass,shutter):
    box('sash casing',(x,y,z),(w+.16,.105,h+.17),trim,.015)
    box('blue reflected window',(x,y-.064,z),(w,.035,h),glass,.008)
    box('sash rail',(x,y-.094,z),(w,.035,.065),trim,.004)
    box('sash mullion',(x,y-.095,z),(.042,.035,h),trim,.003)
    for s in [-1,1]:
        box('louver shutter',(x+s*(w*.5+.25),y+.005,z),(.36,.06,h+.02),shutter,.009)
        for k in range(10):
            slat=box('shutter louver',(x+s*(w*.5+.25),y-.039,z-h*.43+k*h*.095),
                     (.31,.035,.036),shutter)
            slat.rotation_euler.x=.27
    box('stone window sill',(x,y-.11,z-h/2-.072),(w+.28,.21,.09),trim,.012)


def main_house():
    siding=surface('cream clapboard',(.63,.58,.47),(.41,.37,.29),.74,20,.005)
    trim=surface('aged ivory paint',(.88,.85,.72),(.70,.67,.55),.66,35,.002)
    roofmat=surface('weathered graphite asphalt',(.085,.093,.10),(.024,.029,.036),.95,19,.026)
    plinth=surface('foundation brick',(.36,.23,.18),(.18,.105,.084),.91,12,.015)
    door=surface('painted deep sage',(.105,.20,.16),(.045,.095,.084),.49,14,.003)
    glass=surface('blue sky glazing',(.095,.19,.26),(.045,.07,.08),.18,3,0,.28,.06)
    porch=surface('warm gray decking',(.36,.32,.26),(.19,.15,.11),.84,13,.005)
    y=4.7
    box('house body',(0,y+2.3,2.68),(9.0,4.6,5.36),siding)
    box('foundation',(0,y+2.3,.20),(9.05,4.65,.40),plinth)
    # horizontal lap boards cast honest, tiny shadows
    for k in range(32):
        z=.48+.15*k
        o=box('cedar lap board',(0,y-.025,z),(9.02,.075,.166),siding,.007)
        o.rotation_euler.x=.08
    for x in [-4.47,4.47]:
        box('white corner boards',(x,y-.055,2.8),(.17,.10,5.15),trim,.012)
    gable('front triangular gable',0,y-.025,4.5,5.35,7.0,siding)
    roof('main roof',0,y+2.3,9.55,5.05,5.35,7.02,roofmat,trim)
    # front porch shelter with low gable + real decking and steps
    box('porch foundation',(0,3.78,.12),(5.72,1.78,.24),plinth,.02)
    for j in range(13):
        box('porch board',(0,2.99+j*.125,.27),(5.74,.119,.055),porch,.004)
    for j in range(2):
        box('entry step',(0,2.78-.28*j,.15-.065*j),(1.85,.34,.12),porch,.015)
    for x in [-2.55,2.55]:
        box('porch post',(x,3.15,1.66),(.16,.16,2.76),trim,.015)
        box('post base',(x,3.15,.39),(.29,.29,.23),trim,.018)
        box('post capital',(x,3.15,2.93),(.27,.27,.14),trim,.014)
    for s in [-1,1]:
        for j in range(8):
            box('porch railing spindle',(s*(1.1+.18*j),3.13,.69),(.042,.045,.67),trim,.005)
        box('handrail',(s*1.82,3.13,1.06),(1.52,.11,.085),trim,.009)
    roof('porch roof',0,3.76,6.05,2.2,3.08,3.83,roofmat,trim)
    gable('porch pediment',0,2.64,2.93,3.08,3.8,siding)
    # door and brass hardware
    box('entry casing',(0,y-.10,1.46),(1.38,.16,2.35),trim,.025)
    box('front door',(0,y-.215,1.44),(1.11,.085,2.20),door,.018)
    for x in [-.26,.26]:
        for z in [.82,1.46]:
            box('recessed door panel',(x,y-.265,z),(.40,.013,.46),door,.026)
        box('door window',(x,y-.271,2.05),(.40,.020,.44),glass,.012)
    brass=surface('aged brass',(.42,.24,.07),None,.34,0,0,.8)
    ellipsoid('knob',(.045,.040,.045),brass,p=(.43,y-.31,1.26))
    # picture window / upper story
    for x in [-3.43,3.43]:
        facade_window(x,y-.065,1.81,1.11,1.44,trim,glass,door)
    for x in [-2.85,0,2.85]:
        facade_window(x,y-.065,4.3,1.08,1.13,trim,glass,door)
    # wreath of dried foliage on the door
    leafm=[surface('wreath rust',(.32,.075,.012)),surface('wreath saffron',(.64,.29,.035)),
           surface('wreath olive',(.16,.22,.055))]
    for i in range(45):
        a=i*2*math.pi/45
        o=ellipsoid('autumn wreath leaf',(.075,.025,.038),leafm[i%3],
                    p=(.28*math.cos(a),y-.34,1.78+.28*math.sin(a)),seg=10,rings=6)
        o.rotation_euler.y=-a+.4*math.sin(i)
    return trim, roofmat


def batched_leaves(name, leaves, mats):
    """One mesh, individual leaf polygons with per-face seasonal colour."""
    V=[]; F=[]; colors=[]
    # a pointed seven-lobed maple-ish outline with curled central vein
    outline=[(0,0),(-.26,.22),(-.53,.35),(-.15,.39),(-.33,.63),
             (-.11,.56),(0,1),(.11,.56),(.33,.63),(.15,.39),(.53,.35),(.26,.22)]
    for p,d,n,size,color in leaves:
        d=np.array(d,float); d/=max(np.linalg.norm(d),1e-9)
        n=np.array(n,float); n/=max(np.linalg.norm(n),1e-9)
        side=np.cross(d,n)
        if np.linalg.norm(side)<.01: side=np.cross(d,(1,0,0))
        side/=np.linalg.norm(side); n=np.cross(side,d)
        start=len(V)
        V.extend(np.array(p)+size*(a*side+b*d+.085*math.sin(b*math.pi)*n) for a,b in outline)
        V.append(np.array(p)+.39*size*d+.055*size*n)
        F.extend([(start+j,start+(j+1)%len(outline),start+len(outline)) for j in range(len(outline))])
        colors.extend([color]*len(outline))
    o=obj(mesh(name,V,F,mat=mats[0]),name)
    for m in mats[1:]: o.data.materials.append(m)
    o.data.polygons.foreach_set('material_index',np.array(colors,dtype=np.int32))
    return o


def pumpkin(name,p,r,h,mat,stem,phase):
    """Ribbed pumpkin with flattened shoulders and a woody hooked stem."""
    n, rings=64,32; V=[]
    for j in range(rings+1):
        a=math.pi*j/rings
        for i in range(n):
            t=2*math.pi*i/n
            q=r*(1+.105*math.cos(10*t+phase))
            V.append((p[0]+q*math.sin(a)*math.cos(t),p[1]+q*math.sin(a)*math.sin(t),
                      p[2]+h/2+h/2*math.cos(a)-.065*h*math.sin(a)**8))
    F=[(j*n+i,(j+1)*n+i,(j+1)*n+(i+1)%n,j*n+(i+1)%n)
       for j in range(rings) for i in range(n)]
    o=obj(mesh(name,V,F,mat=mat),name)
    x,y,z=p; pipe(name+' woody stem',[(x,y,z+h*.98),(x+.012,y,z+h+.06),(x+.035,y+.009,z+h+.10)],
                 [.025,.019,.013],stem)
    return o


def garden():
    orange=[surface('pumpkin ochre',(.63,.13,.012),(.31,.05,.005),.54,22,.009),
            surface('pumpkin vermilion',(.80,.22,.022),(.46,.08,.005),.61,22,.01),
            surface('heirloom golden squash',(.67,.43,.13),(.37,.22,.06),.68,20,.008)]
    stem=surface('dried pumpkin stalk',(.22,.19,.075),(.068,.09,.035),.8,30,.01)
    vine=surface('green vine',(.12,.21,.045),(.04,.07,.012),.82,15,.005)
    mulch=surface('patch soil',(.12,.06,.027),(.047,.022,.009),.98,17,.045)
    box('pumpkin patch soil',(4.63,1.15,-.012),(2.65,2.28,.04),mulch,.09)
    # hero fruit is near the dog's sniff, patches are spaced behind
    points=[(4.07,.60,.01,.26,.36),(4.68,1.18,.01,.31,.43),(5.21,.50,.01,.20,.27),
            (5.36,1.72,.01,.26,.39),(4.18,1.89,.01,.18,.24),(4.89,2.04,.01,.15,.22),
            (-1.54,2.89,.30,.20,.27),(1.55,2.89,.30,.24,.33),
            (-1.88,3.34,.30,.15,.23),(2.08,3.36,.30,.14,.20)]
    for i,(x,y,z,r,h) in enumerate(points): pumpkin('pumpkin %02d'%i,(x,y,z),r,h,orange[i%3],stem,i*.82)
    for i in range(6):
        x=3.8+i*.31; y=1.44+.26*math.sin(i)
        pipe('twisting ground vine',[(x-.31,y-.13,.034),(x,y,.05),(x+.3,y+.13,.055)],
             [.012,.009,.007],vine)
    leaves=[]
    for i in range(32):
        xy=RNG.uniform([3.7,.45],[5.8,2.15])
        a=RNG.uniform(0,6.28)
        leaves.append(((xy[0],xy[1],RNG.uniform(.045,.16)),(math.cos(a),math.sin(a),.22),(0,0,1),
                       RNG.uniform(.14,.26),0))
    batched_leaves('broad sprawling vine leaves',leaves,[vine])


def lawn_and_street(trim,roofmat):
    lawn=surface('sunny lawn',(.16,.24,.065),(.065,.12,.024),.9,4,.04)
    gray=surface('worn concrete',(.46,.44,.39),(.32,.31,.28),.94,21,.015)
    asphalt=surface('street asphalt',(.105,.115,.115),(.055,.065,.065),.96,30,.012)
    box('lawn foundation',(0,0,-.11),(38,32,.22),lawn)
    box('walk to porch',(0,-1.45,.006),(1.66,8.2,.028),gray,.015)
    for y in np.arange(-5.1,2.5,1.25):
        box('walk expansion seam',(0,y,.022),(1.64,.012,.005),asphalt)
    box('public sidewalk',(0,-5.62,.012),(38,1.2,.04),gray)
    box('curb',(0,-6.46,.035),(38,.18,.15),gray,.018)
    box('asphalt road',(0,-9.65,-.03),(38,6.30,.075),asphalt)
    box('driveway',(-5.9,-.45,.008),(2.7,10.2,.035),gray)
    # fence at edge; horizontal rails and beveled topped vertical pickets
    for x in [-7.6,7.2]:
        for y in np.linspace(-3.7,5.8,38):
            box('white picket',(x,y,.54),(.066,.11,1.07),trim,.014)
        for z in [.34,.80]:
            box('yard fence rail',(x,1.0,z),(.09,9.65,.08),trim,.006)
    for i,cx in enumerate([-14.0,14.1]):
        s=surface('neighbor siding '+str(i),(.37,.45,.46) if i==0 else (.58,.44,.33))
        box('neighbor house',(cx,7,1.92),(6.8,5.2,3.85),s)
        gable('neighbor gable',cx,4.38,3.4,3.84,5.15,s)
        roof('neighbor roof',cx,7,7.3,5.65,3.83,5.14,roofmat,trim)
        for dx in [-1.65,1.65]:
            facade_window(cx+dx,4.36,1.8,1.0,1.2,trim,roofmat,s)
    # true grass geometry in front of the dog, sparse deterministic distant lawn.
    mats=[surface('grass dark',(.083,.16,.026)),surface('grass sunlit',(.20,.32,.075)),
          surface('dry blade tips',(.37,.35,.11))]
    V=[];F=[];ix=[]
    for p in RNG.uniform([-7.4,-5.0],[7.0,4.2],(25000,2)):
        x,y=p
        if abs(x)<.85 or x<-4.52 or (3.4<x<5.97 and .02<y<2.32) or (abs(x)<2.9 and y>2.67): continue
        for q in range(3):
            a=RNG.uniform(0,6.28); s=np.array([math.cos(a),math.sin(a),0.])
            h=RNG.uniform(.035,.098); base=np.array([x,y,.002])+RNG.uniform(-.018,.018,3)*[1,1,0]
            bend=np.array([-s[1],s[0],0])*RNG.uniform(.01,.06)
            j=len(V); V.extend([base-s*.007,base+s*.007,base+bend*.35+s*.005+[0,0,h*.60],
                                 base+bend+[0,0,h],base+bend*.35-s*.005+[0,0,h*.60]])
            F.append((j,j+1,j+2,j+3,j+4)); ix.append(int(RNG.choice(3,p=[.38,.54,.08])))
    # mesh utility handles polygons of uniform size
    o=obj(mesh('individually bent turf blades',V,F,mat=mats[0]),'turf blades')
    for m in mats[1:]: o.data.materials.append(m)
    o.data.polygons.foreach_set('material_index',np.array(ix,np.int32))
    # autumn litter around walk and tree
    colors=[surface('leaf copper',(.40,.12,.025)),surface('leaf red',(.32,.045,.017)),
            surface('leaf yellow',(.67,.37,.055)),surface('leaf old olive',(.25,.26,.059))]
    leaves=[]
    for i in range(2300):
        x,y=RNG.uniform([-7.4,-5.0],[7.0,3.0]); a=RNG.uniform(0,6.28)
        if (3.45<x<6 and .05<y<2.35) or (x<-4.55 and abs(y)<4.8): continue
        if abs(x)<.8 and RNG.random()<.75: continue
        z=.032 if abs(x)<.85 else .012
        leaves.append(((x,y,z),(math.cos(a),math.sin(a),.06),(0,0,1),RNG.uniform(.055,.14),int(RNG.integers(4))))
    batched_leaves('scattered maple leaves on lawn',leaves,colors)
    return colors


def shade_tree(x,y,height,colors,seed):
    g=np.random.default_rng(seed)
    bark=surface('maple bark',(.15,.095,.057),(.065,.039,.02),.95,18,.025)
    pipe('maple trunk',[(x,y,0),(x-.08,y+.02,height*.32),(x+.14,y,height*.64),(x+.03,y,height*.89)],
         [.24,.19,.105,.018],bark,sides=22)
    leaves=[]
    for j in range(15):
        az=j*2.39996
        b=np.array([x,y,height*(.48+.23*g.random())])
        tip=b+np.array([math.cos(az),math.sin(az),.5+g.random()*.6])*height*.25
        mid=(b+tip)*.5+[0,0,.08]
        pipe('maple branch',[b,mid,tip],[.067,.038,.009],bark)
        # real individual leaves instead of coloured spheres: overlapping branch clusters
        for k in range(240):
            offset=g.normal(0,.35,3)*[1.6,1.6,.8]; p=tip+offset
            a=g.uniform(0,6.28)
            leaves.append((p,(math.cos(a),math.sin(a),g.uniform(-.7,.7)),(0,0,1),
                           g.uniform(.14,.28),int(g.choice(4,p=[.33,.18,.35,.14]))))
    batched_leaves('seasonal canopy %d'%seed,leaves,colors)


def build_yard():
    trim,roof=main_house()
    colors=lawn_and_street(trim,roof)
    garden()
    shade_tree(-3.1,-1.0,6.0,colors,40)
    shade_tree(6.1,2.55,5.5,colors,41)
    shade_tree(-9.1,2.0,7.4,colors,42)
    shade_tree(9.6,-2.9,6.5,colors,43)
