"""Blender objects for the cat's forelimbs, updated in place every frame with velocities for motion blur."""
from bl import *
from pawpose import Paw
def hair_bsdf(t, c, rough=.34, radial=.42):
    p = t.n('ShaderNodeBsdfHairPrincipled', model='CHIANG', parametrization='COLOR'); t.put(p.inputs['Color'], c)
    for k, v in (('Roughness', rough), ('Radial Roughness', radial), ('IOR', 1.45), ('Coat', 0.), ('Random Roughness', .3)): p.inputs[k].default_value = v
    return p
def ginger(t, h, bar, cream, ic, guard=None):
    """Ginger tabby along one hair: dusky root, bright orange middle, pale tip; `bar` turns it rust, `cream` fades it to the pale mitten and underside. h: per-hair chance."""
    base = t.ramp(h, [(0, (.42, .118, .022)), (.5, (.56, .178, .036)), (1, (.68, .262, .066))]); rust = t.ramp(h, [(0, (.120, .025, .0065)), (.6, (.185, .042, .0100)), (1, (.27, .072, .0180))]); pale = t.mix(h, (.70, .50, .31, 1), (.86, .70, .50, 1)); c = t.mix(cream, t.mix(bar, base, rust), pale)
    c = t.mix(t.rng(ic, .02, .40), t.hsv(c, .497, .80, .50), c); tip = t.m('MULTIPLY', t.rng(ic, .66, .98), t.rng(bar, 0, 1, .42, .08)); c = t.mix(tip, c, (.82, .48, .21, 1))
    return c if guard is None else t.mix(t.m('MULTIPLY', guard, t.rng(ic, .3, .8, 0, .55)), c, (.84, .70, .52, 1))
def fur_mat(name='fur'):
    m, t = material(name)
    if not t: return m
    hue, hz, hx = t.attr('hue'), t.attr('hz'), t.attr('hx'); ic = t.n('ShaderNodeHairInfo').outputs['Intercept']; belly = t.m('MULTIPLY', t.rng(hz, -.25, -.95, 0, .60, smooth=True), t.rng(hx, -.22, -.02, .55, 1.)); cream = t.m('MAXIMUM', t.rng(t.attr('mit'), 0, 1, 0, .90), belly)
    t.n('ShaderNodeOutputMaterial', {0: hair_bsdf(t, ginger(t, t.m('MINIMUM', hue, 1.), t.attr('band'), cream, ic, t.m('GREATER_THAN', hue, 1.2)))}); return m
def skin_mat():
    """Pink, finely pebbled pads; the skin under the coat takes the coat's own colour, so partings do not show."""
    m, t = material('pawskin')
    if not t: return m
    g = t.n('ShaderNodeAttribute', attribute_name='rest').outputs['Vector']; pad = t.rng(t.attr('pad'), .25, .75, smooth=True); n = t.noise(g, 260, 4, .6); v = t.n('ShaderNodeTexVoronoi', {'Vector': g, 'Scale': 1700.}, feature='DISTANCE_TO_EDGE').outputs[0]
    pink = t.mix(t.rng(n, .3, .7), (.60, .235, .205, 1), (.74, .355, .300, 1)); pink = t.hsv(pink, .5, t.rng(v, 0, .16, 1.12, 1.), t.rng(v, 0, .16, .84, 1.0)); coat = t.mix(t.attr('cream'), t.mix(n, (.20, .072, .024, 1), (.33, .135, .046, 1)), (.44, .27, .17, 1)); c = t.mix(pad, coat, pink); b = t.bump(t.rng(v, 0, .2), .00007, .6); b = t.bump(n, .00025, .4, b)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': t.rng(pad, 0, 1, .7, .44), 'Specular IOR Level': .4, 'Normal': b, 'Subsurface Weight': t.rng(pad, 0, 1, 0, .35), 'Subsurface Scale': .0022}); p.inputs['Subsurface Radius'].default_value = (1, .30, .18); t.n('ShaderNodeOutputMaterial', {0: p}); return m
def claw_mat():
    """Translucent horn: a pink quick shows through the root, the thin edges and the tip stay clear and pale."""
    m, t = material('claw')
    if not t: return m
    c = t.attr('c'); edge = t.rng(t.n('ShaderNodeLayerWeight', {0: .5}).outputs['Facing'], .15, .75, smooth=True); horn = t.ramp(c, [(0, (.62, .47, .37)), (.6, (.72, .60, .47)), (1, (.84, .77, .66))]); core = t.ramp(c, [(0, (.50, .17, .13)), (.42, (.52, .24, .17)), (.62, (.50, .37, .26)), (1, (.78, .69, .57))]); col = t.mix(edge, core, horn)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .20, 'Specular IOR Level': .55, 'Subsurface Weight': .45, 'Subsurface Scale': .0014}); p.inputs['Subsurface Radius'].default_value = (1, .6, .4); t.n('ShaderNodeOutputMaterial', {0: t.n('ShaderNodeMixShader', {0: t.rng(c, 0, 1, .10, .38), 1: p, 2: t.n('ShaderNodeBsdfTranslucent', {0: col})})}); return m

def curves_obj(name, n, k, rad, attrs, mat):
    cu = bpy.data.hair_curves.new(name); cu.add_curves([k] * n); a = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(rad, np.float32).ravel())
    for q, v in attrs.items(): b = cu.attributes.new(q, 'FLOAT', 'CURVE'); b.data.foreach_set('value', np.asarray(v, np.float32))
    cu.materials.append(mat); o = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(o); return o
def upd_curves(o, P):
    cu = o.data; cu.attributes['position'].data.foreach_set('vector', np.asarray(P, np.float32).ravel()); cu.update_tag(); o.update_tag()
def upd_mesh(o, V, vel=None):
    me = o.data; me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    if vel is not None: a = me.attributes.get('velocity') or me.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.asarray(vel, np.float32).ravel())
    me.update()

class Limb:
    """A pose tuple is (wrist, R, elbow, flex, splay, shoulder, claw). Skin and claws carry vertex velocities. Per-hair deformation blur is ruinously slow (every hair becomes a sheet), so the coat is cut at wrist and elbow
    and each piece is blurred rigidly with its bone: posed exactly at mid-shutter, swept by the object transform."""
    PARTS = (('hand', 1), ('fore', 0), ('upper', 17))
    def __init__(s, side):
        s.p = p = Paw(GEO + 'paw.npz', side); s.n = n = 'L' if side > 0 else 'R'; k = p.loc.shape[1]; s.skin = obj(mesh('paw' + n, p.V, p.F, None, dict(rest=p.V, pad=p.pad, cream=np.interp(p.V[:, 0], [.022, .038], [0, 1])), skin_mat())); s.claw = obj(mesh('claw' + n, p.CV, p.CF, None, dict(c=p.CC), claw_mat()))
        taper = np.array([1.0, .95, .66, .12]); r = np.interp(p.hx, [-.2, -.10, -.02, .03], [.000062, .000054, .000046, .000040]) * np.where(p.hue > 1.2, 1.2, 1); s.ix = [np.nonzero(m)[0] for m in (p.hx > -.002, (p.hx <= -.002) & (p.hx > -.106), p.hx <= -.106)]
        s.fur = [curves_obj(f'fur_{q}{n}', len(i), k, r[i, None] * taper[None], {a: getattr(p, a)[i] for a in ('hx', 'hz', 'hue', 'band', 'mit')}, fur_mat()) for (q, _), i in zip(s.PARTS, s.ix)]; s.parts = [s.skin, s.claw, *s.fur]
    def sweep(s, frames, poses, drive, quats):
        """poses[frame][-1, 0, +1]: pose tuples over the shutter -> transforms relative to mid-shutter, as f-curves."""
        L = [[] for _ in s.fur]; Q = [[] for _ in s.fur]
        for f in poses:
            B = []
            for q in f: s.p.bones(np.asarray(q[0], float), q[1], np.asarray(q[2], float), *q[3:]); B.append((s.p.rot, s.p.mid))
            for j, (_, b) in enumerate(s.PARTS):
                for Ro, c in B: L[j].append(c[b]); Q[j].append(Ro[b] @ B[1][0][b].T)                    # each piece turns about its own centre: Cycles blends place and turn separately, a far pivot would swing it out of its path
        for o, l, q in zip(s.fur, L, Q): drive(o, frames, np.array(l), quats(q))
    def set(s, a, b=None, h=None):
        """a, b = pose tuples at t and t+h: b gives velocities."""
        A = s.p.pose(*a); M = s.p.mid; vel = [None] * 2
        if b is not None: B = s.p.pose(*b); vel = [(y - x) / h for x, y in zip(A[:2], B)]
        upd_mesh(s.skin, A[0], vel[0]); upd_mesh(s.claw, A[1], vel[1])
        for o, i, (_, b) in zip(s.fur, s.ix, s.PARTS): upd_curves(o, A[2][i] - M[b])
    def show(s, on):
        for o in s.parts: o.hide_render = not on
