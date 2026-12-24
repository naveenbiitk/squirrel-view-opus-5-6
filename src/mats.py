"""Shared shaders, all procedural. Meshes made by stage.Kit carry g = a grain coordinate in metres (x along the board, shifted at random for every board) and c = a random number per board."""
from bl import *

def _out(t, s): t.n('ShaderNodeOutputMaterial', {0: s})
def _ob(t): return t.n('ShaderNodeTexCoord').outputs['Object']
def _g(t): return t.n('ShaderNodeAttribute', attribute_name='g').outputs['Vector']
def _pr(t, col, rough, normal=None, **k):
    i = {'Base Color': (*col, 1) if isinstance(col, tuple) and len(col) == 3 else col, 'Roughness': rough}
    if normal is not None: i['Normal'] = normal
    i.update({q.replace('_', ' '): v for q, v in k.items()}); return t.n('ShaderNodeBsdfPrincipled', i)
def _vor(t, v, scale, feature='F1', rnd=1.): return t.n('ShaderNodeTexVoronoi', {'Vector': v, 'Scale': scale, 'Randomness': rnd}, feature=feature).outputs
def _facing(t): return t.m('ABSOLUTE', t.n('ShaderNodeVectorMath', {0: t.n('ShaderNodeNewGeometry').outputs['Normal'], 1: t.n('ShaderNodeNewGeometry').outputs['Incoming']}, operation='DOT_PRODUCT').outputs['Value'])
def _schlick(t, f0): return t.m('MULTIPLY_ADD', t.m('POWER', t.m('SUBTRACT', 1., _facing(t)), 5.), 1 - f0, f0)

def snow(name='snow', sparkle=1., bump=1., depth=.022, sss=1.):
    """Fresh snow. depth: how far light travels inside (m); red dies first, so what comes through is blue. The attribute `bare` (0..1) lets dark wet ground show where wheels and shovels have been.
    Glitter: a coat of facets with random normals whose size keeps pace with the distance, so a crystal is never much smaller than a pixel; the facets answer only near the mirror direction of a lamp."""
    m, t = material(name)
    if not t: return m
    ob = _ob(t); far = t.n('ShaderNodeCameraData').outputs['View Distance']; soft = t.noise(t.scl(ob, (1, 1.6, 1)), 5.5, 3, .5); clod = t.noise(ob, 48, 3, .6); grain = t.noise(ob, 520, 2, .7); near = t.rng(far, .6, 6., 1, 0); mid = t.rng(far, 5., 28., 1, .15)
    b = t.bump(soft, .012 * bump, t.m('MULTIPLY', mid, .55)); b = t.bump(clod, .0050 * bump, t.m('MULTIPLY', mid, .65), b); b = t.bump(grain, .0013 * bump, t.m('MULTIPLY', near, .9), b)
    col = t.mix(t.rng(clod, .3, .7), (.84, .885, .93, 1), (.90, .935, .965, 1)); i = {'Base Color': col, 'Roughness': .62, 'Specular IOR Level': .28, 'Normal': b}
    if sparkle:
        lod = t.m('POWER', 2., t.m('FLOOR', t.m('LOGARITHM', t.m('MAXIMUM', t.m('DIVIDE', far, .35), 1.), 2.))); v = _vor(t, ob, t.m('DIVIDE', 1050., lod))[1]; r = t.n('ShaderNodeSeparateColor', {0: v}).outputs[2]
        tilt = t.n('ShaderNodeVectorMath', {0: v, 1: (.5, .5, .5)}, operation='SUBTRACT').outputs[0]; nr = t.n('ShaderNodeVectorMath', {0: t.n('ShaderNodeVectorMath', {0: t.scl(tilt, (1.7, 1.7, 1.7)), 1: t.n('ShaderNodeNewGeometry').outputs['Normal']}, operation='ADD').outputs[0]}, operation='NORMALIZE').outputs[0]
        i.update({'Coat Weight': t.m('MULTIPLY', t.m('GREATER_THAN', r, .80), t.rng(far, 4., 17., min(sparkle, 1.), 0)), 'Coat Roughness': .10, 'Coat IOR': 1.6, 'Coat Normal': nr})
    if sss: i.update({'Subsurface Weight': sss, 'Subsurface Radius': (.62, .84, 1.), 'Subsurface Scale': depth, 'Subsurface Anisotropy': .3})
    p = t.n('ShaderNodeBsdfPrincipled', i); w = t.attr('bare'); q = t.noise(ob, 3.1, 5, .68); k = t.rng(t.m('ADD', w, t.m('MULTIPLY', t.m('SUBTRACT', q, .5), 1.3)), .52, .72, smooth=True)
    wet = _pr(t, t.mix(clod, (.018, .020, .024, 1), (.060, .062, .066, 1)), t.rng(q, .35, .65, .22, .7), b); _out(t, t.n('ShaderNodeMixShader', {0: t.m('MULTIPLY', k, t.m('GREATER_THAN', w, .001)), 1: p, 2: wet})); return m

def glass(name='glass', frost=0., tall=True):
    """A thin pane: what is behind it, plus the mirror image of both its faces; no refraction, so light passes without noise. frost: ice ferns grown from the edges (uv = 0..1 over the pane; geo_set.py draws them)."""
    m, t = material(name)
    if not t: return m
    f = _schlick(t, .04); s = t.n('ShaderNodeMixShader', {0: t.m('DIVIDE', t.m('MULTIPLY', f, 2.), t.m('ADD', f, 1.)), 1: t.n('ShaderNodeBsdfTransparent', {0: (.95, .975, .965, 1)}), 2: t.n('ShaderNodeBsdfGlossy', {0: (1, 1, 1, 1), 'Roughness': .012})})
    if frost:
        k = t.img('frost_tall.png' if tall else 'frost_square.png', t.n('ShaderNodeUVMap').outputs[0], 'Non-Color', 'Cubic', 'EXTEND'); b = t.bump(k, .0006, .8); ice = t.n('ShaderNodeMixShader', {0: .62, 1: _pr(t, (.80, .87, .93), .35, b, Specular_IOR_Level=.5), 2: t.n('ShaderNodeBsdfTranslucent', {0: (.82, .90, .96, 1), 1: b})}); s = t.n('ShaderNodeMixShader', {0: t.m('MULTIPLY', t.m('POWER', k, .85), .92 * frost), 1: s, 2: ice})
    _out(t, s); return m

def ice(name='ice'):
    """Clear ice of the icicles, milky along the core; lets shadow rays pass."""
    m, t = material(name)
    if not t: return m
    ob = _ob(t); b = t.bump(t.noise(t.scl(ob, (1, 1, .35)), 90, 3), .0016, .6); g = t.n('ShaderNodeBsdfGlass', {'Color': (.93, .97, 1, 1), 'Roughness': .03, 'IOR': 1.31, 'Normal': b}); d = _pr(t, (.78, .86, .93), .3, b)
    s = t.n('ShaderNodeMixShader', {0: t.rng(t.noise(t.scl(ob, (1, 1, .2)), 60, 3), .5, .75, .06, .45), 1: g, 2: d}); _out(t, t.n('ShaderNodeMixShader', {0: t.m('MULTIPLY', t.n('ShaderNodeLightPath').outputs['Is Shadow Ray'], .8), 1: s, 2: t.n('ShaderNodeBsdfTransparent')})); return m

def paint(name='paint', colour=(.72, .72, .69), rough=.42, wear=.35):
    """Brushed oil paint on boards: faint brush marks along the grain, a little dirt."""
    m, t = material(name)
    if not t: return m
    g = _g(t); br = t.noise(t.scl(g, (6, 260, 260)), 1., 3, .6); d = t.noise(_ob(t), 7, 5, .62); c = t.attr('c')
    col = t.hsv((*colour, 1), .5, 1, t.m('ADD', t.rng(d, .3, .7, 1 - .28 * wear, 1 + .08 * wear), t.rng(c, 0, 1, -.05, .05))); b = t.bump(br, .0004, .6); b = t.bump(d, .0008, .25, b); _out(t, _pr(t, col, t.rng(d, .3, .7, rough + .1, rough), b)); return m
def clapboard(name='clapboard', colour=(.155, .205, .262)): return paint(name, colour, .55, .7)
def metal(name='metal', colour=(.62, .63, .64), rough=.4, metallic=0.):
    m, t = material(name)
    if not t: return m
    _out(t, _pr(t, colour, rough, t.bump(t.noise(_ob(t), 60, 3), .0004, .4), Metallic=metallic)); return m

def wood(name='wood', colour=(.30, .17, .085), rough=.45, coat=0., contrast=1.):
    """Sawn and planed boards: growth rings cut lengthwise, pores, tone per board."""
    m, t = material(name)
    if not t: return m
    g = _g(t); c = t.attr('c'); w = t.noise(t.scl(g, (1.1, 9, 9)), 1., 2); rings = t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY_ADD', w, 46., t.m('MULTIPLY', c, 20.)))); pore = t.noise(t.scl(g, (22, 900, 900)), 1., 2, .6); k = t.m('ADD', t.m('MULTIPLY', rings, .55), t.m('MULTIPLY', pore, .6))
    a = np.array(colour); col = t.mix(k, (*np.clip(a * (1 - .42 * contrast), 0, 1), 1), (*np.clip(a * (1 + .30 * contrast), 0, 1), 1)); col = t.hsv(col, t.rng(c, 0, 1, .492, .508), t.rng(c, 0, 1, 1.1, .85), t.rng(t.m('FRACT', t.m('MULTIPLY', c, 7.3)), 0, 1, 1 - .25 * contrast, 1 + .18 * contrast))
    b = t.bump(pore, .0003, .6); b = t.bump(rings, .0003, .35, b); _out(t, _pr(t, col, t.rng(pore, .3, .7, rough + .12, rough), b, Coat_Weight=coat, Coat_Roughness=.14)); return m

def shingles(name='shingles'):
    m, t = material(name)
    if not t: return m
    ob = _ob(t); c = t.attr('c'); n = t.noise(ob, 300, 3, .7); _out(t, _pr(t, t.hsv(t.mix(n, (.022, .023, .027, 1), (.085, .085, .092, 1)), .5, 1, t.rng(c, 0, 1, .7, 1.3)), .9, t.bump(n, .0015, .8))); return m
def asphalt(name='asphalt'):
    m, t = material(name)
    if not t: return m
    ob = _ob(t); n = t.noise(ob, 170, 3, .7); _out(t, _pr(t, t.mix(n, (.014, .015, .018, 1), (.062, .064, .070, 1)), t.rng(t.noise(ob, 1.3, 4), .4, .6, .3, .8), t.bump(n, .003, .8))); return m
def concrete(name='concrete'):
    m, t = material(name)
    if not t: return m
    ob = _ob(t); n = t.noise(ob, 140, 4, .65); q = t.noise(ob, 2.6, 5, .6); _out(t, _pr(t, t.hsv(t.mix(n, (.19, .185, .175, 1), (.34, .335, .32, 1)), .5, 1, t.rng(q, .3, .7, .7, 1.1)), .88, t.bump(n, .0016, .7))); return m
def brick(name='brick', scale=1.):
    m, t = material(name)
    if not t: return m
    x = t.n('ShaderNodeSeparateXYZ', {0: _ob(t)}).outputs; v = t.n('ShaderNodeCombineXYZ', {0: t.m('ADD', x[0], x[1]), 1: x[2]}); br = t.n('ShaderNodeTexBrick', {'Vector': v, 'Color1': (.23, .072, .045, 1), 'Color2': (.115, .045, .034, 1), 'Mortar': (.36, .34, .31, 1), 'Scale': 1., 'Mortar Size': .006, 'Mortar Smooth': .2, 'Bias': 0., 'Brick Width': .215, 'Row Height': .075}).outputs
    n = t.noise(_ob(t), 95, 4, .65); b = t.bump(br[1], .006, -.8); b = t.bump(n, .002, .6, b); _out(t, _pr(t, t.hsv(br[0], .5, 1, t.rng(n, .3, .7, .7, 1.25)), .88, b)); return m
def plaster(name='plaster', colour=(.60, .53, .42)):
    """Painted inner walls: roller stipple."""
    m, t = material(name)
    if not t: return m
    ob = _ob(t); _out(t, _pr(t, t.hsv((*colour, 1), .5, 1, t.rng(t.noise(ob, 1.7, 3), .3, .7, .94, 1.04)), .82, t.bump(t.noise(ob, 340, 3, .6), .0006, .5))); return m

def fabric(name='blanket', a=(.36, .030, .026), b=(.030, .075, .042), line=(.70, .60, .42), pitch=.105, hair=False):
    """Woollen tartan, or plain cloth when pitch = 0. Threads are drawn one by one (1.3 mm twill), so it holds a few centimetres from the lens; hair = the nap standing on it, which takes the same pattern."""
    m, t = material(name)
    if not t: return m
    ob = _ob(t); q = t.n('ShaderNodeSeparateXYZ', {0: ob}).outputs; u, v = t.m('MULTIPLY_ADD', q[2], .35, q[0]), t.m('MULTIPLY_ADD', q[2], .35, q[1]); wob = t.noise(ob, 30, 3)
    if pitch:
        def sett(w): f = t.m('FRACT', t.m('DIVIDE', t.m('MULTIPLY_ADD', wob, .004, w), pitch)); return t.ramp(f, [(0, a), (.40, b), (.44, a), (.475, line), (.505, a), (.54, b), (.94, a)], 'CONSTANT')
        su, sv = sett(u), sett(v)
    else: su = sv = (*a, 1)
    tw = t.m('FRACT', t.m('MULTIPLY', t.m('ADD', u, v), 1 / .0026)); over = t.m('GREATER_THAN', tw, .5); col = t.mix(.5 if hair else over, su, sv)
    th = lambda w, f: t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', w, math.pi / f))); h = t.mix(over, th(v, .0013), th(u, .0013)); fz = t.noise(ob, 900, 3, .7); col = t.hsv(col, .5, 1, t.m('MULTIPLY', t.rng(h, 0, 1, .62, 1.12), t.rng(fz, .3, .7, .72, 1.2)) if not hair else t.rng(t.noise(ob, 700, 2), .3, .7, .9, 1.7))
    n = t.bump(h, .0005, .9); n = t.bump(fz, .0004, .7, n); _out(t, _pr(t, col, .92, None if hair else n, Specular_IOR_Level=.15, Sheen_Weight=.35, Sheen_Roughness=.45)); return m

def bark(name='bark', colour=(.105, .088, .072)):
    """Furrowed grey-brown bark; uv.y runs along the limb in metres, so the furrows follow it. Fine twigs come out plain."""
    m, t = material(name)
    if not t: return m
    ob = _ob(t); x = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeUVMap').outputs[0]}).outputs; v = t.n('ShaderNodeCombineXYZ', {0: t.m('MULTIPLY', x[0], 1.), 1: t.m('MULTIPLY', x[1], 4.), 2: 0.}); rd = t.noise(t.scl(ob, (30, 30, 5.5)), 1., 4, .6, .6); f = t.noise(ob, 140, 4, .7); k = t.rng(rd, .36, .60); a = np.array(colour)
    col = t.mix(k, (*(a * .30), 1), (*(a * 1.35), 1)); col = t.hsv(col, .5, t.rng(f, .3, .7, 1.1, .7), t.rng(f, .3, .7, .75, 1.25)); b = t.bump(k, .016, .9); b = t.bump(f, .003, .7, b); _out(t, _pr(t, col, .9, b, Specular_IOR_Level=.25)); return m

def needles(name='needles', a=(.010, .030, .014), b=(.038, .085, .034)):
    """Evergreen foliage; c = tint, uv.y = 0 at the foot of a needle, 1 at its tip."""
    m, t = material(name)
    if not t: return m
    c = t.attr('c'); y = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeUVMap').outputs[0]}).outputs[1]; col = t.hsv(t.mix(t.m('MULTIPLY_ADD', y, .6, t.m('MULTIPLY', c, .4)), (*a, 1), (*b, 1)), t.rng(c, 0, 1, .485, .52), 1, t.rng(c, 0, 1, .7, 1.35))
    _out(t, t.n('ShaderNodeMixShader', {0: .22, 1: _pr(t, col, .45, Specular_IOR_Level=.4), 2: t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, .49, 1.1, 1.5)})})); return m

def lit_window(name='lit_window', colour=(1., .56, .22), strength=1.9):
    """Drawn curtains with a lamp somewhere behind them; uv = 0..1 over the window, c = how brightly the room is lit."""
    m, t = material(name)
    if not t: return m
    x = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeUVMap').outputs[0]}).outputs; c = t.attr('c'); u = t.m('ADD', x[0], t.m('MULTIPLY', t.m('SINE', t.m('MULTIPLY', x[1], 2.2)), .012)); fold = t.noise(t.n('ShaderNodeCombineXYZ', {0: t.m('MULTIPLY', u, 26.), 1: t.m('MULTIPLY', x[1], .7), 2: t.m('MULTIPLY', c, 9.)}), 1., 2, .5)
    gap = t.rng(t.m('ABSOLUTE', t.m('SUBTRACT', u, .5)), .055, .075, 1, 0); lamp = t.m('EXPONENT', t.m('MULTIPLY', t.m('ADD', t.m('POWER', t.m('SUBTRACT', x[0], .62), 2.), t.m('MULTIPLY', t.m('POWER', t.m('SUBTRACT', x[1], .45), 2.), .8)), -4.5))
    e = t.m('MULTIPLY', t.m('MULTIPLY_ADD', lamp, .75, .35), t.m('ADD', t.rng(fold, .3, .7, .55, 1.15), t.m('MULTIPLY', gap, .5))); _out(t, t.n('ShaderNodeEmission', {0: t.mix(gap, (*colour, 1), (1., .66, .34, 1)), 1: t.m('MULTIPLY', e, t.m('MULTIPLY', c, strength))})); return m
def lit_lamp(name='lit_lamp', colour=(1., .60, .27), strength=6.):
    m, t = material(name)
    if not t: return m
    _out(t, t.n('ShaderNodeEmission', {0: (*colour, 1), 1: strength})); return m
def lit_ember(name='lit_ember', strength=9.):
    m, t = material(name)
    if not t: return m
    n = t.noise(_ob(t), 28, 4, .65); _out(t, t.n('ShaderNodeEmission', {0: t.mix(n, (1, .10, .01, 1), (1, .42, .10, 1)), 1: t.m('MULTIPLY', t.rng(n, .42, .66), strength)})); return m
