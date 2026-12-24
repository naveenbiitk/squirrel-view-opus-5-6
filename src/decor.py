"""Everything festive and every prop that moves: the strands of lights.py as real glowing bulbs on wires, wreath, fir trees, snowman, wire reindeer, candy canes, sled, the red ornament and the
stolen hoard, the cat flap, the car across the street. Entry: build_decor()."""
from anim import *
import world as W, lights as L
from mats import snow
unit = L.unit; UP = np.array([0, 0, 1.])

# ------------------------------------------------------------------ geometry
def grid(n, m, wrap=False): i = np.arange(n - 1)[:, None]; j = np.arange(m if wrap else m - 1)[None]; a = i * m + j; b = i * m + (j + 1) % m; return np.stack([a, b, b + m, a + m], -1).reshape(-1, 4)
def lathe(r, h, m=16): a = np.arange(m) * 2 * np.pi / m; r, h = np.asarray(r, float), np.asarray(h, float); return np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(h[:, None], m, 1)], -1).reshape(-1, 3), grid(len(r), m, True)
def ball(r=1., n=16, m=24): t = np.linspace(.004, np.pi - .004, n); return lathe(r * np.sin(t), -r * np.cos(t), m)
def box(a, b):
    a, b = np.minimum(a, b), np.maximum(a, b); v = np.array([(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])], float); q = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]); return v[q].reshape(-1, 3), np.arange(24).reshape(6, 4)
def frames(P):
    T = unit(np.gradient(P, axis=0)); N = np.zeros_like(P); u = UP if abs(T[0, 2]) < .9 else np.array([1., 0, 0]); N[0] = unit(u - T[0] * (T[0] @ u))
    for i in range(1, len(P)): v = N[i - 1] - T[i] * (N[i - 1] @ T[i]); N[i] = v / (math.sqrt(v @ v) + 1e-12)
    return T, N, np.cross(T, N)
def tube(P, r, m=6, cap=True):
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)).copy()
    if cap: P = np.concatenate([P[:1], P, P[-1:]]); r = np.concatenate([[1e-5], r, [1e-5]])
    T, N, B = frames(P + (np.linspace(0, 1e-7, len(P))[:, None] * unit(P[-1] - P[0] + 1e-9))); a = np.arange(m) * 2 * np.pi / m
    return (P[:, None] + r[:, None, None] * (np.cos(a)[:, None] * N[:, None] + np.sin(a)[:, None] * B[:, None])).reshape(-1, 3), grid(len(P), m, True)
def join(*G): o = np.cumsum([0] + [len(v) for v, _ in G]); return np.concatenate([v for v, _ in G]), np.concatenate([f + k for (_, f), k in zip(G, o)])
def tubes(Ps, r, m=4, cap=False): return join(*[tube(P, r, m, cap) for P in Ps])
def lump(p, f, seed, n=16): g = np.random.default_rng(seed); k = unit(g.normal(size=(n, 3))) * f * g.uniform(.6, 1.7, (n, 1)); return np.sin(np.asarray(p) @ k.T + g.uniform(0, 6.28, n)).sum(-1) / math.sqrt(n / 2)     # smooth solid noise, unit variance, features ~ 3 / f metres
def pillow(X, Y, Z, H):
    """Closed cushion of snow over a grid: H = thickness, nothing at the border."""
    n, m = X.shape; t = np.stack([X, Y, Z + H], -1).reshape(-1, 3); b = np.stack([X, Y, Z - .004], -1).reshape(-1, 3); f = grid(n, m); dx, dy = X[1, 0] - X[0, 0], Y[1, 0] - Y[0, 0]; ex, ey = X[0, 1] - X[0, 0], Y[0, 1] - Y[0, 0]; f = f[:, ::-1] if dx * ey - dy * ex > 0 else f; return np.concatenate([t, b]), np.concatenate([f, f[:, ::-1] + n * m])
def dome(n, m, k=.5): u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, m), indexing='ij'); return u, v, (np.clip(1 - u ** 4, 0, 1) * np.clip(1 - v ** 4, 0, 1)) ** k
def ridge(P, w, h, g, m=10):
    """Snow lying along a twig: a loaf of half width w and height h over the polyline P."""
    P = np.asarray(P, float); n = len(P); T = unit(np.gradient(P, axis=0)); S = unit(np.cross(T, UP) + 1e-9); e = np.sqrt(np.clip(1 - np.linspace(-1, 1, n) ** 6, 1e-6, 1)); a = np.arange(m) * 2 * np.pi / m; k = np.convolve(g.uniform(.55, 1.35, n + 4), np.ones(3) / 3, 'same')[2:-2]
    w, h = np.broadcast_to(w, (n,)) * e * k, np.broadcast_to(h, (n,)) * e * np.convolve(g.uniform(.6, 1.3, n + 4), np.ones(3) / 3, 'same')[2:-2]; s = np.sin(a); return (P[:, None] + (w[:, None] * np.cos(a))[..., None] * S[:, None] + (h[:, None] * np.where(s > 0, s, .3 * s))[..., None] * UP).reshape(-1, 3), grid(n, m, True)[:, ::-1]

class Bag:
    """Gathers parts with their materials and per-vertex attributes (scalars or vectors; missing ones are 0) into one object."""
    def __init__(s, name): s.name, s.V, s.F, s.A, s.I, s.M, s.n = name, [], [], [], [], [], 0
    def add(s, vf, mat, **a):
        v, f = vf
        if mat not in s.M: s.M.append(mat)
        s.V.append(v); s.F.append(f + s.n); s.I.append(np.full(len(f), s.M.index(mat), np.int32)); s.A.append({k: np.broadcast_to(np.asarray(x, float), (len(v),) + np.shape(x)[-1:] if np.ndim(x) and np.shape(x)[-1] == 3 else (len(v),)) for k, x in a.items()}); s.n += len(v); return s
    def inst(s, vf, mat, pos, Z, scale=1., seed=0, **a):
        """Realised copies with the local z axis along Z; attributes are given per copy, or (lists of a template) as 't_name' per vertex."""
        v, f = vf; pos = np.atleast_2d(pos); n, k = len(pos), len(v); Z = unit(np.broadcast_to(np.asarray(Z, float), (n, 3))); X = unit(np.cross(Z, np.random.default_rng(seed).normal(size=(n, 3)))); Y = np.cross(Z, X); q = v * scale if np.ndim(scale) == 0 else v[None] * np.asarray(scale)[:, None, None]
        P = pos[:, None] + q[..., 0:1] * X[:, None] + q[..., 1:2] * Y[:, None] + q[..., 2:3] * Z[:, None]; b = {(j[2:] if j[:2] == 't_' else j): (np.tile(x, n) if j[:2] == 't_' else np.repeat(np.asarray(x), k, 0)) for j, x in a.items()}
        return s.add((P.reshape(-1, 3), (f[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, 4)), mat, **b)
    def done(s, smooth=True, loc=None):
        keys = {k: v.shape[1:] for A in s.A for k, v in A.items()}; at = {k: np.concatenate([np.asarray(A.get(k, np.zeros((len(v),) + d))) for A, v in zip(s.A, s.V)]) for k, d in keys.items()}
        me = mesh(s.name, np.concatenate(s.V), np.concatenate(s.F), None, at, None, smooth=smooth)
        for m in s.M: me.materials.append(m)
        me.polygons.foreach_set('material_index', np.concatenate(s.I)); me.update(); o = obj(me)
        if loc is not None: o.location = loc
        return o

# ------------------------------------------------------------------ materials
def vec(t, k): return t.n('ShaderNodeAttribute', attribute_name=k).outputs['Vector']
def out(t, s): t.n('ShaderNodeOutputMaterial', {0: s})
def lit(name, L0, blink=False, gloss=.05):
    """Glowing glass: per-vertex colour 'col' x the strand's strength; 'tw' = (phase, depth, -) of the slow blinking, which follows world time."""
    m, t = material(name)
    if not t: return m
    c = vec(t, 'col')
    if blink:
        tau = t.n('ShaderNodeValue', name='tau'); s = t.n('ShaderNodeSeparateXYZ', {0: vec(t, 'tw')}); q = t.m('MULTIPLY', t.m('SUBTRACT', 1., t.m('COSINE', t.m('ADD', t.m('MULTIPLY', tau, 2 * math.pi * L.F_TW), s.outputs[0]))), .5); c = t.n('ShaderNodeVectorMath', {0: c, 'Scale': t.m('SUBTRACT', 1., t.m('MULTIPLY', q, s.outputs[1]))}, operation='SCALE').outputs[0]
        animate(m.node_tree, 'nodes["tau"].outputs[0].default_value', np.arange(NF), TAU[:, 1])
    e = t.n('ShaderNodeEmission', {0: c, 1: L0}); out(t, t.n('ShaderNodeAddShader', {0: e, 1: t.n('ShaderNodeBsdfGlossy', {'Color': (gloss,) * 3 + (1,), 'Roughness': .1})}) if gloss else e); m.cycles.emission_sampling = 'FRONT'; return m
def plain(name, col, rough=.5, metal=0., coat=0., bump=None, spec=.5, sss=0.):
    """Uniform stuff; col = 'attr' takes the per-vertex colour; bump = (noise scale 1/m, height m)."""
    m, t = material(name)
    if not t: return m
    i = {'Base Color': vec(t, 'col') if isinstance(col, str) else (*col, 1), 'Roughness': rough, 'Metallic': metal, 'Coat Weight': coat, 'Coat Roughness': .04, 'Specular IOR Level': spec}
    if sss: i.update({'Subsurface Weight': sss, 'Subsurface Radius': (.012, .006, .004), 'Subsurface Scale': 1.})
    if bump: i['Normal'] = t.bump(t.noise(t.n('ShaderNodeTexCoord').outputs['Object'], bump[0], 4, .6), bump[1], 1.)
    out(t, t.n('ShaderNodeBsdfPrincipled', i)); return m
def mirror_glass(name, col, rough=.035, stripes=None):
    """Silvered glass ball under a coloured lacquer: a mirror in the colour of the lacquer beneath a clear, colourless reflection; a few finger smudges."""
    m, t = material(name)
    if not t: return m
    ob = t.n('ShaderNodeTexCoord').outputs['Object']; c = vec(t, 'col') if isinstance(col, str) else (*col, 1); r = t.rng(t.noise(ob, 45., 4, .6), .50, .72, rough, rough + .13, True); metal = 1.
    if stripes: z = t.n('ShaderNodeSeparateXYZ', {0: ob}).outputs[2]; w = t.m('FRACT', t.m('ADD', t.m('MULTIPLY', z, 1 / .0165), .5)); k = t.m('LESS_THAN', w, .36); c = t.mix(k, c, (*stripes, 1)); r = t.m('ADD', r, t.m('MULTIPLY', k, .40)); metal = t.m('SUBTRACT', 1., k)      # bands of glitter paint
    n = t.bump(t.noise(ob, 60., 2, .5), .00005, 1.); out(t, t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Metallic': metal, 'Roughness': r, 'Coat Weight': 1., 'Coat Roughness': .015, 'Coat IOR': 1.5, 'Normal': n})); return m
def needles(name, dark, light):
    m, t = material(name)
    if not t: return m
    c = t.ramp(t.attr('c'), [(0, dark), (1, light)]); out(t, t.n('ShaderNodeMixShader', {0: .22, 1: t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': .45, 'Specular IOR Level': .45}), 2: t.n('ShaderNodeBsdfTranslucent', {0: c})})); return m
def knit(name):
    """Hand-knitted stripes: u (attribute 'uvw' x) runs along the scarf in metres, v across it."""
    m, t = material(name)
    if not t: return m
    s = t.n('ShaderNodeSeparateXYZ', {0: vec(t, 'uvw')}); u, v = s.outputs[0], s.outputs[1]; row, col = t.m('MULTIPLY', u, 1 / .0075), t.m('MULTIPLY', v, 1 / .0085); k = t.m('PINGPONG', col, .5); loop = t.m('PINGPONG', t.m('ADD', row, t.m('MULTIPLY', k, 1.3)), .5); h = t.m('MULTIPLY', t.m('POWER', t.m('MULTIPLY', loop, 2), .7), t.m('POWER', t.m('SINE', t.m('MULTIPLY', t.m('FRACT', t.m('MULTIPLY', col, 1.)), math.pi)), .5))
    f = t.m('FRACT', t.m('MULTIPLY', u, 1 / .16)); c = t.mix(t.m('LESS_THAN', f, .5), (.62, .56, .44, 1), (.42, .018, .022, 1)); c = t.mix(t.m('LESS_THAN', t.m('ABSOLUTE', t.m('SUBTRACT', f, .75)), .05), c, (.02, .13, .05, 1)); c = t.mix(t.rng(h, 0, .8, .45, 0.), c, (0, 0, 0, 1))
    out(t, t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': .9, 'Specular IOR Level': .15, 'Sheen Weight': .5, 'Normal': t.bump(h, .003, 1.)})); return m
def smoky():
    """The flap: clear plastic gone a little smoky and scratched."""
    m, t = material('flap')
    if not t: return m
    ob = t.n('ShaderNodeTexCoord').outputs['Object']; w = t.rng(t.noise(t.scl(ob, (260, 1, 34)), 1., 3, .6), .52, .72); fog = t.m('ADD', t.m('MULTIPLY', w, .16), .10); b = t.n('ShaderNodeMixShader', {0: fog, 1: t.n('ShaderNodeBsdfTransparent', {0: (.70, .74, .76, 1)}), 2: t.n('ShaderNodeBsdfTranslucent', {0: (.45, .47, .48, 1)})})
    out(t, t.n('ShaderNodeMixShader', {0: t.m('ADD', t.m('MULTIPLY', t.n('ShaderNodeLayerWeight', {0: .25}).outputs[0], .8), .02), 1: b, 2: t.n('ShaderNodeBsdfGlossy', {'Color': (1, 1, 1, 1), 'Roughness': t.m('ADD', t.m('MULTIPLY', w, .15), .06)})})); return m
def cane_mat():
    """Glossy plastic, white with red spiral stripes, a lamp inside. 'c' = the spiral's phase in turns."""
    m, t = material('lit_cane')
    if not t: return m
    f = t.m('FRACT', t.attr('c')); k = t.rng(t.m('PINGPONG', f, .5), .235, .265, 0, 1, True); c = t.mix(k, (.80, .78, .74, 1), (.62, .012, .016, 1)); e = t.mix(k, (1., .70, .42, 1), (.95, .035, .022, 1)); out(t, t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': .12, 'Coat Weight': .5, 'Emission Color': e, 'Emission Strength': L.KINDS['cane'][1]})); m.cycles.emission_sampling = 'FRONT'; return m
GOLDM = dict(col=(.78, .50, .16), rough=.24, metal=1.)
def gold(): return plain('gold_cap', GOLDM['col'], GOLDM['rough'], 1.)

# ------------------------------------------------------------------ strands of lights
WCOL = dict(green=(.012, .060, .022), white=(.70, .72, .70))
def strands():
    S = L.layout(); gl = {k: Bag('bulbs_' + k) for k in ('c9', 'mini', 'tree', 'far')}; W_ = Bag('wires'); clip = plain('clip', (.75, .76, .75), .4)
    kinds = dict(c9=('c9', 'lit_c9', 14), icicle=('mini', 'lit_mini', 6), mini=('mini', 'lit_mini', 6), tree=('tree', 'lit_tree', 6), far=('far', 'lit_far', 6))
    for j, (name, s) in enumerate(S.items()):
        if s['kind'] not in kinds: continue
        bag, mat, m = kinds[s['kind']]; L0, (r, h) = L.KINDS[s['kind']][1:]
        if s['kind'] == 'far': r, h = r[::2], h[::2]; r = np.append(r, 5e-4); h = np.append(h, L.KINDS['far'][2][1][-1])
        v = lathe(r, h, m); g = L.glow(np.repeat(np.asarray(h) / h[-1], m)) / L.mean_glow(r, h); n = len(s['pos']); c = (s['col'] * (s['watts'] / L0)[:, None])[:, None] * g[None, :, None]
        gl[bag].inst(v, lit(mat, L0, mat in ('lit_tree', 'lit_far')), s['pos'], s['axis'], seed=j); gl[bag].A[-1].update(col=c.reshape(-1, 3), tw=np.repeat(np.c_[s['twinkle'], np.zeros(n)], len(v[0]), 0))
        wm = plain('wire_' + s['wcol'], WCOL[s['wcol']], .45); big = s['kind'] in ('c9', 'far'); so = lathe([.0001, .0085, .0098, .0098, .0001], [-.032, -.031, -.012, .002, .0021], 8 if s['kind'] == 'c9' else 4) if big else lathe([.0001, .0024, .0026, .0001], [-.012, -.0118, .0005, .0006], 5); W_.inst(so, wm, s['pos'], s['axis'], seed=j)
        if s['kind'] == 'c9': W_.inst(box((-.006, -.010, -.040), (.006, .014, -.024)), clip, s['pos'], s['axis'], seed=j)
        if s['wire']: W_.add(tubes(s['wire'], .0019 if big else .0011, 3 if s['kind'] == 'far' else 4), wm)
    [b.done() for b in gl.values() if b.V]
    W_.done(); B = Bag('candles'); s = S['candles']; r, h = L.KINDS['candle'][2]; v = lathe(r, h, 14); B.inst(v, lit('lit_candle', L.KINDS['candle'][1]), s['pos'], UP); g = L.glow(np.repeat(h / h[-1], 14)) / L.mean_glow(r, h); B.A[-1]['col'] = (s['col'][:, None] * g[None, :, None]).reshape(-1, 3)
    B.inst(lathe([.0001, .045, .047, .040, .0135, .0120, .0122, .0095, .0001], [-.205, -.205, -.195, -.186, -.180, -.030, -.004, 0, .0005], 20), plain('candle', (.80, .76, .66), .4, sss=.3), s['pos'], UP); B.done()
    B = Bag('canes'); cm = cane_mat()
    for i in range(len(W.CANES)):
        P = L.cane_line(i, 56); v, f = tube(P, L.CANE_R, 14); Q = np.concatenate([P[:1], P, P[-1:]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); B.add((v, f), cm, c=(s[:, None] / .085 + np.arange(14) / 14 + 7.).ravel()); g = np.random.default_rng(i); k = np.argsort(-P[:, 2])[:13]; k = np.arange(k.min(), k.max() + 1); B.add(ridge(P[k] + [0, 0, L.CANE_R * .7], L.CANE_R * .95, .013, g), snow())
    B.done()

# ------------------------------------------------------------------ firs
CLASS = (.16, .28, .42, .58, .74)                                    # lengths of the bough templates, metres
_boughs = None
def boughs():
    """Two variants of a spruce bough per length: needles, wood and the snow that lies on it, each as a list of meshes. Local x outwards, z up."""
    global _boughs
    if _boughs: return _boughs
    N, D, S = [], [], []
    for q, ln in enumerate(CLASS):
        for var in range(2):
            g = np.random.default_rng(100 + 10 * q + var); prof = lambda t: np.stack([ln * t, ln * .03 * np.sin(4 * t + 3 * var), ln * (.07 * t - .30 * t ** 2 + .13 * t ** 3)], -1); ax = [prof(np.linspace(0, 1, 12))]; rad = [np.linspace(.0045 * (ln / .5) ** .7 + .001, .0011, 12)]; k = max(int(ln / .027), 5)
            for i in range(k):
                t = .10 + .86 * (i + g.uniform(-.2, .2)) / k; p = prof(np.array(t)); s = 1 if i % 2 else -1; l = (ln * .50 * (1 - t) ** .8 * min(1, .35 + 3 * t) + .025) * g.uniform(.8, 1.15); a = np.radians(g.uniform(46, 60)); u = np.linspace(0, 1, 6)[:, None]; d = np.array([math.cos(a), s * math.sin(a), g.normal(0, .10)]); T = p + l * u * d + l * u ** 2 * [.16, -s * .10, -.16]; ax.append(T); rad.append(np.linspace(.0016, .0008, 6))
                for j in range(int(l / .034)):
                    w = (j + 1) * .034 / l
                    if w < .92: b = np.array([np.interp(w, u[:, 0], T[:, c]) for c in range(3)]); s2 = 1 if j % 2 else -1; l2 = (l * .42 * (1 - w) + .014) * g.uniform(.8, 1.2); d2 = unit(unit(d) * .75 + s2 * .62 * np.cross(UP, unit(d)) + [0, 0, g.normal(-.05, .10)]); ax.append(b + l2 * np.linspace(0, 1, 4)[:, None] * d2); rad.append(np.full(4, .0008))
            Q, T, E = [], [], []
            for A in ax: n = max(int(np.linalg.norm(np.diff(A, axis=0), axis=1).sum() * 620), 6); w = np.sort(g.random(n)) ** .9; c = np.linspace(0, 1, len(A)); Q.append(np.stack([np.interp(w, c, A[:, e]) for e in range(3)], 1)); dA = unit(np.gradient(A, axis=0)); T.append(np.stack([np.interp(w, c, dA[:, e]) for e in range(3)], 1)); E.append(w)
            Q, T, E = np.concatenate(Q), unit(np.concatenate(T)), np.concatenate(E); n = len(Q); r = unit(np.cross(T, g.normal(size=(n, 3)))); r = unit(r + [0, 0, .25]); d = unit(.58 * T + .82 * r); l = g.uniform(.011, .0185, n)[:, None]; sd = unit(np.cross(d, g.normal(size=(n, 3)))) * .00075; v = np.stack([Q, Q + d * l * .45 + sd, Q + d * l, Q + d * l * .45 - sd], 1)
            tag = f'{q}{var}'; N.append(mesh('needles' + tag, v.reshape(-1, 3), np.arange(4 * n).reshape(-1, 4), None, dict(c=np.repeat(np.clip(.15 + .5 * E ** 3 + g.normal(0, .14, n), 0, 1), 4)), smooth=False))
            v, f = join(*[tube(A, r_, 4, False) for A, r_ in zip(ax, rad)]); D.append(mesh('twigs' + tag, v, f)); lw = ln * .115 + .008; pads = [ridge(prof(np.linspace(.10, .93, 22)) + [0, 0, .006], lw * np.interp(np.linspace(0, 1, 22), [0, .3, .8, 1], [.6, 1, .6, .35]), .016 + .020 * ln, g, 14)]
            for A in ax[1:]:
                if len(A) == 6 and np.linalg.norm(A[-1] - A[0]) > .045 and g.random() < .72: c = np.linspace(.12, g.uniform(.65, .92), 9); B = np.stack([np.interp(c, np.linspace(0, 1, 6), A[:, e]) for e in range(3)], 1); pads.append(ridge(B + [0, 0, .005], .008 + .032 * np.linalg.norm(A[-1] - A[0]), .009 + .016 * ln, g, 10))
            v, f = join(*pads); S.append(mesh('boughsnow' + tag, v, f, mat=snow()))
    _boughs = N, D, S; return _boughs
def dress(sets, mats_):
    """The same bough templates with other materials (there are only ten)."""
    out_ = []
    for k, (ms, mt) in enumerate(zip(sets, mats_)):
        c = [m.copy() for m in ms]
        for m in c: m.materials.clear(); m.materials.append(mt)
        out_.append(c)
    return out_
def fir(name, x, y, z0, h, r, n, seed, dark, light, snowy=False):
    g = np.random.default_rng(seed); zb = z0 + .13 * h; H = z0 + h - L.TREE_TOP - zb; u = 1 - np.sqrt(np.linspace(.004, .985, n)); th = np.arange(n) * 2.39996 + g.normal(0, .16, n); R = r * L.tree_r(u) * g.uniform(.86, 1.06, n) + .03; e = np.radians(np.interp(u, [0, .35, .8, 1], [-4, 8, 28, 48]) + g.normal(0, 4, n) - (5 if snowy else 0)); ln = R / (np.cos(e) + .10 * np.sin(e))
    X = np.stack([np.cos(e) * np.cos(th), np.cos(e) * np.sin(th), np.sin(e)], 1); Z = np.broadcast_to(UP, X.shape) + g.normal(0, .12, X.shape); zt = zb + u * H - .14 * R; P = np.stack([np.full(n, x), np.full(n, y), zt - ln * np.sin(e) + .10 * ln * np.cos(e)], 1)
    P = np.concatenate([P, [[x, y, z0 + h - .24]] * 3]); X = np.concatenate([X, unit(np.array([[.03, .02, 1], [.28, .1, 1], [-.2, .2, 1]]))]); Z = np.concatenate([Z, [[1., 0, 0], [0, 1., 0], [-1., 0, 0]]]); ln = np.append(ln, [.25, .16, .15]); q = np.abs(np.log(ln[:, None] / np.array(CLASS))).argmin(1); idx = q * 2 + g.integers(0, 2, len(ln)); scl = ln / np.array(CLASS)[q]; eul = euler_from(X, Z)
    N, D, S = boughs(); nd = needles(name + '_needles', dark, light); bk = plain('twig_bark', (.10, .055, .030), .85, bump=(160., .002)); n1, d1 = dress((N, D), (nd, bk)); scatter(name + '_n', n1, P, eul, scl, idx); scatter(name + '_d', d1, P, eul, scl, idx)
    if snowy: k = g.random(len(idx)) < .92; k[-3:] = (True, False, False); scatter(name + '_s', S, P[k], eul[k], scl[k], idx[k])
    obj(mesh(name + '_trunk', *tube(np.array([[x, y, z0 - .05], [x + .004, y, z0 + h * .5], [x, y, z0 + h - .10]]), [.035 * h / 2, .022 * h / 2, .004], 10), mat=bk)); return zb
BALLS = np.array([(.62, .010, .012), (.80, .50, .13), (.015, .22, .06), (.02, .06, .40), (.72, .74, .78), (.42, .03, .25)])       # lacquers: red, gold, green, blue, silver, purple
def cap_parts(r, loop=True):
    """Gold crimped cap and its wire loop for a ball of radius r, on its +z pole."""
    a = np.arange(48) * 2 * np.pi / 48; z = np.array([.955, .965, 1.10, 1.135, 1.150, 1.152]) * r; q = np.array([.292, .300, .275, .255, .16, .001]) * r; cr = np.array([.05, .06, .035, .0, 0, 0]); V = np.stack([(q[:, None] * (1 + cr[:, None] * np.cos(12 * a))) * np.cos(a), (q[:, None] * (1 + cr[:, None] * np.cos(12 * a))) * np.sin(a), np.repeat(z[:, None], 48, 1)], -1).reshape(-1, 3); G = [(V, grid(6, 48, True))]
    if loop: t = np.linspace(-.35, np.pi + .35, 22); G.append(tube(np.stack([.135 * r * np.cos(t), 0 * t, (1.30 + .165 * np.sin(t)) * r], 1), .024 * r, 8)); G.append(tube(np.array([(-.127, 0, 1.13), (-.127, 0, 1.25)]) * r, .024 * r, 6)); G.append(tube(np.array([(.127, 0, 1.13), (.127, 0, 1.25)]) * r, .024 * r, 6))
    return join(*G)
def hung(name, P, seed, rmin=.024, rmax=.036):
    """Glass balls hanging from bough tips."""
    g = np.random.default_rng(seed); n = len(P); r = g.uniform(rmin, rmax, n); B = Bag(name); P = P - np.c_[np.zeros((n, 2)), r * 1.5]; c = BALLS[(np.arange(n) * 5 + seed) % 6]; B.inst(ball(1., 20, 28), mirror_glass('glassball', 'attr'), P, UP, r, seed, col=c); B.inst(cap_parts(1.), gold(), P, UP, r, seed); return B.done()
def star5(R=.085, r=.036, d=.020):
    a = np.pi / 2 + np.arange(10) * np.pi / 5; q = np.where(np.arange(10) % 2, r, R); P = np.stack([q * np.cos(a), 0 * a, q * np.sin(a)], 1); V, F = [], []
    for s in (-1, 1):
        for i in range(10): j = (i + 1) % 10; k = len(V); c = np.array([0, s * d, 0]); T = (P[i], P[j], c) if s < 0 else (P[j], P[i], c); V += [T[0], T[1], T[2], T[2]]; F.append([k, k + 1, k + 2, k + 3])
    return np.array(V), np.array(F)
def trees():
    T = W.TREE_IN; fir('tree_in', T['x'], T['y'], W.FLOOR, T['h'], T['r'], 170, 3, (.006, .026, .010), (.045, .105, .035)); hung('balls_in', L.tree_hang(T['x'], T['y'], W.FLOOR, T['h'], T['r'], 46, 4), 4)
    B = Bag('star'); v, f = star5(); m = lit('lit_star', L.KINDS['star'][1]); B.add((v + L.STAR, f), m, col=np.array(L.GOLD)); B.done(False)
    Y = W.YARD_TREE; fir('yard', Y['x'], Y['y'], L.TREE_BASE, Y['h'], Y['r'], 185, 6, (.005, .020, .012), (.030, .075, .040), True); hung('balls_yard', L.tree_hang(Y['x'], Y['y'], L.TREE_BASE, Y['h'], Y['r'], 26, 9), 9, .027, .036)
    # presents on a red cloth beneath the indoor tree
    g = np.random.default_rng(11); B = Bag('presents'); pm = plain('paper', 'attr', .32, coat=.3); rm = plain('ribbon', 'attr', .28, metal=.35); PAP = [(.45, .012, .018), (.02, .16, .06), (.60, .56, .48), (.02, .05, .22), (.50, .30, .06), (.36, .02, .10)]; RIB = [(.75, .55, .20), (.70, .68, .62), (.55, .015, .02), (.70, .70, .74), (.45, .01, .015), (.75, .55, .20)]
    a = np.linspace(0, 2 * np.pi, 73)[:-1]; rr = np.array([.02, .20, .38, .46, .50]); V = np.stack([T['x'] + (rr[:, None] * (1 + .05 * np.sin(9 * a) * (rr[:, None] > .4))) * np.cos(a), T['y'] + (rr[:, None] * (1 + .05 * np.sin(9 * a) * (rr[:, None] > .4))) * np.sin(a), W.FLOOR + .008 + .010 * np.sin(9 * a) * (rr[:, None] / .5) ** 2 + 0 * rr[:, None]], -1); B.add((V.reshape(-1, 3), grid(5, 72, True)), plain('tree_cloth', (.36, .012, .016), .85))
    for i, (az, d, s) in enumerate([(-150, .42, (.15, .11, .10)), (-95, .47, (.11, .13, .16)), (-40, .44, (.17, .12, .07)), (10, .50, (.12, .10, .13)), (60, .46, (.10, .10, .09)), (-62, .66, (.09, .08, .06)), (-120, .68, (.13, .08, .05))]):
        az = np.radians(az); s = np.array(s); M = rz(az + g.uniform(-.5, .5)); p = np.array([T['x'] + d * math.cos(az), T['y'] + d * math.sin(az), W.FLOOR + .012]); put = lambda vf: (vf[0] @ M.T + p, vf[1]); B.add(put(box(-s * [1, 1, 0], s * [1, 1, 2])), pm, col=np.array(PAP[i % 6])); e = .0012; w = .012; c = np.array(RIB[i % 6])
        B.add(put(box((-w, -s[1] - e, 0), (w, s[1] + e, 2 * s[2] + e))), rm, col=c); B.add(put(box((-s[0] - e, -w, 0), (s[0] + e, w, 2 * s[2] + e))), rm, col=c); B.add(put((lambda q: (q[0] * .55 + [0, 0, 2 * s[2] + .022], q[1]))(bow(flat=True))), rm, col=c)
    B.done(False)

# ------------------------------------------------------------------ wreath
def strip(P, Wd, w):
    """Ribbon along P, its breadth along the unit vectors Wd."""
    w = np.broadcast_to(w, (len(P),)); t = np.linspace(-1, 1, 5); V = P[:, None] + (w[:, None] * t)[..., None] * Wd[:, None] + (1 - t ** 2)[:, None] * .10 * w[:, None, None] * unit(np.cross(np.gradient(P, axis=0), Wd))[:, None]; return V.reshape(-1, 3), grid(len(P), 5)
def bow(flat=False):
    """A tied bow about 24 cm wide, knot at the origin, facing -y (or up when flat)."""
    G = []; t = np.linspace(0, 1, 30)
    for s in (-1, 1):
        a = 2 * np.pi * t; P = np.stack([s * .115 * np.sin(a / 2) ** 1.2 * (1 + .1 * np.cos(a)), -.018 - .038 * np.sin(a), .020 * np.sin(a / 2) + .012 * np.sin(a)], 1); G.append(strip(P, unit(np.stack([0 * t, .15 * np.sin(a), np.ones(30)], 1)), .010 + .022 * np.sin(a / 2)))
        if not flat: P = np.stack([s * (.012 + .075 * t + .012 * np.sin(5 * t)), -.022 - .014 * np.sin(6 * t + s), -.21 * t], 1); G.append(strip(P, unit(np.stack([np.ones(30), .25 * np.cos(6 * t), .3 * s * np.ones(30)], 1)), .012 + .013 * t))
    G.append((lambda q: (q[0] * [.018, .020, .022] + [0, -.024, 0], q[1]))(ball(1., 10, 14))); v, f = join(*G); return (v @ rx(-np.pi / 2).T, f) if flat else (v, f)
def wreath():
    g = np.random.default_rng(21); w = L.WREATH; n = 300; a = np.arange(n) * 2.39996 % (2 * np.pi); b = g.uniform(-.7, np.pi + .7, n); rad = np.stack([np.sin(a), 0 * a, np.cos(a)], 1); tan = np.stack([np.cos(a), 0 * a, -np.sin(a)], 1); o = np.cos(b)[:, None] * rad - np.sin(b)[:, None] * [0, 1., 0]; X = unit(tan + o * g.uniform(.25, .95, (n, 1))); P = w['c'] + w['R'] * rad + .012 * o - tan * .04
    N, D, _ = boughs(); n1, d1 = dress((N[:4], D[:4]), (needles('wreath_needles', (.006, .028, .010), (.050, .115, .038)), plain('twig_bark', (.10, .055, .030), .85))); e = euler_from(X, o); i = g.integers(0, 4, n); s = g.uniform(.50, .75, n) * np.where(i > 1, .62, 1.); scatter('wreath_n', n1, P, e, s, i); scatter('wreath_d', d1, P, e, s, i)
    B = Bag('wreath'); a = np.linspace(0, 2 * np.pi, 60); B.add(tube(w['c'] + w['R'] * np.stack([np.sin(a), 0 * a, np.cos(a)], 1), .026, 8, False), plain('wreath_core', (.010, .022, .010), .9)); v, f = bow(); B.add((v * 1.05 + w['c'] + [0, -.058, -w['R'] + .02], f), plain('velvet', (.40, .008, .014), .55, bump=(900., .0004)))
    a = np.repeat(g.uniform(0, 2 * np.pi, 13), 3) + g.normal(0, .035, 39); r = w['R'] + g.normal(0, .028, 39); B.inst(ball(.0062, 10, 14), plain('berry', (.50, .012, .012), .22, coat=.6), w['c'] + np.stack([r * np.sin(a), np.full(39, -.060) + g.normal(0, .006, 39), r * np.cos(a)], 1), -UP); B.done()

# ------------------------------------------------------------------ snowman, reindeer, sled
MAN_AZ = np.radians(18.)                                             # the snowman looks across the cat's path to the front walk
def snowman():
    x, y = W.SNOWMAN; z0 = float(W.snow_z(x, y)) - .02; g = np.random.default_rng(31); C = [(.225, .275), (.610, .205), (.900, .148)]; M = rz(MAN_AZ); T = lambda v: np.asarray(v, float) @ M.T + [x, y, z0]
    h = np.concatenate([np.linspace(-.02, .90, 190, endpoint=False), .90 + .1479 * np.sin(np.linspace(0, np.pi / 2, 50))]); R = np.stack([np.sqrt(np.clip(r * r - (h - c) ** 2, 1e-8, None)) for c, r in C]); R[1:] = np.where(np.abs(h - np.array([c for c, _ in C])[1:, None]) < np.array([r for _, r in C])[1:, None], R[1:], 0); r = .012 * np.log(np.exp(R / .012).sum(0) - 1.95); r[-1] = 3e-4; m = 230; a = np.arange(m) * 2 * np.pi / m
    r = np.maximum(r, 3e-4) + .06 * np.exp(-np.clip(h, 0, None) / .035); V = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(h[:, None], m, 1)], -1); dr = np.gradient(r) / np.gradient(h); N = unit(np.stack([np.cos(a) * np.ones((len(h), 1)), np.sin(a) * np.ones((len(h), 1)), np.repeat(-dr[:, None], m, 1)], -1)); d = .0075 * lump(V, 11, 1) + .0045 * lump(V * [1, 1, 2.2], 34, 2) + .0022 * lump(V, 95, 3) - .010 * np.clip(lump(V, 20, 4) - 1.1, 0, 1)
    d = d + (.012 + .006 * lump(V, 26, 5)) * W.ss(.35, .85, N[..., 2]) * (h[:, None] < .97); d *= W.ss(0, .02, r)[:, None]; B = Bag('snowman'); B.add((T((V + N * d[..., None]).reshape(-1, 3)), grid(len(h), m, True)), snow())
    coal = plain('coal', (.012, .012, .014), .38, bump=(150., .004)); face = lambda az, el, R=.150: np.array([R * np.cos(el) * np.cos(az), R * np.cos(el) * np.sin(az), .900 + R * np.sin(el)]); cb = ball(1., 9, 12); lp = lambda s, i: ((cb[0] * (1 + .20 * lump(cb[0], 2.6, 50 + i)[:, None])) * s, cb[1])
    pts = [(face(s * .36, .30), .0175) for s in (-1, 1)] + [(face(q, -.42 + .28 * (q / .52) ** 2), .0105) for q in np.linspace(-.52, .52, 7)] + [(np.array([math.sqrt(.205 ** 2 - e * e) + .002, 0, .610 + e]), .0145) for e in (.095, .015, -.070)]
    for i, (p, s) in enumerate(pts): v, f = lp(s, i); B.add((T(v + p), f), coal)
    t = np.linspace(0, 1, 26); q = .0165 * (1 - t) ** .8 * (1 + .05 * np.sin(38 * t + 1) + .03 * np.sin(71 * t)) + .0012; ax = np.stack([.138 + .115 * t, .004 * np.sin(3 * t), .900 + .010 * t - .016 * t * t], 1); B.add((lambda k: (T(k[0]), k[1]))(tube(ax, q, 14)), plain('carrot', (.72, .19, .018), .55, sss=.25))
    bark = plain('stick', (.075, .048, .032), .85, bump=(220., .003))
    for s in (-1, 1):
        w = np.array([(.0, s * .17, .66), (.015, s * .30, .735), (.045, s * .41, .775), (.05, s * .52, .86)]) + g.normal(0, .008, (4, 3)); tt = np.linspace(0, 1, 14); A = np.stack([np.interp(tt, np.linspace(0, 1, 4), w[:, k]) for k in range(3)], 1) + g.normal(0, .0028, (14, 3)); G = [tube(A, np.linspace(.0085, .0035, 14), 7)]
        for i, dv in ((8, (.10, s * .06, .02)), (10, (-.02, s * .10, -.01)), (12, (.05, s * .08, -.02)), (5, (.015, s * .02, .06))): G.append(tube(A[i] + np.linspace(0, 1, 5)[:, None] * np.array(dv) * .9 + g.normal(0, .002, (5, 3)), np.linspace(.0040, .0018, 5), 5))
        v, f = join(*G); B.add((T(v), f), bark); v, f = ridge(A[2:12] + [0, 0, .005], .006, .012, g); B.add((T(v), f), snow())
    kn = knit('scarf'); n = 90; a = np.linspace(0, 2 * np.pi, n); m = 18; b = np.arange(m) * 2 * np.pi / m; sx, sz = np.cos(b), np.sin(b); wob = .008 * np.sin(3 * a + 1) + .005 * np.sin(7 * a)      # wound round the neck
    for lay, (R0, zz, hz) in enumerate([(.142, .775, .036), (.131, .812, .028)]):
        o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); rr = R0 + wob * (.6 + .4 * lay); V = o[:, None] * (rr[:, None] + .017 * np.sign(sx) * np.abs(sx) ** .8)[..., None]; V[..., 2] += zz + hz * np.sign(sz) * np.abs(sz) ** .7 + .7 * wob[:, None]; uvw = np.stack([np.repeat((a * R0)[:, None], m, 1), np.repeat((.04 * np.arange(m) / m * 4)[None], n, 0), np.zeros((n, m))], -1).reshape(-1, 3); B.add((T(V.reshape(-1, 3)), grid(n, m, True)[:, ::-1]), kn, uvw=uvw)
    for k, (az, l) in enumerate([(.50, .34), (.80, .25)]):               # two hanging ends with their fringe
        t = np.linspace(0, 1, 40); zc = .775 - l * t; rb = np.sqrt(np.clip(.205 ** 2 - (zc - .610) ** 2, 0, None)); rb = np.maximum(rb, np.where(zc < .61, np.maximum(np.sqrt(np.clip(.275 ** 2 - (zc - .225) ** 2, 0, None)), .19), .135)) + .018; aa = az + .10 * np.sin(3 * t + k); o = np.stack([np.cos(aa), np.sin(aa), 0 * aa], 1); s = np.stack([-np.sin(aa), np.cos(aa), 0 * aa], 1); P = o * rb[:, None]; P[:, 2] = zc; w = np.linspace(-1, 1, 9); V = P[:, None] + (w * .042)[None, :, None] * s[:, None] + o[:, None] * (.004 * np.sin(5 * t + 2)[:, None] * w)[..., None]; bk = V - o[:, None] * .009; uvw = np.stack([np.repeat((l * t)[:, None], 9, 1), np.repeat((w * .042 + .05)[None], 40, 0), np.zeros((40, 9))], -1).reshape(-1, 3); F = grid(40, 9); B.add((T(V.reshape(-1, 3)), F[:, ::-1]), kn, uvw=uvw); B.add((T(bk.reshape(-1, 3)), F), kn, uvw=uvw)
        for i in range(13): p = V[-1, 0] + (V[-1, -1] - V[-1, 0]) * i / 12; B.add((lambda q: (T(q[0]), q[1]))(tube(np.array([p + [0, 0, .003], p + [*g.normal(0, .003, 2), -.025], p + [*g.normal(0, .006, 2), -.050 + g.normal(0, .004)]]), [.0030, .0026, .0020], 5)), kn, uvw=np.array([.02 if i % 2 else .10, .004, 0]))
    # the hat, a little battered and askew
    HM = rot_xy(.09, -.13); H0 = np.array([-.006, .004, .990]); hv = lambda q: (T(q[0] @ HM.T + H0), q[1]); warp = lambda q: (q[0] + np.c_[np.zeros((len(q[0]), 2)), .010 * np.sin(2 * np.arctan2(q[0][:, 1], q[0][:, 0]) + .6) * W.ss(.10, .185, np.hypot(q[0][:, 0], q[0][:, 1])) + .004 * lump(q[0], 14, 61)], q[1])
    felt = plain('felt', (.030, .026, .028), .92, bump=(700., .0008), spec=.2); B.add(hv(warp(lathe([.118, .183, .187, .183, .120, .1155, .112, .118, .120, .112, .07, .001], [-.004, -.003, .001, .005, .006, .020, .09, .150, .160, .166, .160, .155], 72))), felt); B.add(hv(warp(lathe([.1178, .1196, .1186, .1160], [.010, .012, .044, .046], 72))), plain('hatband', (.30, .012, .016), .5))
    c = np.arange(96) * 2 * np.pi / 96
    for rs, zs, hh in (((.1165, .180), .004, .024), ((.0, .116), .160, .030)):      # snow on brim and crown
        q = np.linspace(-1, 1, 15); rr = (rs[0] + rs[1]) / 2 + (rs[1] - rs[0]) / 2 * q if rs[0] else rs[1] * (q + 1.002) / 2.002; e = np.sqrt(np.clip(1 - np.abs(q) ** 3, 0, 1)) if rs[0] else np.sqrt(np.clip(1 - ((q + 1) / 2) ** 5, 0, 1)); xx, yy = rr[:, None] * np.cos(c), rr[:, None] * np.sin(c); z = zs + e[:, None] * hh * (1 + .22 * lump(np.stack([xx, yy, 0 * xx], -1), 28, 62)); B.add(hv(warp((np.stack([xx, yy, z], -1).reshape(-1, 3), grid(15, 96, True)))), snow()); B.add(hv(warp((np.stack([xx, yy, 0 * xx + zs + .001], -1).reshape(-1, 3), grid(15, 96, True)[:, ::-1]))), snow())
    return B.done()
def rot_xy(a, b): return rx(a) @ ry(b)
def reindeer():
    lit_, dim = L.deer_wires(); g = np.random.default_rng(41); B = Bag('reindeer'); wm = plain('deer_wire', (.74, .75, .74), .35, coat=.3); smooth = lambda P: P if len(P) > 9 else np.stack([np.interp(np.linspace(0, 1, 13), np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)], 1); B.add(tubes([smooth(P) for P in lit_], .0034, 6, True), wm); B.add(tubes([smooth(P) for P in dim], .0024, 6, True), wm)
    c, s = math.cos(L.DEER_AZ), math.sin(L.DEER_AZ); T = lambda v: np.asarray(v) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [*W.REINDEER, 0]; u, v, e = dome(60, 26, .5); e = e * np.sqrt(1 - u * u * .999); X = -.035 + .300 * u; Y = (.070 + .008 * np.sin(9 * u) + .006 * np.sin(23 * u + 1)) * (1.02 - u ** 4) * v; Z = np.interp(X, [-.37, -.31, -.18, 0, .17, .29], .93 * np.array([.81, .84, .84, .845, .865, .87])) - 5.2 * Y ** 2 - .004; H = e * (.034 + .008 * lump(np.stack([X, Y, 0 * X], -1), 22, 42)); q, f = pillow(X, Y, Z, H); B.add((T(q), f), snow())     # snow that settled on its back
    h = np.array([(.505, 0, 1.032), (.545, 0, 1.022), (.60, 0, 1.0)]) * [1, 1, .93] + [0, 0, .030]; q, f = ridge(np.stack([np.interp(np.linspace(0, 1, 10), [0, .5, 1], h[:, k]) for k in range(3)], 1), .022, .016, g); B.add((T(q), f), snow()); return B.done()
def sled():
    S = W.SLED; c, s = math.cos(S['az']), math.sin(S['az']); l, w = S['l'] / 2, S['w'] / 2; z0 = float(W.snow_z(*S['p'])) - .178; T = lambda v: np.asarray(v, float) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [*S['p'], z0]; B = Bag('sled'); st = plain('sled_steel', (.45, .012, .014), .30, metal=.0, coat=.6); wd = plain('sled_wood', (.40, .215, .085), .42, coat=.25, bump=(90., .0008)); g = np.random.default_rng(51); q = lambda vf: (T(vf[0]), vf[1])
    for sy in (-1, 1): t = np.linspace(-.5 * np.pi, .62 * np.pi, 16); P = np.concatenate([np.array([(-l, sy * .165, -.055), (l - .12, sy * .165, -.055)]), np.stack([l - .03 + .105 * np.cos(t), np.full(16, sy * .165), .050 + .105 * np.sin(t)], 1)]); B.add(q(tube(P, .0075, 8)), st); [B.add(q(tube(np.array([(x, sy * .165, -.055), (x, sy * .150, .068)]), .006, 6)), st) for x in (-.36, 0., .30)]
    for k in range(5): y = (k - 2) * .078; B.add(q(box((-l + .02 * abs(k - 2), y - .034, .070), (l - .16 - .02 * abs(k - 2), y + .034, .084))), wd)
    B.add(q(box((l - .075, -w - .02, .172), (l - .030, w + .02, .190))), wd); [B.add(q(box((x - .022, -w + .03, .052), (x + .022, w - .03, .069))), wd) for x in (-.36, .0, .30)]; B.add(q(tube(np.array([(l + .010, -.165, .150), (l + .02, -.10, .150), (l + .02, .10, .150), (l + .010, .165, .150)]), .006, 6)), st)
    t = np.linspace(0, 1, 60); P = np.stack([l - .05 + .34 * np.sin(np.pi * t) + .04 * np.sin(9 * t), -.21 + .42 * t + .05 * np.sin(7 * t), 0 * t], 1); X = T(P); X[:, 2] = np.maximum(W.snow_z(X[:, 0], X[:, 1]) + .008 - .022 * W.ss(.40, .5, t) * W.ss(.68, .6, t), z0 + .190 * np.exp(-np.minimum(t, 1 - t) / .05)); a = np.arange(60)[:, None] * 1.3; B.add(tube(X, .0050 * (1 + .12 * np.sin(np.arange(60) * 2.1)), 7), plain('rope', (.42, .33, .21), .9, bump=(500., .002)))      # the tow rope
    u, v, e = dome(20, 60, .5); B.add(q(pillow(l - .0525 + .024 * u, (w + .018) * v, 0 * u + .190, e * (.020 + .004 * np.sin(17 * v)))), snow()); return B.done()

# ------------------------------------------------------------------ ornaments
STYLES = [('orn_gold', BALLS[1], .06), ('orn_green', BALLS[2], .035), ('orn_silver', BALLS[4], .03), ('orn_blue', BALLS[3], .035), ('orn_stripe', BALLS[0], .035), ('orn_copper', (.66, .24, .10), .26), ('orn_purple', BALLS[5], .035)]      # the hoard; style 4 has bands of glitter, style 5 is matt and lost its cap
def ornaments():
    B = Bag('ornament'); B.add(ball(W.ORN_R, 72, 96), mirror_glass('orn_red', (.70, .010, .012))); B.add(cap_parts(W.ORN_R), gold()); o = B.done(); drive(o, F3, TR['orn'].reshape(-1, 3), quats(TR['ornR'].reshape(-1, 3, 3)))
    d = npz('hoard'); H = []
    for i, (M, r, k) in enumerate(zip(d['M'], d['r'], d['style'])):
        n, c, ro = STYLES[int(k)]; B = Bag(f'hoard{i}'); B.add(ball(float(r), 56, 80), mirror_glass(n, tuple(c), ro, (.80, .76, .66) if k == 4 else None))
        if k == 5: B.add(lathe(np.array([.200, .215, .205, .16, .15]) * r, np.array([.965, 1.00, 1.045, 1.045, .90]) * r, 32), mirror_glass(n, tuple(c), ro))      # bare glass neck
        else: B.add(cap_parts(float(r), i % 3 != 2), gold())
        q = B.done(); q.matrix_world = Matrix(M.tolist()); H.append(q)
    return o, H

# ------------------------------------------------------------------ the cat flap
def flap():
    F = W.FLAP; w, h = F['w'] / 2 - .0012, F['h'] - .0020; n, m = 13, 11; u, v = np.meshgrid(np.linspace(-w, w, n), np.linspace(-h, -.0012, m), indexing='ij'); t = .0013; B = Bag('flap'); f = grid(n, m); V = lambda s: np.stack([u, 0 * u + s * t, v], -1).reshape(-1, 3); fm = smoky(); B.add((V(-1), f), fm); B.add((V(1), f[:, ::-1]), fm)
    dk = plain('flap_dark', (.022, .023, .025), .42); e = .0032
    for a, b in (((-w, -.0016, -h), (-w + e, .0016, 0)), ((w - e, -.0016, -h), (w, .0016, 0)), ((-w, -.0019, -.010), (w, .0019, 0)), ((-w + .035, -.0019, -h), (w - .035, .0019, -h + .013))): B.add(box(a, b), dk)      # edging, hinge bar, magnet strip
    o = B.done(False, (F['x'], W.DOOR['t'] / 2, F['z0'] + F['h'])); a = TR['flap'].reshape(-1) / 2; drive(o, F3, quat=np.stack([np.cos(a), -np.sin(a), 0 * a, 0 * a], 1)); B = Bag('flap_frame'); x0, x1, z0, z1 = F['x'] - F['w'] / 2, F['x'] + F['w'] / 2, F['z0'], F['z0'] + F['h']; b = .020
    for y0, y1 in ((-.003, .0004), (W.DOOR['t'] - .0004, W.DOOR['t'] + .003)): [B.add(box((p, y0, q), (r, y1, s)), dk) for p, q, r, s in ((x0 - b, z0 - b, x1 + b, z0), (x0 - b, z1, x1 + b, z1 + b), (x0 - b, z0, x0, z1), (x1, z0, x1 + b, z1))]
    fr = B.done(False); bv = fr.modifiers.new('b', 'BEVEL'); bv.width = .0015; bv.segments = 2; return o

# ------------------------------------------------------------------ the car across the street
def car():
    """A big SUV; local frame x forward, z up from the road, origin under the middle of the front bumper; modelled 4.6 m long and enlarged by K."""
    K = 1.10
    s = np.array([0, .03, .10, .25, .60, 1.00, 1.12, 1.30, 1.50, 1.72, 1.90, 2.30, 2.75, 3.30, 3.80, 4.08, 4.25, 4.40, 4.50, 4.56, 4.58]); ip = lambda a, b: np.interp(s, a, b); w = ip([0, .10, .30, .9, 3.6, 4.4, 4.58], [.72, .84, .905, .935, .935, .885, .78]); belt = ip([0, .03, .12, .35, 1.05, 2., 4.2, 4.5, 4.58], [.66, .84, .955, 1.0, 1.085, 1.10, 1.14, 1.10, .95]); roof = ip([0, 1.05, 1.12, 1.72, 1.95, 2.75, 3.8, 4.08, 4.42, 4.58], [0, 0, 1.085, 1.56, 1.635, 1.68, 1.64, 1.58, 1.14, 0]); bot = ip([0, .10, .5, 4.1, 4.58], [.36, .27, .24, .26, .42]); G = np.clip(roof - belt, 0, None); k = W.ss(0, .25, G)
    hx = [0, .80, .97, 1., .985, .94]; Z = [bot, bot, bot + .16, .60 + 0 * s, belt - .10, belt - .012]; X = [w * q for q in hx] + [w * (.92 * (1 - k) + .905 * k), w * (.84 * (1 - k) + .835 * k), w * (.70 * (1 - k) + .765 * k), w * (.45 * (1 - k) + .56 * k), 0 * w]; Z += [belt + .012, belt + .020 * (1 - k) + .60 * G, belt + .028 * (1 - k) + .93 * G, belt + .036 * (1 - k) + 1.0 * G, belt + .042 * (1 - k) + 1.02 * G]; X, Z = np.array(X).T, np.array(Z).T; Z = np.maximum(Z, bot[:, None])
    H = np.stack([np.repeat(-s[:, None], 11, 1), X, Z], -1); V = np.concatenate([H, H[:, -2:0:-1] * [1, -1, 1]], 1); m = V.shape[1]; sc = V[[0, -1]].copy(); sc[..., 1] *= .02; sc[..., 2] = .62; V = np.concatenate([sc[:1], V, sc[1:]]); F = grid(len(V), m, True); col = F[:, 0] % m; row = F[:, 0] // m - 1; col = np.where(col >= 10, 19 - col, col); smid = np.append(s, s[-1])[np.clip(row, 0, len(s) - 1)]; side = np.isin(col, (6, 7)) & (smid >= 1.29) & (smid < 4.0) & ~np.isin(smid, (2.30,)); front = (col >= 7) & (smid >= 1.11) & (smid < 1.72); rear = (col >= 7) & (smid >= 4.07) & (smid < 4.35); gm = side | front | rear
    E = bpy.data.objects.new('car', None); bpy.context.scene.collection.objects.link(E); paint = plain('car_paint', (.030, .040, .055), .28, metal=.4, coat=1.); gl = plain('car_glass', (.006, .007, .008), .06, coat=.5); dk = plain('car_dark', (.010, .010, .011), .7); V = V.reshape(-1, 3); B = Bag('car_body'); B.add((V, F[~gm]), paint); B.add((V, F[gm]), gl); g = np.random.default_rng(71)
    for x in (-.86, -3.62):
        for y in (-1, 1): v, f = lathe([.001, .19, .20, .235, .30, .335, .345, .335, .30, .001], [.105, .100, .110, .112, .118, .105, 0, -.105, -.11, -.11], 36); q = v @ rx(-y * np.pi / 2).T + [x, y * .840, .345]; hub = f[:, 0] < 72; B.add((q, f[hub]), plain('car_alloy', (.35, .36, .38), .35, metal=1.)); B.add((q, f[~hub]), dk)
    B.add(box((-.02, -.52, .60), (.012, .52, .80)), dk); B.add(box((-.01, -.74, .36), (.020, .74, .47)), dk); [B.add((ball(1., 9, 12)[0] * [.07, .10, .075] + [-1.42, y * 1.03, 1.12], ball(1., 9, 12)[1]), paint) for y in (-1, 1)]; B.add(box((.013, -.26, .47), (.020, .26, .58)), plain('car_plate', (.5, .5, .48), .4))
    Zt = lambda x, j: np.interp(-x, s, Z[:, j])
    for a, b, hw, h in ((-1.98, -4.06, .60, .085), (-.20, -1.02, .74, .045)):      # snow on roof and hood
        u, v, e = dome(44, 40, .5); X_ = (a + b) / 2 + (a - b) / 2 * u; r = np.abs(v); zz = Zt(X_, 10) - (Zt(X_, 10) - Zt(X_, 8)) * r ** 2.2; B.add(pillow(X_, hw * v * (1 + .03 * np.sin(5 * X_)), zz, e * h * (1 + .16 * lump(np.stack([X_, v, 0 * v], -1), 7, 72))), snow())
    body = B.done(); body.parent = E; body.scale = (K,) * 3; on = W.car(F3 / FPS)[3]; B = Bag('car_lamps'); lm, t = material('lit_headlamp')
    if t: v_ = t.n('ShaderNodeValue', name='on'); fc = t.m('POWER', t.m('SUBTRACT', 1., t.n('ShaderNodeLayerWeight', {0: .5}).outputs[1]), 3.); t.n('ShaderNodeOutputMaterial', {0: t.n('ShaderNodeAddShader', {0: t.n('ShaderNodeEmission', {0: (1., .90, .74, 1), 1: t.m('MULTIPLY', t.m('MULTIPLY', v_, 650.), fc)}), 1: t.n('ShaderNodeBsdfPrincipled', {'Base Color': (.25, .26, .28, 1), 'Roughness': .08, 'Metallic': .6})})}); lm.cycles.emission_sampling = 'NONE'; animate(lm.node_tree, 'nodes["on"].outputs[0].default_value', F3, on)     # what one sees of the lamps; the light itself comes from two spots
    tm, t = material('lit_tail')
    if t: v_ = t.n('ShaderNodeValue', name='on'); t.n('ShaderNodeOutputMaterial', {0: t.n('ShaderNodeBsdfPrincipled', {'Base Color': (.22, .004, .006, 1), 'Roughness': .15, 'Emission Color': (1., .018, .010, 1), 'Emission Strength': t.m('MULTIPLY', v_, 7.)})}); tm.cycles.emission_sampling = 'FRONT'; animate(tm.node_tree, 'nodes["on"].outputs[0].default_value', F3, on)
    bl_ = ball(1., 14, 20)
    for y in (-1, 1): B.add((bl_[0] * [.055, .125, .072] + [-.075, y * L.LAMP_Y / K, L.LAMP_Z / K], bl_[1]), lm); B.add(box((-4.30, y * .72, .92), (-4.60, y * .87, 1.06)), tm)
    q = B.done(); q.parent = E; q.scale = (K,) * 3
    for i, y in enumerate((1, -1)):
        ld = bpy.data.lights.new(f'headlight{i}', 'SPOT'); ld.shadow_soft_size = .07; ld.spot_size = np.radians(140); ld.spot_blend = .3; ld.color = (1., .90, .74); ld.use_nodes = True; t = NT(ld.node_tree); n = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeTexCoord').outputs['Normal']}); a, b = (t.m('DIVIDE', n.outputs[j], n.outputs[2]) for j in (0, 1)); G2 = lambda p, r: t.m('EXPONENT', t.m('MULTIPLY', t.m('ADD', t.m('POWER', t.m('ABSOLUTE', t.m('DIVIDE', a, p)), 2.), t.m('POWER', t.m('ABSOLUTE', t.m('DIVIDE', b, r)), 2.)), -1.))
        t.n('ShaderNodeOutputLight', {0: t.n('ShaderNodeEmission', {1: t.m('ADD', t.m('MULTIPLY', G2(*L.SPREAD), .86), t.m('MULTIPLY', G2(.75, .32), .14))})}); o = bpy.data.objects.new(ld.name, ld); bpy.context.scene.collection.objects.link(o); o.parent = E; f = unit(np.array([1., 0, -.012])); r = np.array([0, -1., 0]); o.matrix_local = Matrix(np.block([[np.stack([r, np.cross(r, f), -f], 1), np.array([[.02], [y * L.LAMP_Y], [L.LAMP_Z]])], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist()); o.visible_camera = False; o.visible_glossy = False; animate(ld, 'energy', F3, 4 * math.pi * L.LAMP_I * on)
    x, y, h, _ = W.car(F3 / FPS); z = np.full(len(x), L.road_z(0, 0)); drive(E, F3, np.stack([x, y, z], 1), np.stack([np.cos(h / 2), 0 * h, 0 * h, np.sin(h / 2)], 1)); return E, [body, q]

# ------------------------------------------------------------------ all of it
def snow_lanterns(objs=None):
    """Call once after stage.build_set(): snow that lies over strings of lights (rail caps, blankets on the shrubs) glows where bulbs are buried under it. Bakes lights.snow_glow into a vertex attribute and
    adds it as emission to a copy of the snow material; the meshes may still move under the cat's paws."""
    done = []
    for o in objs or [o for o in bpy.data.objects if o.type == 'MESH' and (o.name.startswith('rail_cap') or o.name.startswith('shrubs_snow'))]:
        me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); G = L.snow_glow(v.reshape(-1, 3), ('rail',) if o.name.startswith('rail') else ('shrubs',)); a = me.attributes.get('glow') or me.attributes.new('glow', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', G.astype(np.float32).ravel())
        for i, m in enumerate(me.materials):
            c = bpy.data.materials.get(m.name + '_lantern')
            if not c: c = m.copy(); c.name = m.name + '_lantern'; t = NT(c.node_tree, False); out_ = next(n for n in c.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'); src = out_.inputs[0].links[0].from_socket; t.put(out_.inputs[0], t.n('ShaderNodeAddShader', {0: src, 1: t.n('ShaderNodeEmission', {0: vec(t, 'glow'), 1: 1.})})); c.cycles.emission_sampling = 'NONE'
            me.materials[i] = c
        done.append((o.name, G.max(0).round(2).tolist()))
    return done
def build_decor():
    """Builds the lot. Nothing needs a call per frame ('set' is None): all motion is in f-curves. props: objects that move and need motion blur."""
    strands(); trees(); wreath(); snowman(); reindeer(); sled(); orn, hoard = ornaments(); fl = flap(); E, body = car()
    for o in (orn, fl, *body): o.cycles.use_motion_blur = True; o.cycles.motion_steps = 1
    return dict(props=[orn, fl, *body], orn=orn, hoard=hoard, flap=fl, car=E, set=None)
