"""Where every Christmas light is: strands of bulbs with colour, direction, strength and wire, in plain numpy, for the builder (decor.py), the falling snow and the sound.
python3 lights.py BUILD_DIR   ->  BUILD_DIR/lights.npz  (pos, col, power, kind, twinkle, strand, names)"""
import numpy as np, sys
from functools import lru_cache
import world as W
from world import ss

# ------------------------------------------------------------------ the bulbs themselves
# kind: number, radiance of the glass at film exposure 1 (its strongest channel), profile of the glass (radius, height above the socket) in metres
def _c9(k=1.): h = np.array([0, .003, .009, .017, .026, .035, .043, .049, .0535, .0560]); r = np.array([.0088, .0108, .0135, .0147, .0142, .0122, .0092, .0062, .0034, .0004]); return r * k, h * k
def _mini(k=1.): return np.array([.0019, .0025, .0024, .0016, .0002]) * k, np.array([0, .0025, .0070, .0110, .0135]) * k
def _flame(): return np.array([.0040, .0078, .0088, .0070, .0036, .0003]), np.array([0, .006, .013, .024, .036, .044])
KINDS = dict(c9=(0, 105., _c9()), icicle=(1, 48., _mini(1.1)), mini=(2, 48., _mini()), tree=(3, 48., _mini(1.25)), candle=(4, 42., _flame()), far=(5, 95., _c9(1.25)), cane=(6, 3., None), star=(7, 14., None))
def lathe_area(r, h): return float((np.pi * (r[1:] + r[:-1]) * np.hypot(np.diff(r), np.diff(h))).sum())
AREA = {k: lathe_area(*v[2]) for k, v in KINDS.items() if v[2]}
def glow(u): return .55 + .95 * np.exp(-((u - .42) / .27) ** 2)      # the glass is brightest abreast of the filament; u = height along the bulb 0..1
def mean_glow(r, h): r, h = np.asarray(r), np.asarray(h); w = (r[1:] + r[:-1]) * np.hypot(np.diff(r), np.diff(h)); g = glow(h / h[-1]); return float((w * (g[1:] + g[:-1]) / 2).sum() / w.sum())

RED, GREEN, BLUE, AMBER, PINK = (1., .022, .010), (.020, 1., .085), (.018, .110, 1.), (1., .270, .012), (1., .050, .420)
WARM, COOL, FLAME, GOLD = (1., .56, .20), (.66, .84, 1.), (1., .46, .11), (1., .62, .22)
MULTI = np.array([RED, GREEN, BLUE, AMBER, PINK]); REL = np.array([1., .62, 1.15, .72, .80])     # strengths that look alike: the eye takes little light from blue, much from green
F_TW = .30                                                          # slow blinking, cycles per second of world time
def twinkle(tau, tw):
    """Brightness factor of the bulbs with (phase, depth) rows tw at world time tau."""
    tw = np.asarray(tw); return 1 - tw[..., 1] * (.5 - .5 * np.cos(2 * np.pi * F_TW * tau + tw[..., 0]))

# ------------------------------------------------------------------ helpers
def unit(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def resample(P, step, ends=True):
    """Points every ~step along a polyline."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = max(int(round(L[-1] / step)), 1); s = np.linspace(0, L[-1], n + 1) if ends else (np.arange(n) + .5) * L[-1] / n
    return np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)
def slack(P, sag, g, n=5):
    """Wire through the points P, hanging a little between them."""
    t = np.linspace(0, 1, n, endpoint=False)[:, None]; d = (sag * g.uniform(.4, 1.5, len(P) - 1))[:, None, None]; Q = P[:-1, None] * (1 - t) + P[1:, None] * t - d * 4 * t * (1 - t) * [0, 0, 1.]; return np.concatenate([Q.reshape(-1, 3), P[-1:]])
def strand(kind, pos, axis, col=WARM, wire=(), rel=1., tw=None, multi=None, wcol='green'):
    """multi: index of the first colour of the MULTI sequence."""
    pos = np.asarray(pos, float); n = len(pos); ax = unit(np.broadcast_to(np.asarray(axis, float), (n, 3))); i = None if multi is None else (np.arange(n) + multi) % 5
    c = np.broadcast_to(np.asarray(col, float), (n, 3)).copy() if i is None else MULTI[i]; w = np.full(n, KINDS[kind][1]) * rel * (1 if i is None else REL[i])
    return dict(pos=pos, col=c, kind=kind, r=KINDS[kind][2][0].max() if KINDS[kind][2] else .015, watts=w, axis=ax, wire=[np.asarray(q, float) for q in wire], twinkle=np.zeros((n, 2)) if tw is None else tw, wcol=wcol)
def c9_line(P, first, g, step=.30, up=(0, -.45, .9), sag=.012, kind='c9', **k):
    """Big bulbs clipped along an edge every 30 cm; the wire hangs slack between the clips."""
    q = resample(P, step); return strand(kind, q, np.asarray(up) + g.normal(0, .13, (len(q), 3)), wire=[slack(q - unit(np.asarray(up, float)) * .012, sag, g)], **(dict(multi=first) if 'col' not in k else {}), **k)
def icicles(P, g, every=.105, bulb=.070):
    """Drops of 20 - 60 cm hanging from a horizontal wire."""
    q = resample(P, every, False); q[:, :2] += g.normal(0, .008, (len(q), 2)); cyc = np.array([.30, .52, .22, .60, .38, .20, .46, .26])[np.arange(len(q)) % 8]; L = np.clip(cyc + g.uniform(-.05, .05, len(q)), .20, .60); pos, ax, wire = [], [], [slack(resample(P, .3), .010, g)]
    for p, l in zip(q, L):
        m = int(l / bulb); z = -l + bulb * np.arange(m)[::-1]; w = np.array([*g.normal(0, .0035, (m, 2)).T, z]).T + p; pos.append(w); ax.append(np.stack([g.normal(0, .55, m), g.normal(0, .55, m), np.full(m, -1.)], 1)); wire.append(np.concatenate([p[None], w]))
    return strand('icicle', np.concatenate(pos), np.concatenate(ax), wire=wire, wcol='white')
def helix(C, a, b, pitch, bulb, g, U, V, start=0., out=.004):
    """Wire wound round a rectangular bar with half sides a (along U) and b (along V), centre line C[0] -> C[1]."""
    C = np.asarray(C, float); L = np.linalg.norm(C[1] - C[0]); n = max(int(L / pitch * 48), 8); t = np.linspace(0, 1, n); th = start + 2 * np.pi * t * L / pitch; c, s = np.cos(th), np.sin(th); k = 1 / np.maximum(np.abs(c) / 1., np.abs(s) / 1.); u, v = np.clip(c * k, -1, 1) * (a + out), np.clip(s * k, -1, 1) * (b + out)
    P = C[0] + (C[1] - C[0]) * t[:, None] + u[:, None] * np.asarray(U, float) + v[:, None] * np.asarray(V, float); q = resample(P, bulb); i = np.clip(np.round(np.linspace(0, n - 1, len(q))).astype(int), 0, n - 1); o = unit(q - (C[0] + unit(C[1] - C[0]) * ((q - C[0]) @ unit(C[1] - C[0]))[:, None])); T = unit(np.gradient(P, axis=0))[i]
    return P, q + o * .0015, o + .9 * T * np.where(np.arange(len(q)) % 2, 1, -1)[:, None] + g.normal(0, .2, q.shape)
def cat(*S):
    """Join strands of one kind."""
    o = dict(S[0])
    for k in ('pos', 'col', 'watts', 'axis', 'twinkle'): o[k] = np.concatenate([s[k] for s in S])
    o['wire'] = sum([s['wire'] for s in S], []); return o

# ------------------------------------------------------------------ shapes that the builder shares with the lights
TREE_TOP = .05                                                       # height of the bare leader above the uppermost boughs
def tree_r(u): return np.clip(1 - np.asarray(u, float), 0, 1) ** .88 * (1 - .22 * np.exp(-np.asarray(u, float) / .05))    # reach of the boughs at u = 0 (lowest) .. 1 (top), relative
def tree_lights(x, y, z0, h, r, pitch, bulb, seed, start=0.):
    """Spiral of minis over the tips of a conical tree standing on z0."""
    g = np.random.default_rng(seed); zb = z0 + .13 * h; H = z0 + h - TREE_TOP - zb; u = np.linspace(.02, .97, 4000); R = r * tree_r(u); th = start + 2 * np.pi * u * H / pitch; k = 1 + .06 * np.sin(5.3 * th) ; P = np.stack([x + R * k * np.cos(th), y + R * k * np.sin(th), zb + u * H - .10 * R], 1); q = resample(P, bulb)
    o = unit((q - [x, y, 0]) * [1, 1, 0]); q = q + o * g.normal(0, .025, (len(q), 1)) + g.normal(0, .012, q.shape); tw = np.stack([g.uniform(0, 2 * np.pi, len(q)), .75 * (g.random(len(q)) < .30)], 1)
    return strand('tree', q, o + [0, 0, .8] + g.normal(0, .5, q.shape), multi=seed, wire=[slack(q - o * .01, .012, g, 3)], tw=tw)
def tree_hang(x, y, z0, h, r, n, seed):
    """Places (n, 3) at the bough tips where glass balls hang."""
    g = np.random.default_rng(seed); zb = z0 + .13 * h; H = z0 + h - TREE_TOP - zb; u = 1 - np.sqrt(np.linspace(.02, .96, n)); th = np.arange(n) * 2.39996 + g.normal(0, .25, n); R = r * tree_r(u) * g.uniform(.92, 1.02, n); return np.stack([x + R * np.cos(th), y + R * np.sin(th), np.maximum(zb + u * H - .16 * R - .03, z0 + .33)], 1)
TREE_BASE = 0.                                                       # soil under the yard spruce

DEER_AZ = np.radians(240.)                                           # the way the wire reindeer looks: broadside to the run across the lawn and to the front walk
def deer_wires():
    """Polylines of the wire reindeer in the world: (lit outlines, unlit hoops and stays). Local frame x forward, y left, z up from the soil."""
    e = lambda x, z, b, a, tilt=0., n=17: (lambda t: np.stack([x + a * np.cos(t) * np.sin(tilt), b * np.sin(t), z + a * np.cos(t) * np.cos(tilt)], 1))(np.linspace(0, 2 * np.pi, n))
    S = [(-.37, .755, .040, .055, 0), (-.31, .735, .085, .105, 0), (-.18, .715, .105, .125, 0), (0., .715, .110, .130, 0), (.17, .730, .110, .135, 0), (.29, .760, .085, .115, .25), (.375, .850, .058, .080, .75), (.435, .955, .045, .062, .85), (.470, 1.040, .040, .055, .9)]; H = np.array([e(*s[:2], s[2], s[3], s[4]) for s in S]); hoops = list(H)
    lines = [H[:, k] for k in (0, 3, 6, 8, 10, 13)]; lit = [lines[0], lines[2], lines[4], lines[3]]; dim = [lines[1], lines[5]]
    head = [(.455, 1.055, .046, .058, .2), (.545, 1.035, .040, .050, .1), (.625, 1.000, .026, .032, 0.), (.675, .985, .018, .022, 0.)]; K = np.array([e(*s) for s in head]); hoops += list(K); lit += [K[:, 0], K[:, 8]]; dim += [K[:, 4], K[:, 12]]
    for s in (-1, 1):
        lit += [np.array([(.20, s * .090, .66), (.225, s * .085, .42), (.215, s * .080, .22), (.225, s * .080, 0)]), np.array([(-.25, s * .085, .70), (-.225, s * .085, .52), (-.325, s * .080, .34), (-.300, s * .080, 0)])]   # legs
        dim += [np.array([(.265, s * .090, .67), (.260, s * .085, .42), (.243, s * .080, .22), (.250, s * .080, 0)]), np.array([(-.33, s * .080, .70), (-.285, s * .085, .52), (-.355, s * .080, .34), (-.325, s * .080, 0)])]
        a = np.array([(.450, s * .030, 1.105), (.405, s * .085, 1.180), (.375, s * .150, 1.250), (.385, s * .185, 1.330), (.430, s * .190, 1.385)]); lit += [a, np.array([a[1], (.470, s * .110, 1.225), (.505, s * .115, 1.275)]), np.array([a[2], (.320, s * .185, 1.290), (.290, s * .200, 1.340)])]; dim += [np.array([(.455, s * .040, 1.09), (.415, s * .110, 1.115), (.425, s * .085, 1.075), (.455, s * .040, 1.07)])]   # antlers, ears
    dim += [np.array([(-.385, 0, .79), (-.440, 0, .80), (-.450, 0, .74), (-.385, 0, .71)])]; c, s = np.cos(DEER_AZ), np.sin(DEER_AZ); M = np.array([[c, -s, 0], [s, c, 0], [0, 0, .93]]); T = lambda P: np.asarray(P, float) @ M.T + [*W.REINDEER, 0.]; return [T(p) for p in lit], [T(p) for p in dim + hoops]
WREATH = dict(c=np.array([W.DOOR['x'], -.055, W.FLOOR + 1.55]), R=.185, r=.062)
STAR = np.array([W.TREE_IN['x'], W.TREE_IN['y'], W.FLOOR + W.TREE_IN['h'] + .05])
CANE_H, CANE_R = .60, .0125                                           # visible height above the snow, half thickness
def cane_line(i, n=36):
    """Centre line of candy cane i from the snow up and over the hook (towards the lawn, away from the walk)."""
    x, y = W.CANES[i]; z = float(W.snow_z(x, y)); s = -1. if x < W.DOOR['x'] else 1.; R = .062; h = CANE_H - R; a = np.linspace(0, np.pi * 1.12, n // 2); P = np.concatenate([np.stack([np.zeros(n // 2), np.linspace(-.12, h, n // 2, endpoint=False)], 1), np.stack([R - R * np.cos(a), h + R * np.sin(a)], 1)]); g = np.random.default_rng(40 + i); t = g.normal(0, .035, 2)
    return np.stack([x + s * P[:, 0] + t[0] * P[:, 1], y + t[1] * P[:, 1], z + P[:, 1]], 1)
# neighbours, in the same order as world.NEIGHBOURS: half width of the front, eave height, ridge height, style. The front wall's middle stands at world's x, y
NB = [(5.6, 3.1, 5.6, 'warm'), (6.0, 5.3, 7.8, 'multi'), (6.2, 3.0, 5.4, 'cool'), (5.8, 5.2, 7.6, 'warmgable'), (6.0, 3.1, 5.6, 'multi')]
def nb_frame(i): x, y, a = W.NEIGHBOURS[i]; c, s = round(np.cos(a)), round(np.sin(a)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]), np.array([x, y, 0.])

# ------------------------------------------------------------------ all strands
Y_G = -W.OVER - .055; Z_G = W.EAVE - .015                             # the gutter's outer lip, where the clips sit
Y_P = W.P_EAVE - .055; Z_P = W.P_ROOF[1] - .015
PX = (W.PORCH[0] - .22, W.PORCH[2] + .22)                             # the porch roof overhangs its deck a little at the ends
def rake(x0): t = np.linspace(0, 1, 2)[:, None]; return np.array([x0, -W.OVER, W.EAVE + .02]) * (1 - t) + np.array([x0, (W.HOUSE[1] + W.HOUSE[3]) / 2, W.RIDGE + .02]) * t
@lru_cache(None)
def layout():
    S = {}; g = np.random.default_rng(1224); X0, X1 = W.HOUSE[0] - W.OVER, W.HOUSE[2] + W.OVER; G = W.GARAGE; gx = (G[0] + G[2]) / 2; gy = G[1] - W.OVER - .055; k = (W.G_RIDGE - W.G_EAVE) / (gx - G[0])
    S['main_eave'] = c9_line([(X0, Y_G, Z_G), (X1, Y_G, Z_G)], 0, g)
    S['main_rakes'] = cat(c9_line(rake(X0 - .03), 2, g, up=(-.3, -.5, .8)), c9_line(rake(X1 + .03), 4, g, up=(.3, -.5, .8)))
    S['porch_eave'] = c9_line([(PX[0], Y_P, Z_P), (PX[1], Y_P, Z_P)], 1, g); S['porch_west'] = c9_line([(PX[0] - .03, W.P_EAVE + .12, W.P_ROOF[1] + .05), (PX[0] - .03, -.06, W.P_ROOF[0] - .01)], 3, g, up=(-.5, 0, .85))
    S['garage_gable'] = cat(c9_line([(G[0] + .10, gy, W.G_EAVE + .10 * k), (gx, gy, W.G_RIDGE + .01)], 0, g), c9_line([(gx + .28, gy, W.G_RIDGE - .28 * k), (G[2] + W.OVER, gy, W.G_EAVE - W.OVER * k)], 3, g)); S['garage_eave'] = c9_line([(G[2] + W.OVER + .03, gy + .15, W.G_EAVE - W.OVER * k + .01), (G[2] + W.OVER + .03, G[3], W.G_EAVE - W.OVER * k + .01)], 2, g, up=(.5, 0, .85))
    dx = (W.SIDELIGHTS[0][0] - .10, W.SIDELIGHTS[1][1] + .10); dz = W.FLOOR + W.DOOR['h'] + .16; S['door_frame'] = c9_line([(dx[0], -.040, W.FLOOR + .16), (dx[0], -.040, dz), (dx[1], -.040, dz), (dx[1], -.040, W.FLOOR + .16)], 1, g, step=.285, up=(0, -1, .25), sag=.006)
    S['porch_icicles'] = icicles([(PX[0] + .04, Y_P + .012, Z_P - .035), (PX[1] - .04, Y_P + .012, Z_P - .035)], g); S['garage_icicles'] = icicles([(G[0] + .12, G[1] - .030, W.G_EAVE - .16), (G[2] - .05, G[1] - .030, W.G_EAVE - .16)], g)
    # hand rail (the board is 4 x 14 cm, its top at RAIL) and posts
    zc = W.RAIL - .02; hp = W.POST / 2 + .012; bars = [((a + hp, W.RAIL_Y, zc), (b - hp, W.RAIL_Y, zc), (0, 1, 0)) for a, b in W.RAIL_SPANS] + [((x, W.RAIL_Y + hp, zc), (x, -.03, zc), (1, 0, 0)) for x in (W.PORCH[0], W.PORCH[2])]; R = []
    for i, (a, b, u) in enumerate(bars): P, q, ax = helix((a, b), W.RAIL_W / 2, .02, .215, .062, g, u, (0, 0, 1), g.uniform(0, 6)); R.append(strand('mini', q, ax, wire=[P]))
    S['rail'] = cat(*R); R = []
    for i, x in enumerate(W.POSTS):
        for z0, z1 in (((W.FLOOR + .05, W.RAIL - .09), (W.RAIL + .09, W.P_ROOF[1] - .16))): P, q, ax = helix(((x, W.RAIL_Y, z0), (x, W.RAIL_Y, z1)), W.POST / 2, W.POST / 2, .15, .078, g, (1, 0, 0), (0, 1, 0), i * 1.3); R.append(strand('mini', q, ax, wire=[P]))
    S['posts'] = cat(*R); R = []
    for x, y, r, h in W.SHRUBS:                                       # nets: rows of a hexagonal mesh laid over the domes
        rows = max(int(h * 1.25 / .15), 4); pos, wire = [], []
        for j in range(rows):
            a = (j + .35) / rows * np.pi * .47; n = max(int(2 * np.pi * r * np.sin(a) / .155), 4); th = 2 * np.pi * (np.arange(n) + .5 * (j % 2)) / n + .3 * j; rr = shrub_r(np.full(n, a), th, x); p = np.stack([x + rr * r * np.sin(a) * np.cos(th), y + rr * r * np.sin(a) * np.sin(th), rr * h * np.cos(a)], 1); pos.append(p); wire.append(np.concatenate([p, p[:1]]))
        q = np.concatenate(pos); o = unit((q - [x, y, 0]) / [r * r, r * r, h * h]); R.append(strand('mini', q + o * .004, o + g.normal(0, .5, q.shape), wire=wire))
    S['shrubs'] = cat(*R)
    a = np.linspace(0, 2 * np.pi, 44, endpoint=False); w = WREATH; b = a * 5; rr = w['r'] * 1.12; q = w['c'] + np.stack([(w['R'] + rr * np.cos(b)) * np.sin(a), -rr * np.abs(np.sin(b)) * .9 - .012, (w['R'] + rr * np.cos(b)) * np.cos(a)], 1); S['wreath'] = strand('mini', q, unit(q - w['c'] - w['R'] * np.stack([np.sin(a), 0 * a, np.cos(a)], 1)) + g.normal(0, .3, q.shape) + [0, -.5, 0], wire=[np.concatenate([q, q[:1]]) + [0, .012, 0]])
    lit, _ = deer_wires(); R = []
    for P in lit: q = resample(P, .052, False); q = q[q[:, 2] > W.SNOW + .01]; R.append(strand('mini', q + g.normal(0, .003, q.shape), g.normal(0, 1, q.shape), wire=[P + [0, 0, .004]], wcol='white'))
    S['reindeer'] = cat(*R); T = W.TREE_IN; S['tree_in'] = tree_lights(T['x'], T['y'], W.FLOOR, T['h'], T['r'], .175, .115, 5); T = W.YARD_TREE; S['yard_tree'] = tree_lights(T['x'], T['y'], TREE_BASE, T['h'], T['r'], .185, .115, 8, 2.)
    S['star'] = strand('star', STAR[None], (0, 0, 1), GOLD); S['candles'] = strand('candle', [((a + b) / 2, W.WALL + .045, z0 + .215) for a, b, z0, z1, k in W.WINDOWS if k == 'up'], (0, 0, 1), FLAME)
    m = 8; R = []                                                     # the canes glow along their whole length: eight points stand for each
    for i in range(len(W.CANES)): P = cane_line(i); P = P[P[:, 2] > W.snow_z(*W.CANES[i])]; q = resample(P, np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / m, False); R.append(strand('cane', q, (0, 0, 1), (1., .53, .47)))
    S['canes'] = cat(*R)
    for i, (hw, ez, rz, style) in enumerate(NB):
        R, t = nb_frame(i); f = lambda P: np.asarray(P, float) @ R.T + t; kw = dict(warm=dict(col=WARM), cool=dict(col=COOL), warmgable=dict(col=WARM), multi={})[style]; L = [c9_line(f([(-hw - .4, -.5, ez), (hw + .4, -.5, ez)]), i, g, step=.42, up=R @ [0, -.4, .9], kind='far', **kw)]
        if style in ('warmgable', 'multi'): L += [c9_line(f([(s * (hw + .4), -.45, ez + .03), (s * (hw + .4), 4., rz)]), i + 2, g, step=.42, up=R @ [0, -.4, .9], kind='far', **kw) for s in (-1, 1)]
        if style == 'cool': L += [c9_line(f([(s * (hw - .1), -.12, .4), (s * (hw - .1), -.12, ez - .3)]), 0, g, step=.42, up=R @ [0, -1, .1], sag=.004, kind='far', **kw) for s in (-1, 1)]
        if style == 'warm': L += [c9_line(f([(-.65, -.12, .5), (-.65, -.12, 2.55), (.65, -.12, 2.55), (.65, -.12, .5)]), 0, g, step=.42, up=R @ [0, -1, .1], sag=.004, kind='far', **kw)]
        S[f'neighbour{i}'] = cat(*L)
        if i in (1, 4): n = len(S[f'neighbour{i}']['pos']); S[f'neighbour{i}']['twinkle'] = np.stack([g.uniform(0, 6.28, n), .6 * (g.random(n) < .35)], 1)
    return S
def shrub_r(a, th, x): return 1.015 + .035 * np.sin(3 * th + 5 * x) * np.sin(a) + .02 * np.sin(7 * th + 3 * a)      # lumpy domes: relative radius at polar angle a from the top, azimuth th

CANE_AREA = 2 * np.pi * CANE_R * (CANE_H + .135)
def area(kind): return AREA.get(kind) or dict(cane=CANE_AREA / 8, star=.030)[kind]
def flat():
    """All bulbs in flat arrays. power = radiance of the glass (strongest channel, film exposure 1) x its area in m2; a bulb gives an irradiance of about col * power / (4 d^2) at a distance d."""
    S = layout(); n = {k: len(s['pos']) for k, s in S.items()}
    return dict(pos=np.concatenate([s['pos'] + s['axis'] * (.4 * KINDS[s['kind']][2][1][-1] if KINDS[s['kind']][2] else 0.) for s in S.values()]), col=np.concatenate([s['col'] for s in S.values()]), power=np.concatenate([s['watts'] * area(s['kind']) for s in S.values()]), kind=np.concatenate([np.full(n[k], KINDS[s['kind']][0]) for k, s in S.items()]), twinkle=np.concatenate([s['twinkle'] for s in S.values()]), strand=np.concatenate([np.full(m, i) for i, m in enumerate(n.values())]), names=np.array(list(S)))
def snow_glow(P, names, ell=.016, albedo=.9):
    """Radiance (n, 3) that bulbs buried in snow add at points P of its surface: light diffusing through the ice grains, gone after a few times ell metres."""
    P = np.asarray(P, float); S = layout(); q = np.concatenate([S[k]['pos'] for k in names]); e = np.concatenate([S[k]['col'] * (S[k]['watts'] * area(S[k]['kind']))[:, None] for k in names]); out = np.zeros((len(P), 3))
    for i in range(0, len(P), 4096): d = np.sqrt(((P[i:i + 4096, None] - q[None]) ** 2).sum(-1) + .004 ** 2); out[i:i + 4096] = (albedo * np.exp(-d / ell) / (4 * np.pi * d * (d + 2 * ell))) @ e
    return out

# ------------------------------------------------------------------ the car's headlights
LAMP_Y, LAMP_Z, LAMP_I = .73, .95, 3000.                              # half the distance between them, height above the road, radiant intensity on the axis (radiance of a white wall at d metres = LAMP_I / pi / d^2)
SPREAD = (.34, .115)                                                  # full beam: e-folding half widths (tangents), sideways and up/down
def beam(dirs, axis):
    """Relative intensity of a headlight in the directions dirs (n, 3) when it points along axis (3,)."""
    d, a = unit(np.asarray(dirs, float)), unit(np.asarray(axis, float)); s = unit(np.cross(a, [0, 0, 1.])); u = np.cross(s, a); c = np.maximum(d @ a, 1e-3); h, v = d @ s / c, d @ u / c; return np.where(d @ a > .02, .86 * np.exp(-(h / SPREAD[0]) ** 2 - (v / SPREAD[1]) ** 2) + .14 * np.exp(-(h / .75) ** 2 - (v / .32) ** 2), 0.)
def road_z(x, y): return float(W.ground_z(0., -20.)) + .022
def car_lamps(t):
    """The two headlights at film time t (scalar): positions [2, 3], common direction [3], how far on 0..1."""
    x, y, a, on = (float(q) for q in W.car(t)); f, s = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); return np.array([x, y, road_z(x, y) + LAMP_Z]) + s * np.array([[LAMP_Y], [-LAMP_Y]]) - f * .06, unit(f + [0, 0, -.012]), on

if __name__ == '__main__':
    S = layout(); F = flat(); B = W.solids()
    for i, (k, s) in enumerate(S.items()): m = F['strand'] == i; print(f"{k:15s} {s['kind']:7s} {len(s['pos']):5d} bulbs  power {F['power'][m].sum():7.3f}  z {s['pos'][:, 2].min():.2f}..{s['pos'][:, 2].max():.2f}  wire {sum(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() for w in s['wire']):6.1f} m")
    print('total', len(F['pos']), 'bulbs, blinking', int((F['twinkle'][:, 1] > 0).sum()), 'inside solids', {k: int((W.box_dist(s['pos'], B) <= 0).sum()) for k, s in S.items() if (W.box_dist(s['pos'], B) <= 0).any()}, 'c9 area cm2 %.1f, mini %.2f' % (AREA['c9'] * 1e4, AREA['mini'] * 1e4), 'mean glow', {k: round(mean_glow(*KINDS[k][2]), 3) for k in AREA})
    if len(sys.argv) > 1: np.savez(sys.argv[1] + '/lights.npz', **{k: (v.astype(np.float32) if v.dtype == float else v) for k, v in F.items()}); print('lights.npz', {k: v.shape for k, v in F.items()})
