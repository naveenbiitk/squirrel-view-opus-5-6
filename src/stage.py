"""The set: house, porch and hall, garage, yard and street under snow that takes the cat's prints, plants, the houses around, blue-hour light, the eye. The layout is world.py's."""
from bl import *
import sys; sys.path.insert(0, ROOT + '/src')
import mats as MT, world as W
from world import ss, FLOOR
from geo_set import wob, bed_top, dome
from lights import NB, nb_frame, PX
from meshlib import grid_faces, tube, merge
SOF = W.EAVE - .16                                                   # underside of the house eaves
ROW = W.BARE_TREES[:3] + [(W.BARE_TREES[3][0] + .75, *W.BARE_TREES[3][1:])]    # the last trunk stands clear of the neighbour's eave

# ------------------------------------------------------------------ building kit
def _chamfer():
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]); V = np.array([(c[i], k) for i in range(8) for k in range(3)], object); S = np.array([v[0] for v in V], float); K = np.array([v[1] for v in V]); at = {(tuple(c[i]), k): i * 3 + k for i in range(8) for k in range(3)}; F = []
    for k in range(3):
        a, b = [q for q in range(3) if q != k]
        def p(s, u, v, w=k): e = [0, 0, 0]; e[k] = s; e[a] = u; e[b] = v; return at[tuple(e), w]
        for s in (-1, 1): F += [(p(s, -1, -1), p(s, 1, -1), p(s, 1, 1)), (p(s, -1, -1), p(s, 1, 1), p(s, -1, 1))]
        for u in (-1, 1):
            for v in (-1, 1): q = [p(-1, u, v, a), p(1, u, v, a), p(1, u, v, b), p(-1, u, v, b)]; F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    F += [tuple(i * 3 + k for k in range(3)) for i in range(8)]; F = np.array(F); X = S * 2; X[np.arange(24), K] = S[np.arange(24), K] * 3; N = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); fl = (N * X[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; return S, K, F
_S, _K, _F = _chamfer()
class Kit:
    """Collects boards, slabs and surfaces and merges them into one mesh per material. Every board has its own c and a grain coordinate g along its longest side."""
    def __init__(s, name, seed=0): s.n = name; s.g = np.random.default_rng(seed); s.d = {}
    def add(s, mat, v, f, smooth=False, g=None, c=0., bare=None):
        v = np.asarray(v, float).reshape(-1, 3); f = np.asarray(f); f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f; s.d.setdefault((mat, smooth), []).append((v, f, v if g is None else g, np.broadcast_to(np.asarray(c, float), (len(v),)), np.zeros(len(v)) if bare is None else bare))
    def boxes(s, mat, lo, hi, bev=.003, M=None, smooth=False, c=None):
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float)); n = len(lo); h = (hi - lo) / 2; m = (hi + lo) / 2; b = np.minimum(bev, h.min(1) * .9)[:, None, None]; e = np.repeat(h[:, None], 24, 1) - b; e[:, np.arange(24), _K] += b[:, 0]; L = e * _S; ax = np.argsort(-h, axis=1, kind='stable'); g = np.take_along_axis(L, np.repeat(ax[:, None], 24, 1), 2) + s.g.uniform(-40, 40, (n, 1, 3)); V = L + m[:, None]
        if M is not None: M = np.asarray(M, float); V = V @ M[:3, :3].T + M[:3, 3]
        s.add(mat, V, (_F[None] + 24 * np.arange(n)[:, None, None]).reshape(-1, 3), smooth, g.reshape(-1, 3), np.repeat(s.g.random(n) if c is None else np.full(n, c), 24))
    def box(s, mat, x0, y0, z0, x1, y1, z1, bev=.003, **k): s.boxes(mat, [x0, y0, z0], [x1, y1, z1], bev, **k)
    def bar(s, mat, a, b, w, h, bev=.002, up=(0, 0, 1), **k):
        """A straight batten from a to b, w wide and h high."""
        a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); X = (b - a) / L; Y = np.cross(up, X); Y /= np.linalg.norm(Y); M = np.eye(4); M[:3, :3] = np.stack([X, Y, np.cross(X, Y)], 1); M[:3, 3] = (a + b) / 2; s.boxes(mat, [-L / 2, -w / 2, -h / 2], [L / 2, w / 2, h / 2], bev, M=M, **k)
    def slab(s, mat, q, d):
        """A plate: top corners q (4 x 3), carried down by the vector d."""
        q = np.asarray(q, float); v = np.concatenate([q, q + d]); f = np.array([[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]); f = f if np.cross(q[1] - q[0], q[2] - q[0]) @ np.asarray(d, float) < 0 else f[:, ::-1]; s.add(mat, v[f].reshape(-1, 3), np.arange(24).reshape(6, 4), c=.5)
    def tubes(s, mat, ms): m = merge(ms); s.add(mat, m['v'], m['f'], True)
    def build(s, M=None, inst=()):
        """Make the objects; inst: further placements that share the meshes."""
        O = []
        for i, ((mat, sm), P) in enumerate(s.d.items()):
            o = np.cumsum([0] + [len(p[0]) for p in P]); me = mesh(f'{s.n}_{mat.name}{"_s" if sm else ""}', np.concatenate([p[0] for p in P]), np.concatenate([p[1] + k for p, k in zip(P, o)]), None, dict(g=np.concatenate([p[2] for p in P]), c=np.concatenate([p[3] for p in P]), bare=np.concatenate([p[4] for p in P])), mat, smooth=sm)
            O += [obj(me, me.name, None if q is None else Matrix(q)) for q in ([M] + list(inst))]
        return O

def cells(u0, u1, z0, z1, holes):
    """Cut a rectangle round its rectangular holes (u0, u1, z0, z1): rows of cells, merged sideways."""
    zs = sorted({z0, z1, *[min(max(z, z0), z1) for h in holes for z in h[2:4]]}); R = []
    for a, b in zip(zs[:-1], zs[1:]):
        x = u0
        for h in sorted([h for h in holes if h[2] < b - 1e-6 and h[3] > a + 1e-6 and h[1] > u0 and h[0] < u1]) + [(u1, u1)]:
            if h[0] > x + 1e-6: R.append((x, min(h[0], u1), a, b))
            x = max(x, h[1])
    return np.array(R)
def siding(K, mat, O, U, N, z0, z1, u, holes=(), lap=.112):
    """Lap boards on a wall through O (U along it, N outwards): each board leans out over the one below. u(z) -> the wall's ends at height z, so gables taper."""
    O, U, N = (np.asarray(q, float) for q in (O, U, N)); Z = np.array([0, 0, 1.]); V, C = [], []; f = np.array([[0, 1, 2, 3], [4, 5, 1, 0]]); flip = np.cross(U, Z) @ N < 0
    for k in range(int(np.ceil((z1 - z0) / lap - 1e-6))):
        a, b = z0 + k * lap, min(z0 + (k + 1) * lap, z1); br = sorted({a, b, *[z for h in holes for z in h[2:4] if a < z < b]}); c = K.g.random(6)
        for p, q in zip(br[:-1], br[1:]):
            (l0, r0), (l1, r1) = u(p), u(q); H = sorted([h for h in holes if h[2] < q - 1e-6 and h[3] > p + 1e-6]); e = [None] + [w for h in H for w in h[:2]] + [None]
            for i in range(0, len(e), 2):
                A, B = (l0, l1) if e[i] is None else (e[i],) * 2, (r0, r1) if e[i + 1] is None else (e[i + 1],) * 2
                if B[0] - A[0] < 1e-4: continue
                t = lambda z: .015 - .012 * (z - a) / lap; V.append([O + U * A[0] + Z * p + N * t(p), O + U * B[0] + Z * p + N * t(p), O + U * B[1] + Z * q + N * t(q), O + U * A[1] + Z * q + N * t(q), O + U * A[0] + Z * p, O + U * B[0] + Z * p]); C.append(c[i // 2 % 6])
    V = np.array(V); n = len(V); w = V[:, f].reshape(-1, 3); F = np.arange(8 * n).reshape(-1, 4); K.add(mat, w, F[:, ::-1] if flip else F, g=np.stack([w @ U, w[:, 2], w @ N], 1), c=np.repeat(C, 8))
def loaf(x0, x1, y0, y1, z, h, step=.02, seed=0, p=4., lump=.18):
    """A pillow of snow on a flat board: steep rounded sides, uneven top. z may be a function of (x, y)."""
    nx, ny = max(int((x1 - x0) / step), 6), max(int((y1 - y0) / step), 6); a = np.sin(np.linspace(-1, 1, nx + 1) * np.pi / 2) if nx < 14 else None; ex = min(h * 1.2, (x1 - x0) / 3); ey = min(h * 1.2, (y1 - y0) / 3)
    ax = lambda q0, q1, e, n: np.concatenate([q0 + e * (1 - np.cos(np.linspace(0, np.pi / 2, 7)[:-1])), np.linspace(q0 + e, q1 - e, max(n, 2)), q1 - e + e * np.sin(np.linspace(0, np.pi / 2, 7)[1:])]); xs, ys = ax(x0, x1, ex, nx), ax(y0, y1, ey, ny); X, Y = np.meshgrid(xs, ys, indexing='ij'); r = lambda q, q0, q1, e: np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(q - q0, q1 - q) / e, 0, 1)) ** 2, 0, 1)); k = r(X, x0, x1, ex) * r(Y, y0, y1, ey)
    H = h * k * (1 + lump * wob(np.stack([X, Y], -1), 1.6 / max(h, .03), seed) + .3 * lump * wob(np.stack([X, Y], -1), 5 / max(h, .03), seed + 1)); return np.stack([X, Y, (z(X, Y) if callable(z) else z) + H], -1).reshape(-1, 3), grid_faces(len(xs), len(ys))

def blanket(prof, x0, x1, h, lips=(True, True), step=.07, seed=0, over=.02):
    """Snow on a roof whose section is the polyline prof (y, z), extruded along x: a rounded brow over each eave (lips), rounded ends, a softened ridge, wind-made swells."""
    P = np.asarray(prof, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); S = L[-1]; r = .17; ph = np.radians(np.linspace(-32, 90, 13)); lip = np.stack([r - over - (r + 0) * np.cos(ph), np.sin(ph)], 1); lip = np.concatenate([[[.05, -.05]], lip]); mid = np.arange(r - over + .05, S - (r - over) - .02, step)
    a = lip if lips[0] else np.array([[0, 0], [0, 1.]]); b = lip[::-1] * [-1, 1] + [S, 0] if lips[1] else np.array([[S, 1.], [S, 0]]); q = np.concatenate([a, np.stack([mid, 0 * mid + 1], 1), b]); s, t = q.T; y = np.interp(s, L, P[:, 0]); z = np.interp(s, L, P[:, 1]); d0, d1 = (P[1] - P[0]) / L[1], (P[-1] - P[-2]) / (L[-1] - L[-2]); m = s < 0; y[m], z[m] = P[0, 0] + s[m] * d0[0], P[0, 1] + s[m] * d0[1]; m = s > S; y[m], z[m] = P[-1, 0] + (s[m] - S) * d1[0], P[-1, 1] + (s[m] - S) * d1[1]
    for i in range(1, len(P) - 1): z = z - .07 * np.exp(-((s - L[i]) / .13) ** 2)
    rx = .15; n = max(int((x1 - x0) / step), 4); e = rx * (1 - np.cos(np.linspace(0, np.pi / 2, 8))); xs = np.concatenate([[x0 + .01], x0 + e[:-1], np.linspace(x0 + rx, x1 - rx, n), (x1 - e[:-1])[::-1], [x1 - .01]]); k = np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(xs - x0, x1 - xs) / rx, 0, 1)) ** 2, 0, 1)); k[0] = k[-1] = -.1; X, Sg = np.meshgrid(xs, s, indexing='ij'); p = np.stack([X, Sg], -1); H = h * (1 + .10 * wob(p, 1.5, seed) + .05 * wob(p, 6., seed + 1)); edge = np.minimum(np.abs(Sg), np.abs(S - Sg)) < r; T = np.broadcast_to(t, X.shape)
    kk = np.where(T < 0, np.maximum(k, 0)[:, None], k[:, None]); brow = .035 * wob(p, 4., seed + 2) * (T > .1) * edge * np.where(Sg < S / 2, -1, 1) * [[1.]] * np.where(Sg < S / 2, lips[0], lips[1]) * np.maximum(k, 0)[:, None]; return np.stack([X, np.broadcast_to(y, X.shape) + brow * np.where(Sg < S / 2, abs(d0[0]), abs(d1[0])), z + H * T * kk], -1).reshape(-1, 3), grid_faces(len(xs), len(s))
TURN = np.array([[0, -1., 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])                      # x -> y, y -> -x: for roofs whose ridge runs along y
def turned(vf, M): v, f = vf; return v @ M[:3, :3].T + M[:3, 3], f
def pane(name, mat, x0, x1, z0, z1, y, c=0., n=1): obj(mesh(name, [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], [[0, 1, 2, 3]], [[0, 0], [1, 0], [1, 1], [0, 1]], dict(c=np.full(4, c)), mat, smooth=False))

# ------------------------------------------------------------------ the house
def m_trim(): return MT.paint('trim', (.66, .66, .63))
def m_door(): return MT.paint('garage_door', (.60, .60, .57), .4)
def m_brass(): return MT.metal('brass', (.62, .40, .14), .25, 1.)
def window(K, x0, x1, z0, z1, kind, seed, yard=True):
    """A window in the front wall: casing, sill with snow, sashes and muntins, glass, and curtains with light behind them where no room is built."""
    T = m_trim(); sn = MT.snow(); w = .095; K.boxes(T, [(x0 - w, -.030, z0 - .02), (x1, -.030, z0 - .02), (x0 - w - .03, -.042, z1)], [(x0, .0, z1), (x1 + w, .0, z1), (x1 + w + .03, .0, z1 + .115)]); K.box(T, x0 - w - .03, -.095, z0 - .055, x1 + w + .03, .06, z0, .006); K.box(T, x0 - w, -.026, z0 - .14, x1 + w, 0, z0 - .055)
    K.add(sn, *loaf(x0 - w - .02, x1 + w + .02, -.088, .022, z0 - .001, .050, .012, seed), smooth=True); n = {'living': 3}.get(kind, 2 if x1 - x0 > 2 else 1); e = np.linspace(x0, x1, n + 1); B = [(x0, z0, x0 + .05, z1), (x1 - .05, z0, x1, z1), (x0, z0, x1, z0 + .055), (x0, z1 - .05, x1, z1)] + [(a - .035, z0, a + .035, z1) for a in e[1:-1]]; zm = (z0 + z1) / 2
    K.boxes(T, [(a, .030, b) for a, b, *_ in B], [(c, .085, d) for *_, c, d in B]); th = .011; M = []
    for a, b in zip(e[:-1], e[1:]):
        if kind != 'living': M.append((a, zm - .022, b, zm + .022))
        k = 4 if b - a > .9 and kind != 'living' else 2; M += [(a + (b - a) * i / k - th, z0, a + (b - a) * i / k + th, z1) for i in range(1, k)] + [(a, z0 + (z1 - z0) * i / 4 - th, b, z0 + (z1 - z0) * i / 4 + th) for i in (1, 2, 3) if kind == 'living' or i != 2]
        pane(f'glass_{kind}_{a:.1f}', MT.glass('glass_frosted', .8, False), a, b, z0, z1, .058)
    K.boxes(T, [(a, .046, b) for a, b, *_ in M], [(c, .070, d) for *_, c, d in M], .004)
    if kind != 'living': pane(f'curtain_{x0:.1f}_{z0:.1f}', MT.lit_window(), x0 - .25, x1 + .25, z0 - .2, z1 + .2, .30, dict(den=1.).get(kind, .45 + .35 * (seed * .618 % 1)))

def house():
    K = Kit('house', 1); H = W.HOUSE; x0, y0, x1, y1 = H; T = m_trim(); CL = MT.clapboard(); sn = MT.snow(); sh = MT.shingles(); wa = MT.plaster('plaster_wall'); ym = (y0 + y1) / 2; ov = W.OVER; sl = (W.RIDGE - W.EAVE) / (ym - y0 + ov); ent = (W.SIDELIGHTS[0][0] - .06, W.SIDELIGHTS[1][1] + .06, FLOOR - .02, FLOOR + W.DOOR['h'] + .05); win = [tuple(w[:4]) for w in W.WINDOWS]
    c = cells(x0, x1, .0, SOF, win + [ent]); K.boxes(T, np.stack([c[:, 0], 0 * c[:, 0], c[:, 2]], 1), np.stack([c[:, 1], 0 * c[:, 0] + .08, c[:, 3]], 1), 0.); K.boxes(wa, np.stack([c[:, 0], 0 * c[:, 0] + .08, c[:, 2]], 1), np.stack([c[:, 1], 0 * c[:, 0] + W.WALL, c[:, 3]], 1), 0.)
    zc = lambda y: W.P_ROOF[0] + (y / W.P_EAVE) * (W.P_ROOF[1] - W.P_ROOF[0]); siding(K, CL, (0, 0, 0), (1, 0, 0), (0, -1, 0), .30, SOF, lambda z: (x0, x1), [(a - .09, b + .09, c - .05, d + .11) for a, b, c, d in win] + [(ent[0] - .10, ent[1] + .10, 0., ent[3] + .16)])
    zt = lambda y: W.EAVE - .10 + sl * (np.minimum(y - y0, y1 - y) + ov); top = zt(ym)
    for x, n in ((x0, -1), (x1, 1)):                                  # side walls with their gables
        g = lambda z: (y0 + max(0., (z - zt(y0)) / sl), y1 - max(0., (z - zt(y0)) / sl)); siding(K, CL, (x, 0, 0), (0, 1, 0), (n, 0, 0), .30, top - .02, g); xi = x - n * W.WALL; K.box(wa, min(x, xi), y0, 0, max(x, xi), y1, SOF, 0.)
        K.slab(T, [(x, y0, SOF), (x, y1, SOF), (x, ym, top), (x, ym, top)], (-n * .05, 0, 0))
    K.box(CL, x0, y1 - .16, 0, x1, y1, SOF); K.box(MT.concrete(), x0 - .02, y0 - .012, -.3, x1 + .02, y1 + .02, .30); K.boxes(T, [(x0 - .022, y0 - .026, .30), (x1 - .10, y0 - .026, .30), (x0 - .022, y0, .3)], [(x0 + .10, y0, SOF), (x1 + .022, y0, SOF), (x0, y0 + .12, SOF)])
    # roof: two plates, fascia, soffit, gutter with its brackets, rake boards, the snow
    X0, X1 = x0 - ov, x1 + ov; K.slab(sh, [(X0, y0 - ov, W.EAVE), (X1, y0 - ov, W.EAVE), (X1, ym, W.RIDGE), (X0, ym, W.RIDGE)], (0, 0, -.05)); K.slab(sh, [(X0, ym, W.RIDGE), (X1, ym, W.RIDGE), (X1, y1 + ov, W.EAVE), (X0, y1 + ov, W.EAVE)], (0, 0, -.05)); K.box(T, X0, y0 - ov + .055, SOF, X1, y0 - ov + .08, W.EAVE - .03); K.box(T, X0, y0 - ov + .08, SOF, X1, y0, SOF + .015)
    for x in (X0, X1 - .03):
        for a, b in (((y0 - ov, W.EAVE), (ym, W.RIDGE)), ((y1 + ov, W.EAVE), (ym, W.RIDGE))): K.slab(T, [(x, a[0], a[1] - .02), (x + .03, a[0], a[1] - .02), (x + .03, b[0], b[1] - .02), (x, b[0], b[1] - .02)], (0, 0, -.17))
    gutter(K, X0, X1, y0 - ov + .052, W.EAVE - .015); K.bar(T, (x1 - .13, -.06, .35), (x1 - .13, -.06, SOF - .25), .055, .075, up=(1, 0, 0)); K.bar(T, (x1 - .13, -.06, SOF - .24), (x1 - .13, y0 - ov + .01, SOF + .02), .055, .075, up=(1, 0, 0))
    K.add(sn, *blanket([(y0 - ov, W.EAVE), (ym, W.RIDGE), (y1 + ov, W.EAVE)], X0 - .005, X1 + .005, .18, seed=3), smooth=True)
    cx, cy = -3.1, 5.6; K.box(MT.brick(), cx - .45, cy - .35, 0, cx + .45, cy + .35, 9.45, 0.); K.box(MT.concrete(), cx - .52, cy - .42, 9.45, cx + .52, cy + .42, 9.53, .01); K.add(sn, *loaf(cx - .53, cx + .53, cy - .43, cy + .43, 9.53, .17, .05, 5, lump=.10), smooth=True); K.tubes(MT.metal('flue', (.10, .10, .11), .6), [tube([(cx, cy, 9.5), (cx, cy, 9.9)], .10, 12)])
    for i, w in enumerate(W.WINDOWS): window(K, *w, 11 + i)
    entrance(K, ent); garage(K, T, CL, sn, sh); K.build()
def gutter(K, xa, xb, y, z, M=None):
    """Half-round gutter whose outer lip stands at y - .105, z."""
    a = np.linspace(0, np.pi, 9); p = np.stack([-.0525 - .0525 * np.cos(np.pi - a) * -1 - 0 * a, -.07 * np.sin(a)], 1); p = np.concatenate([p, p[::-1] * [1, .95] + [0, .004]]); v = np.array([[(x, y + q[0], z + q[1]) for q in p] for x in np.linspace(xa, xb, 24)]).reshape(-1, 3); v = v if M is None else v @ M[:3, :3].T + M[:3, 3]; K.add(m_trim(), v, grid_faces(24, 18), True)

def entrance(K, ent):
    """Door with the clean opening for the flap (decor.py hangs the panel and its frame), sidelights, jambs, threshold."""
    T = m_trim(); D = W.DOOR; F = W.FLAP; dx0, dx1 = D['x'] - D['w'] / 2, D['x'] + D['w'] / 2; zt = FLOOR + D['h']; s0, s1 = W.SIDELIGHTS; R = MT.paint('door_red', (.30, .018, .020), .30, .25); yb = W.WALL + .012
    for a, b in ((ent[0], s0[0]), (s0[1], dx0), (dx1, s1[0]), (s1[1], ent[1])): K.box(T, a, -.012, FLOOR - .02, b, yb, zt + .05)
    K.box(T, ent[0], -.012, zt + .0015, ent[1], yb, zt + .05); K.boxes(T, [(ent[0] - .10, -.030, FLOOR - .02), (ent[1], -.030, FLOOR - .02), (ent[0] - .13, -.045, zt + .05)], [(ent[0], 0, zt + .05), (ent[1] + .10, 0, zt + .05), (ent[1] + .13, 0, zt + .21)]); K.boxes(T, [(ent[0] - .09, W.WALL, FLOOR), (ent[1], W.WALL, FLOOR), (ent[0] - .09, W.WALL, zt + .05)], [(ent[0], W.WALL + .018, zt + .05), (ent[1] + .09, W.WALL + .018, zt + .05), (ent[1] + .09, W.WALL + .018, zt + .15)])
    for i, (a, b) in enumerate(W.SIDELIGHTS): K.box(T, a, .02, FLOOR, b, .10, W.SIDE_Z[0]); K.box(T, a, .02, W.SIDE_Z[1], b, .10, zt + .001); K.add(MT.snow(), *loaf(a, b, .020, .058, W.SIDE_Z[0], .010, .008, 40 + i), smooth=True); pane(f'sidelight{i}', MT.glass('glass_sidelight', 1.), a, b, *W.SIDE_Z, .0625)
    K.box(MT.wood('door_sill', (.20, .115, .06), .4), ent[0], -.075, FLOOR - .03, ent[1], yb, FLOOR + .004, .003)
    hole = (F['x'] - F['w'] / 2, F['x'] + F['w'] / 2, F['z0'], F['z0'] + F['h']); m = D['x']; P = [(m + s * .235 - .155, m + s * .235 + .155, a, b) for s in (-1, 1) for a, b in ((FLOOR + .43, FLOOR + 1.02), (FLOOR + 1.14, FLOOR + 1.92))]
    c = cells(dx0 + .002, dx1 - .002, FLOOR + .006, zt, P + [hole]); K.boxes(R, np.stack([c[:, 0], 0 * c[:, 0], c[:, 2]], 1), np.stack([c[:, 1], 0 * c[:, 0] + D['t'], c[:, 3]], 1), 0., c=.5)
    for a, b, p, q in P: K.box(R, a, .014, p, b, D['t'] - .014, q, 0., c=.5); K.box(R, a + .035, .006, p + .035, b - .035, D['t'] - .006, q - .035, .007, c=.5)
    br = m_brass(); kx = dx0 + .07
    for s in (-1, 1): y = 0 if s < 0 else D['t']; K.box(br, kx - .022, min(y, y + s * .006), FLOOR + .92, kx + .022, max(y, y + s * .006), FLOOR + 1.12, .003); K.tubes(br, [tube([(kx, y, FLOOR + 1.0), (kx, y + s * .03, FLOOR + 1.0), (kx, y + s * .045, FLOOR + 1.0), (kx, y + s * .062, FLOOR + 1.0), (kx, y + s * .068, FLOOR + 1.0)], [.010, .010, .024, .022, .002], 14)])

def garage(K, T, CL, sn, sh):
    x0, y0, x1, y1 = W.GARAGE; xm = (x0 + x1) / 2; k = (W.G_RIDGE - W.G_EAVE) / (xm - x0); zt = lambda x: W.G_RIDGE - .10 - k * abs(x - xm); d0, d1, dz = 7.3, 11.7, 2.2; ov = W.OVER; Y = y0 - ov; siding(K, CL, (0, y0, 0), (1, 0, 0), (0, -1, 0), .18, zt(xm) - .02, lambda z: (x0 + max(0, (z - zt(x0)) / k), x1 - max(0, (z - zt(x0)) / k)), [(d0 - .12, d1 + .12, 0, dz + .14)])
    siding(K, CL, (x1, 0, 0), (0, 1, 0), (1, 0, 0), .18, zt(x1), lambda z: (y0, y1)); K.box(T, x1 - .1, y0, 0, x1, y1, zt(x1), 0.); K.box(T, x0, y1 - .1, 0, x1, y1, zt(x1), 0.); c = cells(x0, x1, 0, zt(x0), [(d0, d1, -.1, dz)]); K.boxes(T, np.stack([c[:, 0], 0 * c[:, 0] + y0, c[:, 2]], 1), np.stack([c[:, 1], 0 * c[:, 0] + y0 + .12, c[:, 3]], 1), 0.); K.slab(T, [(x0, y0, zt(x0)), (x1, y0, zt(x1)), (xm, y0, zt(xm)), (xm, y0, zt(xm))], (0, .1, 0))
    K.boxes(T, [(d0 - .13, y0 - .032, .0), (d1, y0 - .032, 0), (d0 - .16, y0 - .040, dz), (x1 - .10, y0 - .028, .1), (x0 + .02, y0 - .034, W.G_EAVE - .17)], [(d0, y0, dz), (d1 + .13, y0, dz), (d1 + .16, y0, dz + .15), (x1 + .022, y0, zt(x1)), (x1 + .02, y0, W.G_EAVE - .05)]); G = m_door()
    for i in range(4):                                                # four sections of raised panels, the top one with small dark panes
        a, b = i * dz / 4, (i + 1) * dz / 4 - .006; K.box(G, d0, y0 + .05, a, d1, y0 + .09, b, .004, c=.5); e = np.linspace(d0, d1, 9)
        for p, q in zip(e[:-1], e[1:]): K.box(G if i < 3 else MT.metal('dark_glass', (.012, .014, .018), .06), p + .05, y0 + (.038 if i < 3 else .046), a + .08, q - .05, y0 + .06, b - .08, .010, c=.5)
    R = lambda x: W.G_RIDGE - k * abs(x - xm); xe = x1 + ov
    for a, b in ((x0 + .02, xm), (xm, xe)): K.slab(sh, [(a, Y, R(a)), (b, Y, R(b)), (b, y1 + .3, R(b)), (a, y1 + .3, R(a))], (0, 0, -.05)); K.slab(T, [(a, Y, R(a) - .02), (b, Y, R(b) - .02), (b, Y + .03, R(b) - .02), (a, Y + .03, R(a) - .02)], (0, 0, -.17)); K.slab(T, [(a, Y + .03, R(a) - .16), (b, Y + .03, R(b) - .16), (b, y0, R(b) - .16), (a, y0, R(a) - .16)], (0, 0, -.015))
    K.box(T, xe - .05, Y, R(xe) - .15, xe - .03, y1 + .3, R(xe) - .02); K.add(sn, *turned(blanket([(-xe, R(xe)), (-xm, W.G_RIDGE), (-x0 - .02, R(x0 + .02))], Y - .005, y1 + .3, .17, (True, False), seed=8), TURN), smooth=True)
    for x in (d0 - .42, d1 + .42): lantern(K, x, y0 - .02, 1.95)
def lantern(K, x, y, z):
    """Small carriage lamp on the wall."""
    b = MT.metal('iron', (.018, .018, .020), .5); K.box(b, x - .05, y - .02, z - .10, x + .05, y + .01, z + .14); K.boxes(b, [(x - .075, y - .19, z + .13), (x - .06, y - .175, z - .125), (x - .02, y - .13, z + .15)], [(x + .075, y - .04, z + .15), (x + .06, y - .055, z - .11), (x + .02, y, z + .17)]); K.boxes(b, [(x + a - .005, y - .115 + a2 - .005, z - .115) for a in (-.055, .055) for a2 in (-.055, .055)], [(x + a + .005, y - .115 + a2 + .005, z + .13) for a in (-.055, .055) for a2 in (-.055, .055)]); K.box(MT.lit_lamp('lit_lantern', strength=5.), x - .028, y - .143, z - .06, x + .028, y - .087, z + .07, .012); K.add(MT.snow(), *loaf(x - .08, x + .08, y - .195, y - .035, z + .15, .05, .02, int(abs(x) * 10)), smooth=True)

# ------------------------------------------------------------------ the porch
def porch():
    K = Kit('porch', 2); T = m_trim(); x0, y0, x1, y1 = W.PORCH; sn = MT.snow(); dk = MT.wood('deck', (.20, .185, .165), .62, 0., .8); n = 10; w = (y1 - y0) / n
    for i in range(n):                                                # boards along the porch, 4 mm gaps, a butt joint in each
        j = x0 + (x1 - x0) * (.32 + .36 * (i * .618 % 1))
        for a, b in ((x0 - .03, j - .001), (j + .001, x1 + .03)): K.box(dk, a, y0 + i * w + .002 - .03 * (i == 0), FLOOR - .035, b, y0 + (i + 1) * w - .002, FLOOR, .003)
    K.boxes(T, [(x0, y0, FLOOR - .20), (x0, y0, FLOOR - .20), (x1 - .04, y0, FLOOR - .20)], [(x1, y0 + .04, FLOOR - .036), (x0 + .04, y1, FLOOR - .036), (x1, y1, FLOOR - .036)]); K.box(MT.asphalt('soil'), x0 + .1, y0 + .12, -.1, x1 - .1, y1, .02, 0.)
    for p, a, b, u in ((np.array([0, y0 + .015, 0]), x0, W.STEP_X[0], (1, 0, 0)), (np.array([0, y0 + .015, 0]), W.STEP_X[1], x1, (1, 0, 0)), (np.array([x0 + .015, 0, 0]), y0, y1, (0, 1, 0)), (np.array([x1 - .015, 0, 0]), y0, y1, (0, 1, 0))):      # lattice skirt
        u = np.array(u, float); h = FLOOR - .20
        for d, o in ((1, 0.), (-1, .007)):
            for q in np.arange(a - h, b + h, .095):
                s0, s1 = (q, q + h) if d > 0 else (q + h, q); t = np.array([0., 1.]); X = np.array([s0, s1]); lo, hi = np.clip(sorted([(a - X[0]) / (X[1] - X[0]), (b - X[0]) / (X[1] - X[0])]), 0, 1)
                if hi - lo > .02: K.bar(T, p + u * (X[0] + (X[1] - X[0]) * lo) + [0, 0, h * lo] + o * np.array([u[1], u[0], 0]), p + u * (X[0] + (X[1] - X[0]) * hi) + [0, 0, h * hi] + o * np.array([u[1], u[0], 0]), .007, .032, .001, up=(-u[0] * h * 0 + u[1], u[0], 0))
    h = W.POST / 2; ce = lambda y: W.P_ROOF[0] + y / W.P_EAVE * (W.P_ROOF[1] - W.P_ROOF[0]) - .15; bz = ce(y0) - .19
    for x in W.POSTS: K.box(T, x - h, W.RAIL_Y - h, -.1, x + h, W.RAIL_Y + h, bz, .006); K.box(T, x - h - .015, W.RAIL_Y - h - .015, bz - .10, x + h + .015, W.RAIL_Y + h + .015, bz, .006); K.box(T, x - h - .012, W.RAIL_Y - h - .012, FLOOR + .001, x + h + .012, W.RAIL_Y + h + .012, FLOOR + .07, .006)
    K.box(T, x0 - h, y0 - h, bz, x1 + h, y0 + h, ce(y0) - .001, .004); X0, X1 = PX; e = W.P_EAVE; sh = MT.shingles()
    for x in (x0, x1): K.box(T, x - h, y0 + h, bz, x + h, y1, ce(y0) - .001, .004); K.slab(T, [(x - .02, y0, ce(y0)), (x - .02, y1, ce(y0)), (x - .02, y1, ce(y1)), (x - .02, y1, ce(y1))], (.04, 0, 0))
    nb = 24; ys = np.linspace(e + .03, y1, nb + 1)
    for a, b in zip(ys[:-1], ys[1:]): K.slab(T, [(X0 + .02, a + .003, ce(a)), (X1 - .02, a + .003, ce(a)), (X1 - .02, b, ce(b)), (X0 + .02, b, ce(b))], (0, 0, .012))
    r = lambda y: ce(y) + .15; K.slab(sh, [(X0, e, r(e)), (X1, e, r(e)), (X1, y1, r(y1)), (X0, y1, r(y1))], (0, 0, -.06)); K.box(T, X0, e, W.P_ROOF[1] - .155, X1, e + .03, W.P_ROOF[1] - .012, .004)
    for x in (X0, X1 - .03): K.slab(T, [(x, e, r(e) - .012), (x + .03, e, r(e) - .012), (x + .03, y1, r(y1) - .012), (x, y1, r(y1) - .012)], (0, 0, -.145))
    K.add(sn, *blanket([(e, r(e)), (y1 - .004, r(y1))], X0 - .005, X1 + .005, .17, (True, False), .04, 5), smooth=True)
    # hand rails
    spans = [((a + h, W.RAIL_Y), (b - h, W.RAIL_Y)) for a, b in W.RAIL_SPANS] + [((x, W.RAIL_Y + h), (x, -.002)) for x in (x0, x1)]; B = []
    for i, (a, b) in enumerate(spans):
        a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); u = (b - a) / L; hw = W.RAIL_W / 2; K.bar(T, (*a, W.RAIL - .02), (*b, W.RAIL - .02), W.RAIL_W, .04, .004); K.bar(T, (*a, W.RAIL - .055), (*b, W.RAIL - .055), .06, .03); K.bar(T, (*a, FLOOR + .105), (*b, FLOOR + .105), .06, .05)
        B += [a + u * q for q in np.linspace(0, L, int(round(L / .11)) + 1)[1:-1]]; v, f = loaf(0, L, -.028, .028, 0, .022, .02, 60 + i); K.add(sn, np.concatenate([a + v[:, :1] * u + v[:, 1:2] * np.array([-u[1], u[0]]), v[:, 2:] + FLOOR + .1299], 1), f, True)
    B = np.array(B); K.boxes(T, np.column_stack([B - .016, np.full(len(B), FLOOR + .129)]), np.column_stack([B + .016, np.full(len(B), W.RAIL - .069)]), .002)
    # steps
    sx0, sx1 = W.STEP_X; sx0 += h; sx1 -= h
    for k, z in enumerate(W.STEP_Z): ya, yb = y0 - (k + 1) * W.STEP_D, y0 - k * W.STEP_D; K.box(dk, sx0, ya - .012, z - .038, sx1, yb + .02, z, .004); K.box(T, sx0 + .02, yb - .02, z - .3, sx1 - .02, yb + .0, z + .112); K.add(sn, *tread(sx0 + .01, sx1 - .01, ya - .010, yb, z, k), smooth=True)
    K.box(T, sx0 + .02, y0 - 3 * W.STEP_D + .008, -.1, sx1 - .02, y0 - 3 * W.STEP_D + .03, W.STEP_Z[2] - .036)
    for x in (sx0, sx1 - .04): K.slab(T, [(x, y0, W.STEP_Z[0] - .02), (x + .04, y0, W.STEP_Z[0] - .02), (x + .04, y0 - 3 * W.STEP_D + .02, .02), (x, y0 - 3 * W.STEP_D + .02, .02)], (0, 0, -.25))
    # blown-in snow on the deck: its edge frays out into bare boards
    xs, ys = np.linspace(x0 + .0, x1, 640), np.linspace(y0 - .028, -.50, 90); X, Y = np.meshgrid(xs, ys, indexing='ij'); d = W.deck_snow(X, np.maximum(Y, y0)); p = np.stack([X, Y], -1); fr = np.clip(1 - d / .006, 0, 1); Z = FLOOR + d - fr * (.0022 + .0030 * wob(p, 9., 6) + .0012 * wob(p, 60., 7)); Z[:, :3] -= np.array([.012, .005, .001]) ; K.add(MT.snow('snow_thin', depth=.006), np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(640, 90), True); K.build()
def tread(x0, x1, y0, y1, z, k):
    """Snow on one step, as deep as world.step_snow on the middle line, rounded over the nosing, trodden a little on the way up."""
    q = lambda a, b, r, n: np.unique(np.concatenate([a + r * (1 - np.cos(np.linspace(0, np.pi / 2, 8))), np.linspace(a + r, b - r, n), b - r * (1 - np.cos(np.linspace(0, np.pi / 2, 8)))])); xs, ys = q(x0, x1, .03, 130), q(y0, y1 + .02, .022, 28); X, Y = np.meshgrid(xs, ys, indexing='ij'); e = lambda d, r: np.sqrt(np.clip(1 - (1 - np.clip(d / r, 0, 1)) ** 2, 0, 1)); m = 1 - np.exp(-((X + 1.) / .16) ** 2); H = W.step_snow(np.clip(Y, -1.5 - (k + 1) * W.STEP_D + 1e-4, -1.5 - k * W.STEP_D - 1e-4)) * (1 + m * (.25 + .12 * wob(np.stack([X, Y], -1), 14., k))); return np.stack([X, Y, z - .0001 + H * e(np.minimum(X - x0, x1 - X), .03) * e(Y - y0, .022)], -1).reshape(-1, 3), grid_faces(len(xs), len(ys))

# ------------------------------------------------------------------ the hall
def hall():
    K = Kit('hall', 3); x0, y0, x1, y1 = W.HALL; T = m_trim(); wa = MT.plaster('plaster_wall'); C = W.CEIL; g = K.g; fl = MT.wood('floorboards', (.27, .145, .068), .34, .25); lo, hi = [], []; w = .089
    for i in range(int(np.ceil((y1 - y0) / w))):
        x = x0 - g.uniform(0, 1.2)
        while x < x1: l = g.uniform(.7, 1.8); lo.append((max(x, x0) + .0004, y0 + i * w + .0004, FLOOR - .02)); hi.append((min(x + l, x1) - .0004, min(y0 + (i + 1) * w, y1) - .0004, FLOOR)); x += l
    K.boxes(fl, lo, hi, .0012); K.box(MT.plaster('ceiling', (.70, .67, .60)), x0, y0, C, x1, y1, C + .1, 0.); K.boxes(wa, [(x1, y0, FLOOR - .1), (x0, y1, FLOOR - .1)], [(x1 + .1, y1 + .1, C + .1), (x1, y1 + .1, C + .1)], 0.)
    en = (W.SIDELIGHTS[0][0] - .15, W.SIDELIGHTS[1][1] + .15); b = .13; K.boxes(T, [(x0, y0, FLOOR), (en[1], y0, FLOOR), (x0, y0 + .015, FLOOR), (x1 - .015, y0, FLOOR), (x0, y1 - .015, FLOOR), (x0, y0, C - .09), (x0, y1 - .07, C - .09), (x0, y0, C - .09), (x1 - .07, y0, C - .09)], [(en[0], y0 + .015, FLOOR + b), (x1, y0 + .015, FLOOR + b), (x0 + .015, y1, FLOOR + b), (x1, y1, FLOOR + b), (x1, y1, FLOOR + b), (x1, y0 + .07, C), (x1, y1, C), (x0 + .07, y1, C), (x1, y1, C)], .005)
    wx = W.WINDOWS[0]; K.boxes(T, [(wx[0] - .1, y0, wx[2] - .1), (wx[1], y0, wx[2] - .1), (wx[0] - .1, y0, wx[3]), (wx[0] - .12, y0 - .06, wx[2] - .03)], [(wx[0], y0 + .02, wx[3] + .1), (wx[1] + .1, y0 + .02, wx[3] + .1), (wx[1] + .1, y0 + .02, wx[3] + .1), (wx[1] + .12, y0 + .05, wx[2])], .004)
    # rugs
    K.box(MT.fabric('mat', (.13, .085, .050), pitch=0.), -1.38, .24, FLOOR - .002, -.62, .74, FLOOR + .004, .002); K.box(MT.fabric('rug', (.20, .035, .030), (.045, .055, .085), (.55, .45, .30), .46), -5.6, 1.1, FLOOR, -2.4, 3.7, FLOOR + .010, .004)
    # fireplace on the back wall, sofa, armchair, side tables with lamps, bookcase, pictures
    bk = MT.brick('brick_in'); fx = -3.1; F = FLOOR; K.boxes(bk, [(fx - .85, y1 - .35, F), (fx + .42, y1 - .35, F), (fx - .43, y1 - .35, F + .72)], [(fx - .42, y1, F + 1.15), (fx + .85, y1, F + 1.15), (fx + .43, y1, F + 1.15)], .003); K.box(MT.metal('soot', (.010, .009, .008), .95), fx - .43, y1 - .02, F, fx + .43, y1 - .005, F + .73, 0.); K.box(T, fx - .98, y1 - .42, F + 1.15, fx + .98, y1, F + 1.23, .01); K.box(MT.concrete(), fx - .85, y1 - .75, F, fx + .85, y1 - .35, F + .035, .005); K.tubes(MT.lit_ember(), [tube([(fx - .25, y1 - .14 - .05 * i, F + .06 + .05 * (i == 1)), (fx, y1 - .15 - .05 * i, F + .07 + .05 * (i == 1)), (fx + .25, y1 - .13 - .05 * i, F + .06 + .05 * (i == 1))], .035, 9) for i in range(3)])
    so, ar = MT.fabric('sofa', (.075, .105, .115), pitch=0.), MT.fabric('armchair', (.23, .115, .050), pitch=0.)
    def seat(m, x, y, a, L, D=.86):
        c, s = np.cos(a), np.sin(a); M = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, F], [0, 0, 0, 1.]]); n = max(int(round((L - .4) / .62)), 1); u = np.linspace(-L / 2 + .2, L / 2 - .2, n + 1); K.boxes(m, [(-L / 2, -D / 2, .08), (-L / 2, -D / 2, .1), (L / 2 - .2, -D / 2, .1), (-L / 2, D / 2 - .24, .1)], [(L / 2, D / 2, .32), (-L / 2 + .2, D / 2, .62), (L / 2, D / 2, .62), (L / 2, D / 2, .86)], .06, M=M, smooth=True); K.boxes(m, [(p, -D / 2 - .02, .30) for p in u[:-1]] + [(p, .02, .42) for p in u[:-1]], [(q, D / 2 - .2, .47) for q in u[1:]] + [(q, .24, .90) for q in u[1:]], .07, M=M, smooth=True)
    seat(so, .95, 3.2, -np.pi / 2, 2.1); seat(ar, -5.55, 3.95, np.radians(38), .95); wd = MT.wood('furniture', (.115, .055, .026), .35, .2)
    for x, y in ((1.05, 1.80), (-4.55, 4.62)):                        # tables
        K.box(wd, x - .24, y - .24, F + .53, x + .24, y + .24, F + .56, .006); K.boxes(wd, [(x + a - .018, y + b - .018, F) for a in (-.2, .2) for b in (-.2, .2)], [(x + a + .018, y + b + .018, F + .53) for a in (-.2, .2) for b in (-.2, .2)])
    bx, by = -.75, y1 - .32; K.boxes(wd, [(bx - .02, by, F), (bx + 1.4, by, F)] + [(bx, by, F + .06 + .36 * i) for i in range(6)], [(bx, y1, F + 2.0), (bx + 1.42, y1, F + 2.0)] + [(bx + 1.4, y1, F + .085 + .36 * i) for i in range(6)])
    for i in range(5):
        x = bx + .02
        while x < bx + 1.32:
            t = g.uniform(.018, .045)
            if g.random() < .9: K.box(MT.paint('book%d' % g.integers(5), [(.20, .03, .025), (.03, .07, .10), (.30, .22, .11), (.04, .09, .05), (.09, .05, .03)][g.integers(5)], .6), x, by + .06, F + .085 + .36 * i, x + t, by + .24, F + .085 + .36 * i + g.uniform(.19, .29), .002)
            x += t + .001 if g.random() < .93 else .12
    for x, z, w_, h_, c in ((-5.35, 1.75, .5, .65, (.10, .14, .13)), (fx, 2.25, .85, .6, (.16, .12, .08))): K.box(wd, x - w_ / 2 - .04, y1 - .03, z - h_ / 2 - .04, x + w_ / 2 + .04, y1, z + h_ / 2 + .04, .006); K.box(MT.paint('picture%d' % (x < -5), c, .5, 1.), x - w_ / 2, y1 - .036, z - h_ / 2, x + w_ / 2, y1 - .03, z + h_ / 2, 0.)
    K.box(MT.paint('door_in', (.52, .50, .45)), x1 - .02, .45, F, x1 + .001, 1.30, F + 2.03, .004); K.build(); bed()

def bed():
    """The round bed. The blanket that lines it has a nap of short wool, since the eye lies a hand's breadth from it."""
    b = W.BED; R = b['r']; r = np.concatenate([np.linspace(0, .19, 48), np.linspace(.192, R, 40)]); a = np.linspace(0, 2 * np.pi, 300, endpoint=False); Rr, A = np.meshgrid(r, a, indexing='ij'); ring = np.stack([np.cos(A), np.sin(A)], -1)
    def top(x, y):
        rr = np.hypot(x, y); q = np.stack([x, y], -1); k = ss(.05, .14, rr); return bed_top(np.minimum(rr, R)) + (.0022 * wob(q, 42., 3) + .0012 * wob(q, 110., 4)) * (.35 + .65 * k) + ss(.17, .22, rr) * .0045 * wob(q / np.maximum(rr, 1e-6)[..., None], 11., 5)
    P = np.stack([b['x'] + Rr * ring[..., 0], b['y'] + Rr * ring[..., 1], FLOOR + np.maximum(top(Rr * ring[..., 0], Rr * ring[..., 1]), .001)], -1); f = grid_faces(len(r), 300, True)[:, ::-1]; me = mesh('bed_lining', P.reshape(-1, 3), f[:, ::-1], None, None, MT.fabric()); obj(me)
    p = np.radians(np.linspace(-90, 75, 14)); w = np.stack([(R - .03) + .036 * np.cos(p) * (1 + 0 * p), .050 + .050 * np.sin(p)], 1); pu = 1 + .05 * np.abs(np.sin(9 * a))[None] ** .5; X = (w[:, :1] - R + .03) * pu + R - .03; obj(mesh('bed_wall', np.stack([b['x'] + X * np.cos(a), b['y'] + X * np.sin(a), np.repeat(FLOOR + w[:, 1:], 300, 1)], -1).reshape(-1, 3), grid_faces(14, 300, True), None, None, MT.fabric('bed_felt', (.30, .25, .19), pitch=0.)))
    g = np.random.default_rng(5); n = 90000; rr = R * .985 * np.sqrt(g.random(n)); th = g.uniform(0, 6.283, n); x, y = rr * np.cos(th), rr * np.sin(th); e = 1e-3; z = top(x, y); N = np.stack([-(top(x + e, y) - z) / e, -(top(x, y + e) - z) / e, 1 + 0 * x], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); L = g.uniform(.003, .0085, n)[:, None]; d = N + g.normal(0, .55, (n, 3)); b0 = np.stack([b['x'] + x, b['y'] + y, FLOOR + z - .0004], 1); t = np.linspace(0, 1, 4)[None, :, None]; q = b0[:, None] + L[:, None] * (d[:, None] * t + g.normal(0, .5, (n, 1, 3)) * t ** 2)
    cu = bpy.data.hair_curves.new('bed_nap'); cu.add_curves([4] * n); cu.attributes['position'].data.foreach_set('vector', q.astype(np.float32).ravel()); at = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); at.data.foreach_set('value', np.tile(np.array([6e-5, 5.5e-5, 4.5e-5, 2e-5], np.float32), n)); cu.materials.append(MT.fabric('blanket_nap', hair=True)); obj(cu, 'bed_nap')

# ------------------------------------------------------------------ snow on the ground and on the rail
def geom(a, b, s, k=1.09):
    """Coordinates from a to b that start with steps s and widen by the factor k."""
    n = int(np.ceil(np.log(1 + abs(b - a) * (k - 1) / s) / np.log(k))); q = np.cumsum(s * k ** np.arange(n)); return a + (b - a) * np.concatenate([[0], q / q[-1]])
def bare_ground(x, y):
    """How far wheels and shovels have cleared the ground (0..1, the snow shader's `bare`) and how deep the wheels pressed (m)."""
    w = lambda q, c, h: np.exp(-np.abs((q - c) / h) ** 4); st = (y < W.CURB - .6) & (y > W.STREET[0] + .3); t = sum(w(y + .12 * np.sin(.13 * x + c), c, .17) for c in (-14.75, -16.15, -17.25, -18.65)) * st; dr = sum(w(x, c, .15) for c in (8.75, 10.25)) * ss(W.CURB - .8, W.CURB + .2, y) * ss(1.4, 1.0, y)
    wk = ss(-.02, .16, W._box(x, y, W.WALK[0], W.WALK[1], W.WALK[2], W.WALK[3] + .5)); sw = ss(-.02, .2, W._box(x, y, -40., 40., *W.SIDEWALK)); return np.clip(.62 * t + .42 * dr + .42 * np.maximum(wk, sw) + .28 * st * (1 - t), 0, 1), .014 * np.clip(t, 0, 1)
class Snow:
    """The snow that takes the cat's prints. set(t): exactly the prints made up to film time t are there. The ground has a 6 mm grid in square metres where prints will be, a coarse one elsewhere."""
    M = 160                                                          # cells along a fine metre
    def __init__(s, prints=None):
        P = s.P = np.asarray(np.load(ROOT + '/build/track.npz')['prints'] if prints is None else prints, float); s.sn = MT.snow(); s.tiles = []; g = P[P[:, 5] == 0]; m = 2.2 * g[:, 3] + .03; T = set()
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1): T |= set(zip(np.floor(g[:, 1] + sx * m).astype(int).tolist(), np.floor(g[:, 2] + sy * m).astype(int).tolist()))
        s.T = {q for q in T if -11 <= q[0] < 13 and -13 <= q[1] < 0}; s.sheet(g)
        s.rails(P[P[:, 5] == 1]); s.set(-1e9)
    def sheet(s, g):
        """Yard and street in one mesh, so that light can wander under the seams: a 5 cm grid, and in the tiles a grid of 1 / M m. The rest of the neighbourhood is a second one."""
        x = np.concatenate([geom(-11, -120, .055)[:0:-1], np.round(np.arange(-220, 261) * .05, 4), geom(13, 120, .055)[1:]]); y = np.concatenate([np.round(np.arange(-400, 1) * .05, 4), geom(0, 120, .055)[1:]]); X, Y = np.meshgrid(x, y, indexing='ij'); f = grid_faces(len(x), len(y)); cx, cy = X.ravel()[f].mean(1), Y.ravel()[f].mean(1); k = np.ones(len(f), bool)
        for q in (W.HOUSE, W.PORCH, W.GARAGE): k &= ~((cx > q[0] + .1) & (cx < q[2] - .1) & (cy > q[1] + .1) & (cy < q[3] - .1))
        near = (cx > -11) & (cx < 13) & (cy > -13) & (cy < 0); fine = np.isin(np.floor(cx).astype(int) * 1000 + np.floor(cy).astype(int), [a * 1000 + b for a, b in s.T]) & near; P = np.stack([X.ravel(), Y.ravel()], 1); n = s.M; c = n // 20
        def cut(f, P): u, i = np.unique(f, return_inverse=True); return P[u], i.reshape(-1, 4)
        def height(P): b, dz = bare_ground(*P.T); return W.snow_z(*P.T) - dz, b
        p, h = cut(f[k & ~near], P); z, b = height(p); s.o = obj(mesh('snow_sheet', np.column_stack([p, z]), h, None, dict(bare=b), s.sn)); p, h = cut(f[k & near & ~fine], P); z, b = height(p)
        t = np.array(sorted(s.T)).reshape(-1, 2); i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); C = (t[:, None] * n + np.stack([i, j], -1).reshape(1, -1, 2)).reshape(-1, 2) + 20 * n; key = lambda q: q[..., 0] * 10 ** 5 + q[..., 1]; F = key(C[:, None] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])); u, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); I = np.stack([u // 10 ** 5, u % 10 ** 5], 1) - 20 * n; q = I / n; Z, B = height(q); T = {tuple(a) for a in t.tolist()}
        for ax in (0, 1):                                              # where the coarse grid begins, the tile's rim follows its straight edges
            e = np.flatnonzero((I[:, ax] % n == 0) & (I[:, 1 - ax] % c != 0)); o = np.floor_divide(I[e], n); o2 = o.copy(); o2[:, ax] -= 1; e = e[[(tuple(a) in T) != (tuple(b_) in T) for a, b_ in zip(o.tolist(), o2.tolist())]]; r = (I[e, 1 - ax] % c)[:, None]; lo = I[e].copy(); lo[:, 1 - ax] -= r[:, 0]; hi = lo.copy(); hi[:, 1 - ax] += c; Z[e] = height(lo / n)[0] * (1 - r[:, 0] / c) + height(hi / n)[0] * r[:, 0] / c
        V = np.concatenate([np.column_stack([p, z]), np.column_stack([q, Z])]); F = np.concatenate([h, F + len(p)]); s.tiles.append(s.dents(obj(mesh('snow_yard', V, F, None, dict(bare=np.concatenate([b, B])), s.sn)), V, g, W.ground_z(*V[:, :2].T) + .004, np.arange(len(V)) >= len(p)))
    def rails(s, r):
        h = W.POST / 2; th = np.linspace(0, np.pi, 53); ph = np.linspace(0, np.pi, 16)[1:-1]; e = .088
        lat = np.concatenate([-e * np.cos(th), e * np.cos(ph)]); n = len(lat)
        for i, (a, b, st, along) in enumerate([(W.RAIL_SPANS[0][0] + h, W.RAIL_SPANS[0][1] - h, .004, 0), (W.RAIL_SPANS[1][0] + h, W.RAIL_SPANS[1][1] - h, .009, 0), (W.RAIL_Y + h, -.004, .009, 1), (W.RAIL_Y + h, -.004, .009, 1)]):
            u = np.linspace(a, b, int((b - a) / st)); U, L = np.meshgrid(u, lat, indexing='ij'); side = (W.PORCH[0], W.PORCH[2])[i - 2] if along else 0; Z = W.RAIL + W.rail_cap(U + 3.1 * side, L); Z[:, 53:] = W.RAIL - .007 * np.sin(ph) ** .7 * (1 + .4 * np.sin(23 * U[:, 53:] + 2)); v = np.stack([side + L, U, Z] if along else [U, W.RAIL_Y + L, Z], -1).reshape(-1, 3); f = grid_faces(len(u), n, True); o = obj(mesh(f'rail_cap{i}', v, f[:, ::-1] if along else f, None, None, MT.snow('snow_cap', depth=.030)))
            if not along: up = np.tile(np.arange(n) < 53, len(u)); s.tiles.append(s.dents(o, v, r, np.where(up, W.RAIL + .003, -9.), up))
    def dents(s, o, v, g, lo, up=None):
        """What every print does to this mesh: vertices, how deep they go, how high the rim is thrown."""
        D = []
        for t, x, y, r, d, _ in g:
            dx, dy = v[:, 0] - x, v[:, 1] - y; i = np.flatnonzero((np.abs(dx) < 2.2 * r) & (np.abs(dy) < 2.2 * r) & (True if up is None else up))
            if not len(i): continue
            p = np.stack([dx[i], dy[i]], 1); q = np.hypot(*p.T) / (r * (1 + .07 * wob(p, 1.6 / r, int(abs(x * 977 + y * 331)) % 9973))); cr = wob(p, 270., int(abs(x * 71 + y * 1931)) % 9973); big = r > .08
            if big: w = np.clip(1 - q ** 2.4, 0, 1) ** 1.2 * (1 + .10 * cr); rim = .22 * d * np.exp(-((q - 1.16) / .24) ** 2) * (1 + .8 * wob(p, 60., 5) + .35 * cr)
            else: w = 1 - ss(.74, 1.06, q); rim = np.minimum(.22 * d, .009) * np.exp(-((q - 1.22) / .20) ** 2) * (1 + .75 * cr)
            D.append((t, i, d * w, np.maximum(rim, 0), w))
        return dict(o=o, z=v[:, 2].copy(), v=v.astype(np.float32), lo=np.broadcast_to(lo, (len(v),)), D=sorted(D, key=lambda q: q[0]), n=-1)
    def set(s, t):
        for T in s.tiles:
            n = sum(d[0] <= t for d in T['D'])
            if n == T['n']: continue
            T['n'] = n; a, b, c = np.zeros((3, len(T['z']))); me = T['o'].data
            for _, i, d, r, w in T['D'][:n]: a[i] = np.maximum(a[i], d); b[i] = np.maximum(b[i], r); c[i] = np.maximum(c[i], w)
            T['v'][:, 2] = np.maximum(T['z'] - a + b * (1 - c), np.minimum(T['lo'], T['z'])); me.vertices.foreach_set('co', T['v'].ravel()); me.update()

def across():
    """The other side of the street: a ploughed bank, a cleared walk, lawns, and the drives, level with the street, that lead to the garages."""
    x = np.concatenate([geom(-26, -120, .12)[:0:-1], np.arange(-26, 26.01, .12), geom(26, 120, .12)[1:]]); y = np.concatenate([[-19.95], np.linspace(-20, -24, 60), geom(-24, -120, .09)[1:]]); X, Y = np.meshgrid(x, y, indexing='ij'); p = np.stack([X, Y], -1); lot = .15 + .035 * wob(p, .8, 1) + .012 * wob(p, 3., 2); lot = lot * (1 - .7 * ss(-21.4, -21.6, Y) * ss(-22.9, -22.7, Y)) + .10 * np.exp(-((Y + 23.) / .2) ** 2) + .26 * np.exp(-((Y + 20.55) / .32) ** 2) * (1 + .3 * wob(p, 2., 3))
    dr = np.max([ss(2.05, 1.55, np.abs(X - W.NEIGHBOURS[i][0] + 3.7)) for i in (2, 3, 4)], 0) * ss(-30, -28.2, Y); base = W.snow_z(X, Y); k = ss(-19.95, -20.25, Y); Z = base + (lot - base) * k * (1 - dr); Z[:, 0] -= .03; return obj(mesh('snow_across', np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(len(x), len(y))[:, ::-1], None, dict(bare=(.35 * dr * k).ravel()), MT.snow('snow_far', sss=0.)))

# ------------------------------------------------------------------ yard
def yard():
    K = Kit('yard', 4); sn = MT.snow(); F = W.FENCE; fw = MT.wood('fence', (.17, .125, .085), .75, 0., .9); y = np.arange(F['y0'], F['y1'], .15); g = K.g; h = F['h'] + g.normal(0, .006, len(y)); x = F['x']; K.boxes(fw, np.stack([0 * y + x - .010, y + .003, 0 * y], 1), np.stack([0 * y + x + .010, y + .146, h], 1), .003)
    K.boxes(fw, [(x - .05, F['y0'], z) for z in (.35, 1.45)], [(x - .010, F['y1'], z + .09) for z in (.35, 1.45)]); K.boxes(fw, [(x - .15, q, 0) for q in np.arange(F['y0'], F['y1'], 2.4)], [(x - .05, q + .1, F['h'] - .03) for q in np.arange(F['y0'], F['y1'], 2.4)]); K.box(fw, x - .045, F['y0'], F['h'], x + .045, F['y1'], F['h'] + .025); K.add(sn, *loaf(x - .055, x + .055, F['y0'] - .01, F['y1'], F['h'] + .024, .075, .025, 9, lump=.3), smooth=True)
    mx, my = W.MAILBOX; K.box(fw, mx - .045, my - .045, -.1, mx + .045, my + .045, 1.02, .006); K.box(fw, mx - .08, my - .24, 1.02, mx + .08, my + .24, 1.045); bk = MT.metal('mailbox', (.035, .045, .060), .35); a = np.linspace(0, np.pi, 13); p = np.array([(-.085, 0), *np.stack([-.085 * np.cos(a), .12 + .085 * np.sin(a)], 1), (.085, 0)]); v = np.array([[(mx + q[0], yy, 1.045 + q[1]) for q in p] for yy in (my - .25, my + .25)]); K.add(bk, v.reshape(-1, 3), grid_faces(2, 15, True), False)
    for e in (0, 1): c = v[e].mean(0); n = len(p); K.add(bk, np.concatenate([v[e], [c]]), [[i, (i + 1) % n, n] if e == 0 else [(i + 1) % n, i, n] for i in range(n)])
    fl = MT.paint('flag', (.45, .02, .02)); K.box(fl, mx + .087, my - .05, 1.10, mx + .092, my - .02, 1.32); K.box(fl, mx + .087, my - .05, 1.27, mx + .092, my + .05, 1.33); K.box(bk, mx - .015, my - .265, 1.19, mx + .015, my - .25, 1.215); K.add(sn, *loaf(mx - .10, mx + .10, my - .265, my + .26, lambda X, Y: 1.155 + .095 * np.sqrt(np.clip(1 - ((X - mx) / .1) ** 2, 0, 1)), .07, .015, 21), smooth=True); K.build()
    for i in range(len(W.SHRUBS)): obj(part('shrubs', f'leaf{i}', MT.needles('shrub', (.012, .030, .012), (.045, .085, .030)))); obj(part('shrubs', f'snow{i}', sn))
    TB = [[part(f'bare{i}', k, m) for k, m in (('wood', MT.bark()), ('snow', MT.snow('snow_limb', sparkle=0., sss=0.)))] for i in range(2)]; SP = [[part(f'spruce{i}', k, m) for k, m in (('wood', MT.bark()), ('needle', MT.needles()), ('snow', MT.snow('snow_bough', sparkle=.6, depth=.012)))] for i in range(2)]
    def put(ms, x, y, s, a, z=0.):
        for me in ms: obj(me, f'{me.name}_{x:.0f}_{y:.0f}', Matrix.Translation((x, y, z)) @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Scale(s, 4))
    for i, (x, y, s) in enumerate(ROW): put(TB[i % 2], x, y, s, 1.3 + 2.1 * i)
    for i, (x, y, h_) in enumerate(W.EVERGREENS): put(SP[i % 2], x, y, h_ / 5., 1.9 * i)
    return TB, SP

def street_lamp():
    x, y = W.LAMP; h = W.LAMP_H; K = Kit('lamp', 5); m = MT.metal('lamp_iron', (.022, .026, .026), .45); dy = -1.1; K.tubes(m, [tube([(x, y, -.1), (x, y, .5), (x, y, .52), (x, y, h - .5)], [.10, .085, .055, .040], 14), tube([(x, y, h - .5), (x, y - .10, h - .12), (x, y - .40, h + .10), (x, y - .80, h + .14)], [.040, .032, .028, .026], 12)]); K.box(m, x - .13, y - 1.45, h + .06, x + .13, y - .75, h + .17, .03); K.box(MT.lit_lamp('lit_street', (1., .55, .20), 60.), x - .10, y - 1.38, h + .045, x + .10, y - .86, h + .062, .004); K.add(MT.snow(), *loaf(x - .13, x + .13, y - 1.45, y - .75, h + .17, .08, .03, 31), smooth=True); K.build()
    L = bpy.data.lights.new('street_lamp', 'SPOT'); L.energy = 420; L.color = (1., .64, .32); L.spot_size = math.radians(150); L.spot_blend = .9; L.shadow_soft_size = .12; o = obj(L, 'street_lamp', Matrix.Translation((x, y + dy, h + .02))); return o

# ------------------------------------------------------------------ the houses around
def shell(i, side=1):
    """Kit of neighbour house i of lights.NB in its own frame: front wall y = 0, looking towards -y, the house behind it. The garage bay stands at x 2.2 .. 5.2 (times side)."""
    hw, ez, rz, _ = NB[i]; K = Kit(f'nb{i}', 50 + i); T = m_trim(); D = 8.; col = [(.42, .36, .26), (.23, .040, .032), (.30, .31, .30), (.20, .25, .20), (.40, .38, .34)][i]; CL = MT.clapboard(f'clap_nb{i}', col); wn = MT.lit_window('lit_window_far', strength=1.7); g = K.g; two = ez > 4; bay = sorted((2.2 * side, 5.2 * side)); mg = lambda q: tuple(sorted((q[0] * side, q[1] * side)))
    wins = [(*mg((-4.7, -2.6)), 1.05, 2.45)] + ([(*mg(q), 3.45, 4.75) for q in ((-4.6, -3.0), (-.7, .7), (2.9, 4.5))] if two else [(*mg((1.0, 1.85)), 1.05, 2.45)]); door = (-.5, .5, .4, 2.5); H = [(a - .1, b + .1, c - .1, d + .1) for a, b, c, d in wins] + [(-.62, .62, 0, 2.6), (bay[0] - .12, bay[1] + .12, 0, 2.42)]; st = ez - .16; siding(K, CL, (0, 0, 0), (1, 0, 0), (0, -1, 0), .15, st, lambda z: (-hw, hw), H, .16); c = cells(-hw, hw, 0, st, [(bay[0], bay[1], -.1, 2.3)]); K.boxes(T, np.stack([c[:, 0], 0 * c[:, 0], c[:, 2]], 1), np.stack([c[:, 1], 0 * c[:, 0] + .1, c[:, 3]], 1), 0.)
    for a, b, c, d in wins:
        K.boxes(T, [(a - .1, -.03, c - .1), (b, -.03, c - .1), (a - .1, -.03, d), (a - .1, -.06, c - .1), ((a + b) / 2 - .025, -.022, c), (a, -.022, (c + d) / 2 - .02)], [(a, 0, d + .1), (b + .1, 0, d + .1), (b + .1, 0, d + .1), (b + .1, 0, c), ((a + b) / 2 + .025, -.004, d), (b, -.022 + .018, (c + d) / 2 + .02)]); K.add(MT.snow('snow_far', sss=0.), *loaf(a - .1, b + .1, -.06, 0, c, .05, .04, 3), smooth=True)
    K.boxes(T, [(-.62, -.03, .3), (.5, -.03, .3), (-.62, -.03, 2.5), (-hw, -.02, .1), (hw - .1, -.02, .1), (bay[0] - .12, -.03, 0), (bay[1], -.03, 0), (bay[0] - .12, -.03, 2.3)], [(-.5, 0, 2.6), (.62, 0, 2.6), (.62, 0, 2.62), (-hw + .1, 0, st), (hw, 0, st), (bay[0], 0, 2.3), (bay[1] + .12, 0, 2.3), (bay[1] + .12, 0, 2.42)]); K.box(MT.paint(f'door_nb{i}', [(.03, .07, .10), (.5, .48, .42), (.25, .02, .02), (.02, .05, .03), (.10, .05, .03)][i]), -.5, -.012, .4, .5, 0, 2.5); K.box(MT.concrete(), -.9, -1.0, -.2, .9, 0, .38); K.add(MT.snow('snow_far', sss=0.), *loaf(-.9, .9, -1.0, 0, .38, .05, .1, 4), smooth=True)
    zg = lambda y: ez - .10 + (rz - ez) / 4.5 * (min(y, D - y) + .5); gs = (rz - ez) / 4.5
    for x, n in ((-hw, -1), (hw, 1)): siding(K, CL, (x, 0, 0), (0, 1, 0), (n, 0, 0), .15, zg(D / 2) - .02, lambda z: (max(0., (z - zg(0)) / gs), D - max(0., (z - zg(0)) / gs)), (), .16)
    X0, X1 = -hw - .37, hw + .37
    for a, b in (((-.45, ez), (D / 2, rz)), ((D + .45, ez), (D / 2, rz))): K.slab(MT.shingles(), [(X0, a[0], a[1]), (X1, a[0], a[1]), (X1, b[0], b[1]), (X0, b[0], b[1])], (0, 0, -.05)); [K.slab(T, [(x, a[0], a[1] - .02), (x + .03, a[0], a[1] - .02), (x + .03, b[0], b[1] - .02), (x, b[0], b[1] - .02)], (0, 0, -.15)) for x in (X0, X1 - .03)]
    K.box(T, X0, -.47, ez - .17, X1, -.44, ez - .02); K.box(T, X0, -.44, st, X1, 0, st + .015); K.add(MT.snow('snow_roof', sss=0.), *blanket([(-.45, ez), (D / 2, rz), (D + .45, ez)], X0, X1, .18, step=.16, seed=20 + i), smooth=True)
    if i == 3:                                                        # the car opposite rolls out of this one: an open bay with a dim lamp in it
        gr = MT.plaster('garage_wall', (.34, .32, .29)); K.boxes(gr, [(bay[0] - .1, .1, -.2), (bay[1], .1, -.2), (bay[0], 6.6, -.2), (bay[0], .1, 2.45)], [(bay[0], 6.6, 2.5), (bay[1] + .1, 6.6, 2.5), (bay[1], 6.7, 2.5), (bay[1], 6.6, 2.55)], 0.); K.box(MT.concrete(), bay[0], -.3, -.3, bay[1], 6.6, -.105, 0.); K.box(MT.lit_lamp('lit_garage', strength=4.), sum(bay) / 2 - .6, 4., 2.40, sum(bay) / 2 + .6, 4.1, 2.44)
    else:
        for k in range(4): K.box(m_door(), bay[0], .04, k * .575, bay[1], .08, (k + 1) * .575 - .01, .01)
    return K, [(*w, float(g.choice([0., .35, .7, 1.], p=[.2, .2, .3, .3])) if j else 1.) for j, w in enumerate(wins)], wn
def panes(name, wins, mat, M):
    """All window panes of one house in one mesh; the dark ones reflect the sky."""
    for k, m in ((1, mat), (0, MT.metal('dark_glass', (.012, .014, .018), .06))):
        w = [q for q in wins if (q[4] > 0) == bool(k)]
        if w: obj(mesh(f'{name}_{k}', [p for a, b, c, d, _ in w for p in ((a, -.006, c), (b, -.006, c), (b, -.006, d), (a, -.006, d))], np.arange(4 * len(w)).reshape(-1, 4), np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(w), 1)), dict(c=np.repeat([q[4] for q in w], 4)), m, smooth=False), None, Matrix(M))
FAR = [(-43., 3., 0, 1), (43., 2., 0, 3), (62., 1., 0, 0), (-64., 1.5, 0, 4), (-38., -28.5, 1, 0), (-57., -28., 1, 1), (37., -28.5, 1, 1), (56., -28., 1, 2), (-14., -58., 1, 3), (8., -60., 1, 4), (30., -57., 1, 0), (-36., -59., 1, 2)]    # further down the street and in the next one: x, y, 1 = facing us, which house
def houses():
    F = {i: [nb_frame(i)] for i in range(len(NB))}
    for x, y, a, k in FAR: s = -1. if a else 1.; F[k].append((np.diag([s, s, 1.]), np.array([x, y, 0.])))
    for i, L in F.items():
        Ms = [np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for R, t in L]; K, w, m = shell(i); K.build(Matrix(Ms[0]), [Matrix(q) for q in Ms[1:]])
        for j, M in enumerate(Ms): g = np.random.default_rng(90 + 10 * i + j); panes(f'pane{i}_{j}', w if j == 0 else [(*q[:4], float(g.choice([0., .4, .8]))) for q in w], m, M)

def backdrop(TB, SP):
    """Low hills round the neighbourhood with a dark wood on them, garden trees between the houses."""
    a, r = np.linspace(0, 2 * np.pi, 181), np.array([64., 78, 92, 106, 119]); R, A = np.meshgrid(r, a, indexing='ij'); hz = lambda x, y: (np.hypot(x, y + 8) > 60) * ss(62, 112, np.hypot(x, y + 8)) * (6.5 + 2.6 * wob(np.stack([x, y], -1), .045, 2)) * (1 - .9 * np.exp(-((y + 16.5) / 11.) ** 2)); X, Y = R * np.cos(A), R * np.sin(A) - 8; Z = hz(X, Y) + .1; Z[0] = -.6; Z[:, -1] = Z[:, 0]; obj(mesh('hills', np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(5, 181), None, None, MT.snow('snow_hill', sparkle=0., sss=0.)))
    g = np.random.default_rng(6); n = 520; q = 64 + 52 * g.random(n) ** .8; t = np.arange(n) * 2.39996 + g.normal(0, .1, n); x, y = q * np.cos(t), q * np.sin(t) - 8; k = np.abs(y + 16.5) > 7; x, y = x[k], y[k]; hs = [(h[0], h[1]) for h in FAR]
    m = 70; u, v = g.uniform(-60, 60, m), np.where(g.random(m) < .5, g.uniform(11, 40, m), g.uniform(-52, -38.5, m)); x, y = np.concatenate([x, u]), np.concatenate([y, v]); k = np.all([np.hypot(x - a_, y - b_ + (4 if b_ < -10 else -4)) > 7.5 for a_, b_ in hs], 0); x, y = x[k], y[k]; n = len(x); ix = np.where(g.random(n) < .5, 0, 1); sp = g.random(n) < .42; z = hz(x, y) - .15; eu = np.stack([0 * x, 0 * x, g.uniform(0, 6.28, n)], 1); sc = np.where(sp, g.uniform(.9, 2.1, n), g.uniform(.8, 1.35, n)); P = np.stack([x, y, z], 1)
    for S, w, nm in ((TB, ~sp, 'wood'), (SP, sp, 'spruces')):
        for j in range(len(S[0])): scatter(f'far_{nm}{j}', [S[0][j], S[1][j]], P[w], eu[w], sc[w], ix[w])

# ------------------------------------------------------------------ icicles
def icicles():
    g = np.random.default_rng(44); T = []; k = (W.G_RIDGE - W.G_EAVE) / 3.; xe = W.GARAGE[2] + W.OVER
    L = [((W.HOUSE[0] - .4, -W.OVER - .045, W.EAVE - .075), (W.HOUSE[2] + .4, -W.OVER - .045, W.EAVE - .075), 120, .36), ((PX[0], W.P_EAVE + .012, W.P_ROOF[1] - .15), (PX[1], W.P_EAVE + .012, W.P_ROOF[1] - .15), 84, .25), ((xe - .04, W.GARAGE[1] - .4, W.G_EAVE - W.OVER * k - .14), (xe - .04, W.GARAGE[3], W.G_EAVE - W.OVER * k - .14), 34, .26)]
    for a, b, n, lm in L:
        a, b = np.array(a), np.array(b); u = np.sort(g.random(n)); grp = .35 + .65 * ss(-.2, .8, wob((u * np.linalg.norm(b - a))[:, None], 2.2, int(n)))
        for q, h in zip(u, grp):
            l = lm * h * g.uniform(.25, 1.) ** 1.3 + .02; t = np.linspace(0, 1, 11); r = (.0060 + .038 * l) * (1 - t) ** .75 * (1 + .10 * np.sin(t * l * 330 + g.uniform(0, 6))) + .0011; r[0] *= 1.6; r[-1] = 2e-4; P = a + (b - a) * q + np.stack([g.normal(0, .006) * t ** 2, g.normal(0, .006) * t ** 2, .008 - l * t], 1); T.append(tube(P, r, 8))
    m = merge(T); return obj(mesh('icicles', m['v'], m['f'], None, None, MT.ice()))

# ------------------------------------------------------------------ light
LAMPS = ('street_lamp', 'lamp_1', 'lamp_-5', 'lamp_-6', 'hall_lamp', 'fire')
def light(sky=1.):
    """Blue hour under thin cloud: deep blue overhead, paler to the horizon, the last warmth low in the west (-x, -y); the street lamp; lamps in the hall. A second call finds them made."""
    if bpy.data.objects.get('street_lamp'): return [o for o in bpy.data.objects if o.type == 'LIGHT' and o.data.name in LAMPS]
    w = bpy.data.worlds.new('sky'); bpy.context.scene.world = w; w.use_nodes = True; t = NT(w.node_tree); d = t.n('ShaderNodeTexCoord').outputs['Generated']; v = t.n('ShaderNodeSeparateXYZ', {0: d}).outputs; z = t.m('MAXIMUM', v[2], 0.); col = t.ramp(z, [(0, (.190, .250, .335)), (.10, (.165, .230, .325)), (.35, (.118, .176, .275)), (1., (.080, .128, .212))])
    west = t.m('MAXIMUM', t.n('ShaderNodeVectorMath', {0: d, 1: (-.80, -.60, 0)}, operation='DOT_PRODUCT').outputs['Value'], 0.); glow = t.m('MULTIPLY', t.m('POWER', west, 3.), t.m('EXPONENT', t.m('MULTIPLY', z, -7.))); col = t.mix(t.m('MULTIPLY', glow, .75), col, (.40, .285, .275, 1))
    zz = t.m('ADD', z, .10); q = t.n('ShaderNodeCombineXYZ', {0: t.m('DIVIDE', v[0], zz), 1: t.m('MULTIPLY', t.m('DIVIDE', v[1], zz), 1.7), 2: 2.3}); c = t.rng(t.noise(q, .55, 6, .58, .5), .36, .68, .80, 1.26, True); t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeBackground', {0: t.hsv(col, .5, 1, c), 1: sky})}); w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 256
    o = [street_lamp()]; K = Kit('lamps', 6); F = FLOOR; C2700 = (1., .60, .27); br = m_brass(); sh = MT.lit_lamp('lit_shade', C2700, 1.7)
    def lamp(n, x, y, z, e, r=.05): L = bpy.data.lights.new(n, 'POINT'); L.energy = e; L.color = C2700; L.shadow_soft_size = r; o.append(obj(L, n, Matrix.Translation((x, y, z))))
    def shade(x, y, z, r0, r1, h): a = np.linspace(0, 2 * np.pi, 33); K.add(sh, [(x + r * np.cos(b), y + r * np.sin(b), zz) for r, zz in ((r0, z), (r1, z + h)) for b in a], grid_faces(2, 33), True)
    K.tubes(br, [tube([(1.05, 1.8, F + .56), (1.05, 1.8, F + .58), (1.05, 1.8, F + .66), (1.05, 1.8, F + .78), (1.05, 1.8, F + .95)], [.08, .07, .055, .015, .01], 16), tube([(-4.55, 4.62, F + .56), (-4.55, 4.62, F + .70), (-4.55, 4.62, F + .95)], [.07, .05, .01], 16), tube([(-6.0, 3.2, F), (-6.0, 3.2, F + .02), (-6.0, 3.2, F + .025), (-6.0, 3.2, F + 1.5)], [.15, .15, .012, .012], 16), tube([(-1., 2.0, W.CEIL), (-1., 2.0, W.CEIL - .03), (-1., 2.0, W.CEIL - .031), (-1., 2.0, W.CEIL - .22)], [.07, .07, .008, .008], 12)])
    for x, y, zz, a, b, h, e in ((1.05, 1.8, F + .86, .19, .12, .24, 15.), (-4.55, 4.62, F + .86, .17, .11, .22, 13.), (-6.0, 3.2, F + 1.36, .22, .15, .27, 19.)): shade(x, y, zz, a, b, h); lamp(f'lamp_{x:.0f}', x, y, zz + .10, e)
    K.add(MT.lit_lamp('lit_globe', C2700, 5.), *globe((-1., 2.0, W.CEIL - .30), .11), smooth=True); lamp('hall_lamp', -1., 2.0, W.CEIL - .30, 46., .11); lamp('fire', -3.1, 4.45, F + .25, 5., .12); o[-1].data.color = (1., .33, .07)
    for q in K.build(): q.visible_shadow = 'lit_' not in q.name
    return o
def globe(c, r, n=14, m=24): a, b = np.meshgrid(np.linspace(1e-3, np.pi - 1e-3, n), np.linspace(0, 2 * np.pi, m, endpoint=False), indexing='ij'); return np.stack([c[0] + r * np.sin(a) * np.cos(b), c[1] + r * np.sin(a) * np.sin(b), c[2] + r * np.cos(a)], -1).reshape(-1, 3), grid_faces(n, m, True)[:, ::-1]

def camera(lens=None, fstop=5.6):
    """The eye: an equisolid fisheye in the format frame.py gives (wide or vertical)."""
    c = bpy.data.cameras.new('eye'); c.type = 'PANO'; c.panorama_type = 'FISHEYE_EQUISOLID'; c.fisheye_lens = lens or FR.LENS; c.fisheye_fov = math.pi; c.sensor_width, c.sensor_height = FR.SENSOR; c.sensor_fit = 'HORIZONTAL'; c.clip_start = .002; c.clip_end = 400
    c.dof.use_dof = True; c.dof.aperture_fstop = fstop; o = obj(c, 'eye'); bpy.context.scene.camera = o; return o
def aim(cam, pos, look, roll=0., focus=1.0, fstop=None):
    d = Vector(look) - Vector(pos); q = d.to_track_quat('-Z', 'Y').to_matrix().to_4x4(); cam.matrix_world = Matrix.Translation(pos) @ q @ Matrix.Rotation(roll, 4, 'Z'); cam.data.dof.focus_distance = focus
    if fstop: cam.data.dof.aperture_fstop = fstop

def build_set(prints=None):
    """Everything that stands still, the snow, the lamps, the eye. Per frame: ['snow'].set(film seconds)."""
    lamps = light(); house(); porch(); hall(); snow = Snow(prints); across(); TB, SP = yard(); houses(); backdrop(TB, SP); icicles(); return dict(snow=snow, cam=camera(), lamps=lamps)
