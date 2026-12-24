"""What else of itself the cat sees: whiskers at the edge of the view, chest fur when it looks down, the tail round its nose asleep, and its own shadow."""
from anim import *
from rig import curves_obj, upd_curves, fur_mat, skin_mat, hair_bsdf
def nrm(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def hairs(name, P, r, attrs, mat): o = curves_obj(name, *P.shape[:2], r, attrs, mat); upd_curves(o, P); return o
def tube(P, r, m=14):
    """Closed tube along a polyline: vertices, quads."""
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), len(P)); T = nrm(np.gradient(P, axis=0)); N = nrm(np.cross(T, [.03, .05, 1.])); B = np.cross(T, N); a = np.linspace(0, 2 * np.pi, m, endpoint=False)[None, :, None]; n = len(P); q = np.arange(n * m).reshape(n, m); k = np.roll(q, -1, 1); return (P[:, None] + r[:, None, None] * (np.cos(a) * N[:, None] + np.sin(a) * B[:, None])).reshape(-1, 3), np.stack([q[:-1], k[:-1], k[1:], q[1:]], -1).reshape(-1, 4)
def egg(c, r, tilt=0., n=15, m=26):
    """Ellipsoid as a tube of rings; tilt about the length of the body."""
    b = np.linspace(1e-3, np.pi - 1e-3, n); v, f = tube(np.stack([-np.cos(b), 0 * b, 0 * b], 1), np.sin(b), m); return v * r @ rx(tilt).T + c, f
def join(ms): o = np.cumsum([0] + [len(v) for v, _ in ms]); return np.concatenate([v for v, _ in ms]), np.concatenate([f + k for (_, f), k in zip(ms, o)])
def body_frame():
    """Eye position and (ahead, left, up) of head and chest at every shutter sample."""
    f, u, e = (TR[k].reshape(-1, 3) for k in ('fb', 'ub', 'eye')); l = nrm(np.cross(u, f)); return e.copy(), np.stack([f, l, np.cross(f, l)], -1)
def ride(obs, loc, M):
    q = quats(M)
    for o in obs: drive(o, F3, loc, q); o.cycles.use_motion_blur = True
    return obs

# ------------------------------------------------------------------ whiskers
def whisker_mat():
    m, t = material('whisker')
    if not t: return m
    t.n('ShaderNodeOutputMaterial', {0: hair_bsdf(t, (.93, .91, .87, 1), .22, .30)}); return m
def whisker_curves(seed=7, K=14):
    """Points (n, K, 3) and radii in the camera frame (right, up, back): four rows a side on the whisker pad, two or three over each eye."""
    g = np.random.default_rng(seed); P, R = [], []; w = np.linspace(0, 1, K)
    for s in (1, -1):
        for k in range(15):
            if k < 12: row, col = divmod(k, 3); p = np.array([12 + 1.8 * col, -22.5 - 2.3 * row, -30 + 3.2 * col]); el = np.radians((21, 10, -1, -14)[row] + g.normal(0, 3)); az = np.radians((33, 20, 7)[col] + g.normal(0, 3)); L = g.uniform(50, 75) * (1, 1, .97, .85)[row]; r = .17; sag = (0, -.10, .10)
            else: p = np.array([11 + 3 * (k - 12), 15.5 + .8 * (k - 13), -7.]); el = np.radians(44 - 7 * (k - 12) + g.normal(0, 3)); az = np.radians(28 - 8 * (k - 12)); L = g.uniform(34, 46); r = .11; sag = (.12, -.16, .10)
            d = np.array([np.cos(el) * np.cos(az), np.sin(el), -np.cos(el) * np.sin(az)]); P.append((p + L * (d * w[:, None] + np.array(sag) * w[:, None] ** 2)) * [s, 1, 1]); R.append(r * ((1 - w) ** .8 * .93 + .07))
    return np.array(P) * 1e-3, np.array(R) * 1e-3
def whisker_view(P, R, f=21., X=18., Y=10.125, w=960, h=540):
    """Where the whiskers fall in the equisolid picture: covered fraction in focus, and the nearest approach to the middle (1 = half the width / height)."""
    t = np.linspace(0, 1, 260); i = np.minimum((t * (P.shape[1] - 1)).astype(int), P.shape[1] - 2); u = (t * (P.shape[1] - 1) - i)[None, :, None]; Q = P[:, i] * (1 - u) + P[:, i + 1] * u; q = R[:, i] * (1 - u[..., 0]) + R[:, i + 1] * u[..., 0]; d = np.linalg.norm(Q, axis=-1); th = np.arccos(-Q[..., 2] / d); r = 2 * f * np.sin(th / 2); a = np.arctan2(Q[..., 1], Q[..., 0]); x, y = r * np.cos(a), r * np.sin(a); on = (np.abs(x) < X) & (np.abs(y) < Y); ds = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)); area = (ds * 2 * f * (q / d)[:, 1:] * on[:, 1:]).sum()
    return dict(cover=area / (4 * X * Y), seen=int(on.any(1).sum()), inner=float(np.abs(x[on]).min() / X) if on.any() else 9., x=x, y=y, on=on)
def whiskers(fat=1.6):
    """fat: they are drawn somewhat thicker than life, or the open iris would dissolve them altogether."""
    P, R = whisker_curves(); R = R * fat; v = whisker_view(P, R); print('whiskers: %d of %d reach the picture, cover %.3f %% of it in focus, none nearer the middle than %.2f of the half width' % (v['seen'], len(P), 100 * v['cover'], v['inner'])); return ride([hairs('whiskers', P, R, {}, whisker_mat())], TR['eye'].reshape(-1, 3), TR['R'].reshape(-1, 3, 3))

# ------------------------------------------------------------------ the body, which exists only as a shadow
def dark_mat():
    m, t = material('shadowbody')
    if not t: return m
    t.n('ShaderNodeOutputMaterial', {0: t.n('ShaderNodeBsdfDiffuse', {0: (.05, .025, .012, 1)})}); return m
def shadow_only(o):
    for k in ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter'): setattr(o, 'visible_' + k, False)
EGGS = [((-.026, 0, -.006), (.052, .045, .041)), ((.018, 0, -.024), (.022, .021, .015)), ((-.090, 0, -.036), (.050, .032, .034)), ((-.165, 0, -.088), (.085, .037, .058)), ((-.280, 0, -.084), (.120, .050, .056)), ((-.385, 0, -.088), (.072, .053, .068))] + [((-.392, .036 * s, -.128), (.050, .021, .056)) for s in (1, -1)]
def body(seed=4):
    """Head, pointed ears, neck, chest, trunk, haunches, hind legs and tail in the frame (ahead, left, up) with the eye at the origin. Never seen, only its shadow is."""
    g = np.random.default_rng(seed); w = np.linspace(0, 1, 24); M = [egg(np.array(c), np.array(r)) for c, r in EGGS]; tail = np.stack([-.445 - .205 * w, .022 * np.sin(3 * w), -.066 - .115 * np.sin(1.9 * w) + .085 * w ** 2.4], 1); M.append(tube(tail, np.interp(w, [0, .1, .9, 1], [.012, .010, .008, .001]))); z = np.linspace(0, 1, 8)
    for s in (1, -1):
        ear = tube(np.array([-.046, .027 * s, .022]) + z[:, None] * [-.003, .013 * s, .050], .023 * (1 - z) ** .85 + .0006); c = ear[0] - [-.046, 0, 0]; M += [(c * [.72, 1, 1] + [-.046, 0, 0], ear[1]), tube([(-.420, .036 * s, -.150), (-.445, .036 * s, -.185), (-.440, .036 * s, -.215), (-.425, .036 * s, -.245), (-.395, .036 * s, -.250)], [.016, .011, .009, .010, .010])]
    v, f = join(M); a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; N = np.cross(c - a, v[f[:, 3]] - b); A = np.linalg.norm(N, axis=1); n = 16000; i = g.choice(len(f), n, p=A / A.sum()); u = g.random((2, n, 1)); p = (a[i] * (1 - u[0]) + b[i] * u[0]) * (1 - u[1]) + (v[f[i, 3]] * (1 - u[0]) + c[i] * u[0]) * u[1]; N = nrm(N)[i]
    N *= np.sign((N * (p - np.repeat([m[0].mean(0) for m in M], [len(m[1]) for m in M], 0)[i])).sum(1, keepdims=True)); q = nrm(N * .55 + [-.95, 0, -.05] + g.normal(0, .2, (n, 3))); ln = np.interp(p[:, 0], [-.7, -.44, -.2, -.06, .03], [.013, .016, .014, .008, .003]) * g.uniform(.6, 1.15, n) * np.where((p[:, 2] > .035) | (p[:, 2] < -.16), .35, 1); w = np.linspace(0, 1, 4); X = p[:, None] + (q[:, None] - np.array([0, 0, .2]) * w[None, :, None]) * (w[None] * ln[:, None])[..., None]
    o = [obj(mesh('body', v, f, None, None, dark_mat())), hairs('bodyfur', X, np.array([1, .9, .6, .12])[None] * np.full((n, 1), .00011), {}, dark_mat())]
    for x in o: shadow_only(x)
    return ride(o, *body_frame())

# ------------------------------------------------------------------ chest and throat, seen when it looks down between its forelegs
CHEST = (np.array([-.104, 0, -.104]), np.array([.058, .046, .067]))
def chest(n=42000, seed=12):
    """A cream bib between ginger shoulders on the front of the chest, rigid with head and chest."""
    g = np.random.default_rng(seed); c, r = CHEST; d = nrm(g.normal(size=(n * 6, 3))); d = d[(d[:, 0] > -.25) & (d[:, 2] < .72)][:n]; n = len(d); p = d * r + c; N = nrm(d / r); fl = np.array([-.42, 0, -1.]) + N * [0, .35, 0]; fl = nrm(fl - N * (fl * N).sum(1, keepdims=True)); cl = (np.floor(d[:, 1] * 11) * 37 + np.floor(d[:, 2] * 9)).astype(int) % 997; lock = g.normal(0, 1, (997, 3))[cl]
    ln = np.interp(p[:, 2], [-.175, -.12, -.07, -.045], [.017, .022, .017, .010]) * g.uniform(.65, 1.12, n); w = np.linspace(0, 1, 6); X = p[:, None] + (fl[:, None] * w[None, :, None] + N[:, None] * (.42 * w * (1.35 - .75 * w))[None, :, None] + (lock * .11 + g.normal(0, .06, (n, 3)))[:, None] * w[None, :, None] ** 2) * ln[:, None, None]
    y = np.abs(p[:, 1]) + .003 * np.sin(p[:, 2] * 210) + g.normal(0, .0022, n); mit = 1 - ss(.012, .030, y); bar = ss(.1, .7, np.cos(2 * np.pi * (p[:, 2] + .25 * y) / .027)) * ss(.016, .030, y); at = dict(hx=np.full(n, -.15), hz=np.ones(n), hue=g.random(n), band=bar, mit=mit)
    v, f = egg(c, r - .0006, 0, 25, 40); k = v[f].mean(1); f = f[(k[:, 0] > c[0] - .3 * r[0]) & (k[:, 2] < c[2] + .75 * r[2])]; sk = obj(mesh('chest', v, f, None, dict(rest=v, pad=0 * v[:, 0], cream=1 - ss(.014, .030, np.abs(v[:, 1]))), skin_mat())); return ride([sk, hairs('chestfur', X, np.array([1, .97, .9, .75, .48, .10])[None] * g.uniform(.000050, .000075, n)[:, None], at, fur_mat())], *body_frame())

# ------------------------------------------------------------------ its own tail, curled round the nose while it sleeps
def tail(n=34000, seed=9, R0=.084):
    """Local frame: x ahead of the nose, y left, z up, origin at the eye. The spine comes round from behind on the right, the tip lies in front of the nose to the left."""
    g = np.random.default_rng(seed); s = np.linspace(0, 1, 300)
    def spine(u): ph = np.radians(-150 + 184 * u); R = R0 - .007 * np.cos(ph * 1.3) + .012 * (1 - u) ** 3; return np.stack([R * np.cos(ph), R * np.sin(ph), -.0400 + .0045 * np.sin(ph * 1.7 + .6) + .004 * u ** 4], 1)
    ds = np.linalg.norm(np.diff(spine(s), axis=0), axis=1).sum(); u = g.random(n) ** .93; u = np.where(g.random(n) < .05, 1 - .015 * g.random(n), u); c = spine(u); T = nrm(spine(u + 1e-3) - c); core = lambda u: np.interp(u, [0, .8, .96, 1], [.0074, .0062, .0045, .0012]); up = np.array([0, 0, 1.]); O = nrm(np.cross(up, T)); B = np.cross(T, O); a = g.uniform(0, 2 * np.pi, n); rad = O * np.cos(a)[:, None] + B * np.sin(a)[:, None]
    cl = ((u * 95).astype(int) * 9 + (a / .7).astype(int)) % 1009; lock = g.normal(0, 1, (1009, 3))[cl]; ln = g.uniform(.68, 1.1, n) * np.interp(u, [0, .75, 1], [.0165, .0185, .0170]); d0 = nrm(rad * .85 + T + lock * .10 + g.normal(0, .07, (n, 3))); d1 = nrm(rad * .30 + 1.1 * T + lock * .22 + g.normal(0, .10, (n, 3)) - [0, 0, .12]); K = 6; P = np.zeros((n, K, 3)); P[:, 0] = c + rad * core(u)[:, None]
    for k in range(1, K): w = (k - .5) / (K - 1); P[:, k] = P[:, k - 1] + ((1 - w) * d0 + w * d1) * (ln / (K - 1))[:, None]
    wob = .10 * np.sin(2 * a + 14 * u) + .07 * np.sin(3 * a - 23 * u) + g.normal(0, .035, n); ring = lambda u, e: np.maximum(ss(-.05, .45, np.cos(2 * np.pi * (u * ds / .034 + .12 + e))), ss(.865, .90, u + .12 * e)); at = dict(hx=np.full(n, -.15), hz=np.ones(n), hue=np.clip(g.random(n) * .7 + .3 * g.random(1009)[cl], 0, 1) * np.where(u > .88, .45, 1), band=ring(u, wob), mit=np.zeros(n)); o = hairs('tail', P, np.array([1, .97, .88, .72, .46, .10])[None] * g.uniform(.000045, .000068, n)[:, None], at, fur_mat())
    v, f = tube(spine(s), core(s), 16); sk = obj(mesh('tailcore', v, f, None, dict(rest=v, pad=0 * v[:, 0], cream=0 * v[:, 0]), skin_mat())); t = F3 / FPS; k = 1 - np.clip(TR['curl'].reshape(-1), 0, 1); e, M = body_frame(); loc = e + np.array([0, 0, 1.]) * (.0010 * np.sin(2 * np.pi * .42 * t) * (1 - k) - .034 * np.sin(np.pi * k) - .012 * k)[:, None]; loc[k > .9995] = (0, 0, -20)              # unrolls to the right and behind, then it is put away under the ground
    return ride([o, sk], loc, np.stack([m @ rz(-math.radians(165) * q) for m, q in zip(M, k)]))
