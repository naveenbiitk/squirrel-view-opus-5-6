"""python post.py EXRDIR OUTDIR [first last step] [procs]
Linear EXR frames -> finished 8-bit pictures. In this order: temporal clean-up along the known camera path, falling snow, snow thrown up by the paws and
the cat's breath, focus of waking eyes, halation and glare, eyelids, AgX tone curve, vignette, colour fringe, grain. Frames behind closed eyes are drawn without a render.
FILM_SCALE=2: 4K. FILM_THUMB=320: test frames of that width. FILM_BUILD: another build folder."""
import sys, os, json, numpy as np, cv2, OpenEXR, numba as nb
import world, lights
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.environ.get('FILM_BUILD') or HERE + '/../build'
Q = float(os.environ.get('FILM_THUMB') or 1920 * float(os.environ.get('FILM_SCALE', 1))) / 1920; W, H, FPS = round(1920 * Q), round(540 * Q) * 2, 30; K = 2 * 21. / 36. * W; PXR = K / 2     # equisolid lens: r = K sin(theta / 2); pixels per radian on the axis (every pixel covers the same solid angle, 1 / PXR^2). Q: 1 = 1080p, 2 = 4K; every size below that is meant in 1080p pixels is multiplied by it

# ------------------------------------------------------------------ what can only be tuned by eye, on real frames (radiances are scene-linear at ev = 0)
PUPIL = .050                                                          # aperture diameter = PUPIL / f-stop: Cycles takes the camera's `lens` property (50 mm unless set), not fisheye_lens (measured)
SKY = np.array([.215, .275, .370])                                    # ambient light on a flake: a little above the mean radiance of the blue-hour sky and the snow under it (.12 .17 .25), so that flakes read against both
FLAKE, FWD = 1.6, .55                                                 # how much of the lamps' light a flake sends on (1 = physical, a white grain); share of it that goes forwards, away from the lamp
LAMP_J, LAMP_C, LAMP_P = 33.4, (1., .64, .32), world.LAMP + (0, -1.1)  # the street lamp: radiant intensity (stage.street_lamp: 420 W / 4 pi), colour, where its head hangs (LAMP_H + .02)
WINDOW_L, WINDOW_C = .40, (1., .58, .25)                              # radiance and colour of the lit windows, as the flakes in front of them see it
BEAM_C = (1., .90, .74)                                               # colour of the headlights; their strength is lights.LAMP_I
SNOWFALL = ((.9, 220.), (3., 95.), (8., 24.), (18., 2.2))             # boxes round the eye: half size in m, flakes per m3 (they add up)
FALL, WIND = (.80, 1.30), np.array([.30, .12, 0.])                    # terminal speeds, sideways drift, m/s
POWDER, HAZE = 1., .075                                               # number of grains in the thrown snow (relative); density of the fine cloud among them
BREATH = .012                                                         # density of the breath
HALO = (.045, .035, .016, .008)                                       # light spread round the bulbs by gaussians of 3, 9, 34 and 120 px; colour kept
KNEE = (8., 20.)                                                      # radiance (as exposed) at which halation sets in and is complete
BLOOM = .020                                                          # cold bloom on bright snow
VEIL = .0014                                                          # glare of the headlights: veil = VEIL * irradiance at the eye / angle^2 (Stiles and Holladay: .003)
EXPO = .35                                                            # print exposure in stops
SHOULDER = (.6, 2.2, 14.)                                              # saturated lights are rolled off with their hue kept: from, to, how slowly
GRAIN = (.0030, .0100)                                                # in the blacks, in the mid tones

TR = dict(np.load(B + '/track.npz')); CUE = json.load(open(B + '/cues.json')); EYE, ROT, EV, LID, TAU = TR['eye'], TR['R'], TR['ev'][:, 1], TR['lid'][:, 1], TR['tau'][:, 1]; IN = EYE[:, 1, 1] > 0
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def rays(w, h):
    k = W / w; y, x = np.mgrid[0:h, 0:w].astype(np.float32); X, Y = (x + .5) * k - W / 2, H / 2 - (y + .5) * k; r = np.hypot(X, Y) + 1e-6; s = r / K; c = np.sqrt(1 - s * s); return np.stack([2 * s * c * X / r, 2 * s * c * Y / r, 2 * s * s - 1], -1).astype(np.float32)
CAM = rays(W, H); W2, H2, W4, H4 = W // 2, H // 2, W // 4, H // 4; CAM2 = rays(W2, H2); CAM4 = rays(W4, H4)

# ------------------------------------------------------------------ frames
STORE = {}
def load(d, i):
    """Beauty (linear) and distance in metres."""
    if i not in STORE:
        p = f'{d}/f{i:04d}.exr'; q = None
        if os.path.exists(p):
            q = {}
            for part in OpenEXR.File(p).parts:
                n = part.name()
                if 'Combined' in n: q['c'] = np.nan_to_num(np.asarray(next(iter(part.channels.values())).pixels, np.float32)[..., :3], posinf=1200).clip(0, 4000)
                elif 'Mist' in n: q['m'] = np.asarray(next(iter(part.channels.values())).pixels, np.float32) * 250.
            q = (q['c'], q['m'])
            if q[1].shape != (H, W): raise ValueError(f'{p} is {q[1].shape[1]} x {q[1].shape[0]}, expected {W} x {H}: set FILM_THUMB or FILM_SCALE')
        STORE[i] = q
        for k in [k for k in STORE if abs(k - i) > 4]: del STORE[k]
    return STORE[i]

# ------------------------------------------------------------------ temporal clean-up: neighbours are looked up through the known camera
@nb.njit(fastmath=True)
def warp(cam, m, e, Ri, ej, Rj, mx, my, dd):
    h, w = m.shape; M = Rj.T.astype(np.float32) @ Ri.astype(np.float32); o = (Rj.T @ (e - ej)).astype(np.float32); k = np.float32(K)
    for y in range(h):
        for x in range(w):
            a, b, c = cam[y, x]; z = m[y, x]; X = (M[0, 0] * a + M[0, 1] * b + M[0, 2] * c) * z + o[0]; Y = (M[1, 0] * a + M[1, 1] * b + M[1, 2] * c) * z + o[1]; Z = (M[2, 0] * a + M[2, 1] * b + M[2, 2] * c) * z + o[2]
            d = np.sqrt(X * X + Y * Y + Z * Z) + 1e-9; q = k * np.sqrt(max(0., .5 * (1 + Z / d))) / (np.sqrt(X * X + Y * Y) + 1e-12); mx[y, x] = W / 2 + q * X - .5; my[y, x] = H / 2 - q * Y - .5; dd[y, x] = d
def tone(c): return cv2.GaussianBlur(np.log1p(c * 4), (0, 0), max(1.4 * Q, .5))                  # equal steps for equal contrast, so that the inside of a bright bokeh disc is told from its rim too
def turn(i, j): return np.degrees(np.arccos(np.clip((np.trace(ROT[i, 1].T @ ROT[j, 1]) - 1) / 2, -1, 1))), np.linalg.norm(EYE[i, 1] - EYE[j, 1])
def temporal(d, i, reach=3):
    c, m = load(d, i); near = [j for n in range(1, reach + 1) for j in (i - n, i + n) if 0 <= j < len(EV)]; todo = []
    for j in near:
        a, s = turn(i, j)
        if a < 1.4 * abs(i - j) and s < .035 * abs(i - j) and a < 3 and load(d, j) is not None: todo.append(j)
    if not todo: return c, m, 0
    acc = c.copy(); own = 1 - ss(4., 10., cv2.dilate(c.max(-1), np.ones((5, 5), np.uint8))); wt = np.ones((H, W), np.float32); ref = tone(c); mx, my, dd = (np.empty((H, W), np.float32) for _ in range(3))       # own: bulbs and their surroundings are clean as they are; a neighbour's could only smear them
    for j in todo:
        cj, mj = load(d, j); warp(CAM, m, EYE[i, 1], ROT[i, 1], EYE[j, 1], ROT[j, 1], mx, my, dd); g = np.float32(2. ** (EV[i] - EV[j])); q = np.maximum(cv2.remap(cj, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9, -9, -9)), -1); z = cv2.remap(mj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9)
        bad = (q.min(-1) < -.05) | (z < 0) | (mx < 1) | (my < 1) | (mx >= W - 2) | (my >= H - 2); q = np.maximum(q * g, 0); w = np.exp(-((z - dd) / (.05 * dd + .004)) ** 2 - (np.abs(tone(q) - ref).max(-1) / .055) ** 2) * (.9 - .08 * abs(i - j)) * own; w[bad] = 0; acc += q * w[..., None]; wt += w
    return acc / wt[..., None], m, float(wt.mean())

# ------------------------------------------------------------------ the light on what floats in the air
SHUT = .42                                                            # of a frame, as rendered
def moment(i, u):
    """Eye, camera matrix, world time and film time at u = -1 .. 1 through the open shutter of frame i."""
    j, w = (0, -u) if u < 0 else (2, u); w *= SHUT / .5; f = lambda a: a[i, 1] * (1 - w) + a[i, j] * w; R = f(ROT); return f(EYE), R / np.linalg.norm(R, axis=0), float(f(TR['tau'])), (i + u * SHUT / 2) / FPS
def at(t):
    """Eye, camera matrix, velocity of the eye (per world second) and world time at film time t."""
    x = min(max(t * FPS, 0), len(EV) - 1.001); i = int(x); f = x - i; h = lambda a: a[i] * (1 - f) + a[i + 1] * f; return h(EYE[:, 1]), h(ROT[:, 1]), (EYE[i + 1, 1] - EYE[i, 1]) / (TAU[i + 1] - TAU[i]), float(h(TAU))
def bulbs():
    """The bulbs out of doors, sorted into cells of 1 m."""
    L = dict(np.load(B + '/lights.npz')) if os.path.exists(B + '/lights.npz') else lights.flat(); p = L['pos'].astype(float); h = world.HOUSE; o = ~((p[:, 1] > .02) & (p[:, 1] < h[3]) & (p[:, 0] > h[0]) & (p[:, 0] < h[2]) & (p[:, 2] < world.CEIL)); _, c = np.unique(np.floor(p[o]).astype(int), axis=0, return_inverse=True); c = c.ravel(); k = np.argsort(c, kind='stable'); return p[o][k], L['col'][o][k].astype(float), L['power'][o][k].astype(float), L['twinkle'][o][k].astype(float), np.r_[0, np.cumsum(np.bincount(c))]
BP, BC, BW, BT, BS = bulbs()
PANEL = np.array([((a + b) / 2, -.05, (c + d) / 2, (b - a) * (d - c)) for a, b, c, d in [w[:4] for w in world.WINDOWS] + [(*s, *world.SIDE_Z) for s in world.SIDELIGHTS]])
def hg(c, g): return (1 - g * g) / (4 * np.pi * np.maximum(1 + g * g - 2 * g * c, 1e-6) ** 1.5)
@nb.njit(fastmath=True)
def strands(P, e, bp, E, bs, cp, cE, fwd, soft=.03):
    """Radiance (n, 3) of white grains at P seen from e in the light of all bulbs: one by one near by, a whole cell at once from further off. E: irradiance at 1 m."""
    out = np.zeros((len(P), 3))
    for n in range(len(P)):
        x, y, z = P[n]; vx, vy, vz = e[0] - x, e[1] - y, e[2] - z; q = 1 / (np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-9)
        for c in range(len(cp)):
            dx, dy, dz = x - cp[c, 0], y - cp[c, 1], z - cp[c, 2]; d2 = dx * dx + dy * dy + dz * dz; near = d2 < 4.
            for b in range(bs[c], bs[c + 1] if near else bs[c] + 1):
                if near: dx, dy, dz = x - bp[b, 0], y - bp[b, 1], z - bp[b, 2]; d2 = dx * dx + dy * dy + dz * dz
                co = (dx * vx + dy * vy + dz * vz) * q / np.sqrt(d2 + 1e-9); a = 1.36 - 1.2 * co; k = (fwd * .64 / (a * np.sqrt(a)) + (1 - fwd)) * .0795775 / (d2 + soft * soft)      # Henyey and Greenstein, g = .6
                F = E if near else cE; r = b if near else c; out[n, 0] += k * F[r, 0]; out[n, 1] += k * F[r, 1]; out[n, 2] += k * F[r, 2]
    return out
def lit(P, e, i):
    """Radiance (n, 3) of white grains at P as seen from e in frame i."""
    E = BC * (BW * lights.twinkle(TAU[i], BT) / 4)[:, None]; w = E.sum(1) + 1e-9; s = BS[:-1]; cE = np.add.reduceat(E, s); cp = np.add.reduceat(BP * w[:, None], s) / np.add.reduceat(w, s)[:, None]; L = strands(P, np.asarray(e, float), BP, E, BS, cp, cE, FWD)
    V = e - P; V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    def lamp(p, J, col, g=.6): D = P - p; d = np.linalg.norm(D, axis=1) + 1e-6; c = (D * V).sum(1) / d; return ((J(D / d[:, None]) / (d * d + .01)) * (FWD * hg(c, g) + (1 - FWD) / 4 / np.pi))[:, None] * np.array(col)
    L += lamp(np.array([*LAMP_P, world.LAMP_H + .02]), lambda D: LAMP_J * ss(np.cos(1.31), np.cos(.8), -D[:, 2]), LAMP_C)
    for x, y, z, a in PANEL: D = P - (x, y, z); d2 = (D ** 2).sum(1); L += (WINDOW_L * a * np.clip(-D[:, 1], 0, None) / np.sqrt(d2 + .01) / (d2 + a / 3) / 4 / np.pi)[:, None] * np.array(WINDOW_C)
    p, ax, on = lights.car_lamps(i / FPS)
    if on > 0:
        for q in p: L += lamp(q, lambda D: lights.LAMP_I * on * lights.beam(D, ax), BEAM_C, .72)
    return SKY + FLAKE * L

# ------------------------------------------------------------------ where the open air is
def skymap():
    """Highest surface above every point of the ground (skymap.py); without the file, the roofs as rectangles."""
    if os.path.exists(B + '/skymap.npz'): S = np.load(B + '/skymap.npz'); return S['top'].astype(np.float32), float(S['x0']), float(S['y0']), float(S['cell'])
    print('post.py: no skymap.npz, falling back to the roof rectangles', flush=True); c = .05; x0, y0 = -30., -40.; X, Y = np.meshgrid(x0 + c * np.arange(1300), y0 + c * np.arange(1100)); t = np.where(Y > 0, world.SNOW, world.snow_z(X, Y)); h, g, p, o = world.HOUSE, world.GARAGE, world.PORCH, world.OVER
    for a, b, c1, d, z in ((h[0] - o, h[1] - o, h[2] + o, h[3] + o, world.EAVE), (g[0] - o, g[1] - o, g[2] + o, g[3] + o, world.G_EAVE), (p[0] - .22, world.P_EAVE, p[2] + .22, 0., world.P_ROOF[1])): t[(X > a) & (X < c1) & (Y > b) & (Y < d)] = z
    return t.astype(np.float32), x0, y0, c
TOP, TX, TY, TC = skymap()
@nb.njit
def free(P, top, x0, y0, cell):
    """1 where the sky is open straight above the point, 0 under a roof, on a slope of one cell between."""
    o = np.ones(len(P)); ny, nx = top.shape
    for n in range(len(P)):
        u, v, z = (P[n, 0] - x0) / cell, (P[n, 1] - y0) / cell, P[n, 2]; i, j = int(np.floor(u)), int(np.floor(v))
        if i < 0 or j < 0 or i >= nx - 1 or j >= ny - 1: o[n] = z > .1; continue
        a, b = u - i, v - j; o[n] = (z > top[j, i]) * (1 - a) * (1 - b) + (z > top[j, i + 1]) * a * (1 - b) + (z > top[j + 1, i]) * (1 - a) * b + (z > top[j + 1, i + 1]) * a * b
    return o
def pane(e, P, d, i):
    """Seen from indoors: how far the glass (or the open flap) is along the way to P, and 1 where the way leads through one. The rendered distance ends at the glass."""
    if e[1] <= .05: return d, np.ones(len(P))
    s = (.05 - e[1]) / np.minimum(P[:, 1] - e[1], -1e-6); x, z = e[0] + (P[:, 0] - e[0]) * s, e[2] + (P[:, 2] - e[2]) * s; f = world.FLAP; ok = np.zeros(len(P), bool)
    for a, b, c, h in [(*q, *world.SIDE_Z) for q in world.SIDELIGHTS] + [w[:4] for w in world.WINDOWS if w[4] == 'living'] + ([(f['x'] - f['w'] / 2, f['x'] + f['w'] / 2, f['z0'], f['z0'] + f['h'])] if abs(TR['flap'][i, 1]) > .25 else []): ok |= (x > a + .02) & (x < b - .02) & (z > c + .02) & (z < h - .02)
    ok &= P[:, 1] < 0; return np.where(ok, np.minimum(d, d * s * .96), d), ok * .6

# ------------------------------------------------------------------ flakes and grains
@nb.njit(fastmath=True)
def dab(img, cov, m, x, y, d, rx, ry, lump, ph, I, col):
    """One white grain of image area I (px^2), blurred to an ellipse rx, ry: light col on img, coverage on cov. A soft point when small, a disc with a melting rim when not; hidden by anything nearer than d."""
    h, w = m.shape; r = np.sqrt(rx * ry); s2 = .42 * Q * Q + r * r / 4; g0 = 1 / (6.28319 * s2); b = min(1., max(0., (r / Q - 1.2) / 1.8)); b = b * b * (3 - 2 * b); s = Q + .24 * r; d0 = 1 / (3.14159 * (r * r + s * s / 5)); q = max(3.2 * np.sqrt(s2) * (b < 1), (r + s) * (b > 0) * (1 + .4 * lump)); e2 = np.sqrt((ry * ry + .6 * Q * Q) / (rx * rx + .6 * Q * Q)); qx, qy = q / np.sqrt(e2), q * np.sqrt(e2)
    for v in range(max(0, int(y - qy)), min(h - 1, int(y + qy) + 1) + 1):
        for u in range(max(0, int(x - qx)), min(w - 1, int(x + qx) + 1) + 1):
            dx, dy = u + .5 - x, v + .5 - y; a2 = dx * dx * e2 + dy * dy / e2
            if a2 > q * q: continue
            if lump > 0: f = np.arctan2(dy, dx); a2 *= 1 + lump * (.55 * np.sin(2 * f + ph) + .4 * np.sin(5 * f + 3 * ph) + .25 * np.sin(9 * f + 7 * ph))     # a flake is a ragged tuft of crystals
            k = 0.
            if b < 1: k += (1 - b) * g0 * np.exp(-a2 / (2 * s2))
            if b > 0: t = min(1., max(0., (r + s - np.sqrt(a2)) / (2 * s))); k += b * d0 * t * t * (3 - 2 * t) * (.84 + .32 * min(1.3, a2 / (r * r)))
            z = m[v, u]
            if z < d: k *= max(0., 1 - (d - z) / (.12 * d + .002))
            k *= I; cov[v, u] += k
            for c in range(3): img[v, u, c] += k * col[c]
@nb.njit(fastmath=True)
def grains(img, cov, m, X, Y, D, RX, RY, A, lump, ph, col):
    """Every grain drawn out along its way through the open shutter (X Y D RX RY A: [moment, grain]) without gaps, fading at both ends."""
    h, w = m.shape; ns, n = X.shape
    for i in range(n):
        if A[:, i].max() <= 0: continue
        r = 1.4 * max(RX[:, i].max(), RY[:, i].max()) + 4
        if X[:, i].max() < -r or X[:, i].min() > w + r or Y[:, i].max() < -r or Y[:, i].min() > h + r: continue
        for k in range(ns - 1):
            dx, dy = X[k + 1, i] - X[k, i], Y[k + 1, i] - Y[k, i]; q = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / max(.5 * Q, .22 * min(RX[k, i], RY[k, i])))))
            for j in range(q):
                f = (j + .5) / q; u = (k + f) / (ns - 1); t = min(1., min(u, 1 - u) / .28); I = (A[k, i] * (1 - f) + A[k + 1, i] * f) * t * t * (3 - 2 * t) / .72 / (ns - 1) / q
                if I > 0: dab(img, cov, m, X[k, i] + dx * f, Y[k, i] + dy * f, D[k, i] * (1 - f) + D[k + 1, i] * f, RX[k, i] * (1 - f) + RX[k + 1, i] * f, RY[k, i] * (1 - f) + RY[k + 1, i] * f, lump[i], ph[i], I, col[i])
def project(P, e, R): c = (P - e) @ R; d = np.linalg.norm(c, axis=1) + 1e-9; cz = c[:, 2] / d; q = K * np.sqrt(np.clip((1 + cz) / 2, 0, 1)) / (np.hypot(c[:, 0], c[:, 1]) + 1e-9); return W / 2 + q * c[:, 0], H / 2 - q * c[:, 1], d, cz
class Snow:
    """The snowfall: four boxes of flakes wrapped round the eye, falling, drifting and swirling in world time."""
    def __init__(s, seed=24):
        g = np.random.default_rng(seed); s.box = []
        for h, rho in SNOWFALL:
            n = int(rho * (2 * h) ** 3); a = .0015 * np.exp(g.normal(0, .30, n)).clip(.6, 1.8) * (1.25 if h > 10 else 1); c = g.random(n) < .03; a[c] *= 2.2; v = g.uniform(*FALL, n) + .15 * c
            s.box.append(dict(h=h, p=g.uniform(0, 2 * h, (n, 3)), a=a, v=np.outer(v, (0, 0, -1.)) + WIND * g.uniform(.6, 1.4, (n, 1)), w=g.uniform(.8, 2.6, (n, 3)), f=g.uniform(0, 6.28, (n, 3)), s=g.uniform(.02, .10, (n, 1)) * (1, 1, .35)))
    def at(s, b, tau, k=slice(None)): return b['p'][k] + b['v'][k] * tau + b['s'][k] * np.sin(b['w'][k] * tau + b['f'][k]) + np.array([.30 * np.sin(.37 * tau) + .12 * np.sin(.9 * tau + 1), .22 * np.sin(.29 * tau + 2), 0])          # the last term: slow gusts
    def sets(s, e, R, tau):
        """(positions as a function of world time, radius, share alive) of the flakes that can be in the picture."""
        for b in s.box:
            h = b['h']; P = s.at(b, tau); o = np.floor((P - e + h) / (2 * h)) * 2 * h; q = (P - o - e) / h; c = q @ R; k = np.nonzero((c[:, 2] < .15 * np.linalg.norm(q, axis=1)) & (np.abs(q) < 1).all(1))[0]; o, l = o[k], (1 - ss(.8, 1., np.abs(q[k]))).prod(1); l = l * free(P[k] - o, TOP, TX, TY, TC); j = l > 0; k, o, l = k[j], o[j], l[j]; yield (lambda t, b=b, k=k, o=o: s.at(b, t, k) - o), b['a'][k], l
class Thrown:
    """Snow thrown up by the cat: at the landing, by every paw in deep snow, off the rail at the push-off, round the ornament when it is hit. Ballistic, slowed by the air."""
    def __init__(s, seed=5):
        g = np.random.default_rng(seed); s.ev = []; pr = TR['prints']; Z = np.array([0, 0, 1.]); un = lambda v: v / (np.linalg.norm(v) + 1e-9)
        def add(t, p, n, r, out, up, push, a=(.0003, .0009), big=.04, haze=0, slip=1.):
            n = int(n * POWDER); th = g.uniform(0, 6.283, n); u = np.stack([np.cos(th), np.sin(th), 0 * th], 1); c = g.random(n) < big; T = np.where(c, .5, g.uniform(.05, .32, n)); vt = np.where(c, 2.2, g.uniform(.25, .9, n)); v = u * g.uniform(*out, (n, 1)) + Z * (g.uniform(*up, (n, 1)) * g.random((n, 1)) ** .5) + push * g.uniform(1 - slip, 1.1, (n, 1)); tau = at(t)[3]
            s.ev.append(dict(t=tau, p=p + u * r * g.random((n, 1)) ** .5 + Z * g.uniform(0, .02, (n, 1)), v=v, T=T[:, None], vt=WIND * .5 - Z * vt[:, None], a=np.where(c, g.uniform(.0012, .0026, n), g.uniform(*a, n)), haze=haze, hz=np.r_[p, push], r=r))
        t = CUE['land']; c = pr[(np.abs(pr[:, 0] - t) < .2) & (pr[:, 3] > .1)][0]; v = at(t - .06)[2] * (1, 1, 0); add(t, np.array([c[1], c[2], world.snow_z(c[1], c[2]) - .02]), 8000, .13, (.3, 2.6), (.6, 3.4), un(v) * 1.5, haze=150)
        t = CUE['leap']; e, _, v, _ = at(t + .1); add(t, np.array([at(t)[0][0], world.RAIL_Y - .02, world.RAIL + .03]), 1500, .09, (.05, .7), (-.2, .5), v * (.55, .55, .3), slip=.9, haze=25)
        t = CUE['rail_on']; e = at(t)[0]; add(t, np.array([e[0] - .05, world.RAIL_Y, world.RAIL + .04]), 260, .06, (.1, .6), (.1, .8), un(at(t)[2]) * .4)
        for t, k in TR['steps']:
            if k not in (3, 4) or t < CUE['land'] + .1: continue
            q = pr[(pr[:, 5] == 0) & (np.abs(pr[:, 0] - t) < .004)]
            if not len(q): continue
            q = q[0]; f = at(t)[2] * (1, 1, 0); sp = np.linalg.norm(f); hard = ss(.5, 3.2, sp); deep = 1. if k == 3 else .45; add(t, np.array([q[1], q[2], world.snow_z(q[1], q[2])]), (60 + 420 * hard) * deep, .022, (.1, .35 + .9 * hard), (.2, .6 + 1.5 * hard), f * .55, haze=int(14 * hard * deep))
        o = np.append(CUE.get('ornament_stop', world.ORN), 0)[:2] - world.ORN; p = np.array([*world.ORN, world.snow_z(*world.ORN) + .01])
        for t, n, u in ((CUE['pat1'], 40, .5), (CUE['pat2'], 50, .5), (CUE['bat'], 420, 1.3)): add(t, p, n, .035, (.05, .4 * u), (.1, .9 * u), np.append(un(o), 0) * .7 * u, haze=8 if n > 99 else 0)
    def sets(s, tau):
        for b in s.ev:
            if 0 < tau - b['t'] < 2.3 and len(b['a']):
                f = lambda t, b=b: (lambda q: b['p'] + b['vt'] * q + (b['v'] - b['vt']) * b['T'] * (1 - np.exp(-q / b['T'])))(max(t - b['t'], 0)); P = f(tau); l = (P[:, 2] > np.where(P[:, 1] < world.RAIL_Y - .07, world.snow_z(P[:, 0], P[:, 1]), world.RAIL)) * (1 - ss(1.3, 2.3, tau - b['t'])); yield f, b['a'], l
SNOWING = Snow(), Thrown()
def air(c, m, i):
    """Falling and thrown snow laid over the picture."""
    e, R, tau, _ = moment(i, 0.); far = TR['foc'][i, 1]; A = PUPIL / TR['fst'][i, 1]; sl = np.sqrt(TR['slit'][i, 1]); lay = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); U = np.linspace(-1, 1, 7)
    for f, a, l in [*SNOWING[0].sets(e, R, tau), *(SNOWING[1].sets(tau) if not IN[i] else ())]:
        P = f(tau); X, Y, d, cz = project(P, e, R); k = np.nonzero((l > 0) & (cz < 0) & (d > .012) & (np.abs(X - W / 2) < W * .5 + 60 * Q + 25 * Q / d) & (np.abs(Y - H / 2) < H * .5 + 60 * Q + 25 * Q / d))[0]          # near ones may still sweep in or show their blur
        if not len(k): continue
        u, v = X[k].astype(int), Y[k].astype(int); g = (u >= 2) & (v >= 2) & (u < W - 2) & (v < H - 2); P = P[k]; a = a[k]; dg, th = pane(e, P, d[k], i); g &= d[k] > 1; g[g] = dg[g] > 1.3 * np.max([m[v[g] + y, u[g] + x] for x, y in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))], 0); g = ~g & (th > 0); k, P, a, th = k[g], P[g], a[g], th[g] * l[k][g]
        if not len(k): continue
        col = lit(P, e, i) * 2. ** EV[i]; way = []
        for u in U: e1, R1, t1, _ = moment(i, u); p = f(t1)[k]; X, Y, d, cz = project(p, e1, R1); b = .5 * A * np.abs(1 / d - 1 / far) * PXR; r = a / d * PXR; b = np.minimum(b, 300 * Q); way.append((X, Y, pane(e1, p, d, i)[0], np.hypot(b / sl, r), np.hypot(b * sl, r), np.pi * np.minimum(r, 300 * Q) ** 2 * th * (d > .012) * (cz < 0)))
        X, Y, D, RX, RY, S = (np.array(q) for q in zip(*way)); r2 = S[3] / np.pi; q = RX[3] * RY[3]; lump = (np.minimum(r2 / (q + 1e-9), 1) * ss(1.2, 2.5, np.sqrt(q) / Q)); lump[lump < .3] = 0; grains(lay, cov, m, X, Y, D, RX, RY, S, lump * .8, a * 1e5 % 6.28, col)
    return c * np.exp(-cov)[..., None] + lay

# ------------------------------------------------------------------ breath and fine powder: clouds of soft blobs, at a quarter of the size
@nb.njit(fastmath=True)
def blobs(T, L, G, m, X, Y, D, R, S, A, col):
    h, w = m.shape
    for n in range(len(X)):
        r = R[n]; q = 2.6 * r
        for v in range(max(0, int(Y[n] - q)), min(h - 1, int(Y[n] + q)) + 1):
            for u in range(max(0, int(X[n] - q)), min(w - 1, int(X[n] + q)) + 1):
                a2 = ((u + .5 - X[n]) ** 2 + (v + .5 - Y[n]) ** 2) / (r * r)
                if a2 > 6.76: continue
                k = A[n] * (np.exp(-a2 / 2) - .034) * min(1., max(0., (m[v, u] - D[n]) / (1.5 * S[n]) + .5)); T[v, u] += k; G[v, u] += k * D[n]
                for c in range(3): L[v, u, c] += k * col[n, c]
_n = np.random.default_rng(3).normal(size=(64, 64, 64)); _f = np.fft.fftfreq(64) * 64; _r = np.sqrt(_f[:, None, None] ** 2 + _f[None, :, None] ** 2 + _f[None, None, :] ** 2); WISP = np.real(np.fft.ifftn(np.fft.fftn(_n) * (_r > 1.5) / np.maximum(_r, 1) ** 2.1 * (_r < 24))).astype(np.float32); WISP /= WISP.std()
@nb.njit(fastmath=True)
def wisps(cam, G, e, R, noi, rise, f, amp):
    """Vapour is torn into wisps: a density factor per ray, from a noise that hangs in the air where the ray meets the cloud (distance G)."""
    h, w = G.shape; o = np.empty((h, w), np.float32); n = noi.shape[0]
    for y in range(h):
        for x in range(w):
            p = [0., 0., 0.]
            for k in range(3): p[k] = ((e[k] + (R[k, 0] * cam[y, x, 0] + R[k, 1] * cam[y, x, 1] + R[k, 2] * cam[y, x, 2]) * G[y, x] - rise[k]) * f) % 1. * n
            i, j, l = int(p[0]) % n, int(p[1]) % n, int(p[2]) % n; a, b, c = p[0] - int(p[0]), p[1] - int(p[1]), p[2] - int(p[2]); s = 0.
            for u in range(8): q, r, t = u & 1, u >> 1 & 1, u >> 2; s += noi[(i + q) % n, (j + r) % n, (l + t) % n] * (a if q else 1 - a) * (b if r else 1 - b) * (c if t else 1 - c)
            o[y, x] = np.exp(amp * s - .5 * amp * amp)
    return o
def breath(i, tau, seed=77):
    """Blobs of every breath still in the air: centre, radius, density. They leave the nose, below and ahead of the eye, with the cat's own speed and are soon left behind."""
    t = i / FPS; out = []
    for n, (t0, k, dur) in enumerate(CUE['breaths']):
        if t <= t0 or TAU[i] - at(t0 + dur)[3] > 1.3: continue
        g = np.random.default_rng(seed + n); N = 240; k = k / (1 + np.linalg.norm(at(t0)[2]) / 1.6); u = np.sort(g.random(N)) * dur
        for s, z, f, w, y in zip(t0 + u, g.normal(size=(N, 3)), g.uniform(0, 6.28, (N, 3)), g.uniform(.6, 1.5, N), g.uniform(.55, 1., N)):
            if s >= t: break
            e, R, v, ts = at(s); q = tau - ts
            if e[1] > -.02 or not 0 < q < 1.3: continue
            TD = .20; p = e - R[:, 1] * .036 - R[:, 2] * .045; v0 = v + (-R[:, 2] * .85 - R[:, 1] * .12) * (.4 + .6 * k) * y + z * .16; p = p + v0 * TD * (1 - np.exp(-q / TD)) + (WIND * .5 + (0, 0, .10)) * q + z * .045 * q ** .7 + .030 * q ** .6 * np.sin(3.1 * q * w + f + p * 9); r = (.007 + .042 * q ** .75) * w; out.append((*p, r, BREATH * k * w * ss(0, .05, q) * (1 - q / 1.3) ** 1.6 * (.02 / (.012 + r)) ** 1.1 * 2))
    return out
def powder(tau):
    out = []
    for j, b in enumerate(SNOWING[1].ev):
        q = tau - b['t']
        if b['haze'] and 0 < q < 2.: g = np.random.default_rng(900 + j); N = b['haze']; k = b['r'] / .13; z = g.normal(size=(N, 3)); y = g.random((N, 1)); T = .22; v = b['hz'][3:] * y + z * (.9, .9, .3) * (.35 + .65 * k) + (0, 0, 1.) * g.uniform(.1, 1.7, (N, 1)) * (.3 + .7 * k); p = b['hz'][:3] + z * b['r'] * (.6, .6, .1) + v * T * (1 - np.exp(-q / T)) + (WIND * .5 - (0, 0, .16)) * q; r = (.03 * k ** .5 + .11 * q ** .6) * g.uniform(.6, 1.3, N); out += [(*a, c, HAZE * float(ss(0, .03, q)) * (1 - q / 2.) ** 1.5 * (.07 / (.04 + c)) ** 1.2) for a, c in zip(p, r)]
    return out
def mist(c, m, i):
    e, R, tau, _ = moment(i, 0.); o = np.array([] if IN[i] else breath(i, tau) + powder(tau)).reshape(-1, 5)
    if not len(o): return c
    P, S, A = o[:, :3], o[:, 3], o[:, 4]; X, Y, d, cz = project(P, e, R); A = A * ss(.02, .22, d) * (1 - ss(-.25, 0, cz)); k = A > 0
    if not k.any(): return c
    q = W4 / W; r = np.hypot(np.clip(S / d, 0, .6), .5 * PUPIL / TR['fst'][i, 1] * np.abs(1 / d - 1 / TR['foc'][i, 1])) * PXR * q; T = np.zeros((H4, W4), np.float32); L = np.zeros((H4, W4, 3), np.float32); G = np.zeros((H4, W4), np.float32); blobs(T, L, G, cv2.resize(m, (W4, H4), interpolation=cv2.INTER_NEAREST), X[k] * q, Y[k] * q, d[k], np.maximum(r[k], .7), S[k], A[k], lit(P[k], e, i) * 2. ** EV[i]); b = lambda a: cv2.blur(cv2.blur(a, (n, n)), (n, n)); n = int(50 * Q) | 1; z = float(G.sum() / T.sum()) if T.max() > 0 else 1.; G = wisps(CAM4, (z * (np.maximum(b(G), 1e-9 * z) / np.maximum(b(T), 1e-9) / z) ** .35).astype(np.float32), e, R, WISP, (WIND * .4 + (0, 0, .14)) * tau, 2.6, .85); T *= G; L *= G[..., None]; T, L = (cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC) for a in (T, L)); T = np.maximum(T, 0)[..., None]; o = np.exp(-T); return c * o + np.maximum(L, 0) * (1 - o) / np.maximum(T, 1e-6)

# ------------------------------------------------------------------ optics of the eye
def soft(a, s):
    """Gaussian of s 1080p pixels on a half-size picture; wide ones by way of a smaller copy."""
    s *= Q / 2; n = max(1, int(s / 4)); h, w = a.shape[:2]
    if n == 1: return cv2.GaussianBlur(a, (0, 0), max(s, .3), borderType=cv2.BORDER_REPLICATE)
    b = cv2.resize(a, (max(2, w // n), max(2, h // n)), interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(b, (0, 0), s * b.shape[1] / w, borderType=cv2.BORDER_CONSTANT), (w, h), interpolation=cv2.INTER_CUBIC)
def dazzle(m, i):
    """The headlights full in the eye: a 1 / angle^2 veil over the whole picture with the fine uneven rays an eye draws round a lamp; a narrow pupil draws it out sideways."""
    p, ax, on = lights.car_lamps(i / FPS); out = np.zeros((H2, W2, 3), np.float32)
    if on <= 0 or IN[i]: return out
    e, R = EYE[i, 1], ROT[i, 1]
    for n, q in enumerate(p):
        X, Y, d, cz = (float(v[0]) for v in project(q[None], e, R)); v = float(1 - ss(-.35, .10, cz)); E = lights.LAMP_I * on * float(lights.beam((e - q)[None], ax)[0]) / d ** 2 * v
        if 0 <= X < W and 0 <= Y < H: r = max(1, round(.10 / d * PXR)); y, x = int(Y), int(X); E *= float((m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] > d - .7).mean())      # hidden behind the snowman, a trunk, a paw
        if E < 1e-3: continue
        co = np.clip(CAM2 @ (((q - e) / d) @ R).astype(np.float32), -1, 1); th2 = 2 * (1 - co); y, x = np.mgrid[0:H2, 0:W2].astype(np.float32); a = np.arctan2(y + .5 - Y * H2 / H, x + .5 - X * W2 / W); g = np.random.default_rng(8 + n); ray = sum(np.cos(k * a + g.uniform(0, 6.28)) * g.uniform(.5, 1.) for k in (7, 11, 17, 26, 41, 63, 90)) / 1.55
        s = float(TR['slit'][i, 1] - 1) / 2; ray = np.exp(.26 * ray * np.clip(np.sqrt(th2) / .02, 0, 1)) + s * 2.2 * np.exp(-(np.sin(a) / .045) ** 2) * np.exp(-np.sqrt(th2) / .30); out += (VEIL * E * 2. ** EV[i] * ray / (th2 + .010 ** 2))[..., None] * np.array([1., .92, .80], np.float32)
    return out
def glare(c, m, i):
    s = cv2.resize(c, (W2, H2), interpolation=cv2.INTER_AREA); p = s.max(-1, keepdims=True); hot = s * ss(*KNEE, p) * np.minimum(1, 160 / np.maximum(p, 1e-6)); hot = hot.astype(np.float32); out = dazzle(m, i)
    if hot.max() > 0: out = out + sum(k * soft(hot, r) for k, r in zip(HALO, (3, 9, 34, 120)))
    b = np.minimum(s - hot, 12) * ss(.15, .6, p); b = (b.mean(-1, keepdims=True) * .6 + .4 * b).astype(np.float32); out = out + BLOOM * (soft(b, 7) + soft(b, 40)) * np.array([.78, .92, 1.10], np.float32); q = .02 * soft(np.minimum(s, 40), 2.5)
    return c * .98 + cv2.resize((out + q).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
def disc(c, r):
    if r < .6: return c
    n = int(np.ceil(r)) + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1]; k = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(np.float32); return cv2.filter2D(np.minimum(c, 120), -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); XN = (XX - W / 2) / (W / 2)
def lids(c, k, warm):
    """k: 0 open .. 1 shut. Both lids are far too close to be in focus; the upper one does most of the travelling."""
    if k <= 0: return c
    s = 105. * Q; o = (1 - k) ** .85; mid = H * (.50 + .17 * k); h = -s + o * (H * .80 + s); arch = 1 - .30 * XN ** 2 * o; up = mid - h * arch * 1.06; lo = mid + h * arch * .86
    M = ss(up - s, up + s, YY) * (1 - ss(lo - s, lo + s, YY)); M = (M ** 1.5)[..., None].astype(np.float32); return c * M + (1 - M) * np.array([.017, .0052, .0022], np.float32) * warm

# ------------------------------------------------------------------ tone and print
_L = np.load(B + '/agx.npz'); LUT = _L['mhc'].astype(np.float32); LO, HI = -14., 8.
@nb.njit(fastmath=True)
def agx(c, lut, lo, hi, gain):
    h, w, _ = c.shape; out = np.empty_like(c); n = lut.shape[0] - 1; f0 = np.float32(n / (hi - lo)); mn = np.float32(2. ** lo)
    for y in range(h):
        for x in range(w):
            p = [0., 0., 0.]; q = [0, 0, 0]
            for k in range(3): v = (np.log2(max(c[y, x, k] * gain, mn)) - lo) * f0; v = min(max(v, 0.), n - 1e-3); q[k] = int(v); p[k] = v - q[k]
            i, j, k = q; a, b, d = p
            for z in range(3):
                e = (lut[i, j, k, z] * (1 - a) + lut[i + 1, j, k, z] * a) * (1 - b) + (lut[i, j + 1, k, z] * (1 - a) + lut[i + 1, j + 1, k, z] * a) * b; g = (lut[i, j, k + 1, z] * (1 - a) + lut[i + 1, j, k + 1, z] * a) * (1 - b) + (lut[i, j + 1, k + 1, z] * (1 - a) + lut[i + 1, j + 1, k + 1, z] * a) * b; out[y, x, z] = e * (1 - d) + g * d
    return out
RR = np.sqrt(((XX - W / 2) ** 2 + (YY - H / 2) ** 2)) / np.hypot(W / 2, H / 2); VIG = (1 - .30 * ss(.35, 1.12, RR) ** 1.2)[..., None].astype(np.float32); GR = [cv2.GaussianBlur(np.random.default_rng(90 + k).normal(size=(H, W, 3)).astype(np.float32), (0, 0), .54 * Q) for k in range(6)]; GR = [.72 * g.mean(-1, keepdims=True) * 1.7 + .28 * g for g in GR]; GR = [g / g.std() for g in GR]
def fringe(c, a=.00055):
    out = c.copy()
    for k, s in ((0, 1 - a), (2, 1 + a)): out[..., k] = cv2.warpAffine(c[..., k], np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]]), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return np.maximum(out, 0)
def lamps(c):
    """Coloured lights rolled off with their hue kept: the tone curve alone would bleach a red bulb to pink. White ones go on to white."""
    a, b, k = SHOULDER; p = c.max(-1, keepdims=True); m = c.min(-1, keepdims=True); w = np.minimum(m, .2) + np.maximum(m - .2 - .06 * p, 0); p = p - w; return w + (c - w) * np.where(p > a, a + (b - a) * (1 - np.exp(-(p - a) / k)), p) / np.maximum(p, 1e-6)        # w: the white in it, left alone
def grade(x):
    """x: display values 0..1. Blue hour: the snow's blues deep, not electric; a breath of warmth in the lights, richer colour in what is lit."""
    l = (x @ np.array([.2627, .678, .0593], np.float32))[..., None]; b = np.clip((x[..., 2:] - np.maximum(x[..., :1], x[..., 1:2])) * 4, 0, 1); x = l + (x - l) * (1.10 - .16 * b); return x + (np.array([.008, .002, -.008], np.float32) * ss(.45, .95, l) + np.array([-.003, .000, .005], np.float32) * (1 - ss(.0, .40, l))).astype(np.float32)
WAKE = lambda t: 15 * (1 - ss(.95, 1.75, t)) + 13 * ss(28.95, 29.55, t)
def finish(d, i, parts=('tf', 'air', 'mist', 'glare')):
    k = float(LID[i]); t = i / FPS; lid = (1. if IN[i] else .45) * (1 - ss(29.55, 29.80, t))
    if k >= .999: c = lids(np.zeros((H, W, 3), np.float32), 1., lid); info = 0
    else:
        if 'tf' in parts: c, m, info = temporal(d, i)
        else: (c, m), info = load(d, i), 0
        if 'air' in parts: c = air(c, m, i)
        if 'mist' in parts: c = mist(c, m, i)
        c = disc(c.astype(np.float32), WAKE(t) * Q)
        if 'glare' in parts: c = glare(c, m, i)
        c = lids(c, k, lid)
    x = agx(np.ascontiguousarray(lamps(fringe((c * VIG).astype(np.float32))).astype(np.float32)), LUT, LO, HI, np.float32(2 ** EXPO)); x = grade(x); g = np.random.default_rng(i); n = GR[i % 6][::g.choice([1, -1]), ::g.choice([1, -1])]; n = np.roll(n, (int(g.integers(H)), int(g.integers(W))), (0, 1)); l = np.clip(x.max(-1, keepdims=True) * .5 + x.mean(-1, keepdims=True) * .5, 0, 1); x = x + n * (GRAIN[0] + GRAIN[1] * np.sqrt(l) * (1 - .85 * l)) * (1 if k < .999 else .4); x = x * float(1 - ss(29.72, 29.86, t)); return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8), info
def job(a):
    d, out, i = a; cv2.setNumThreads(1); p = f'{out}/p{i:04d}.png'
    if LID[i] < .999 and not os.path.exists(f'{d}/f{i:04d}.exr'): return i, None
    x, n = finish(d, i); cv2.imwrite(p, x[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]); return i, n
if __name__ == '__main__':
    from multiprocessing import get_context
    a = sys.argv[1:]; d, out = a[0], a[1]; lo, hi, st = (map(int, a[2:5]) if len(a) > 4 else (0, len(EV) - 1, 1)); pr = int(a[5]) if len(a) > 5 else 5; os.makedirs(out, exist_ok=True); ids = list(range(lo, hi + 1, st)); size = max(1, min(12, len(ids) // pr + 1)); miss = []
    with get_context('spawn').Pool(pr) as P:
        for n, (i, w) in enumerate(P.imap(job, [(d, out, i) for i in ids], chunksize=size)):
            if w is None: miss.append(i)
            if n % 50 == 49: print(f'{n + 1}/{len(ids)}', flush=True)
    print('done', len(ids) - len(miss), 'missing', miss[:40], len(miss)); sys.exit(1 if miss else 0)       # ffmpeg would end the film at the first gap
