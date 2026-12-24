"""Plants and frost for the set: leafless trees and spruces under snow, clipped shrubs, ferns of ice on the panes.  python3 geo_set.py GEO_DIR TEX_DIR
Also the pure-numpy shapes that others may import: shrub_surface(), bed_top()."""
import numpy as np, sys
import world as W
from lights import shrub_r
from meshlib import norm, grid_faces, tube, merge, save

def wob(P, f, seed, k=7):
    """Smooth noise, about -1..1: a few plane waves of frequency ~f (radians per metre) in random directions."""
    g = np.random.default_rng(seed); P = np.asarray(P, float); d = norm(g.normal(0, 1, (k, P.shape[-1]))) * f * g.uniform(.6, 1.7, (k, 1)); return np.sin(P @ d.T + g.uniform(0, 6.28, k)).sum(-1) / k ** .5 * .75

def bed_top(r):
    """Height of the cat bed's upper surface above the floor at distance r from its middle: a flat cushion, a steep soft wall, the rounded rim."""
    r = np.asarray(r, float); b = W.BED; pad, rim, R = b['pad'], b['rim'], b['r']; e = R - .0225; up = pad + (rim - pad) * W.ss(R - .066, e, r); return np.where(r < e, up + .004 * W.ss(.05, .17, r) * (r < e), rim * np.sqrt(np.clip(1 - ((r - e) / (R - e)) ** 2, 0, 1)))
def shrub_surface(i, n, seed=0):
    """n points on the outer surface of shrub i (world.SHRUBS) and the outward normals there."""
    x, y, r, h = W.SHRUBS[i]; g = np.random.default_rng(seed); a = np.arccos(1 - .93 * g.random(n)); th = g.uniform(0, 2 * np.pi, n); return dome(i, a, th), norm(np.stack([np.sin(a) * np.cos(th) / r, np.sin(a) * np.sin(th) / r, np.cos(a) / h], 1))
def dome(i, a, th, k=1.): x, y, r, h = W.SHRUBS[i]; q = shrub_r(a, th, x) * k; return np.stack([x + q * r * np.sin(a) * np.cos(th), y + q * r * np.sin(a) * np.sin(th), q * h * np.cos(a)], -1)

# ------------------------------------------------------------------ leafless trees
def grow(p, d, L, n, wander, trop, g):
    P = [np.array(p, float)]; d = norm(np.array(d, float))
    for _ in range(n): d = norm(d + g.normal(0, wander, 3) + [0, 0, trop * L / n]); P.append(P[-1] + d * L / n)
    return np.array(P)
def side(d, ang, az): a = norm(np.cross(d, [.31, .2, .93])); b = np.cross(d, a); return norm(d * np.cos(ang) + (a * np.cos(az) + b * np.sin(az)) * np.sin(ang))
def settled(P, r, g):
    """Snow lying along a limb: a second tube that shows as a crest on the upper side, thickest where the limb lies flat."""
    T = norm(np.gradient(P, axis=0)); h = np.clip((np.hypot(T[:, 0], T[:, 1]) - .35) / .5, 0, 1); q = np.clip(.8 + .5 * wob(P, 5., int(g.integers(1e6))), .1, 1.2) * h; return tube(P + np.stack([0 * r, 0 * r, .45 * r + .0045 * q], 1), .45 * r + q * np.minimum(.45 * r + .0045, .03), 5)
def bare(seed, H=9., r0=.17, fork=2.1, spread=1.):
    """Broadleaf in winter: five orders of branches down to the twigs."""
    g = np.random.default_rng(seed); wood, snow = [], []; plan = [(24, .40, (38, 66), 8, 9, .10, .30), (9, .42, (28, 55), 6, 7, .13, .22), (7, .46, (25, 55), 4, 5, .15, .15), (6, .55, (20, 50), 3, 4, .16, .1)]
    P = grow([0, 0, -.25], [0, 0, 1], H + .25, 22, .035, .05, g); r = r0 * (1 - np.linspace(0, 1, 23) ** 1.1 * .93) * (1 + .5 * np.exp(-np.clip(P[:, 2], 0, None) / .3)); wood.append(tube(P, r, 16, 1., 1.))
    def kids(P, r, L, lv):
        n, kl, an, ns, m, wa, tr = plan[lv]; s = np.linspace(fork / H if lv == 0 else .22, 1., n); s = s + (0 if lv else g.uniform(-.015, .015, n)); az = g.uniform(0, 6.28); x = np.linspace(0, 1, len(P))
        for q in np.clip(s, 0, 1):
            az += 2.4 + g.normal(0, .35); j = min(int(q * (len(P) - 1)), len(P) - 2); p = P[j] + (P[j + 1] - P[j]) * (q * (len(P) - 1) - j); d = norm(P[j + 1] - P[j]); l = L * kl * g.uniform(.75, 1.2) * ((1.12 - .72 * (q - fork / H)) * spread if lv == 0 else 1.15 - .6 * q); rr = min(np.interp(q, x, r) * .72, .0135 * l ** 1.25 * (1.6 if lv < 2 else 1.3) + .0012)
            d2 = side(d, np.radians(g.uniform(*an)) * (1 - .35 * q), az); Q = grow(p, d2, l, m, wa, tr, g); R = rr * (1 - np.linspace(0, 1, m + 1) * (.72 if lv < 3 else .55)); wood.append(tube(Q, R, ns, 1., 1.))
            if lv < 3: snow.append(settled(Q, R, g)); kids(Q, R, l, lv + 1)
    kids(P, r, H, 0); return merge(wood), merge(snow)

# ------------------------------------------------------------------ spruces
def bough(seed, tw=13, nn=17):
    """One bough, 1 m along +x: drooping stem, flat sprays of twigs set with needles, a broken load of snow. -> wood, needles, snow"""
    g = np.random.default_rng(seed); stem = lambda x: np.stack([x, .035 * np.sin(4 * x + seed), -.20 * x ** 1.7 + .05 * x ** 5], -1); X = np.linspace(0, 1, 9); wood = [tube(stem(X), .013 * (1 - X) + .002, 5)]; half = lambda x: .40 * np.clip(1 - x, 0, 1) ** .75 * np.clip(x / .16, 0, 1) ** .5 + .035
    A, B, side_ = [np.linspace(.03, 1, 40)], [], []; base, dr, N = [], [], []
    def dress(P, n, k):
        T = norm(np.gradient(P, axis=0)); u = np.sort(g.random(n)); i = u * (len(P) - 1); p = np.stack([np.interp(i, np.arange(len(P)), P[:, c]) for c in range(3)], 1); t = T[np.round(i).astype(int)]; o = g.normal(0, 1, (n, 3)) * [1, 1, .75]; o = norm(o - t * (o * t).sum(1)[:, None]); base.append(p); dr.append(norm(o + .75 * t) * g.uniform(.028, .044, n)[:, None] * k)
    dress(stem(np.linspace(.05, 1, 12)), 60, 1.)
    for q in np.linspace(.08, .96, tw):
        for s in (-1, 1):
            q1 = q + g.uniform(-.02, .02); L = half(q1) * g.uniform(.85, 1.15) * 1.15; a = np.radians(g.uniform(42, 60)); t = np.linspace(0, 1, 5)[:, None]; P = stem(np.array(q1)) + L * t * [np.cos(a), s * np.sin(a), -.10] + t ** 2 * [0, 0, -.24 * L]; wood.append(tube(P, .0045 * (1 - t[:, 0]) + .0012, 3)); dress(P, int(nn * (.5 + 1.6 * L)), 1.)
    b, d = np.concatenate(base), np.concatenate(dr); w = norm(np.cross(d, g.normal(0, 1, d.shape))) * .0036; n = len(b); V = np.stack([b, b + d * .45 + w, b + d, b + d * .45 - w], 1).reshape(-1, 3); nd = dict(v=V, f=np.arange(4 * n).reshape(-1, 4), uv=np.tile([[.5, 0], [0, .45], [.5, 1], [1, .45]], (n, 1)), c=np.repeat(g.random(n), 4))
    U, S = np.meshgrid(np.linspace(0, 1, 22), np.linspace(-1, 1, 11), indexing='ij'); x = .10 + .92 * U; e = np.clip(1 - (2 * U - 1) ** 4, 0, 1) ** .5; y = S * half(x) * .80 * e * (1 + .30 * wob(np.stack([9 * x + 3 * np.sign(S), S], -1), 1.5, seed + 5)); c = stem(x); top = np.clip(1 - S ** 2, 0, 1) ** .5 * e; h = .062 * top * np.clip(.75 + .55 * wob(np.stack([x, y], -1), 13., seed + 6), .12, 1.4); z0 = c[..., 2] - .30 * np.abs(y) + .004
    lo = np.stack([x, y, z0 - .010 * top], -1); hi = np.stack([x, y, z0 + h], -1); f = grid_faces(22, 11); sn = dict(v=np.concatenate([hi.reshape(-1, 3), lo.reshape(-1, 3)]), f=np.concatenate([f, f[:, ::-1] + 242]), uv=np.zeros((484, 2)), c=np.zeros(484)); return merge(wood), nd, sn
def spruce(seed, H=5., R=1.45, n=235):
    """Snow-laden spruce, H tall: boughs in a spiral, hanging low at the foot and rising towards the leader."""
    g = np.random.default_rng(seed); B = [bough(10 * seed + i) for i in range(4)]; out = [[tube([[0, 0, -.1], [0, 0, H * .5], [.01, 0, H]], [.075, .045, .006], 8)], [], []]; u = (np.arange(n) + .5) / n; z = .22 + (H - .32) * (1 - (1 - u) ** .62); az = np.arange(n) * 2.39996 + g.normal(0, .2, n)
    for zi, a in zip(z, az):
        q = zi / H; L = (R * (1 - q) ** .85 + .10) * g.uniform(.82, 1.1); e = np.radians(-20 + 58 * q ** 1.5 + g.normal(0, 5)); ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e); M = np.array([[ca * ce, -sa, -ca * se], [sa * ce, ca, -sa * se], [se, 0, ce]]) @ np.diag([L, L * g.uniform(.85, 1.1), L if L > .6 else .6 * L + .24]); b = B[g.integers(4)]
        for k in range(3): out[k].append(dict(b[k], v=b[k]['v'] @ M.T + [0, 0, zi]))
    return [merge(o) for o in out]

# ------------------------------------------------------------------ shrubs
def hang(th, seed): r = np.stack([np.cos(th), np.sin(th)], -1); return 1.02 + .20 * wob(r, 3.5, seed + 1) + .10 * wob(r, 13., seed + 2) + .05 * wob(r, 33., seed + 4)     # how far down the snow reaches at azimuth th
def shrub(i, seed):
    """Clipped evergreen: a shell of leafy sprigs over a dark core, a blanket of snow on its head with a ragged hem."""
    g = np.random.default_rng(seed); x, y, r, h = W.SHRUBS[i]; n = int(4200 * r * (r + h)); a = np.arccos(1 - g.random(n)); th = g.uniform(0, 6.283, n); k = (a > hang(th, seed) * .93) | (g.random(n) < .07); a, th = a[k], th[k]; n = len(a); P = dome(i, a, th, .90); N = norm(np.stack([np.sin(a) * np.cos(th) / r, np.sin(a) * np.sin(th) / r, np.cos(a) / h], 1) + g.normal(0, .35, (n, 3)) + [0, 0, .25]); m = 11
    t = np.repeat(np.linspace(0, 1, m)[None], n, 0); L = (.07 + .05 * g.random((n, 1))) * (r / .5) ** .3; b = (P[:, None] + N[:, None] * (t * L)[..., None]).reshape(-1, 3); T = np.repeat(N, m, 0); o = g.normal(0, 1, (n * m, 3)); o = norm(o - T * (o * T).sum(1)[:, None]); d = norm(o + .8 * T) * g.uniform(.015, .026, (n * m, 1)); w = norm(np.cross(d, T + .3 * o)) * .0052; k = len(b)
    lf = dict(v=np.stack([b, b + d * .5 + w, b + d, b + d * .5 - w], 1).reshape(-1, 3), f=np.arange(4 * k).reshape(-1, 4), uv=np.tile([[.5, 0], [0, .5], [.5, 1], [1, .5]], (k, 1)), c=np.repeat(g.random(k), 4))
    A, B = np.meshgrid(np.linspace(0, np.pi / 2, 10), np.linspace(0, 2 * np.pi, 24), indexing='ij'); co = dict(v=dome(i, A, B, .84).reshape(-1, 3), f=grid_faces(10, 24), uv=np.zeros((240, 2)), c=np.zeros(240)); nv = 121; U, B = np.meshgrid(np.linspace(0, 1, 40) ** .8, np.linspace(0, 2 * np.pi, nv), indexing='ij'); A = U * hang(B, seed); q = dome(i, A, B, 1.); th = np.clip(1 - U ** 7, 0, 1) ** .5; k = .885 + (.115 + .012 * wob(q, 16., seed + 3)) * th; k[0] = k[0].mean(); s = dome(i, A, B, k); s[:, -1] = s[:, 0]; sn = dict(v=s.reshape(-1, 3), f=grid_faces(40, nv), uv=np.zeros((40 * nv, 2)), c=np.zeros(40 * nv)); return merge([lf, co]), sn

# ------------------------------------------------------------------ frost
def ferns(w, h, px, reach, seed):
    """Dendrites of ice from the edges of a pane w x h metres, px metres per pixel. reach: how far they grow from the sides, the foot, the head."""
    import cv2
    g = np.random.default_rng(seed); W_, H_ = int(w / px), int(h / px); im = np.zeros((H_, W_), np.float32); S = 16
    def line(p, q, t, v): cv2.line(im, tuple(int(c / px * S) for c in p), tuple(int(c / px * S) for c in q), float(v), max(1, int(round(t / px))), cv2.LINE_AA, 4)
    def fern(p, a, L, lv):
        n = max(int(L / (2.6 * px)), 3); bend = g.normal(0, .5) / n; q = np.array(p, float); s = L / n
        for i in range(n):
            a += bend + g.normal(0, .03); e = q + s * np.array([np.cos(a), np.sin(a)]); u = i / n; line(q, e, px * (1.6 if lv == 0 else .75) * (1 - .6 * u), (.95 - .35 * u) * (1 - .22 * lv)); q = e
            if lv < 2 and i > 0:
                for sg in (-1, 1):
                    if g.random() < .85: fern(q, a + sg * np.radians(g.uniform(48, 62)), L * (.34 if lv == 0 else .26) * (1 - .8 * u) * g.uniform(.5, 1.15), lv + 1)
    for (x0, y0, x1, y1, a, r) in ((0, 0, 0, h, 0., reach[0]), (w, 0, w, h, np.pi, reach[0]), (0, 0, w, 0, np.pi / 2, reach[1]), (0, h, w, h, -np.pi / 2, reach[2])):
        l = np.hypot(x1 - x0, y1 - y0)
        for u in np.sort(g.random(int(l / (17 * px)))): fern((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u), a + g.normal(0, .35), r * g.uniform(.25, 1.) ** 1.5 * (1.5 if g.random() < .12 else 1.), 0)
    Y, X = np.mgrid[0:H_, 0:W_].astype(np.float32) * px; film = np.maximum.reduce([np.exp(-np.minimum(X, w - X) / (.22 * reach[0])), np.exp(-Y / (.22 * reach[1])), np.exp(-(h - Y) / (.22 * reach[2]))]); grain = cv2.GaussianBlur(g.random(im.shape).astype(np.float32), (0, 0), 1.2); grain = (grain - .5) * 2.4 + .7
    return np.clip(np.maximum(cv2.GaussianBlur(im, (0, 0), .7), film * grain) , 0, 1)

if __name__ == '__main__':
    import cv2
    geo, tex = sys.argv[1:3]
    for i, kw in enumerate((dict(seed=5), dict(seed=9, H=10.5, r0=.20, fork=2.6, spread=.85))): w, s = bare(**kw); save(f'{geo}/bare{i}.npz', wood=w, snow=s)
    for i in range(2): w, n, s = spruce(3 + i); save(f'{geo}/spruce{i}.npz', wood=w, needle=n, snow=s)
    q = {}
    for i in range(len(W.SHRUBS)): q[f'leaf{i}'], q[f'snow{i}'] = shrub(i, 70 + i)
    save(f'{geo}/shrubs.npz', **q); sw, sh = W.SIDELIGHTS[0][1] - W.SIDELIGHTS[0][0], W.SIDE_Z[1] - W.SIDE_Z[0]
    for n, a in (('tall', (sw, sh, .00036, (.045, .040, .10), 1)), ('square', (.8, 1.2, .0008, (.13, .20, .06), 2))): cv2.imwrite(f'{tex}/frost_{n}.png', (ferns(*a)[::-1] * 255).astype(np.uint8))
