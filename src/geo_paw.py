"""Cat forelimb: signed-distance anatomy -> marching cubes -> skin weights -> clumped fur roots, tabby bars. Rest pose: wrist at 0, metacarpus +x, dorsal +z, toes raised 30 deg (half way between standing and curled), elbow bent 125 deg, metres.
The toes and pads are laid out as they stand on the ground (ahead, inner side, up; wrist at 0, ground at -GR) and folded back into the rest pose."""
import numpy as np, sys
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from pawpose import unit, rotm, UPPER, FORE, METACARPAL, PAD, STAND
OUT = sys.argv[1]; mm = 1e-3; Z = np.array([0, 0, 1.]); Y = np.array([0, 1., 0])
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def wob(P, L, seed, n=14):
    """Smooth noise of unit spread with features of about L."""
    g = np.random.default_rng(seed); k = g.normal(size=(n, 3)); k *= (2 * np.pi / L * g.uniform(.5, 1.3, n) / np.linalg.norm(k, axis=1))[:, None]; return np.sin(P @ k.T + g.uniform(0, 6.28, n)).sum(1) / np.sqrt(n / 2)
# ---- skeleton (mm): head, tail, r0, r1; digits 1..4 are index..little on the LEFT limb (+y = dewclaw side); 17 = upper arm, elbow -> shoulder; 18 = metacarpal pad; 19 = dewclaw; 20..24 = claws
LIFT = np.radians(30); GR = (METACARPAL * np.sin(STAND) + PAD) / mm; RS = rotm(Y, STAND); FOLD = rotm(Y, STAND - LIFT)                           # RS: wrist frame -> standing; FOLD: standing toes -> rest toes
KS = np.array([[15.0, 9.9, 8.3], [18.8, 3.7, 7.7], [18.9, -3.7, 7.7], [14.9, -9.9, 8.3]]) - [0, 0, GR]; KN = KS @ RS; KM = KN.mean(0); AZ = np.radians([4.5, 1.8, -1.8, -4.5]); LEN = np.array([[11.6, 8.2, 6.4], [13.0, 9.0, 7.0], [13.0, 9.0, 7.0], [11.4, 8.0, 6.3]]); PIT = np.radians([24, -27, -13])
rest = lambda P, k: k + (np.asarray(P, float) @ RS - k) @ FOLD.T; stand = lambda P, k: (k + (P - k) @ FOLD) @ RS.T
EL = np.array([-np.cos(np.radians(10)), 0, np.sin(np.radians(10))]) * FORE / mm; UD = np.array([np.cos(np.radians(115)), 0, np.sin(np.radians(115))]); UN = np.array([UD[2], 0, -UD[0]]); SHO = EL + UD * UPPER / mm; AX = unit(-EL)
BONES = [(EL, np.zeros(3), 15.8, 10.6)]; PAR = [-1]
for i in range(4): BONES.append((np.array([1.0, KN[i, 1] * .42, .2]), KN[i], 6.6, 5.9)); PAR.append(0)
RT = np.array([[5.1, 5.6, 5.3, 4.6], [5.3, 5.9, 5.5, 4.8], [5.3, 5.9, 5.5, 4.8], [5.1, 5.5, 5.2, 4.5]])
for i in range(4):
    p = KS[i]; par = 1 + i
    for j in range(3): q = p + LEN[i, j] * np.array([np.cos(AZ[i]) * np.cos(PIT[j]), np.sin(AZ[i]) * np.cos(PIT[j]), np.sin(PIT[j])]); BONES.append((rest(p, KN[i]), rest(q, KN[i]), RT[i, j], RT[i, j + 1])); PAR.append(par); par = len(BONES) - 1; p = q
DH, DT = np.array([13.5, 8.2, -2.4]), np.array([24.0, 13.2, -3.8]); BONES += [(EL, SHO, 17.0, 24.0), (KM, rest(KS.mean(0) + [8, 0, 0], KM), 4., 4.), (DH, DT, 3.7, 3.0)]; PAR += [0, 1, 1]
H, T = (np.array([b[k] for b in BONES], float) for k in (0, 1)); R0, R1 = (np.array([b[k] for b in BONES], float) for k in (2, 3)); NB = len(BONES)
def seg(P, a, b): ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(P - a - t[..., None] * ab, axis=-1), t
def cap(G, b): d, t = seg(G, H[b], T[b]); return d - (R0[b] + (R1[b] - R0[b]) * t)
def ell(P, c, r): q = (P - c) / r; k = np.linalg.norm(q, axis=-1); return k * (k - 1) / (np.linalg.norm(q / r, axis=-1) + 1e-6)
def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def cubes(S, ax, h): V, F, _, _ = marching_cubes(S, 0, spacing=(h, h, h)); return V + [a[0] for a in ax], F[:, ::-1]
# ---- pads: (centre, half axes) standing, and the frame each one folds back with
TP = [(KS[i] + [np.cos(AZ[i]) * (LEN[i, 0] + LEN[i, 1] + .16 * LEN[i, 2]), np.sin(AZ[i]) * (LEN[i, 0] + LEN[i, 1] + 2), 0], np.array([5.4, 3.7, 3.7]) * (1 if i in (1, 2) else .92)) for i in range(4)]; TP = [(np.array([c[0], c[1], r[2] - GR]), r) for c, r in TP]
MP = [(np.array([x, y, r[2] - GR]), np.array(r)) for x, y, r in ((19.2, 0, (5.8, 7.0, 4.7)), (13.8, 7.5, (4.9, 4.9, 4.4)), (12.8, 0, (5.0, 5.2, 4.6)), (13.8, -7.5, (4.9, 4.9, 4.4)))]
def pads(G):
    """Signed distances of the toe pads (4), the metacarpal pad, the carpal pad and the dewclaw's."""
    q = stand(G, KM); m = ell(q, *MP[0])
    for c, r in MP[1:]: m = smin(m, ell(q, c, r), 1.3)
    return [ell(stand(G, KN[i]), *TP[i]) for i in range(4)] + [m, ell(G, np.array([-5.5, -3.6, -9.6]), np.array([4.4, 3.4, 3.2])), ell(G, np.array([22.6, 12.0, -6.6]), np.array([3.6, 2.7, 2.3]))]
def armsdf(G):
    d, t = seg(G, H[0], T[0]); e = d - (R0[0] + (R1[0] - R0[0]) * t ** .8 + .9 * np.sin(np.pi * np.clip(t * 1.6, 0, 1)) ** 2); d, t = seg(G, H[17], T[17]); e = smin(e, d - (R0[17] + (R1[17] - R0[17]) * t), 10.); return smin(e, np.linalg.norm(G - (EL + [-5.5, 0, -6.5]), axis=-1) - 10.5, 7.)
def sdf(G):
    pm = cap(G, 1)
    for b in (2, 3, 4): pm = smin(pm, cap(G, b), 3.2)
    P = pads(G); S = smin(armsdf(G), pm, 9.); S = smin(S, cap(G, 19), 2.); S = smin(S, P[5], 1.6); S = smin(S, P[6], .8); f = None
    for i in range(4): b = 5 + 3 * i; e = smin(smin(cap(G, b), cap(G, b + 1), 1.2), cap(G, b + 2), 1.2); e = smin(e, P[i], .9); f = e if f is None else smin(f, e, 1.8)
    return smin(smin(S, f, 4.5), P[4], 1.1)
h = .55; ax = [np.arange(-46, 74, h), np.arange(-23, 23, h), np.arange(-24, 33, h)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).astype(np.float32); V1, F1 = cubes(sdf(G), ax, h)
h2 = 1.6; a2 = [np.arange(-182, -42.5, h2), np.arange(-30, 30.1, h2), np.arange(-20, 142, h2)]; V2, F2 = cubes(armsdf(np.stack(np.meshgrid(*a2, indexing='ij'), -1)), a2, h2)
def clip(V, F, k): F = F[k[F].all(1)]; u = np.unique(F); r = np.zeros(len(V), int); r[u] = np.arange(len(u)); return V[u], r[F]
V1, F1 = clip(V1, F1, V1[:, 0] > -45.); V2, F2 = clip(V2, F2, V2[:, 0] < -43.4); V = np.concatenate([V1, V2]); F = np.concatenate([F1, F2 + len(V1)]); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); cen = V[F].mean(1)
for q, f in ((slice(0, len(F1)), sdf), (slice(len(F1), None), armsdf)):                                                                   # outward = up the distance field
    if (f(cen[q] + .2 * unit(n[q])) - f(cen[q] - .2 * unit(n[q]))).mean() < 0: F[q] = F[q][:, ::-1].copy()
# ---- weights: soft partition over the hand's bones, relaxed over the mesh; pads ride whole; wrist and elbow bend over a few centimetres
PD = np.stack(pads(V), 1); pad = (1 - ss(.35, 1.25, PD)).max(1) * (V[:, 0] > -20); q = np.sort(PD[:, :4], 1); pad *= np.where(PD.min(1) == q[:, 0], ss(.6, 2.6, q[:, 1] - q[:, 0]), 1); D = np.stack([cap(V, b) for b in range(NB)], 1); D[:, 7:17:3] = np.minimum(D[:, 7:17:3], PD[:, :4]); D[:, 18] = PD[:, 4]; D[:, 19] = np.minimum(D[:, 19], PD[:, 6]); D[:, [0, 17]] = 99
W = np.exp(-(D - D.min(1, keepdims=True)) / .8); W /= W.sum(1, keepdims=True); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); M = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(V),) * 2).tocsr(); M.data[:] = 1; M = M.multiply(1 / np.maximum(np.asarray(M.sum(1)), 1)).tocsr()
for _ in range(14): W = .4 * W + .6 * (M @ W)
hold = (1 - ss(.2, 2.6, PD[:, 4]))[:, None]; W *= 1 - hold; W[:, 18] += hold[:, 0]; W[W < .015] = 0; W /= W.sum(1, keepdims=True)
ww = ss(-13., 11., V @ AX); W *= ww[:, None]; W[:, 0] = 1 - ww; wu = ss(-15., 15., (V - EL) @ unit(UD - AX)) * (V[:, 0] < -55); W *= 1 - wu[:, None]; W[:, 17] = wu; print('skin', len(V), len(F), 'weights ok', np.allclose(W.sum(1), 1), 'pad vertices', int((pad > .5).sum()))
# ---- claws: laterally compressed hooks, modelled unsheathed; `claw` slides them back and up into the toe
CV, CF, CB, CC = [], [], [], []; o = 0; CH, CT = [], []
for i in range(5):
    b = 7 + 3 * i if i < 4 else 19; d = unit(T[b] - H[b]); nn = unit(np.array([-np.sin(LIFT), 0, np.cos(LIFT)]) if i < 4 else np.array([-.1, .15, 1.])); side = unit(np.cross(nn, d)); up = np.cross(d, side); L = (9.4, 10.2, 10.2, 9.2, 8.2)[i]; m, k = 30, 16; s = np.linspace(0, 1, m); ang = np.radians(10 - 92 * s ** 1.1); st = L / (m - 1)
    tg = np.cos(ang)[:, None] * d + np.sin(ang)[:, None] * up; nu = -np.sin(ang)[:, None] * d + np.cos(ang)[:, None] * up; c = T[b] + d * R1[b] * .45 + up * .9 + np.concatenate([np.zeros((1, 3)), np.cumsum(tg[:-1] * st, 0)])
    rad = (1 - s) ** .8 + .015; th = np.linspace(0, 2 * np.pi, k, endpoint=False); P = c[:, None] + (side * np.cos(th)[:, None])[None] * (.80 * rad)[:, None, None] + nu[:, None] * ((np.sin(th) * np.where(np.sin(th) < 0, 1.15, .9))[None, :, None] * (1.55 * rad)[:, None, None])
    q = np.arange(m * k).reshape(m, k); f = np.stack([q[:-1], np.roll(q, -1, 1)[:-1], np.roll(q, -1, 1)[1:], q[1:]], -1).reshape(-1, 4); CV.append(P.reshape(-1, 3)); CF.append(f + o); o += m * k; CB += [20 + i] * (m * k); CC.append(np.repeat(s, k)); CH.append(H[b]); CT.append(c[-1]); PAR.append(b)
CV = np.concatenate(CV); CF = np.concatenate(CF); CB = np.array(CB); CC = np.concatenate(CC); H = np.concatenate([H, CH]); T = np.concatenate([T, CT])
# ---- fur: combed towards the paw, tips drawn together in locks, a few long guard hairs; none on the pads
g = np.random.default_rng(5); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1) / 2; N = unit(N); cc = (a + b + c) / 3; wf = W[F, 17].mean(1)
lx = cc[:, 0] * (1 - wf) + (EL[0] - np.clip((cc - EL) @ UD, 0, None)) * wf                                                                    # arc length along the limb, wrist = 0
dens = np.interp(lx, [-200, -120, -100, -40, -8, 25, 70], [1.0, 1.9, 3.4, 4.9, 7.5, 11.5, 15]) * (1 - ss(.12, .5, pad[F].mean(1)))
nh = 140000; cs = np.cumsum(A * dens); ti = np.searchsorted(cs, g.random(nh) * cs[-1]); u = g.random((nh, 2)); fl = u.sum(1) > 1; u[fl] = 1 - u[fl]; ba = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1); root = (V[F[ti]] * ba[..., None]).sum(1); nr = N[ti]; w = wf[ti]; x = lx[ti]; guard = g.random(nh) < .05
ln = np.interp(x, [-206, -150, -108, -60, -15, 8, 35, 52, 70], [16, 15.5, 12.8, 11, 8.6, 6.8, 6.0, 5.6, 5.0]) * g.uniform(.68, 1.12, nh) * np.where(guard, 1.3, 1); lift = np.interp(x, [-200, -60, 0, 40, 70], [.30, .24, .20, .26, .34]) * np.where(guard, 1.25, 1) * g.uniform(.6, 1.4, nh)
own = np.stack([np.min([seg(root, H[5 + 3 * i + j], T[5 + 3 * i + j])[0] for j in range(3)], 0) for i in range(4)], 1).argmin(1); td = unit(np.stack([T[7 + 3 * i] - H[5 + 3 * i] for i in range(4)]))[own]; tw = ss(34, 46, x)[:, None]
fd = AX * (1 - ss(-14, 8, x))[:, None] + np.array([1., 0, 0]) * ss(-14, 8, x)[:, None]; ax0 = (fd * (1 - tw) + td * tw) * (1 - w[:, None]) - UD[None] * w[:, None]; di = ax0 - nr * (nr * ax0).sum(1, keepdims=True); di = unit(di + g.normal(0, .10, (nh, 3))); di = unit(di - nr * (di * nr).sum(1, keepdims=True))
nc = 8000; ci = g.choice(nh, nc, False); cl = cKDTree(root[ci]).query(root)[1]; cg = g.normal(0, 1, (nc, 3)); jit = cg[cl] * .15 + g.normal(0, .07, (nh, 3)); pull = root[ci][cl] - root; pull -= nr * (pull * nr).sum(1, keepdims=True); pull = np.where(guard[:, None], 0, pull) * (.55 * (1 - ss(20, 50, x)))[:, None]
s = np.array([0, .3, .65, 1.])[None, :, None]; off = (di[:, None] * s + nr[:, None] * (lift[:, None, None] * s * (1.7 - 1.0 * s)) + jit[:, None] * s ** 2 * .6) * ln[:, None, None] + pull[:, None] * s ** 1.3
def over(P): return np.min(np.stack(pads(P), -1), -1)
kp = np.ones(nh); near = np.nonzero((x > -24) & (over(root) < 7))[0]                                                                  # hair that would hang across a pad is cut short: it frames the pads, never buries them
for _ in range(6): bad = (over((root[near, None] + off[near, 1:] * kp[near, None, None]).reshape(-1, 3)).reshape(len(near), -1) < .55).any(1); kp[near[bad]] *= .68
ln = ln * kp; off = off * kp[:, None, None]
e1 = unit(b - a); e2 = np.cross(N, e1); Lf = np.stack([e1, e2, N], 1)[ti]; loc = np.einsum('nij,nkj->nki', Lf, off)                    # offsets in the triangle frame
hz = nr[:, 2] * (1 - w) + (nr @ UN) * w; hue = np.clip(.60 * g.random(nh) + .40 * g.random(nc)[cl], 0, 1); hue = np.where(guard, 1.5, hue)
# ---- tabby: rust rings round the arm, wavering, broken in places, open on the inside; thinner bars towards the wrist, a last faint one behind the toes
rp = root[ci][cl] * .45 + root * .55; ph = np.interp(x, [-206, -150, -108, -60, -20, 10, 44], [0, 2.3, 4.25, 6.75, 9.2, 10.9, 12.2]) + .17 * wob(rp, 34, 11) + .07 * wob(rp, 11, 12) + .05 * nr[:, 1]; bar = ss(-.22, .38, np.cos(2 * np.pi * ph) + .22 * wob(rp, 26, 13))
band = bar * np.clip(1.0 + .28 * wob(rp, 22, 14), .25, 1) * (.38 + .62 * ss(-.75, .05, hz)) * (1 - .9 * ss(16, 30, x)) + g.normal(0, .06, nh); band = np.clip(band, 0, 1); mit = ss(-1, 1, (x - 30 + 3.5 * wob(rp, 15, 15) + 7 * (1 - ss(-.5, .1, hz)) + g.normal(0, 2.2, nh)) / 9)                # mit: cream mitten over the toes
print('hairs', nh, 'len mm', np.round([ln.min(), ln.mean(), ln.max()], 2), 'reach x', V[:, 0].min().round(1), V[:, 0].max().round(1), 'per mm2', [int(((x > p) & (x <= q)).sum() / A[(lx > p) & (lx <= q)].sum() * 10) / 10 for p, q in ((-210, -106), (-106, 0), (0, 40), (40, 80))], 'barred %.2f' % (band > .5).mean())
np.savez(OUT + '/paw.npz', V=(V * mm).astype(np.float32), F=F.astype(np.int32), W=W.astype(np.float32), H=H * mm, T=T * mm, PAR=np.array(PAR), NT=np.array([-np.sin(LIFT), 0, np.cos(LIFT)]), CV=(CV * mm).astype(np.float32), CF=CF.astype(np.int32), CB=CB, CC=CC, pad=pad.astype(np.float32), ti=ti.astype(np.int32), ba=ba.astype(np.float32), loc=(loc * mm).astype(np.float32), hx=(x * mm).astype(np.float32), hz=hz.astype(np.float32), hue=hue.astype(np.float32), band=band.astype(np.float32), mit=mit.astype(np.float32))
