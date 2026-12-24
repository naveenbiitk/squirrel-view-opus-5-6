"""The cat's 30 seconds: eye path, gaze, focus, pupil, exposure, eyelids, forelimbs with their footfalls, prints in the snow, the glass ornament and the cat flap,
for 900 frames x 3 shutter times. One continuous take, baked at 480 Hz.   film.py BUILD_DIR   ->  BUILD_DIR/track.npz, BUILD_DIR/cues.json"""
import numpy as np, sys, json
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from pawpose import unit, flexes, elbow_ik, scapula, UPPER, FORE, METACARPAL, PAD, STAND
import world as W
FPS, NF, DT, END = 30, 900, 1 / 480, 30.0
T = np.arange(0, END + .1, DT); N = len(T); Z = np.array([0, 0, 1.]); D = np.radians; G = 9.81
U = (W.ORN - W.LAND) / np.linalg.norm(W.ORN - W.LAND); Vn = np.array([-U[1], U[0]]); LEN = float(np.linalg.norm(W.ORN - W.LAND)); BX, BY = W.BED['x'], W.BED['y']; ZC = W.FLOOR + W.BED['pad']
CUE = dict(wake=.25, head_up=1.25, sniff=1.60, rim=2.10, flap_out=3.18, crouch=3.72, jump_up=3.98, rail_on=4.40, walk=4.62, rail_end=7.85, look_down=7.98, wiggle=8.50, leap=9.56, land=12.16, trot=12.95, orn=16.85, sniff2=17.30, pat1=18.36, pat2=18.80,
           bat=19.42, roll_end=20.50, follow=20.20, pick=21.12, lights=W.CAR['on'], bolt=23.55, steps_up=26.00, deck=26.45, flap_in=26.98, bed=27.55, hoard=28.02, look_out=28.40, slow_blink=28.92, shut=29.72)
EYE_H, SINK, REACH = .235, .09, UPPER + FORE - .008                # eye above the paws' contact level when standing; how deep a paw goes in deep snow; longest shoulder-to-carpus distance
# ------------------------------------------------------------------ small maths
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mj(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def keys(K, smooth=0.):                                             # monotone cubic through (t, value) keys
    t = np.array([k[0] for k in K], float); v = np.array([k[1] for k in K], float); o = PchipInterpolator(t, v, axis=0)(np.clip(T, t[0], t[-1])); return gaussian_filter1d(o, smooth / DT, axis=0, mode='nearest') if smooth else o
def sacc(K, v0=0.):                                                 # quick changes: (start, new value, duration)
    o = np.zeros(N) + v0; prev = v0
    for t, v, d in K: o = o + mj((T - t) / d) * (v - prev); prev = v
    return o
def travel(t0, t1, up=.2, dn=.2, dip=()):                           # 0..1 with smooth start and stop (fractions of the leg); dip: (centre time, half width, depth) slows down on the way
    x = np.linspace(0, 1, 4001); v = (ss(0, up, x) if up else 1 + 0 * x) * (1 - (ss(1 - dn, 1, x) if dn else 0 * x))
    for c, w, a in dip: v = v * (1 - a * np.exp(-((t0 + x * (t1 - t0) - c) / w) ** 2))
    c = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)]); return np.interp(np.clip((T - t0) / (t1 - t0), 0, 1), x, c / c[-1])
def wob(f, seed, n=4): g = np.random.default_rng(seed); return sum(np.sin(2 * np.pi * f * g.uniform(.6, 1.5) * T + g.uniform(0, 6.28)) for _ in range(n)) / n ** .5
def perp(v, n): return unit(v - n * (v * n).sum(-1, keepdims=True))
def turn(f, u, yaw, pitch):                                         # direction from a frame: yaw to the left, pitch up
    l = np.cross(u, f); c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]; h = f * c + l * s; return h * np.cos(pitch)[:, None] + u * np.sin(pitch)[:, None]
def i_(t): return int(round(t / DT))
def col(v): return np.asarray(v)[:, None]
def xyz(p, z): return np.array([p[0], p[1], z])
class Way:                                                          # smooth plan curve through points, by arc length
    def __init__(s, P): P = np.array(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, t[-1], 3000); c = gaussian_filter1d(np.stack([np.interp(q, t, P[:, k]) for k in (0, 1)], 1), 60, axis=0, mode='nearest'); c[0], c[-1] = P[0], P[-1]; s.c = c; s.q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; s.L = s.q[-1]
    def __call__(s, u): return np.stack([np.interp(u, s.q, s.c[:, k]) for k in (0, 1)], -1)
# ------------------------------------------------------------------ what is under a paw
def under(x, y):
    """Height at which a paw comes to rest at (x, y), what it stands on (the kinds of track['steps']) and how deep it went into snow."""
    x, y = np.asarray(x, float), np.asarray(y, float); rb = np.hypot(x - BX, y - BY); inside = (y > 0) | ((y > -.02) & (np.abs(x - W.DOOR['x']) < .2)); deck = (~inside) & (y > W.PORCH[1]) & (x > W.PORCH[0]) & (x < W.PORCH[2])
    steps = (~inside) & (~deck) & (y > -1.5 - 3 * W.STEP_D) & (x > W.STEP_X[0]) & (x < W.STEP_X[1]); d = W.snow_depth(x, y); sink = np.clip(.55 * d, .012, SINK) * (1 - .8 * np.clip(W.sled_hump(x, y) / .05, 0, 1))             # the hump is a sled under a little snow: it does not give
    z = np.where(inside, np.where(rb < .19, ZC, np.where(rb < W.BED['r'], W.FLOOR + W.BED['rim'], W.FLOOR)), np.where(deck, W.FLOOR + .4 * W.deck_snow(x, y), np.where(steps, W.step_z(y) + .4 * W.step_snow(y), W.snow_z(x, y) - sink)))
    kind = np.where(inside, 0, np.where(deck, 1, np.where(steps, 5, np.where(d > .08, 3, 4)))); return z, kind, np.where(inside | deck | steps, 0., sink)
def on_rail(x, y): return W.RAIL + W.rail_cap(x, y - W.RAIL_Y) - .018, 2 + 0 * np.asarray(x), .018 + 0 * np.asarray(x)

# ================================================================== the eye
def eye_path():
    r = lambda t: i_(t); zr = lambda x: float(W.RAIL + W.rail_cap(x) - .018)
    # --- bed, hall, flap, deck, crouch
    E0 = (BX - .03, BY - .01, ZC + .078); TK = np.array([-1.50, -.62]); zd = W.FLOOR + .4 * float(W.deck_snow(*TK))
    a = keys([(0, E0), (1.25, E0), (1.60, (BX - .03, BY - .02, ZC + .115)), (2.10, (BX - .01, BY - .03, ZC + .165)), (2.45, (BX + .13, BY - .03, .835)), (2.70, (BX + .35, BY - .10, .835)), (3.00, (-1.07, .27, .800)), (3.09, (-1.005, .13, .787)), (3.18, (-1.0, .0, .785)), (3.34, (-1.03, -.17, .800)),
              (3.72, (*TK, zd + EYE_H)), (3.86, (TK[0] + .012, TK[1] + .012, zd + .165)), (3.98, (TK[0] - .03, TK[1] - .04, zd + .20))], .025)
    a[:, 2] += .0011 * np.sin(2 * np.pi * 7.5 * T) * ss(1.65, 1.75, T) * (1 - ss(2.0, 2.1, T)) + .0012 * np.sin(2 * np.pi * .55 * T) * (1 - ss(1.2, 1.6, T))          # sniffing; breathing asleep
    # --- up onto the rail
    t0, t1 = CUE['jump_up'], CUE['rail_on']; A = a[r(t0)].copy(); B = np.array([-2.20, W.RAIL_Y + .004, zr(-2.20) + .185]); tj = t1 - t0; v0 = (B - A) / tj + Z * .5 * G * tj; q = np.clip(T - t0, 0, tj); up = A + v0 * col(q) - Z * col(.5 * G * q * q)
    # --- along the rail, the stop at its end, the crouch
    xe = -5.33; x = -2.20 - .07 * ss(t1, t1 + .22, T) - (-2.27 - xe) * travel(CUE['walk'], CUE['rail_end'], .16, .18, ((5.98, .22, .5),)); ph = (-2.27 - x) / .60; en = np.clip(np.abs(np.gradient(x, DT)) / .9, 0, 1)
    h = .185 + .05 * ss(t1 + .05, t1 + .3, T) - .028 * np.exp(-((T - t1 - .06) / .06) ** 2); rl = np.stack([x, W.RAIL_Y + .004 + .006 * np.sin(2 * np.pi * ph) * en, W.RAIL + W.rail_cap(x) - .018 + h - .005 * np.cos(4 * np.pi * ph) * en], 1)
    ze = zr(xe); c = keys([(7.85, (xe, W.RAIL_Y + .004, ze + EYE_H)), (8.50, (xe, W.RAIL_Y - .035, ze + .225)), (9.05, (xe, W.RAIL_Y - .040, ze + .190)), (9.42, (xe, W.RAIL_Y - .036, ze + .165)), (9.56, (xe - .006, W.RAIL_Y - .080, ze + .200))], .02)
    c[:, 0] += .006 * np.sin(2 * np.pi * 3.4 * (T - 8.5)) * ss(8.5, 8.7, T) * (1 - ss(9.2, 9.4, T))                                                                     # the wiggle is in the haunches; the head only just shows it
    # --- the leap: a ballistic arc, shown at a seventh of its speed
    tl, tf = CUE['leap'], CUE['land']; dur = tf - tl; A2 = c[r(tl)].copy(); L0 = W.LAND - HL * SLIDE; G1 = xyz(L0, float(W.snow_z(*L0)) + .20); Tf = .655; xx = np.linspace(0, dur, 4001); sl = .145; wsp = sl + (1 - sl) * ((1 - ss(.03, .34, xx)) + ss(dur - .24, dur - .02, xx))
    I = np.concatenate([[0], np.cumsum((wsp[1:] + wsp[:-1]) / 2) * (xx[1] - xx[0])]); I *= Tf / I[-1]; p = np.interp(T - tl, xx, I); v0 = (G1 - A2) / Tf + Z * .5 * G * Tf; fl = A2 + v0 * col(p) - Z * col(.5 * G * p * p); slow = np.where((T > tl) & (T < tf), np.interp(T - tl, xx, wsp * Tf / np.trapezoid(wsp, xx)), 1.)
    # --- into the powder, then the trot across the lawn
    td = np.clip(T - tf, 0, None); s1 = LEN - .20; s = s1 * travel(CUE['trot'], CUE['orn'], .14, .16); lat = .035 * np.sin(1.9 * s + .5) * ss(.3, 1., s) * (1 - ss(s1 - 1., s1 - .2, s)); vh = float(np.linalg.norm(v0[:2])); xy = W.LAND - HL * col(SLIDE * np.exp(-td * vh / SLIDE)) + U * col(s) + Vn * col(lat)
    ze = float(W.snow_z(*W.LAND)) - SINK + EYE_H; om = 16.; Ad = G1[2] - ze; Bd = (v0[2] - G * Tf) + om * Ad; dip = (Ad + Bd * td) * np.exp(-om * td)                                                    # the legs and the powder take up the fall: a critically damped dip
    ph2 = s / .74; en2 = np.clip(np.abs(np.gradient(s, DT)) / 1.4, 0, 1) * (T > CUE['trot'] - .1); gz = gaussian_filter1d(W.snow_z(xy[:, 0], xy[:, 1]), .10 / DT); hop = .045 * np.exp(-((s - 3.9) / .24) ** 2) * en2
    lw = np.column_stack([xy, gz - SINK + EYE_H + dip - .012 * np.cos(4 * np.pi * ph2) * en2 + .012 * en2 + hop])
    # --- at the ornament: offsets (forward, left, up) from the stop; then after it to where it rolled
    Sx = W.LAND + U * s1; f1 = np.append(U, 0); l1 = np.append(Vn, 0); o = keys([(16.85, (0, 0, 0)), (17.10, (.010, 0, -.010)), (17.40, (.100, 0, -.055)), (17.70, (.115, .008, -.060)), (18.00, (.100, -.005, -.055)), (18.25, (.070, 0, -.030)), (19.30, (.070, 0, -.030)), (19.55, (.040, 0, -.010)), (20.20, (0, 0, .010))], .03)
    o[:, 0] += .0016 * np.sin(2 * np.pi * 7.2 * T) * ss(17.35, 17.45, T) * (1 - ss(18.0, 18.1, T)); at = np.column_stack([Sx + 0 * xy, np.full(N, float(W.snow_z(*Sx)) - SINK + EYE_H)]) + f1 * o[:, :1] + l1 * o[:, 1:2] + Z * o[:, 2:]
    S2 = ORN2 - DR * .20; k = mj((T - CUE['follow']) / .70); z2 = float(W.snow_z(*S2)) - float(under(*S2)[2]) + EYE_H; f2 = np.append(DR, 0)
    o2 = keys([(20.90, (0, 0, 0)), (21.02, (.035, 0, -.045)), (21.12, (.070, 0, -.075)), (21.26, (.030, 0, -.020)), (21.42, (-.012, 0, .022)), (23.40, (-.016, 0, .024)), (23.55, (-.02, 0, -.02))], .025)
    at2 = np.column_stack([Sx + (S2 - Sx) * col(k), float(W.snow_z(*Sx)) - SINK + EYE_H + (z2 - (float(W.snow_z(*Sx)) - SINK + EYE_H)) * k + .010 * np.sin(np.pi * k) ** 2 * np.abs(np.sin(2 * np.pi * 2.9 * (T - CUE['follow'])))]) + f2 * o2[:, :1] + Z * o2[:, 2:]
    at2 += .00035 * col(wob(14, 31)) * col(ss(21.5, 21.6, T) * (1 - ss(23.4, 23.5, T)))                                                                                   # frozen in the headlights, trembling
    # --- the sprint home up the walk, the steps, the deck, the flap, the bed
    way = Way([S2, (-1.82, -8.92), (-1.25, -8.30), (-1.0, -7.40), (-1.0, -5.0), (-1.0, -2.52)]); u = way.L * travel(CUE['bolt'] + .07, CUE['steps_up'], .22, .10); pxy = way(u); ph3 = u / 1.05; en3 = np.clip(np.gradient(u, DT) / 3., 0, 1); zz, _, _ = under(pxy[:, 0], pxy[:, 1])
    sp = np.column_stack([pxy, gaussian_filter1d(zz, .06 / DT) + EYE_H - .02 * en3 - .020 * np.cos(2 * np.pi * (ph3 - .1)) * en3]); e26 = sp[r(CUE['steps_up'])]
    hm = keys([(26.00, tuple(e26)), (26.14, (-1.0, -2.10, .40)), (26.28, (-1.0, -1.72, .72)), (26.45, (-1.0, -1.30, W.FLOOR + .245)), (26.75, (-1.0, -.45, .830)), (26.90, (-1.0, -.16, .795)), (26.98, (-1.0, .0, .785)), (27.08, (-1.01, .15, .790)), (27.22, (-1.10, .33, .810)), (27.42, (-1.45, .50, .835)),
               (27.60, (-1.70, .58, .835)), (27.95, (-1.90, .68, .775)), (28.08, (-1.90, .68, .775)), (28.50, (BX - .01, BY + .01, .800)), (29.10, (BX - .01, BY, .800)), (29.70, (BX - .01, BY - .03, ZC + .085)), (30.2, (BX - .01, BY - .03, ZC + .085))], .022)
    hm[:, 2] += .0010 * np.sin(2 * np.pi * .85 * T) * ss(28.3, 28.7, T)
    eye = np.select([col(T < t0), col(T < t1), col(T < CUE['rail_end']), col(T < tl), col(T < tf), col(T < CUE['orn']), col(T < CUE['follow']), col(T < CUE['bolt'] + .07), col(T < CUE['steps_up'])], [a, up, rl, c, fl, lw, at, at2, sp], hm)
    return gaussian_filter1d(eye, .011 / DT, axis=0, mode='nearest'), slow, dict(en=en, ph=ph, en2=en2, ph2=ph2, en3=en3, ph3=ph3, td=td, way=way, S2=S2, Sx=Sx)
# ================================================================== the glass ornament
HL = unit(W.LAND - np.array([-5.336, W.RAIL_Y - .080])); SLIDE = .28                # direction of the leap in plan; how far the cat ploughs on through the powder
DR = unit(U * .9 - Vn * .3); ROLL = .62; ORN0 = xyz(W.ORN, float(W.snow_z(*W.ORN)) - .014 + W.ORN_R); ORN2 = W.ORN + U * .014 + DR * ROLL
def rot(ax, a):
    ax = unit(np.asarray(ax, float)); c, s = np.cos(a), np.sin(a); x, y, z = ax; C = 1 - c; return np.stack([np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1), np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1), np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1)], -2)
def orth(M): u, _, v = np.linalg.svd(M); return u @ v
def ornament(eye, fw, upv):
    """Lying in the snow, rocked by two pats, batted so that it rolls, taken in the mouth, carried home, laid with the others."""
    R0 = rot(np.append(Vn, 0), D(62)) @ rot(Z, .7); c = ORN0 + np.append(U, 0) * col(.008 * ss(CUE['pat1'], CUE['pat1'] + .08, T) + .006 * ss(CUE['pat2'], CUE['pat2'] + .08, T)); rock = sum(.42 * np.exp(-np.clip(T - p, 0, None) / .13) * np.sin(2 * np.pi * 5.5 * (T - p)) * (T > p) for p in (CUE['pat1'], CUE['pat2']))
    q = np.clip((T - CUE['bat']) / (CUE['roll_end'] - CUE['bat']), 0, 1); sr = ROLL * (1 - (1 - q) ** 2.6); xy = W.ORN + U * .014 + DR * col(sr); roll = np.column_stack([xy, W.snow_z(xy[:, 0], xy[:, 1]) - .010 + W.ORN_R + .022 * np.sin(np.pi * np.clip(q * 4.5, 0, 1)) ** 2]); c = np.where(col(T > CUE['bat']), roll, c)
    R = rot(np.cross(Z, np.append(DR, 0)), .8 * sr / W.ORN_R) @ rot(np.append(Vn, 0), rock) @ R0
    mo = ss(CUE['pick'] - .07, CUE['pick'] + .10, T); lf = np.cross(upv, fw); mouth = eye + fw * .060 - upv * .062; Rm = np.stack([lf, np.cross(unit(upv * .9 + fw * .45), lf), unit(upv * .9 + fw * .45)], -1); c = c * col(1 - mo) + mouth * col(mo); R = R * (1 - mo)[:, None, None] + Rm * mo[:, None, None]
    pw = ss(CUE['hoard'] - .32, CUE['hoard'], T); Rh = rot(np.array([1., .4, 0]), D(55)); c = c * col(1 - pw) + W.HOARD * col(pw) + Z * col(.012 * np.sin(np.pi * pw)); R = R * (1 - pw)[:, None, None] + Rh * pw[:, None, None]; return c, orth(R), sr
# ================================================================== the paws
FX = {k: flexes(k) for k in ('stand', 'press', 'reach', 'tuck', 'relax', 'spread', 'hook', 'pat', 'knead')}
def fmix(*kw):                                                      # weighted mixture of named paw poses: flex, splay, claws
    s = sum(w for _, w in kw) + 1e-9; return sum(FX[k][0] * (w / s)[:, None, None] for k, w in kw), sum(FX[k][1] * (w / s)[:, None] for k, w in kw), sum(FX[k][2] * (w / s) for k, w in kw)
def one(): return np.ones(N)
def paw_frame(p, f, pitch):
    """Carpus and paw axes of a paw whose knuckles rest PAD above the point p, toes along f, metacarpus pitched `pitch` below the horizontal (STAND when it bears weight)."""
    x = f * col(np.cos(pitch)) - Z * col(np.sin(pitch)); z = Z * col(np.cos(pitch)) + f * col(np.sin(pitch)); return p + Z * PAD - x * METACARPAL, x, z
def feet(ev, arc=.035, stance='stand'):
    """ev: footfalls (touch, lift, point, toe direction). Between them the paw folds, swings forward on an arc and opens before it comes down."""
    ev = sorted(ev, key=lambda e: e[0]); t0 = np.array([e[0] for e in ev]); t1 = np.array([e[1] for e in ev]); P = np.array([e[2] for e in ev]); Fd = unit(np.array([e[3] for e in ev])); k = np.clip(np.searchsorted(t0, T, 'right') - 1, 0, len(ev) - 1); k2 = np.minimum(k + 1, len(ev) - 1)
    sw = np.clip((T - t1[k]) / np.maximum(t0[k2] - t1[k], 1e-3), 0, 1) * (k2 > k); e = ss(0, .88, sw); p = P[k] + (P[k2] - P[k]) * col(e); f = unit(Fd[k] + (Fd[k2] - Fd[k]) * col(e)); dst = np.linalg.norm(P[k2] - P[k], axis=1); h = np.minimum(arc + .5 * np.abs(P[k2, 2] - P[k, 2]), .30 * dst + .006) * np.sin(np.pi * sw ** .8) ** 1.2
    pit = STAND + D(42) * np.exp(-((sw - .16) / .15) ** 2) * (sw > 0) - D(34) * np.exp(-((sw - .78) / .16) ** 2) * (sw > 0); p = p + Z * col(h); hm = W.sled_hump(p[:, 0], p[:, 1]); p[:, 2] = np.where(hm > .01, np.maximum(p[:, 2], under(p[:, 0], p[:, 1])[0]), p[:, 2]); w, x, z = paw_frame(p, f, pit)     # a swinging paw goes over the sled, not through it
    Fl, S, C = fmix((stance, np.where((sw <= 0) | (sw >= 1), 1., 0) + ss(.90, 1, sw)), ('tuck', ss(.02, .22, sw) * (1 - ss(.38, .62, sw))), ('reach', ss(.40, .66, sw) * (1 - ss(.92, 1, sw))), ('relax', ss(0, .08, sw) * (1 - ss(.1, .25, sw)) + .02)); return dict(w=w, x=x, z=z, F=Fl, S=S, C=C, G=1. * ((sw <= 0) | (sw >= 1)))     # G: the paw stands on the ground
def mixp(a, b, w): w = np.asarray(w, float); g = lambda d, k: d[k] if k in d else np.zeros(N); return {k: g(a, k) * (1 - (v := w[(...,) + (None,) * (g(a, k).ndim - 1)])) + g(b, k) * v for k in ('w', 'x', 'z', 'F', 'S', 'C', 'G')}     # a paw held in the air has no G
def body(eye, f, u, sd, fw, la, up, x, z, pose):                    # a paw held in the frame of the chest: offsets ahead, to its own side, up; axes likewise
    l = np.cross(u, f); c = lambda v: f * v[:, :1] + l * v[:, 1:2] * sd + u * v[:, 2:]; a = lambda v: np.broadcast_to(np.asarray(v, float), (N, 3)); Fl, S, C = pose; return dict(w=eye + c(np.stack(np.broadcast_arrays(fw, la, up, np.zeros(N))[:3], 1)), x=unit(c(a(x))), z=unit(c(a(z))), F=Fl, S=S, C=C)
def gait(eye, fb, a0, a1, L, off, duty, reach, lat, sd, g, surf=under):
    """Footfalls of one fore paw while the eye travels from time a0 to a1: one per stride length L, `reach` ahead of the eye, `lat` to its own side."""
    m = slice(i_(a0), i_(a1)); tp = T[m]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eye[m, :2], axis=0), axis=1))] / L + 1e-9 * np.arange(len(tp)); E = []; l = np.stack([-fb[:, 1], fb[:, 0]], 1)
    for k in range(int(np.floor(d[0] - off)) + 1, int(np.floor(d[-1] - off)) + 1):
        tk = np.interp(k + off, d, tp); tl = max(np.interp(k + off + duty, d, tp), tk + .05); j = i_(tk); q = eye[j, :2] + unit(fb[j, :2]) * (reach + g.normal(0, .006)) + unit(l[j]) * sd * (lat + g.normal(0, .003)); z, kind, sink = surf(q[0], q[1]); E.append((tk, tl, np.array([q[0], q[1], float(z)]), np.append(unit(fb[j, :2]), 0), int(kind), float(sink)))
    return E
def plant(eye, fb, t, lift, sd, reach, lat, surf=under):
    j = i_(t); f = unit(fb[j, :2]); q = eye[j, :2] + f * reach + np.array([-f[1], f[0]]) * sd * lat; z, kind, sink = surf(q[0], q[1]); return (t, lift, np.array([q[0], q[1], float(z)]), np.append(f, 0), int(kind), float(sink))
def follow(E, eye, fb, sd, far=.150):
    """A planted paw is lifted once the shoulder has left it more than `far` behind (or beside), and set down again under the shoulder, as often as the wait for the next planned footfall needs."""
    out = []; sh = eye[:, :2] - unit(fb[:, :2]) * .100 + np.stack([-fb[:, 1], fb[:, 0]], 1) * sd * .045
    for j, e in enumerate(E):
        nxt = E[j + 1][0] if j + 1 < len(E) else END + 1
        while True:
            a, b = i_(e[0]), min(i_(min(e[1], nxt)), N - 1); d = np.linalg.norm(sh[a:b + 1] - e[2][:2], axis=1); k = np.nonzero(d > far)[0]; k = k[k > i_(.06)] if len(k) else k
            if not len(k) or e[0] > END: out.append(e); break
            tl = T[a + k[0]]; out.append((e[0], tl, *e[2:]))
            tn = tl + .15
            if nxt - tl < .40 or any(a0 - .2 < tn < a1 for a0, a1 in ((CUE['jump_up'], CUE['rail_on']), (CUE['leap'], CUE['land']))): break      # not in the air
            e = plant(eye, fb, tn, min(e[1], nxt - .055) if e[1] < 9e8 else 9e9, sd, .0, .040, on_rail if e[4] == 2 else under)
    return out
def paws(eye, fb, ub, orn, M):
    g = np.random.default_rng(7); P = {}; steps = []; prints = []; bedc = np.array([BX, BY]); zr = W.FLOOR + W.BED['rim']; tl, tf, c = CUE['leap'], CUE['land'], CUE; fo = np.append(U, 0); f2 = np.append(DR, 0)
    for sd in (1, -1):
        o = .5 * (sd < 0); E = []                                                                              # the right paw goes half a stride after the left
        a = D(-12 + 14 * sd); rim = bedc + .225 * np.array([np.cos(a), np.sin(a)]); E.append((2.20 + .12 * (sd < 0), 2.50 + .10 * (sd < 0), xyz(rim, zr), np.array([.97, -.25, 0]), 0, 0.))                    # on the rim of the bed
        E += gait(eye, fb, 2.50, 3.70, .40, .15 + o, .55, .025, .032, sd, g)                                       # hall, flap, deck
        E.append(plant(eye, fb, 3.72 + .03 * (sd < 0), c['jump_up'] + .01, sd, .045, .034)); zc = float(on_rail(-2.30, W.RAIL_Y)[0]); E.append((c['rail_on'] - .03 * (sd > 0), 4.60 + .15 * (sd < 0), np.array([-2.30 - .03 * sd, W.RAIL_Y + .018 * sd, zc]), np.array([-1., -.25, 0]), 2, .018))
        E += gait(eye, fb, 4.60, c['rail_end'] + .02, .60, .20 + o, .60, .022, .017, sd, g, on_rail)             # along the rail, one paw nearly before the other
        xe = eye[i_(8.6), 0]; E.append((8.05 + .22 * (sd < 0), tl + .02, np.array([xe - .036 * sd, W.RAIL_Y - .045, float(on_rail(xe, W.RAIL_Y - .045)[0])]), np.array([0, -1., 0]), 2, .018))                     # both at the rail's outer edge, facing the yard
        L0 = W.LAND - HL * .23 + Vn * .045 * sd; E.append((tf + .02 * (sd > 0), c['trot'] + .08 + .2 * (sd < 0), xyz(L0, float(W.snow_z(*L0)) - SINK - .012), np.append(HL, 0), 3, SINK + .012))                              # into the powder
        E += gait(eye, fb, c['trot'], c['orn'] - .10, .74, .25 + o, .46, .025, .036, sd, g)                         # the trot across the lawn
        E.append(plant(eye, fb, c['orn'] + .02 + .10 * (sd < 0), c['follow'] + .02 + .16 * (sd < 0), sd, .045, .040)); E += gait(eye, fb, c['follow'], c['follow'] + .72, .30, .3 + o, .5, .04, .038, sd, g)
        E.append(plant(eye, fb, 20.95 + .06 * (sd < 0), c['bolt'] - .02 + .06 * (sd > 0), sd, .040, .042)); E.append(plant(eye, fb, c['bolt'] + .10 + .05 * (sd > 0), c['bolt'] + .22 + .05 * (sd > 0), sd, .03, .04))   # planted in the headlights; the spin
        E += gait(eye, fb, c['bolt'] + .2, c['steps_up'] - .06, 1.05, .30 + .13 * (sd < 0), .24, .045, .030, sd, g)   # the gallop: the fore paws strike one just after the other
        for ty, dt in ((-2.20, 0.), (-1.92, .0), (-1.36, .0)):                                                  # up the steps in two bounds: both paws on the first tread, on the second, on the deck
            tk = float(np.interp(ty - .075, eye[i_(25.9):i_(26.6), 1], T[i_(25.9):i_(26.6)])) + .035 * (sd < 0); q = np.array([-1.0 + .034 * sd, ty]); z, kind, _ = under(*q); E.append((tk, tk + .09, xyz(q, float(z)), np.array([0, 1., 0]), int(kind), 0.))
        E += gait(eye, fb, 26.50, 27.50, .52, .10 + o, .45, .06, .032, sd, g)                                      # deck, flap, hall
        a = D(150 + 28 * sd); q = bedc + .10 * np.array([np.cos(a), np.sin(a)]); E.append((27.70 + .09 * (sd > 0), 9e9, xyz(q, ZC), np.array([-.8, .5, 0]), 0, 0.))                                                 # in the bed
        E = sorted(E, key=lambda e: e[0]); E = [e if j == len(E) - 1 else (e[0], min(max(e[1], E[j + 1][0] - .30), E[j + 1][0] - .055), *e[2:]) for j, e in enumerate(E)]; E = follow(E, eye, fb, sd)
        steps += [(e[0], e[4]) for e in E]; prints += [(e[0], e[2][0], e[2][1], .024, e[5], 1 if e[4] == 2 else 0) for e in E if e[5] > 0]
        prints += [(e[0] + .11, *(e[2][:2] + e[3][:2] * .23 + np.array([-e[3][1], e[3][0]]) * sd * .012), .025, e[5], 0) for e in E if e[5] > 0 and c['bolt'] + .2 < e[0] < c['steps_up']]                       # in the gallop the hind paws land ahead of the fore prints; at walk and trot they step into them
        Lg = feet([e[:4] for e in E])
        # asleep: one paw lies before the nose, the other is tucked under the chest
        cu = body(eye, fb, ub, sd, .050 if sd > 0 else .012, .020 if sd > 0 else .030, -.066, (.92, -.2, -.3), (.3, 0, .95), fmix(('relax', one()))); Lg = mixp(cu, Lg, ss(2.02, 2.20 + .12 * (sd < 0), T)); Lg = mixp(Lg, cu, ss(29.0, 29.5, T))
        # up to the rail: reaching, claws out as they take hold
        up = body(eye, fb, ub, sd, .100, .034, -.035 - .05 * ss(4.2, 4.38, T), (.85, 0, .5), (-.5, 0, .85), fmix(('reach', 1 - ss(4.2, 4.36, T)), ('spread', ss(4.2, 4.36, T)))); Lg = mixp(Lg, up, ss(c['jump_up'], c['jump_up'] + .10, T) * (1 - ss(c['rail_on'] - .09, c['rail_on'] - .01, T)))
        # the leap: forelegs folded at the push, then stretched far out, toes spread and claws out for the snow
        r2 = keys([(9.6, 0), (10.5, 1), (11.5, .85), (12.1, 1.08)]); d = .003 * wob(.9, 20 + sd); air = body(eye, fb, ub, sd, .045 + .125 * r2 + d + (.008 if sd > 0 else 0), .030 + .012 * r2, -.105 + .060 * r2 + d - .060 * ss(11.75, tf, T), (.96, .08, -.05), (.05, .1, .99), fmix(('tuck', 1 - ss(9.9, 10.45, T)), ('reach', ss(9.9, 10.45, T) * (1 - ss(11.6, 12.05, T))), ('spread', ss(11.6, 12.05, T))))
        Lg = mixp(Lg, air, ss(tl + .03, tl + .15, T) * (1 - ss(tf - .09, tf + .02 * (sd > 0), T)))
        if sd < 0:                                                                                               # the right paw at the ornament: two soft pats from above, then a hook from the side that sends it rolling
            top = orn + Z * W.ORN_R; x = unit(fo * .80 - Z * .60); z = unit(Z * .80 + fo * .60); wp = sum(np.exp(-((T - p) / .055) ** 2) for p in (c['pat1'], c['pat2'])); hov = ss(c['pat1'] - .24, c['pat1'] - .10, T) * (1 - ss(c['pat2'] + .12, c['pat2'] + .30, T))
            pat = dict(w=top - x * (METACARPAL + .014) + Z * col(-.007 + .068 * (1 - np.clip(wp, 0, 1))) - fo * .01, x=x + 0 * eye, z=z + 0 * eye); pat['F'], pat['S'], pat['C'] = fmix(('pat', one())); Lg = mixp(Lg, pat, hov)
            # the claw tips, not the knuckles, catch it
            sw = mj((T - (c['bat'] - .07)) / .13); side = np.append(Vn, 0); hx = unit(fo * .5 + side * (.9 - 1.5 * sw)[:, None] - Z * .35); hz = unit(Z + 0 * eye); a0 = ORN0 - side * .075 - fo * .03 + Z * .004; a1 = ORN0 + np.append(DR, 0) * .09 + Z * .018
            hk = dict(w=a0 * col(1 - sw) + a1 * col(sw) - hx * .0596 + perp(hz, hx) * .0115, x=hx, z=perp(hz, hx)); hk['F'], hk['S'], hk['C'] = fmix(('reach', 1 - ss(c['bat'] - .2, c['bat'] - .08, T)), ('hook', ss(c['bat'] - .2, c['bat'] - .08, T))); Lg = mixp(Lg, hk, ss(c['bat'] - .36, c['bat'] - .16, T) * (1 - ss(c['bat'] + .10, c['bat'] + .36, T)))
        P[sd] = Lg
    lc = W.LAND - HL * .20; prints += [(tf + .03, lc[0], lc[1], .15, .10, 0), (tf + .06, *(W.LAND - HL * .42 + Vn * .05), .03, .11, 0), (tf + .06, *(W.LAND - HL * .42 - Vn * .05), .03, .11, 0), (-1., W.ORN[0], W.ORN[1], .036, .016, 0), (c['roll_end'], ORN2[0], ORN2[1], .034, .012, 0)]
    for s in np.arange(.03, ROLL - .02, .022): q = W.ORN + U * .014 + DR * s; prints.append((float(np.interp(s, M['sr'], T)), q[0], q[1], .021, .009, 0))                                                         # the groove the ornament leaves
    return P, sorted(steps), sorted(prints)
# ================================================================== everything together
def performance():
    eye, slow, M = eye_path(); c = CUE; td = M['td']
    # --- heading and pitch of the chest
    psi = D(sacc([(2.08, -15, .45), (2.62, -60, .36), (2.96, -90, .16), (3.22, -136, .34), (4.30, -180, .34), (7.90, -96.5, .62), (12.20, np.degrees(np.arctan2(U[1], U[0])), .62), (c['follow'] - .05, np.degrees(np.arctan2(DR[1], DR[0])), .55), (c['bolt'] - .06, 36., .30), (24.25, 74., .30), (24.62, 90., .34), (27.08, 159., .36), (27.62, 150., .3), (28.16, 270., .42)], 160.))
    way = M['way']; tg = np.gradient(way.c, axis=0); m = (T > c['bolt'] + .3) & (T < c['steps_up']); u = way.L * travel(c['bolt'] + .07, c['steps_up'], .22, .10); a = np.unwrap(np.arctan2(np.interp(u, way.q, tg[:, 1]), np.interp(u, way.q, tg[:, 0]))); psi = np.where(m, gaussian_filter1d(a, .05 / DT), psi); psi = gaussian_filter1d(psi, .03 / DT)
    beta = D(sacc([(c['jump_up'] - .05, 38, .14), (4.24, 8, .16), (4.42, 0, .2), (9.50, 12, .12), (10.3, 0, .6), (11.2, -24, .8), (12.12, -8, .12), (12.5, 0, .3), (26.02, 20, .12), (26.40, 0, .14)], 0.)); fb = np.stack([np.cos(psi) * np.cos(beta), np.sin(psi) * np.cos(beta), np.sin(beta)], 1); ub = perp(Z + 0 * fb, fb)
    # --- gaze: a list of things looked at; ('p', point), ('b', yaw, pitch, distance) relative to the chest, ('o',) the ornament
    orn0, _, _ = ornament(eye, fb, ub); zs = float(W.snow_z(*W.LAND)); car = np.stack([*W.car(T)[:2], np.full(N, .72)], 1)
    LOOK = [(0, .1, ('d', (-.80, .55, -.10), .30)), (1.38, .50, ('p', (W.TREE_IN['x'], W.TREE_IN['y'], 1.25))), (1.98, .17, ('p', (W.FLAP['x'], .03, .79))), (2.26, .20, ('p', (BX + .30, BY - .08, W.FLOOR + .10))), (2.50, .20, ('b', 0, -12, .5)), (2.74, .22, ('p', (W.FLAP['x'], .02, .78))), (3.02, .20, ('b', 0, -6, .7)), (3.26, .20, ('b', -18, -12, .7)), (3.50, .18, ('p', (-2.15, W.RAIL_Y, W.RAIL + .06))), (4.04, .22, ('p', (-3.3, W.RAIL_Y, W.RAIL + .05))),
            (4.34, .20, ('b', 0, -17, .45)), (5.14, .15, ('p', (-4.3, W.P_EAVE, W.P_ROOF[1] - .30))), (5.52, .16, ('b', 0, -19, .40)), (5.86, .18, ('p', (*W.REINDEER, .75))), (6.24, .17, ('b', 0, -18, .45)), (7.00, .12, ('b', 3, -24, .30)), (7.40, .12, ('b', -2, -15, .6)),
            (c['look_down'], .19, ('p', (*W.LAND, zs))), (8.34, .19, ('p', (*W.SNOWMAN, 1.0))), (8.74, .20, ('p', (*(W.LAND - HL * .1), zs))), (11.45, .50, ('p', (*(W.LAND + U * 1.1), zs))), (12.22, .14, ('b', 6, -16, .5)), (12.50, .12, ('b', -5, -10, .8)), (c['trot'] - .05, .20, ('b', 0, -11, 1.4)), (13.55, .15, ('p', (*W.SNOWMAN, .95))), (14.10, .15, ('b', 0, -12, 1.2)),
            (14.62, .15, ('p', (*W.REINDEER, .70))), (15.00, .15, ('p', (*W.SLED['p'], .34))), (15.40, .16, ('b', 0, -9, 1.5)), (16.25, .20, ('o',)), (c['lights'] + .12, .10, ('b', 6, -2, 3.)), (c['lights'] + .52, .17, ('P', car)), (c['bolt'] - .10, .22, ('b', 0, -9, 2.)), (24.10, .15, ('p', (W.DOOR['x'], 0., 1.9))), (24.90, .15, ('p', (W.DOOR['x'], 0., 1.1))),
            (25.55, .14, ('b', 0, -8, 1.2)), (26.10, .14, ('b', 0, 14, .8)), (26.42, .14, ('p', (W.FLAP['x'], 0., .78))), (26.84, .14, ('b', 0, -6, .6)), (27.04, .16, ('b', 12, -10, .5)), (27.26, .18, ('p', (BX + .08, BY, ZC))), (27.56, .22, ('p', tuple(W.HOARD))), (28.14, .40, ('p', (-1.66, .06, .90))), (28.46, .40, ('p', (-1.10, -6.0, .55))), (29.00, .70, ('b', 0, -30, .25))]
    az = el = lf = None; wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    for t0, d, sp in LOOK:
        if sp[0] == 'd': v = unit(np.array(sp[1], float)) + 0 * eye; ds = np.full(N, sp[2])
        elif sp[0] in 'pP': q = np.asarray(sp[1], float) - eye; ds = np.linalg.norm(q, axis=1); v = q / col(ds)
        elif sp[0] == 'o': q = orn0 - eye; ds = np.linalg.norm(q, axis=1); v = q / col(ds)
        else: v = turn(fb, ub, np.full(N, D(sp[1])), np.full(N, D(sp[2]))); ds = np.full(N, sp[3])
        a, e = np.unwrap(np.arctan2(v[:, 1], v[:, 0])), np.arcsin(np.clip(v[:, 2], -1, 1)); ds = np.maximum(ds, .09)
        if az is None: az, el, lf = a, e, np.log(ds); continue
        j = i_(t0); df = a - az; df = df - (df[j] - wrap(df[j])); d = max(d, float(np.hypot(df[j] * np.cos(el[j]), e[j] - el[j])) / D(330)); k = mj((T - t0) / d); az = az + k * df; el = el + k * (e - el); k = mj((T - t0 - .04) / (d + .18)); lf = lf * (1 - k) + np.log(ds) * k      # the head takes the short way round, at no more than 330 degrees a second on average
    fw = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    en = np.maximum.reduce([M['en'] * (T > c['walk']) * (T < c['rail_end']), M['en2'], M['en3'] * (T > c['bolt']) * (T < c['steps_up'])]); ph = np.where(T < c['leap'], M['ph'], np.where(T < c['bolt'], M['ph2'], M['ph3'])); fr = ss(21.5, 21.6, T) * (1 - ss(23.4, 23.5, T))
    yaw = .15 * wob(1.1, 5) + en * .22 * wob(13, 6) + (td > 0) * 1.2 * np.exp(-td * 6) * wob(8, 9) + .05 * wob(12, 38) * fr; pit = .10 * wob(1.3, 3) + en * .9 * np.sin(4 * np.pi * (ph - .05)) + en * .2 * wob(15, 4) - 4.5 * np.exp(-td * 12) * np.sin(2 * np.pi * 9 * td) * (td > 0) + .05 * wob(13, 36) * fr
    upv = perp(Z + 0 * fw, fw); fw = turn(fw, upv, D(yaw), D(pit)); upv = perp(Z + 0 * fw, fw)
    rol = sacc([(1.30, 6, .55), (1.98, -5, .16), (2.30, 0, .3), (3.50, -5, .2), (4.42, 0, .25), (5.86, 6, .18), (6.24, 0, .17), (c['look_down'], -7, .18), (8.34, 0, .19), (9.65, 5, .7), (10.9, -5, .9), (12.05, 3, .1), (12.24, -9, .10), (12.36, 8, .10), (12.48, -5, .10), (12.60, 0, .2), (17.30, 5, .14), (17.75, -4, .16), (18.2, 0, .2), (19.50, -8, .2),
                (20.25, 0, .3), (21.05, 6, .12), (21.30, 0, .15), (c['bolt'] - .08, 10, .14), (c['bolt'] + .22, 0, .2), (27.60, -6, .2), (28.14, 5, .3), (28.50, 0, .32), (29.05, 18, .7)], 24.) + .15 * wob(.9, 7) + en * .7 * np.sin(2 * np.pi * ph)
    foc = np.exp(gaussian_filter1d(lf, .02 / DT)); foc = np.where(T < 1.1, .30 + (foc - .30) * ss(.5, 1.1, T), foc)
    fst = keys([(0, 4.5), (1.2, 4.5), (2.9, 4.0), (3.5, 3.2), (7.8, 3.2), (8.2, 4.0), (9.5, 4.0), (10.3, 5.6), (12.2, 5.6), (13.0, 3.5), (16.4, 3.5), (17.0, 5.6), (17.5, 8.), (20.9, 8.), (21.3, 6.), (21.8, 18.), (23.4, 20.), (23.9, 5.6), (24.6, 4.0), (26.9, 4.0), (27.3, 4.5), (28.2, 4.5), (28.7, 3.2), (30.1, 2.8)])
    slit = keys([(0, 1.6), (3.0, 1.6), (3.7, 1.12), (21.3, 1.12), (21.75, 3.0), (23.4, 3.0), (24.1, 1.35), (26.9, 1.25), (27.5, 1.6), (30.1, 1.5)])
    ev = keys([(0, .35), (1.2, .30), (2.9, .10), (3.2, .45), (4.2, 0), (21.3, 0), (21.48, -.1), (21.95, -.9), (23.4, -1.0), (23.75, -.4), (24.6, -.1), (26.9, 0), (27.1, -.3), (27.6, .1), (28.3, .1), (28.8, .3), (30.1, .35)])
    lid = keys([(0, 1), (.22, 1), (.62, .50), (.78, .52), (.95, 1), (1.02, 1), (1.30, .10), (1.55, 0), (2.02, 0), (2.08, .95), (2.17, 0), (6.02, 0), (6.08, .95), (6.16, 0), (12.20, 0), (12.27, 1), (12.36, 1), (12.50, .15), (12.62, 0), (17.02, 0), (17.08, .95), (17.17, 0), (20.50, 0), (20.56, .95), (20.65, 0), (c['bolt'] - .05, 0), (c['bolt'] + .02, .9), (c['bolt'] + .10, 0),
                (27.42, 0), (27.49, .95), (27.58, 0), (c['slow_blink'], 0), (29.20, .92), (29.30, .92), (29.50, .30), (29.56, .30), (c['shut'], 1), (30.2, 1)])
    curl = 1 - ss(1.25, 2.15, T) + ss(29.0, 29.6, T)
    # --- the flap (hinged along the top of its opening, in the middle of the door's thickness) rides on the nose, head and back as the cat goes through, then swings shut
    y = eye[:, 1]; out = (T > 2.9) & (T < 3.9); HY = W.DOOR['t'] / 2; th = np.where(out, np.arctan2(np.clip(HY + .085 - y, 0, .42), .105), 0.); th = np.where(out & (y < -.17) & (y > -.50), np.maximum(th, D(68)), th); t_r = T[np.argmax(out & (y < -.50))]; q = np.clip(T - t_r, 0, None); th = np.where(T >= t_r, D(66) * np.exp(-q * 4.2) * np.cos(2 * np.pi * 2.7 * q), th)
    inn = (T > 26.7) & (T < 27.5); th2 = np.where(inn, -np.arctan2(np.clip(y + .085 - HY, 0, .42), .105), 0.); th2 = np.where(inn & (y > .21) & (y < .50), np.minimum(th2, -D(68)), th2); t_r2 = T[np.argmax(inn & (y > .50))]; q = np.clip(T - t_r2, 0, None); th2 = np.where(T >= t_r2, -D(66) * np.exp(-q * 4.2) * np.cos(2 * np.pi * 2.7 * q), th2)
    flap = gaussian_filter1d(np.where(T < 20, th, th2), .006 / DT)
    orn, oR, sr = ornament(eye, fw, upv); M['sr'] = np.maximum.accumulate(sr + 1e-9 * np.arange(N)); P, steps, prints = paws(eye, fb, ub, orn, M)
    return dict(eye=eye, fwd=fw, up=upv, roll=D(rol), foc=foc, fst=fst, slit=slit, ev=ev, lid=np.clip(lid, 0, 1), slow=slow, curl=np.clip(curl, 0, 1), flap=flap, fb=fb, ub=ub, orn=orn, ornR=oR, P=P, steps=steps, prints=prints)
def cues(p):
    g = np.random.default_rng(11); c = dict(CUE); c['barks'] = [21.62, 21.98, 22.55, 22.93, 23.62, 24.06, 24.92, 25.4]; c['car'] = dict(W.CAR); v = np.linalg.norm(np.gradient(p['eye'], DT, axis=0), axis=1); b = []; t = 3.45
    while t < 26.9:                                                 # breaths that show as vapour in the cold: slower when still, quick in the sprint, one long one in the leap
        if c['leap'] - .3 < t < c['land']: b.append([c['leap'] + .9, 1.0, 1.4]); t = c['land'] + .25; continue
        s = float(v[i_(t)]); b.append([round(t, 3), round(float(np.clip(.55 + .12 * s + g.normal(0, .06), .4, 1.1)), 3), round(float(np.clip(.55 - .08 * s, .22, .6)), 3)]); t += float(np.clip(1.25 - .22 * s, .42, 1.3) * g.uniform(.9, 1.1))
    c['breaths'] = b; c['sniffs'] = [1.72, 1.855, 1.985, 17.38, 17.51, 17.645, 17.785, 17.95]; c['ornament_stop'] = [float(ORN2[0]), float(ORN2[1])]; return c
# ================================================================== sample frames
def rotq(fwd, up, roll):                                            # camera matrix columns: right, up, -forward
    z = -unit(fwd); x = unit(np.cross(up, z)); y = np.cross(z, x); c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]; return np.stack([x * c + y * s, y * c - x * s, z], -1)
def main(out):
    from scipy.spatial.transform import Rotation as Ro
    p = performance(); tc = np.arange(NF) / FPS; tt = tc[:, None] + np.array([-.25, 0, .25]) / FPS; i = np.clip(tt / DT, 0, N - 1.001); i0 = i.astype(int); O = {}
    def S(v): a = (i - i0)[(...,) + (None,) * (v.ndim - 1)]; return v[i0] * (1 - a) + v[i0 + 1] * a
    for k in ('eye', 'foc', 'fst', 'slit', 'ev', 'lid', 'slow', 'curl', 'flap', 'fb', 'ub', 'orn'): O[k] = S(p[k])
    O['ornR'] = orth(S(p['ornR'])); R = rotq(S(p['fwd']), S(p['up']), S(p['roll'])); O['R'] = R; O['quat'] = Ro.from_matrix(R.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(NF, 3, 4)
    for sd, nm in ((1, 'L'), (-1, 'R')):
        w, x, z, F, Sp, C = (S(p['P'][sd][k]) for k in ('w', 'x', 'z', 'F', 'S', 'C')); x = unit(x); y = unit(np.cross(z, x)); Rw = np.stack([x, y, np.cross(x, y)], -1); f, u, e = O['fb'], O['ub'], O['eye']; l = np.cross(u, f) * sd; sh = e - f * .100 + l * .045 - u * .060; pole = -f * 1. + l * .25 - u * .35; E = np.zeros_like(w)
        dw = w - sh; dn = np.linalg.norm(dw, axis=-1); lim = np.where(dn > REACH - .02, REACH - .02 + .020 * (1 - np.exp(-(dn - REACH + .02) / .020)), np.maximum(dn, .075)); O['d' + nm] = np.abs(lim - dn) * (S(p['P'][sd]['G']) > .99); w = w + dw * (lim / dn - 1)[..., None]          # a paw never outruns the leg: it hangs at full reach until the ground arrives
        for j in np.ndindex(NF, 3): sh[j] = scapula(sh[j], w[j], f[j], u[j], 1.); E[j] = elbow_ik(sh[j], w[j], pole[j])
        O['w' + nm], O['R' + nm], O['e' + nm], O['f' + nm], O['s' + nm], O['h' + nm], O['c' + nm] = w, Rw, E, F, Sp, sh, C
    O['tau'] = (np.cumsum(O['slow'][:, 1]) - O['slow'][0, 1])[:, None] / FPS + np.array([-.25, 0, .25]) / FPS * O['slow'][:, 1:2]; O['steps'] = np.array(p['steps'], float); O['prints'] = np.array(p['prints'], float)
    np.savez(out + '/track.npz', **{k: np.asarray(v, np.float64) for k, v in O.items()}); json.dump(cues(p), open(out + '/cues.json', 'w'), indent=1); report(O, p)
def report(O, p):
    e = O['eye'][:, 1]; v = np.linalg.norm(np.diff(e, axis=0), axis=1) * FPS; R = O['R'][:, 1]; an = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1))); rv = v / O['slow'][1:, 1]
    print('eye speed max %.2f m/s on screen (frame %d), %.2f m/s in real time (frame %d); head turn max %.1f deg/frame at %d' % (v.max(), v.argmax(), rv.max(), rv.argmax(), an.max(), an.argmax()))
    E = p['eye']; acc = np.linalg.norm(np.gradient(np.gradient(gaussian_filter1d(E, .02 / DT, axis=0), DT, axis=0), DT, axis=0), axis=1); m = (T < CUE['leap'] - .02) | (T > CUE['land'] - .01); acc = acc * m; k = (T > CUE['land'] - .01) & (T < CUE['land'] + .3)
    print('eye acceleration outside the slow motion (20 ms smoothing): 99th percentile %.0f m/s2, max %.0f at t=%.2f (the landing: %.0f); the leap itself is a free fall of %.3f s from %.2f m to %.2f m' % (np.percentile(acc[m], 99), acc.max(), T[acc.argmax()], acc[k].max(), .655, E[i_(CUE['leap']), 2], E[i_(CUE['land']), 2]))
    d = W.box_dist(e); x, y = e[:, 0], e[:, 1]; out = (y < -1.5 - 3 * W.STEP_D) | (x < W.PORCH[0]) | (x > W.PORCH[2]); g = np.where(out, e[:, 2] - W.snow_z(x, y), np.where(y < 0, e[:, 2] - W.FLOOR - W.deck_snow(x, y), e[:, 2] - W.FLOOR)); rl = (np.abs(y - W.RAIL_Y) < .12) & (x < -1.9) & (e[:, 2] > 1.4); g = np.where(rl, e[:, 2] - W.RAIL - W.rail_cap(x, y - W.RAIL_Y), g)
    st = (~out) & (y < -1.5) & (y > -1.5 - 3 * W.STEP_D) & (np.abs(x + 1) < .8); g = np.where(st, e[:, 2] - W.step_z(y) - W.step_snow(y), g); print('eye to the nearest wall, post, rail or door edge: min %.1f cm at frame %d;  eye above the surface below it: min %.1f cm at frame %d' % (d.min() * 100, d.argmin(), g.min() * 100, g.argmin()))
    k = np.argmin(np.abs(e[:, 1])[80:110]) + 80; print('through the flap at frame %d: x %.3f (opening %.3f..%.3f), z %.3f (opening %.3f..%.3f)' % (k, e[k, 0], W.FLAP['x'] - W.FLAP['w'] / 2, W.FLAP['x'] + W.FLAP['w'] / 2, e[k, 2], W.FLAP['z0'], W.FLAP['z0'] + W.FLAP['h']))
    for nm in 'LR':
        c = np.einsum('nij,ni->nj', R, O['w' + nm][:, 1] - e); el = np.arctan2(c[:, 1], np.hypot(c[:, 0], c[:, 2])); vis = (-c[:, 2] > .015) & (np.abs(np.arctan2(c[:, 0], -c[:, 2])) < D(50)) & (np.abs(el) < D(28)); r = np.linalg.norm(O['w' + nm][:, 1] - O['h' + nm][:, 1], axis=1)
        print('paw', nm, 'in frame %d/900' % vis.sum(), ''.join('#' if q else '.' for q in vis[::6]), ' shoulder to carpus %.3f..%.3f m (leg %.3f)' % (r.min(), r.max(), UPPER + FORE))
    print('footfalls %d, prints %d (ground %d, rail %d)' % (len(O['steps']), len(O['prints']), (O['prints'][:, 5] == 0).sum(), (O['prints'][:, 5] == 1).sum()))
if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else '../build')
