"""python audio.py OUT.wav [STEMDIR]
The sound of the film, computed from scratch with numpy: no samples. Everything is driven by the same track as the pictures: paw touches, camera speed, head turns,
slow motion, the cat flap, the rolling ornament. Radio, car and dog have places in the world, so they swing round when the cat turns its head."""
import sys, os, re, json, wave, numpy as np, world as W
from scipy.signal import fftconvolve
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); TR = dict(np.load(HERE + '/../build/track.npz')); CUE = json.load(open(HERE + '/../build/cues.json')); SR = 48000; DUR = 30.; N = int(SR * DUR); t = np.arange(N) / SR; FR = np.arange(900) / 30.; F3 = ((np.arange(900)[:, None] + np.array([-.25, 0, .25])) / 30.).ravel()
def tk(x, sm=0.): x = np.asarray(x, float); x = gaussian_filter1d(x, sm, axis=0) if sm else x; return np.interp(t, FR, x) if x.ndim == 1 else np.stack([np.interp(t, FR, x[:, k]) for k in range(x.shape[1])], 1)
ss = W.ss
def rng(s): return np.random.default_rng(s)
def filt(x, fn): m = next_fast_len(len(x), True); f = np.fft.rfftfreq(m, 1 / SR); return np.fft.irfft(np.fft.rfft(x, m) * fn(f), m)[:len(x)]
def band(lo, hi, s=2): return lambda f: 1 / np.sqrt((1 + (lo / np.maximum(f, 1.)) ** (2 * s)) * (1 + (f / hi) ** (2 * s)))
def noise(n, seed, fn): y = filt(rng(seed).normal(size=n), fn); return y / (y.std() + 1e-12)
def drift(seed, fc, n=N): m = int(n / SR * fc * 8) + 16; y = gaussian_filter1d(rng(seed).normal(size=m), 3.2, mode='wrap'); return np.interp(np.arange(n) / SR * fc * 8, np.arange(m), y / y.std())
def add(bus, at, x, g=1., pan=0.):
    i = int(round(at * SR)); n = min(len(x), N - i)
    if n > 0 and i >= 0: bus[i:i + n, 0] += x[:n] * g * np.sqrt(.5 * (1 - pan)); bus[i:i + n, 1] += x[:n] * g * np.sqrt(.5 * (1 + pan))
flut = lambda n, seed, lo, hi, k, o=1: np.exp(k * np.clip(noise(n, seed, band(lo, hi, o)), -2.6, 1.9) - .5 * k * k)      # uneven rustling, free of freak peaks
new = lambda: np.zeros((N, 2)); st = lambda a: a[:, None] * np.ones(2); nz = lambda x: x / (np.abs(x).max() + 1e-12); sd = lambda g: int(g.integers(1 << 30)); ax = lambda d: np.arange(int(d * SR)) / SR   # nz: every building block peaks at 1, so the gains below are levels

# ---------------------------------------------------------------- what the camera is doing
E, R = TR['eye'][:, 1], TR['R'][:, 1]; TAU = tk(TR['tau'][:, 1]); SLOW = np.interp(t, F3, TR['slow'].ravel()); v = np.linalg.norm(np.gradient(E, axis=0), axis=1) * 30
w = np.r_[0, np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1))) * 30]
EYE = tk(E, .5); FLAP = np.interp(t, F3, TR['flap'].ravel()); IN = ss(-.16, .16, EYE[:, 1]); OPEN = 1 - IN                     # 1 in the hall, 0 out of doors: it changes while the head is in the flap
LIGHTS, BOLT, LEAP, LAND = CUE['lights'], CUE['bolt'], CUE['leap'], CUE['land']; WT = np.arange(next_fast_len(int((TR['tau'].max() + 3.) * SR), True)) / SR; WN = len(WT)
MUTE = 1 - .72 * ss(LIGHTS, LIGHTS + .25, t) * (1 - ss(BOLT + .2, BOLT + 2.2, t))                                          # the ears close on the quiet things when the light comes
FADE = ss(0, .55, t) * (1 - ss(29.05, 29.95, t)); warp = lambda x: np.interp(TAU, WT, x, left=0, right=0)                   # warp: a sound made in world time, as slow motion stretches it

# ---------------------------------------------------------------- building blocks
def ring(fs, ds, am, dur, g, a=.0002): q = ax(dur); return sum(a_ * np.sin(2 * np.pi * f * q + g.uniform(0, 6.283)) * np.exp(-q / d) for f, d, a_ in zip(fs, ds, am)) * (1 - np.exp(-q / a))
def burst(dur, lo, hi, g, a=.001, d=.02, s=2): q = ax(dur); return nz(noise(len(q), sd(g), band(lo, hi, s)) * (1 - np.exp(-q / a)) * np.exp(-q / d))
def put(o, at, x, g=1.): i = int(at * SR); n = min(len(x), len(o) - i); o[i:i + n] += x[:n] * g if n > 0 else 0
def thump(g, f, d=.024): return nz(ring([f, f * 1.9, f * 3.1], [d, d * .55, d * .3], [1, .42, .2], .22, g, .0006))
def hump(n, a=.18, b=.35): q = np.linspace(0, 1, n); return ss(0, a, q) * (1 - ss(1 - b, 1, q))
def grains(dur, n, g, f0=2900., spread=.45, d=(.0003, .0016)):
    """Ice crystals breaking: many tiny brittle clicks."""
    o = np.zeros(int(dur * SR) + 600)
    for a in np.minimum(g.gamma(1.2, dur * .16, n), dur): f = float(np.clip(g.lognormal(np.log(f0), spread), 700, 11000)); q = g.uniform(*d); put(o, a, ring([f, f * 1.63], [q, q * .6], [1, .5], .010, g), min(1.3, 10 ** g.normal(-.62, .34)))
    return o
def squeak(g, d, f0, f1):
    """Cold dry snow gripping and slipping: a rough little chirp that climbs as the snow packs."""
    n = int(d * SR); q = np.linspace(0, 1, n); ph = 2 * np.pi * np.cumsum((f0 + (f1 - f0) * q) * (1 + .045 * noise(n, sd(g), band(60, 420, 1)))) / SR; am = np.clip(.35 + noise(n, sd(g), band(70, 330, 1)), 0, 2.2) ** 1.2
    return nz((np.sin(ph) + .45 * np.sin(2 * ph + .6) + .22 * np.sin(3 * ph)) * am * hump(n, .10, .5))
def snow(g, size=1., hard=.5, sq=1.):
    """A paw going into snow: hard = 0 powder, 1 a trodden crust."""
    d = .15 - .08 * hard; o = np.zeros(int(.34 * SR)); put(o, 0, burst(.05, 1100, 6500, g, .0004, .007), .30 + .30 * hard); put(o, 0, grains(d, int(g.poisson(70 * size)), g, 2500 + 900 * hard), .30 + .15 * hard); q = burst(d + .06, 700, 5200, g, .002, d * .34); put(o, 0, q * flut(len(q), sd(g), 40, 260, .9), .16 + .14 * hard)
    for k in range(int(g.integers(2, 5))): f = g.uniform(1050, 2300); put(o, .004 + k * d * .22 + g.uniform(0, .008), squeak(g, g.uniform(.022, .05) * (1.4 - .5 * hard), f, f * g.uniform(1.12, 1.5)), .30 * sq * g.uniform(.5, 1.))
    return nz(o)
def pad(g, soft=1.): o = np.zeros(int(.2 * SR)); put(o, 0, thump(g, g.uniform(105, 145), .016), 1.); put(o, 0, burst(.08, 180, 1100 / soft, g, .0010, .011), .55); return nz(o)
def wood(fs, d, g, am=(1, .7, .5, .32)): return nz(ring([f * g.uniform(.97, 1.03) for f in fs], [d, d * .7, d * .5, d * .35], am, .3, g, .0004))
def paw(k, g, a):
    """The six things a paw comes down on (track['steps'] kinds)."""
    o = np.zeros(int(.42 * SR))
    if k == 0: bed = a < 2.5 or a > CUE['bed'] - .02; put(o, 0, pad(g, 1.6 if bed else 1.), 1.); put(o, .001, burst(.12, 260, 1700 if bed else 900, g, .002, .035), .35 if bed else .12); return nz(o) * .055
    if k == 1: put(o, 0, wood((138, 231, 386, 640), .034, g)); put(o, 0, pad(g), .8); put(o, .002, snow(g, .4, .8, 1.3), .20); return nz(o) * .13
    if k == 2: put(o, 0, wood((212, 347, 598, 905), .050, g), .55); put(o, 0, pad(g), .35); put(o, 0, snow(g, 1.1, .7, 1.5), .85); return nz(o) * .17
    if k == 3: put(o, 0, burst(.24, 70, 430, g, .0016, .048), 1.); put(o, 0, thump(g, g.uniform(78, 98), .030), .7); put(o, 0, snow(g, 1.4, .1, .8), .60); z = burst(.16, 1500, 6200, g, .03, .05, 1); put(o, g.uniform(.17, .20), z, .085); return nz(o) * .20
    if k == 4: put(o, 0, thump(g, g.uniform(125, 160), .014), .8); put(o, 0, snow(g, .9, 1., 1.7), 1.); return nz(o) * .24
    put(o, 0, wood((176, 288, 472, 765), .030, g, (1, .85, .6, .4))); put(o, 0, burst(.03, 500, 3000, g, .0004, .004), .4); put(o, .001, snow(g, .6, .9, 1.4), .42); return nz(o) * .30
def rustle(dur, g, lo=220, hi=2600, a=8, b=55): n = int(dur * SR); return nz(noise(n, sd(g), band(lo, hi, 1)) * flut(n, sd(g), a, b, 1.) * hump(n, .2, .5))                     # blanket, fur
BALL = np.array([2380., 3720., 5290., 7060., 8900.])                                                                            # the modes of a thin glass sphere 66 mm across
def glass(g, d=.05, bright=.6, tune=1.): f = BALL * tune * g.uniform(.992, 1.008, 5); return nz(ring(f, d * np.array([1, .8, .55, .4, .28]), bright ** np.arange(5.), max(.12, 7 * d), g, .00012) + np.pad(burst(.012, 2500, 9500, g, .0001, .0012) * .45, (0, int(max(.12, 7 * d) * SR) - int(.012 * SR))))
def voice(f, forms, n, seed, tilt=.7, breath=.15, kmax=26):
    """A throat: harmonics of f shaped by resonances (centre, width, gain), and the breath that goes with them."""
    ph = 2 * np.pi * np.cumsum(f) / SR; F = lambda x: sum(a / (1 + ((x - c) / b) ** 2) for c, b, a in forms) + .02; r = rng(seed); x = sum(np.sin(k * ph + r.uniform(0, 6.28)) * k ** -tilt * F(k * f) * (k * f < 9000) for k in range(1, kmax)); return x / x.std() + breath * filt(noise(n, seed + 1, band(200, 7000, 1)), lambda q: sum(np.mean(a) / (1 + ((q - np.mean(c)) / b) ** 2) for c, b, a in forms)) * 3

# ---------------------------------------------------------------- places and rooms
def place(s, pos, near=10., spread=.72, smooth=2.5, lo=2., air=True):
    """A mono sound heard from a point in the world by a moving, turning head: level, delay (hence Doppler), side, and a little less from behind."""
    p = np.asarray(pos, float); rel = (p if p.ndim == 2 else p[None]) - E; c = np.einsum('nij,ni->nj', R, rel); d = np.linalg.norm(rel, axis=1); h = np.hypot(c[:, 0], c[:, 2]) + .1; s_ = tk(c[:, 0] / h, smooth); f = tk(-c[:, 2] / h, smooth); d = tk(d, 4 if air else 1); g = near / np.maximum(d, lo) * (.84 + .16 * f); o = np.empty((N, 2))
    for k, e in ((0, -1), (1, 1)): o[:, k] = np.interp(t - d / 343. + e * .00030 * s_, t, s, left=0, right=0) * g * np.sqrt(np.clip(.5 * (1 + e * spread * s_), .02, 1))
    return o
def echoes(s, src, lev=1.):
    """Slap-back off the houses: each front answers from its own place, as late as the way there takes."""
    o = new(); src = np.asarray(src, float); src = src if src.ndim == 2 else np.repeat(src[None], 900, 0)
    for x, y, a in W.NEIGHBOURS + [(0., W.HOUSE[1], 0.)]: H = np.array([x, y, 2.8]); d = tk(np.linalg.norm(src - H, axis=1)); o += place(filt(np.interp(t - d / 343., t, s, left=0) * 9. / np.maximum(d, 9.), band(160, 2300, 1)), H, 10., lo=5.)
    return o * lev
def yard_ir(seed=40, rt=.55, n=.9):
    """Out of doors over snow: hardly any reverberation, and what there is is dark."""
    q = ax(n); o = np.empty((len(q), 2))
    for k in range(2): o[:, k] = (noise(len(q), seed + k, band(160, 1500, 1)) + .35 * noise(len(q), seed + 5 + k, band(700, 3800, 1)) * np.exp(-q / .06)) * np.exp(-6.9 * q / rt) * ss(.006, .05, q)
    return o / np.sqrt((o ** 2).sum(0).mean())
def hall_ir(seed=70, rt=.42, n=.7):
    """The hall: plaster, floor boards, a rug, coats on hooks."""
    q = ax(n); o = np.empty((len(q), 2))
    for k in range(2):
        g = rng(seed + k); a = noise(len(q), seed + 10 + k, band(180, 1800, 1)) * np.exp(-6.9 * q / rt) + .5 * noise(len(q), seed + 20 + k, band(1500, 6000, 1)) * np.exp(-6.9 * q / (rt * .55)); e = np.zeros(len(q)); e[(g.uniform(.003, .035, 14) * SR).astype(int)] = g.choice([-1, 1], 14) * g.uniform(2, 7, 14); o[:, k] = a * ss(.002, .015, q) + filt(e, band(150, 5000, 1))
    return o / np.sqrt((o ** 2).sum(0).mean())
conv = lambda x, ir: np.stack([fftconvolve(x[:, k], ir[:, k])[:N] for k in range(2)], 1)
both = lambda x, fn: np.stack([filt(x[:, k], fn) for k in range(2)], 1); YARD, ROOM = yard_ir(), hall_ir(); GAP = np.abs(FLAP) / 1.26
def outside(x):
    """Street and weather: whole in the open; in the hall what door and wall let through, and a little more while the flap swings."""
    return x * st(OPEN) + (both(x, band(50, 260, 1)) * .30 + conv(both(x, band(60, 700, 1)), ROOM) * .035) * st(IN) + x * st(IN * GAP * .10)
def inside(x):
    """Radio and room: whole in the hall; a dull trace through the wall on the porch, nothing on the lawn; through the flap as long as it hangs open."""
    y = np.clip(-EYE[:, 1], 0, None); return x * st(IN) + both(x, band(120, 420, 2)) * st(OPEN * 1.3 * np.exp(-y / 1.7) * (1 - ss(1.9, 3.6, y))) + x * st(OPEN * GAP * .30 * np.exp(-y / .45) * (1 - ss(1.9, 3.6, y)))

# ---------------------------------------------------------------- the carol: "Stille Nacht" (F. X. Gruber, 1818), on a radio in the den
TONIC = 466.16; SEMI = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11); BAR = 2.70; LAST = 28.20                                       # B flat; a bar of 6/8 in seconds; the last bar, where the tune comes home, begins at LAST: the film opens in the first bar
TUNE = 'g3a1g2e6 g3a1g2e6 D4D2b6 C4C2g6 a4a2C3b1a2 g3a1g2e6 a4a2C3b1a2 g3a1g2e6 D4D2F3D1b2 C6E6 C3g1e2g3f1d2 c12'.split()      # note and length in sixteenths, capitals an octave up; 12 to the bar
CHORDS = dict(C=(0, 4, 7), F=(5, 9, 12), G=(-5, -1, 5)); HARMONY = 'C C G C F C F C G C CG C'.split()                             # tonic, subdominant and dominant seventh (without its fifth)
def carol():
    o = np.zeros(N + 8 * SR); at0 = LAST - (len(TUNE) - 1) * BAR; g = rng(1818); Hz = lambda s: TONIC * 2 ** (s / 12.); u = BAR / 12; pre = 6.
    def tine(f, l): return ring([f, f * 2.003, f * 3.01, f * 5.42], [.45, .24, .14, .035], [1, .20, .10, .16], 2.2, g, .0015) * l             # the comb of a music box
    def pluck(f, l): return ring([f * k for k in range(1, 7)], [.75 / k ** .7 for k in range(1, 7)], [1, .55, .34, .18, .10, .06], 1.6, g, .002) * l        # Gruber's guitar
    def pipe(f, d, l): q = ax(d + .25); return sum(a * np.sin(2 * np.pi * f * k * q * + .25 * np.sin(2 * np.pi * 4.6 * q) * k) for k, a in ((1, 1.), (2, .22), (3, .10))) * ss(0, .10, q) * (1 - ss(d - .04, d + .22, q)) * l
    for b, (m, h) in enumerate(zip(TUNE, HARMONY)):
        a = pre + at0 + b * BAR; x = a
        for c, d in re.findall(r'([a-gA-G])(\d+)', m): f = Hz(SEMI[c.lower()] + 12 * c.isupper()); d = int(d) * u * (1.6 if b == 11 else 1); put(o, x, tine(f, .55)); put(o, x, pipe(f / 2, d * .96, .16)); put(o, x, pipe(f, d * .96, .13)); x += d
        for j, c in enumerate(h):
            n = 6 // len(h); ch = CHORDS[c]; a1 = a + j * n * 2 * u; [put(o, a1, pipe(Hz(s - 12), n * 2 * u * (1.6 if b == 11 else 1), .055)) for s in ch]
            for k in range(n): s = (ch[0] - 24, ch[1] - 12, ch[2] - 12, ch[0], ch[2] - 12, ch[1] - 12)[k] if n == 6 else (ch[0] - 24, ch[1] - 12, ch[2] - 12)[k]; put(o, a1 + 2 * k * u, pluck(Hz(s), .30 if k else .42))
    o = nz(np.tanh(1.4 * nz(o))); o = filt(o, band(190, 3000, 2)); o = o[int(pre * SR):][:N]; dry = place(nz(o), (4.4, 3.6, 1.3), 3.8, .5); return dry * .5 + conv(dry, ROOM) * 1.05
def room():
    """The house in winter: warm air in the ducts, the refrigerator two rooms away, a clock in the hall."""
    o = np.stack([noise(N, 20 + k, band(55, 210, 1)) * .80 + noise(N, 24 + k, band(200, 900, 1)) * .14 for k in range(2)], 1) * .0062; o += st(sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in ((60, .4, 0), (120, 1., 1.), (180, .3, 2.), (240, .25, .4))) * .0019 * (1 + .15 * drift(26, .4))); g = rng(27); s = np.zeros(N)
    for k in range(60): put(s, .28 + .5 * k, ring([1850 * (1, .86)[k % 2], 3300, 5100], [.004, .003, .0015], [1, .6, .4], .03, g) + .8 * ring([410 * (1, .92)[k % 2]], [.010], [1], .03, g), g.uniform(.85, 1.))
    c = place(nz(s), (.7, 2.6, 2.35), 3., .6); return o + (c * .5 + conv(c, ROOM) * .6) * .016

# ---------------------------------------------------------------- the evening: wind, flakes, town, chime, the lights on the rail
def evening():
    o = new(); gust = np.exp(.38 * drift(11, .13, WN) + .14 * drift(12, .5, WN)); gust /= gust.mean()
    for k in range(2):
        a = noise(WN, 30 + k, band(70, 330, 1)) * gust * .60 + noise(WN, 32 + k, band(300, 1000, 1)) * gust ** 1.7 * .17 + noise(WN, 34 + k, band(38, 130, 1)) * .42 * (1 + .2 * drift(36, .07, WN))                    # wide low wind; the town, far off
        a += noise(WN, 38 + k, band(4800, 10500, 1)) * flut(WN, 40 + k, 14, 140, 1.05) * .050 * gust ** .5; o[:, k] = warp(a) * .0125                                                                                              # flakes settling
    g = rng(44); f = np.zeros(WN); [put(f, a, ring([g.uniform(4200, 9000)], [g.uniform(.0006, .002)], [1], .012, g), g.uniform(.2, 1.)) for a in np.sort(g.uniform(3.4, 26., 420))]; o += np.stack([warp(np.roll(f, 9100 * k)) for k in range(2)], 1) * .0042 * st(OPEN)
    s = np.zeros(WN)                                                                                                                                                                                                        # the neighbour's wind chime: in B flat like the carol; its last touch is caught by the slow motion and sinks
    for a, k, l in ((5.42, 2, .8), (5.60, 0, .6), (5.98, 3, 1.), (6.31, 1, .5), (9.16, 3, .75), (9.37, 4, 1.), (15.62, 1, .7), (15.90, 4, .5)): f0 = 2 * TONIC * 2 ** ((0, 2, 4, 7, 9)[k] / 12.); put(s, np.interp(a, FR, TR['tau'][:, 1]), ring([f0, f0 * 2.756, f0 * 5.404], [.95, .34, .09], [1, .38, .15], 3.2, g, .0008), l)
    c = place(warp(s), (-14.5, 1.5, 2.8), 10., lo=5.); o += (c * .6 + conv(c, YARD) * .5) * .0085
    q = np.clip(t - 13.7, 0, None); e = ss(0, .35, q) * (1 - ss(1.35, 1.9, q)) + .9 * ss(2.15, 2.4, q) * (1 - ss(2.7, 3.3, q)); h = sum(a * np.sin(2 * np.pi * f * (t + .0004 * np.sin(2 * np.pi * .4 * t)) + f) for f, a in ((233.1, .6), (277.2, .8), (311.1, 1.), (370, .9), (466.2, .6), (622, .25), (740, .2))) * e     # a freight train miles away
    c = place(filt(h, band(200, 620, 1)), (90, 60, 5), 100.); o += (c * .4 + conv(c, YARD) * .8) * .0016
    x = np.clip(EYE[:, 0], *W.RAIL_SPANS[0]); d = np.sqrt((EYE[:, 0] - x) ** 2 + (EYE[:, 1] - W.RAIL_Y) ** 2 + (EYE[:, 2] - W.RAIL) ** 2); b = np.sin(2 * np.pi * 60 * t); hum = .5 * b + np.sin(2 * np.pi * 120 * t + .5) + .55 * np.sin(2 * np.pi * 240 * t) + .4 * np.sin(2 * np.pi * 360 * t + 1) + .3 * np.sin(2 * np.pi * 480 * t) + .22 * np.sin(2 * np.pi * 600 * t) + noise(N, 48, band(1500, 5000, 1)) * np.abs(b) ** 6 * .22
    o += st(hum * .0062 / (1 + (d / .30) ** 2) * (1 + .12 * drift(49, 2.)) * SLOW ** .5); return o * st(MUTE)

# ---------------------------------------------------------------- the cat: paws, purr, breath, heart, voice
F3P = {s: TR['w' + s].reshape(-1, 3) for s in 'LR'}
def side(a):
    """Which fore paw came to rest at time a: the one that moved just before and is still just after (-1 left, 1 right)."""
    sc = []
    for s in 'LR': p = np.stack([np.interp(a + np.array([-.045, -.005, .005, .045]), F3, F3P[s][:, k]) for k in range(3)], 1); sc.append(np.linalg.norm(p[1] - p[0]) - np.linalg.norm(p[3] - p[2]))
    return -1 if sc[0] > sc[1] else 1
def gapto(S, a): n = S[:, 0][S[:, 0] > a + 1e-6]; return n[0] - a if len(n) else 9.
def paws():
    o = new(); S = TR['steps']; g = rng(5)
    for j, (a, k) in enumerate(S):
        k = int(k); s = side(a) if j == 0 or a - S[j - 1, 0] > .06 else -s; run = BOLT < a < CUE['steps_up']; twin = j > 0 and a - S[j - 1, 0] < .045; add(o, a, paw(k, g, a), g.uniform(.85, 1.1) * (1.45 if run else 1.) * (1.25 if twin else .9 if gapto(S, a) < .045 else 1.), .30 * s)
        nx = S[S[:, 0] > a + .06][:, 0]; gap = nx[0] - a if len(nx) else 9; trot = CUE['trot'] < a < CUE['orn'] - .1
        if run: h = a + .11                                                                                                                 # gallop: fore, fore, hind, hind, flight; the same .11 s as the hind prints of the track
        elif trot: h = a + gap + .030                                                                                                         # trot: the hind paw drops into the print half a stride on, a shade after the other fore paw
        elif a in S[:, 0][(S[:, 0] >= CUE['rail_on'] - .05) & (S[:, 0] < CUE['rail_on'] + .02)] or abs(a - LAND) < .04: h = a + .085         # up on the rail, down in the powder: the hind legs follow
        elif .08 < gap < .45 and a < CUE['hoard']: h = a + gap * .52                                                                         # walk: four even beats
        else: continue
        add(o, h, paw(k, g, a), (1. if run else .50) * g.uniform(.8, 1.05), .16 * s)
    return o
def purr(a, b, seed, lev):
    """Glottal pulses some 25 times a second, on the in-breath (quicker, brighter) and the out-breath (slower, rounder)."""
    n = int((b - a) * SR); g = rng(seed); x = np.zeros(n); y = np.zeros(n); at = 0.; q = ax(.036); kern = lambda fs, d: nz(sum(a_ * np.sin(2 * np.pi * f * q + p) * np.exp(-q / d_) for f, a_, p, d_ in fs) * (1 - np.exp(-q / .0012)))
    kin = kern(((96, .6, 0, .012), (212, 1., .4, .008), (395, .8, 1.1, .006), (720, .45, 2., .004), (1350, .30, .3, .0025)), 1); kout = kern(((82, 1., 0, .014), (165, 1., .6, .010), (300, .65, 1.4, .007), (560, .28, 2.2, .004)), 1); out = False
    while at < (b - a) - .05:
        d = g.uniform(1.0, 1.15) if out else g.uniform(.78, .90); r = 23.6 if out else 26.4; z = 0.
        while z < d and at + z < b - a - .04: e = float(ss(0, .16, z / d) * (1 - ss(.80, 1., z / d))) * g.uniform(.82, 1.08); put(x, at + z, kout if out else kin, e * (1. if out else .8)); put(y, at + z, burst(.03, 350, 2600 if out else 4200, g, .003, .008), e * (.10 if out else .17)); z += 1 / (r * (1 + .05 * np.sin(np.pi * z / d)) * g.uniform(.975, 1.025))
        at += d + .05; out = not out
    return (x + y) * lev
def puff(o, g, a, d, lev, out=True, sharp=False, low=1.):
    n = int(d * SR); f = (lambda f: band(300 * low, 1300 * low, 1)(f) + .40 * band(1300 * low, 2400 * low, 2)(f)) if out else (lambda f: .6 * band(700, 2100, 1)(f) + .7 * band(2300, 4600, 2)(f)); x = noise(n, sd(g), f) * (hump(n, .10, .55) if sharp else hump(n, .30, .6)) ** 1.4; add(o, a, x * (1 + .25 * np.clip(noise(n, sd(g), band(20, 90, 1)), -2, 2)), lev)
def cat():
    o = new(); g = rng(31); add(o, 0, purr(0, 2.3, 7, 1.) * (1 - ss(1.15, 2.1, ax(2.3))), .085); b = CUE['hoard'] + .23; x = purr(b, 30., 9, 1.); q = np.arange(len(x)) / SR; add(o, b, x * ss(0, .5, q), .105)
    for a in CUE['sniffs']: puff(o, g, a, .085, .030, False, True); puff(o, g, a + .075, .05, .010, True)
    for a, s, d in CUE['breaths']:
        sl = float(np.interp(a + d / 2, t, SLOW)); run = BOLT < a < 26.9; puff(o, g, a, d, (.0125 if run else .0072) * s ** 1.3, True, False, max(.45, sl ** .4))
        if run: puff(o, g, a - .17, .15, .0075 * s, False)
    puff(o, g, LEAP - .30, .24, .011, False); puff(o, g, LIGHTS + .10, .17, .042, False, True); puff(o, g, LIGHTS + .60, .30, .010, True); puff(o, g, BOLT - .04, .13, .040, True, True); puff(o, g, LAND + .01, .16, .024, True, True); puff(o, g, 27.25, .30, .011); puff(o, g, 27.80, .36, .009); puff(o, g, 28.98, .75, .010)
    n = int(.36 * SR); z = np.linspace(0, 1, n); f = (430 + 330 * ss(.15, .95, z) - 30 * np.sin(np.pi * z)) * (1 + .010 * noise(n, 61, band(20, 90, 1))); tr = 1 - .75 * (1 - ss(.45, .75, z)) * (.5 + .5 * np.sin(2 * np.pi * 27 * z * .36)) ** 1.5; m = ss(.05, .30, z)                      # "mrrp?" with a rolled start, the mouth opening
    x = voice(f, ((620, 260, 1.), (1550, 320, .15 + .60 * m), (2900, 500, .05 + .25 * m)), n, 62, .9, .10) * tr * hump(n, .10, .22) * (.55 + .45 * m); add(o, CUE['orn'] - .45, nz(x), .115); return o + heart()
def heart():
    o = new(); g = rng(8)
    def beat(a, l, s=1.):
        for off, f, k in ((0, 62, 1.), (.105 / s, 78, .62)): q = ax(.30 / s); ph = 2 * np.pi * np.cumsum(f * s * (1 + .9 * np.exp(-q * s / .018))) / SR; x = np.tanh(2.2 * np.sin(ph) * np.exp(-q * s / .045) * (1 - np.exp(-q / .003))); add(o, a + off, x + .10 * burst(len(q) / SR, 90, 420, g, .003, .016), l * k * .20)
    a = LIGHTS + .22
    while a < BOLT + .05: z = (a - LIGHTS) / (BOLT - LIGHTS); beat(a, .35 + .65 * ss(0, .5, z)); a += 1 / (2.7 + 1.9 * z)
    while a < BOLT + 1.: beat(a, .5 * (1 - (a - BOLT) / 1.05)); a += .21
    a = 27.62
    while a < 29.3: z = (a - 27.62) / 1.7; beat(a, .35 * (1 - z) ** .8); a += .235 + .20 * z
    for a in (LEAP + .44, LEAP + 1.60): beat(a, .75, .42)
    return o

# ---------------------------------------------------------------- the things that happen
def clacks():
    """The moments the swinging flap passes its magnet: (time, angular speed there)."""
    f = TR['flap'].ravel(); j = np.where((f[1:] * f[:-1] < 0) & (np.abs(f[1:] - f[:-1]) > 1e-3))[0]; return [(F3[i] + (F3[i + 1] - F3[i]) * f[i] / (f[i] - f[i + 1]), abs(f[i + 1] - f[i]) / (F3[i + 1] - F3[i])) for i in j]
def clack(g, v): return nz(ring(np.array([920, 1690, 2580, 4050, 6100]) * g.uniform(.98, 1.02), [.011, .008, .006, .004, .002], [1, .8, .7, .45, .3], .12, g) + .9 * np.pad(thump(g, 235, .014), (0, 0))[:int(.12 * SR)] + np.pad(burst(.02, 1200, 7000, g, .0001, .002), (0, int(.10 * SR))) * .8 * min(1, v / 8))
def flap():
    s = np.zeros(N); g = rng(33); f = np.abs(TR['flap'].ravel()); top = f.max()
    for a, v_ in clacks():
        l = .62 * (v_ / 14.) ** .85; put(s, a, clack(g, v_), l)
        if v_ > .3: z = .010; [put(s, a + (z := z + g.uniform(.009, .017)), clack(g, 2.), l * .22 * .6 ** k) for k in range(4)]                                                         # it chatters on the magnet
    for lo, hi in ((0, 15), (15, 30)):
        m = (F3 > lo) & (F3 < hi); a0 = F3[m][np.argmax(f[m] > .012)]; a1 = F3[m][np.where(f[m] > .998 * f[m].max())[0][-1]]; n = int((a1 - a0) * SR); x = noise(n, sd(g), band(650, 4600, 1)) * flut(n, sd(g), 12, 90, .9) * hump(n, .12, .3); put(s, a0, nz(x), .10); put(s, a0, clack(g, 3.), .16); put(s, a0 + .012, nz(np.sin(2 * np.pi * np.cumsum(310 + 60 * noise(int(.3 * SR), sd(g), band(4, 30))) / SR) * np.clip(noise(int(.3 * SR), sd(g), band(25, 70)), 0, 3) * hump(int(.3 * SR), .1, .6)), .05)   # forehead on the panel, fur along its edge, the hinge
    return place(s, (W.FLAP['x'], .02, W.FLAP['z0'] + .10), .75, .6, 1., .60, False)
def events():
    o = flap(); g = rng(77); U = CUE['jump_up']; L = CUE['rail_on']; add(o, 1.32, rustle(.50, g), .032, -.1); add(o, 1.98, rustle(.42, g), .040, .2)                                       # out of the blanket
    for k in range(7): add(o, U - .035 + .009 * k + g.uniform(0, .004), ring([g.uniform(1900, 5200)], [.0022], [1], .02, g), .07 * g.uniform(.4, 1.), g.uniform(-.3, .3))                      # claws scrape the deck
    add(o, U - .03, burst(.12, 900, 4200, g, .012, .028), .075); add(o, U, wood((126, 214, 371, 602), .045, g), .16); add(o, L - .20, burst(.16, 300, 1200, g, .07, .06), .02)
    for a, l in ((L - .03, .8), (L, 1.), (L + .085, .8)): add(o, a, wood((118, 203, 340, 575), .085, g), .20 * l); add(o, a, nz(sum(np.pad(wood((f, f * 2.2, f * 3.4, f * 5), .06, g, (1, .5, .2, .1)), (int(z * SR), int(.02 * SR) - int(z * SR))) for f, z in ((262, 0), (281, .003), (301, .007), (247, .012)))), .10 * l, -.1); add(o, a, grains(.05, 7, g, 3600, .3, d=(.001, .0026)), .06, .1)   # the rail, its balusters, claws
    sh = np.zeros(WN); d = np.interp(LEAP, FR, TR['tau'][:, 1]); q = ax(.9); put(sh, d, nz(noise(len(q), 81, band(800, 5000, 1)) * flut(len(q), 82, 15, 120, 1.) * ss(0, .06, q) * np.exp(-q / .20)), .55); put(sh, d + .05, grains(.6, 190, g, 3000), .30); put(sh, d + .12, burst(.4, 120, 700, g, .03, .08), .5); add(o, 0, warp(sh), .17, .05)                                                                    # snow off the rail, falling into the shrubs: slowed with everything else
    for a, l in ((LEAP - .012, .8), (LEAP + .012, 1.)): add(o, a, nz(wood((112, 196, 330, 560), .075, g) + np.pad(snow(g, 1.6, .7, 1.4), (0, int(.3 * SR)))[:int(.3 * SR)] * .9), .24 * l, g.uniform(-.2, .2)); add(o, a, grains(.03, 9, g, 3800, .3, d=(.001, .0026)), .10)      # push-off
    x = np.zeros(int(1.6 * SR)); q = ax(.6); put(x, 0, np.sin(2 * np.pi * np.cumsum(54 + 78 * np.exp(-q / .040)) / SR) * np.exp(-q / .105) * (1 - np.exp(-q / .0012)), 1.); put(x, 0, burst(.5, 80, 420, g, .0015, .085), 1.05); put(x, 0, burst(.25, 400, 1900, g, .001, .030), .34); put(x, 0, snow(g, 3., .15, .8), .40); add(o, LAND, nz(x), .78)                       # whump
    n = int(1.5 * SR); z = np.linspace(0, 1, n); add(o, LAND + .015, nz(noise(n, 83, band(1300, 6000, 1)) * flut(n, 84, 10, 110, .9) * (1 - z) ** 3.2 * ss(0, .03, z)), .115); add(o, LAND + .03, grains(1.2, 260, g, 3600), .075, -.2); add(o, LAND + .06, grains(1.3, 200, g, 4200), .06, .3)                                                          # the spray comes down
    for a, l in ((CUE['pat1'], .85), (CUE['pat2'], 1.)): add(o, a, glass(g, .024, .62), .19 * l, .12); add(o, a + .001, pad(g, 1.4), .035, .1); add(o, a + .014, glass(g, .012, .75, 1.01), .055 * l, .15); add(o, a + .02, snow(g, .4, .2, .8), .028, .1)
    B = CUE['bat']; add(o, B, glass(g, .050, .82), .34, .15); add(o, B + .002, snow(g, .9, .3, .7), .10, .1); r = np.linalg.norm(np.gradient(TR['orn'][:, 1], axis=0), axis=1) * 30; r = r * (FR >= B - .02) * (FR < CUE['pick'] - .12); r = tk(r / r.max()) * (t > B) * (1 - ss(CUE['roll_end'] - .06, CUE['roll_end'], t)); i0, i1 = int(B * SR), int(CUE['roll_end'] * SR); rr = r[i0:i1]; n = len(rr)
    add(o, B + .24, glass(g, .020, .7), .10, .2); s = noise(n, 85, band(1200, 5600, 1)) * flut(n, 86, 14, 120, .8) * (.75 + .25 * np.sin(np.cumsum(rr) * 6.5 / SR / W.ORN_R * r.max())) * rr ** .55; add(o, B, nz(s), .085, .2); cs = np.cumsum(rr ** .6); [add(o, B + a, glass(g, g.uniform(.004, .010), .7, g.uniform(.96, 1.04)), .030 * (.35 + .65 * rr[min(int(a * SR), n - 1)]) * g.uniform(.4, 1.), .22) for a in np.interp(np.sort(g.uniform(.12, .97, 26)), cs / cs[-1], np.arange(n) / SR)]    # it rolls, slower and slower
    P = CUE['pick']; add(o, P, nz(ring([4650, 6480, 9200], [.010, .006, .003], [1, .7, .4], .06, g)), .085); add(o, P + .034, nz(ring([5100, 7300], [.006, .004], [1, .6], .05, g)), .045); add(o, P + .002, glass(g, .030, .5, 1.02), .040); add(o, P - .10, snow(g, .7, .2, .8), .035)                                                                            # teeth on the cap
    for a, l, p in ((BOLT, 1., -.2), (BOLT + .045, .8, .3), (BOLT + .10, 1., .1), (BOLT + .19, .7, -.3)): add(o, a, nz(np.pad(snow(g, 2.2, .55, 1.6), (0, 2400)) + .7 * np.pad(burst(.18, 80, 500, g, .002, .04), (0, int(.34 * SR) + 2400 - int(.18 * SR)))), .20 * l, p)
    n = int(.42 * SR); add(o, BOLT + .02, nz(noise(n, 87, band(900, 5200, 1)) * flut(n, 88, 25, 160, .9) * hump(n, .1, .6)), .09); H = CUE['hoard']                                                                                                                                                                       # the spin throws snow
    for a, l, tu, d, p in ((0, 1., 1., .085, -.10), (.004, .6, 1.17, .070, -.05), (.082, .62, .93, .075, .05), (.085, .4, 1.21, .06, .1), (.19, .20, 1.08, .05, 0), (.47, .10, .95, .04, -.1)): add(o, H + a, glass(g, d, .55, tu), .15 * l, p)                                                                                       # glass against glass
    add(o, CUE['bed'] + .02, rustle(.34, g), .040, .1); add(o, H + .08, rustle(.52, g), .062, -.15); add(o, H + .30, rustle(.42, g, 160, 1500), .050, .2); add(o, 29.0, rustle(.5, g, 160, 1300), .022, 0); return o
def rush():
    """Air in the ears: louder and brighter with speed; and the swish of quick turns of the head."""
    o = new(); vv = tk(v, 1.6); ww = tk(np.minimum(w, 1500), 1.); real = vv / np.maximum(SLOW, .13); sl = gaussian_filter1d(np.where(SLOW < .9, 1., 0.), .10 * SR); hush = .30 + 1.05 * np.exp(-((t - LEAP - .14) / .24) ** 2) + .85 * ss(LAND - .81, LAND - .06, t)      # push-off, a deep hush, and the snow rushing up
    for k in range(2):
        for f, s in ((90, 0), (180, 1), (360, 2), (720, 3), (1440, 4), (2900, 5), (5800, 6)):
            n = noise(N, 300 + 10 * k + s, band(f * .7, f * 1.4, 2)) * flut(N, 600 + 10 * k + s, 1.5 + f / 400, 9 + f / 90, .50 if f < 1000 else .34); fc = 160 + 260 * real; run = (real / 3.) ** 1.6 / (1 + (f / fc) ** 1.5) * (1 - .78 * sl); fl = f / .22; fly = sl * (real / 5.) ** 1.2 / (1 + (fl / 1450.) ** 2) * (1 + .30 * np.clip(drift(400 + 10 * k + s, 1.2), -2, 2)); swish = (ww / 700.) ** 1.6 / (1 + ((np.log2(f / 900.)) / 1.5) ** 2)
            o[:, k] += n * (np.minimum(run, 2.5) * .013 + np.maximum(fly, 0) * hush * .050 + np.minimum(swish, 2.2) * .009)
    q = np.clip((t - LEAP) / (LAND - LEAP), 0, 1); sub = np.sin(2 * np.pi * np.cumsum(46 - 10 * q) / SR) * ss(LEAP, LEAP + .35, t) * (1 - ss(LAND - .45, LAND, t)) * .045; return (o + st(sub)) * st(.45 + .55 * OPEN)

# ---------------------------------------------------------------- the startle: the car opposite, the dog behind the fence
def car():
    g = rng(64); x, y, h, _ = W.car(FR); pos = np.stack([x, y, np.full(900, .6)], 1); sp = tk(np.hypot(np.gradient(x), np.gradient(y)) * 30, 1.); on = LIGHTS; go = t - on; c = .30; z = np.zeros(N); put(z, on, nz(ring([640, 1180, 2100, 3300], [.012, .008, .005, .003], [1, .8, .6, .4], .08, g) + .8 * thump(g, 150, .02)[:int(.08 * SR)]), .75)                 # the relay
    n = int((c + .06) * SR); q = ax(c + .06); cr = 1 - .45 * (.5 + .5 * np.cos(2 * np.pi * 13. * q)); ph = 2 * np.pi * np.cumsum(395 * (1 + .12 * (cr - .8)) * (1 + .02 * noise(n, 65, band(20, 200, 1)))) / SR; put(z, on + .012, nz((sum(np.sin(k * ph + k) * k ** -.8 for k in range(1, 9)) + 1.3 * noise(n, 66, band(250, 2400, 1))) * cr ** 2 * ss(0, .012, q) * (1 - ss(c - .02, c + .06, q))), .62)                # the starter grinds through four compressions
    rpm = 780 + 1500 * ss(c - .04, c + .13, go) * np.exp(-np.clip(go - c - .16, 0, None) / .32) + 900 * ss(.7, 1.9, go) + 950 * ss(2.0, 3.7, go) - 1050 * ss(3.75, 3.95, go) + 700 * ss(4.0, 6.5, go); rpm *= 1 + .012 * drift(67, 5.); fire = 2 * np.pi * np.cumsum(rpm / 30.) / SR; j = 1 + .22 * np.clip(noise(N, 68, band(6, 60, 1)), -2, 2)
    e = sum(np.sin(k * fire / 2 + (k * k) % 7) * a * ((k % 2 == 0) + .30 * (k % 2)) for k, a in ((1, .7), (2, 1.), (3, .8), (4, .95), (5, .6), (6, .75), (7, .45), (8, .6), (10, .42), (12, .34), (14, .22), (16, .20), (20, .13), (24, .10), (30, .06))) * j; e = np.tanh(e * .7) + noise(N, 69, band(180, 1900, 1)) * (.55 + .45 * np.sin(fire)) ** 2 * .42; e = filt(e, band(105, 7000, 1)) * 1.35; load = .55 + .45 * ss(900, 2400, rpm) + .8 * ss(c - .02, c + .08, go) * np.exp(-np.clip(go - c, 0, None) / .4)
    z += e * load * ss(c - .03, c + .05, go) * .26; ty = noise(N, 70, band(450, 2600, 1)) * flut(N, 71, 22, 190, .7) * np.clip(sp / 4.2, 0, 1) ** .8 * .17; z += ty; a = on + .35
    while a < 27.5: s = float(sp[int(a * SR)]) / 4.2; f = g.uniform(900, 2100); put(z, a, squeak(g, g.uniform(.05, .13), f, f * g.uniform(.9, 1.35)), .17 * min(1, s * 1.5) * g.uniform(.3, 1.)); a += g.exponential(.045 + .10 * (1 - min(1, s)))      # tyres on packed snow
    z = filt(z, band(30, 3000, 2)) * (1 + 1.1 * (1 - ss(.45, 1.1, go))); far = tk(np.linalg.norm(pos - E, axis=1), 4); dry = place(z, pos, 13., lo=5.) * st(np.minimum(1, 15. / far) ** 1.3 * (1 - .42 * ss(BOLT, BOLT + .8, t)) * (1 - .75 * ss(24.6, 27.4, t))); return (dry + echoes(z, pos, .10) * st(1 - .8 * ss(24.6, 27.4, t)) + conv(dry, YARD) * .22) * .30     # it is loudest as it catches; the houses close behind it
def dog():
    g = rng(90); s = np.zeros(N)
    for i, a in enumerate(CUE['barks']):
        d = g.uniform(.17, .23); n = int(d * SR); q = np.linspace(0, 1, n); f = g.uniform(205, 235) * (.72 + .62 * np.sin(np.pi * np.clip(q, 0, 1) ** .62) ** 1.2) * (1 + .055 * noise(n, sd(g), band(45, 260, 1))); x = voice(f, ((560, 200, 1.), (1080, 260, .85), (2250, 450, .42), (3400, 700, .18)), n, sd(g), .35, .30); x *= 1 + .45 * np.sin(np.pi * np.cumsum(f) / SR)
        x = np.tanh(x * .8) * (1 - np.exp(-q * d / .005)) * (1 - ss(.45, 1., q)) ** 1.3; put(s, a, nz(x), g.uniform(.85, 1.) * (1 - .45 * float(ss(BOLT - .2, BOLT + 1.4, a)))); m = int(.10 * SR); put(s, a + d * .9, nz(noise(m, sd(g), band(300, 1800, 1)) * hump(m, .2, .7)), .05)                                                # the bark, and the air after it
    s = filt(s, lambda f: .35 + .65 / (1 + (f / 1900.) ** 2)); dry = place(s, W.DOG, 9., lo=3.); return (dry + echoes(s, W.DOG, .22) + conv(dry, YARD) * .25) * .55
def street(): z = ss(LIGHTS, LIGHTS + .9, t) * (1 - ss(BOLT - .2, BOLT + .3, t)); return car() + dog() + st((np.sin(2 * np.pi * 41 * t) + .6 * np.sin(2 * np.pi * 43.3 * t) + .22 * np.sin(2 * np.pi * 87 * t)) * z * .020)

GAIN = 1.25
if __name__ == '__main__':
    out = sys.argv[1]; own = lambda x: x + conv(x, ROOM) * st(IN) * .22 + conv(x, YARD) * st(OPEN) * .06; stems = dict(room=inside(room()), carol=inside(carol() * .056), evening=outside(evening()), paws=own(paws()), cat=own(cat()), events=own(events()), rush=rush(), street=outside(street())); mix = sum(stems.values()) * st(FADE)
    mix = mix * GAIN; pk = np.abs(mix).max(1); lim = .92; g = np.minimum(1, lim / np.maximum(pk, 1e-9)); g = gaussian_filter1d(minimum_filter1d(g, int(.012 * SR)), .004 * SR); mix = mix * st(g); mix = np.tanh(mix * 1.05) / 1.05
    print('peak %.3f  rms %.4f  strongest limiting %.2f' % (np.abs(mix).max(), np.sqrt((mix ** 2).mean()), g.min()))
    for k, x in stems.items(): print('%-9s rms %.4f  peak %.3f' % (k, np.sqrt((x ** 2).mean()), np.abs(x).max()))
    d = rng(1).triangular(-1, 0, 1, mix.shape) / 32767; y = (np.clip(mix * .97 + d, -1, 1) * 32767).astype('<i2'); F = wave.open(out, 'wb'); F.setnchannels(2); F.setsampwidth(2); F.setframerate(SR); F.writeframes(y.tobytes()); F.close()
    if len(sys.argv) > 2: np.savez(sys.argv[2] + '/stems.npz', **{k: x.astype(np.float32) for k, x in stems.items()})
