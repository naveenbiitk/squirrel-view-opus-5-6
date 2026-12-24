"""python check.py [BUILD_DIR] [sound]
Checks the baked performance with numbers, without Blender and without a single rendered frame: the eye stays clear of everything solid, every footfall sits on the
surface it claims, the cat moves like a cat, the paws really touch the ornament, the beats fall where the film says; and with `sound` as second argument (after audio.py BUILD/audio.wav BUILD) the sound is as long
as the picture, not clipped, and has an onset at every footfall. Ends with status 1 if a check fails."""
import sys, os, json, wave, numpy as np
import world as W
from pawpose import UPPER, FORE, METACARPAL, PAD, Paw
B = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)) + '/../build'; O = dict(np.load(B + '/track.npz')); C = json.load(open(B + '/cues.json')); FPS = 30; BAD = []
def say(ok, s):
    print(('ok    ' if ok else 'FAIL  ') + s); BAD.append(s) if not ok else None
def surface(x, y, kind):
    """Top of what a paw of the given step kind stands on, before the paw presses in."""
    rb = np.hypot(x - W.BED['x'], y - W.BED['y']); return {0: np.where(rb < .19, W.FLOOR + W.BED['pad'], np.where(rb < W.BED['r'], W.FLOOR + W.BED['rim'], W.FLOOR)), 1: W.FLOOR + W.deck_snow(x, y), 2: W.RAIL + W.rail_cap(x, y - W.RAIL_Y), 3: W.snow_z(x, y), 4: W.snow_z(x, y), 5: W.step_z(y) + W.step_snow(y)}[int(kind)]
e = O['eye'][:, 1]; R = O['R'][:, 1]; t = np.arange(900) / FPS; slow = O['slow'][:, 1]; x, y, z = e.T
# ---- the eye and the set
d = W.box_dist(e); say(d.min() > .05, 'eye to the nearest wall, post, rail board, door edge or step: never under %.1f cm (frame %d)' % (d.min() * 100, d.argmin()))
out = (y < -1.5 - 3 * W.STEP_D) | (x < W.PORCH[0]) | (x > W.PORCH[2]); st = (~out) & (y < -1.5) & (np.abs(x - W.DOOR['x']) < .8); rail = (np.abs(y - W.RAIL_Y) < .12) & (x < -1.9) & (z > 1.4) & ~out
g = np.where(out, z - W.snow_z(x, y), np.where(rail, z - W.RAIL - W.rail_cap(x, y - W.RAIL_Y), np.where(st, z - W.step_z(y) - W.step_snow(y), np.where(y < 0, z - W.FLOOR - W.deck_snow(x, y), z - W.FLOOR)))); air = (t > C['jump_up']) & (t < C['rail_on']) | (t > C['leap']) & (t < C['land'])
say(g.min() > .05, 'eye above the snow, deck, rail cap, step or floor below it: never under %.1f cm (frame %d)' % (g.min() * 100, g.argmin())); rb = np.hypot(x - W.BED['x'], y - W.BED['y']); inbed = (y > 0) & (rb < W.BED['r'] + .03)
say((z[inbed & (rb > .19)] > W.FLOOR + W.BED['rim'] + .05).all() and (z[inbed] > W.FLOOR + W.BED['pad'] + .06).all(), 'eye clears the bed: %.1f cm over the cushion at least, %.1f cm over the rim where it crosses it' % ((z[inbed] - W.FLOOR - W.BED['pad']).min() * 100, (z[inbed & (rb > .19)] - W.FLOOR - W.BED['rim']).min() * 100))
for name in ('flap_out', 'flap_in'):
    k = int(np.argmin(np.abs(y) + 9 * (np.abs(t - C[name]) > .4))); f = W.FLAP; say(abs(x[k] - f['x']) < f['w'] / 2 - .05 and f['z0'] + .05 < z[k] < f['z0'] + f['h'] - .05, '%s: eye crosses the door plane at frame %d, %.1f cm from the opening\'s sides, %.1f cm above its sill, %.1f cm under its top' % (name, k, (f['w'] / 2 - abs(x[k] - f['x'])) * 100, (z[k] - f['z0']) * 100, (f['z0'] + f['h'] - z[k]) * 100))
    m = np.abs(y) < .30; m &= np.abs(t - C[name]) < .6; th = O['flap'][:, 1]; H = np.array([W.DOOR['t'] / 2, f['z0'] + f['h']]); dv = np.stack([-np.sin(th), -np.cos(th)], 1); q = np.stack([y, z], 1) - H; u = np.clip((q * dv).sum(1), 0, f['h']); dd = np.linalg.norm(q - dv * u[:, None], axis=1)[m]     # the panel, hinged along the top of the opening, seen edge-on in the y-z plane
    say(dd.min() > .012, '%s: the swinging flap panel stays %.1f cm from the eye at least (it rides on the forehead: %.0f degrees open as the eye crosses)' % (name, dd.min() * 100, np.degrees(abs(th[k]))))
say(np.linalg.norm(O['orn'][:, 1] - e, axis=1).min() > W.ORN_R + .03, 'the ornament never comes nearer to the eye than %.1f cm (its radius is %.1f)' % (np.linalg.norm(O['orn'][:, 1] - e, axis=1).min() * 100, W.ORN_R * 100))
obst = [(*W.SNOWMAN, .34, 1.5), (*W.REINDEER, .30, 1.3), (W.YARD_TREE['x'], W.YARD_TREE['y'], W.YARD_TREE['r'], W.YARD_TREE['h'])] + [(cx, cy, .03, .7) for cx, cy in W.CANES] + [(sx, sy, sr, sh + .1) for sx, sy, sr, sh in W.SHRUBS]
do = np.min([np.where(z < h, np.hypot(x - cx, y - cy) - r, 9) for cx, cy, r, h in obst], 0); say(do.min() > .10, 'eye to snowman, reindeer, yard spruce, candy canes and shrubs (as upright cylinders): never under %.0f cm (frame %d)' % (do.min() * 100, do.argmin()))
# ---- the paw and the ornament
if os.path.exists(B + '/geo/paw.npz'):
    pw = Paw(B + '/geo/paw.npz', -1); gap = {}
    for name in ('pat1', 'pat2', 'bat'):
        k0 = int(round(C[name] * FPS)); gap[name] = min(float(np.linalg.norm(np.concatenate(pw.pose(*(O[q + 'R'][i, j] for q in 'wRefshc'))[:2]) - O['orn'][i, j], axis=1).min()) - W.ORN_R for i in range(k0 - 2, k0 + 3) for j in range(3))      # skin and claws of the right paw against the glass
    mv = np.linalg.norm(O['orn'][:int(C['pat1'] * FPS) - 1, 1] - O['orn'][0, 1], axis=1).max(); say(all(-.012 < g < .006 for g in gap.values()) and mv < 1e-4, 'the right paw meets the ornament: nearest skin or claw %+.1f mm from the glass at the first pat, %+.1f at the second, %+.1f at the hook (negative: pressed in); the ball does not stir before the first pat' % tuple(gap[k] * 1000 for k in ('pat1', 'pat2', 'bat')))
else: print('(no build/geo/paw.npz: paw against ornament not checked)')
# ---- footfalls
S = O['steps']; err = []; fl = 0
for ts, kind in S:
    want = {2: -.018, 3: -.085, 4: -.02}.get(int(kind), 0.); best = 9.
    for i in (min(int(round(ts * FPS)) + 1, 899), min(int(round(ts * FPS)) + 2, 899)):                            # one and two frames after the touch (in the gallop a paw is down for three), whichever paw it was
        for nm in 'LR':
            w = O['w' + nm][i, 1]; Rp = O['R' + nm][i, 1]; k = w + Rp[:, 0] * METACARPAL; p = k - np.array([0, 0, PAD]); q = float(p[2] - surface(p[0], p[1], kind)); best = q if abs(q - want) < abs(best - want) else best     # under the knuckle pads
    err.append(best)
err = np.array(err); [print('      step %.2f kind %d: %+.0f mm' % (S[i, 0], S[i, 1], err[i] * 1000)) for i in range(len(S)) if not (-.036 < err[i] < .022 if S[i, 1] in (0, 1, 5) else -.125 < err[i] < .004)]; snow = np.isin(S[:, 1], (2, 3, 4)); hard = ~snow
say((err[hard] > -.036).all() and (err[hard] < .022).all(), 'footfalls on floor, bed, deck and steps (%d): knuckle pads within %.1f mm of the surface just after the touch (the thin snow on deck and steps gives)' % (hard.sum(), np.abs(err[hard]).max() * 1000))
say((err[snow] < .004).all() and (err[snow] > -.125).all(), 'footfalls in snow (%d): pads %.1f to %.1f cm below the untrodden surface (rail cap ~2, powder up to 9 to 10, walk ~2)' % (snow.sum(), -err[snow].max() * 100, -err[snow].min() * 100))
P = O['prints']; pz = np.array([surface(p[1], p[2], 2 if p[5] == 1 else 3) for p in P]); say(len(P) > 60 and (P[:, 4] > 0).all() and (P[:, 4] < .13).all(), '%d prints, each pressed into existing snow (%.1f to %.1f cm deep; snow there %.1f cm at least)' % (len(P), P[:, 4].min() * 100, P[:, 4].max() * 100, np.where(P[:, 5] == 1, W.rail_cap(P[:, 1], P[:, 2] - W.RAIL_Y), W.snow_depth(P[:, 1], P[:, 2])).min() * 100))
dr = np.maximum(O['dL'][:, 1], O['dR'][:, 1]); say((dr > .03).sum() < 16 and np.percentile(dr, 99) < .04, 'a paw that stands is pulled off its place by a leg at full stretch on %d of 900 frames by more than 3 cm (most: %.1f cm at frame %d; landings, the sled, the steps)' % ((dr > .03).sum(), dr.max() * 100, dr.argmax()))
for nm in 'LR':
    r = np.linalg.norm(O['w' + nm] - O['h' + nm], axis=-1); u = np.linalg.norm(O['e' + nm] - O['h' + nm], axis=-1); f = np.linalg.norm(O['w' + nm] - O['e' + nm], axis=-1); say(r.max() < UPPER + FORE and np.abs(u / UPPER - 1).max() < .06 and np.abs(f / FORE - 1).max() < .06, 'leg %s: shoulder to carpus %.3f..%.3f m of %.3f; bones keep their length within %.1f %%' % (nm, r.min(), r.max(), UPPER + FORE, 100 * max(np.abs(u / UPPER - 1).max(), np.abs(f / FORE - 1).max())))
# ---- movement
v = np.r_[0, np.linalg.norm(np.diff(e, axis=0), axis=1)] * FPS / slow; an = np.r_[0, np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1)))]
def seg(a, b): return (t >= a) & (t < b)
rows = (('walk on the rail', C['walk'] + .3, C['rail_end'] - .3, .5, 1.4), ('trot across the lawn', C['trot'] + .4, C['orn'] - .5, 1.0, 2.4), ('sprint home', C['bolt'] + .5, C['steps_up'], 2.5, 6.5))
for name, a, b, lo, hi in rows: m = seg(a, b); say(lo < v[m].mean() < hi and v[m].max() < hi * 1.25, '%s: %.2f m/s mean, %.2f max (a cat: %.1f to %.1f)' % (name, v[m].mean(), v[m].max(), lo, hi))
def strides(a, b): return S[(S[:, 0] >= a) & (S[:, 0] < b), 0]
for name, a, b, lo, hi in (('rail walk', C['walk'], C['rail_end'], 1.2, 2.3), ('trot', C['trot'] + .2, C['orn'] - .3, 1.6, 3.0), ('gallop', C['bolt'] + .4, C['steps_up'], 2.4, 4.5)):
    ts = strides(a, b); f = ((len(ts) - 1) / 2) / (ts[-1] - ts[0] + 1e-9); dist = np.interp(ts[[0, -1]], t, np.cumsum(v * slow / FPS)); L = (dist[1] - dist[0]) / ((len(ts) - 1) / 2); say(lo < f < hi, '%s: %d fore footfalls, %.2f strides a second, stride %.2f m (expected %.1f to %.1f a second)' % (name, len(ts), f, L, lo, hi))
tj = C['rail_on'] - C['jump_up']; h = z[int(C['rail_on'] * FPS)] - z[int(C['jump_up'] * FPS)]; say(.3 < tj < .6, 'jump up to the rail: %.2f m up in %.2f s (take-off about %.1f m/s)' % (h, tj, np.hypot((h + 4.905 * tj * tj) / tj, 1.1 / tj)))
m = seg(C['leap'], C['land']); real = (slow[m] / FPS).sum(); drop = z[m][0] - z[m][-1]; reach = np.linalg.norm(e[m][-1, :2] - e[m][0, :2]); zz = e[m][:, 2]; tr = np.cumsum(slow[m]) / FPS; a2 = np.polyfit(tr[3:-3], zz[3:-3], 2)[0] * 2
say(abs(real - .655) < .03 and abs(a2 + 9.81) < .6, 'the leap: %.2f s on screen = %.3f s of real time, %.2f m out and %.2f m down, vertical acceleration %.2f m/s2 (free fall), %.1f m/s at the snow' % (C['land'] - C['leap'], real, reach, drop, a2, v[m][-2]))
acc = np.linalg.norm(np.gradient(np.gradient(e, 1 / FPS, axis=0), 1 / FPS, axis=0), axis=1) * ~seg(C['leap'] - .1, C['land'] + .05); say(np.percentile(acc, 99) < 60, 'eye acceleration outside the leap, at frame rate: 99th percentile %.0f m/s2, max %.0f at %.2f s' % (np.percentile(acc, 99), acc.max(), t[acc.argmax()]))
say(an.max() < 40, 'head turns %.0f degrees a frame at most (frame %d); over 20 in %d frames' % (an.max(), an.argmax(), (an > 20).sum()))
say((O['fst'] > 1.5).all() and (O['foc'] > .08).all() and (O['slit'] >= 1).all() and O['lid'].min() >= 0 and O['lid'].max() <= 1, 'focus %.2f..%.1f m, f-stop %.1f..%.0f, slit %.2f..%.1f, exposure %.1f..%+.1f stops; eyes shut on %d frames' % (O['foc'].min(), O['foc'].max(), O['fst'].min(), O['fst'].max(), O['slit'].min(), O['slit'].max(), O['ev'].min(), O['ev'].max(), (O['lid'][:, 1] >= .999).sum()))
# ---- framing, wide and vertical: is what the story hangs on inside the picture, and in the vertical film inside the part the apps leave free (not the top tenth, the bottom fifth, the right-hand eighth)?
def frame_xy(P, i, lens, sensor, tl):
    """Points P (world) in frame i -> picture coordinates, -1..1 across and up, for an equisolid lens."""
    c, s_ = np.cos(tl), np.sin(tl); Rc = R[i] @ np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]]); q = np.einsum('nji,nj->ni', Rc, P - e[i]); d = np.linalg.norm(q, axis=1); th = np.arccos(np.clip(-q[:, 2] / d, -1, 1)); r = 2 * lens * np.sin(th / 2) / (np.hypot(q[:, 0], q[:, 1]) + 1e-12); return q[:, 0] * r / (sensor[0] / 2), q[:, 1] * r / (sensor[1] / 2)
fr = lambda a, b: np.arange(int(a * FPS), int(b * FPS)); car = np.stack([*W.car(t)[:2], np.full(900, .72)], 1); wR = O['wR'][:, 1] + O['RR'][:, 1][:, :, 0] * .05
subj = (('the flap, when it is looked at', np.concatenate([fr(2.15, 2.30), fr(2.80, 3.10)]), np.tile([W.FLAP['x'], .02, .78], (900, 1))), ('the place to land, from the rail', fr(8.95, 9.5), np.tile([*W.LAND, float(W.snow_z(*W.LAND))], (900, 1))), ('the ornament in the snow', fr(C['orn'] + .2, C['pick'] - .25), O['orn'][:, 1]),
        ('the paw at the pats and the hook', np.concatenate([fr(C[k] - .04, C[k] + .07) for k in ('pat1', 'pat2', 'bat')]), wR), ('the headlights', fr(C['lights'] + .8, C['bolt'] - .15), car), ('the front door, in the sprint', fr(24.4, 25.5), np.tile([W.DOOR['x'], 0., W.FLOOR + 1.2], (900, 1))), ('the hoard', fr(C['hoard'] - .25, C['hoard'] + .1), np.tile(W.HOARD, (900, 1))))
print('\nframing: share of the frames in which it is in the picture / in the free part of a Short           wide      vertical')
for name, ii, Pt in subj:
    out = []
    for lens, sensor, tl, safe in ((21., (36., 20.25), 0., (-.96, .96, -.96, .96)), (17., (20.25, 36.), np.radians(5.), (-.96, .75, -.60, .80))):
        u, v_ = frame_xy(Pt[ii], ii, lens, sensor, tl); out += [np.mean((np.abs(u) < 1) & (np.abs(v_) < 1)), np.mean((u > safe[0]) & (u < safe[1]) & (v_ > safe[2]) & (v_ < safe[3]))]
    say(out[0] > .9 and out[2] > .9 and out[3] > .8, '%-34s wide %3.0f %%   vertical %3.0f %% in the picture, %3.0f %% in the free part' % (name, out[0] * 100, out[2] * 100, out[3] * 100))
# ---- beats
print('\nbeat                         film time   what the eye is doing there')
def where(i): return 'x %+.2f y %+.2f z %.2f  %.1f m/s' % (x[i], y[i], z[i], v[i])
for name, key in (('eyes begin to open', 'wake'), ('paws on the rim', 'rim'), ('through the flap, out', 'flap_out'), ('jump to the rail', 'jump_up'), ('on the rail', 'rail_on'), ('end of the rail', 'rail_end'), ('look down', 'look_down'), ('leap', 'leap'), ('landing', 'land'), ('trot', 'trot'), ('at the ornament', 'orn'), ('sniff', 'sniff2'), ('pat', 'pat1'), ('bat', 'bat'), ('in the mouth', 'pick'), ('headlights', 'lights'), ('bolt', 'bolt'), ('porch steps', 'steps_up'), ('through the flap, in', 'flap_in'), ('ornament on the hoard', 'hoard'), ('last look out', 'look_out'), ('eyes shut', 'shut')):
    print('%-28s %6.2f      %s' % (name, C[key], where(min(int(round(C[key] * FPS)), 899))))
say(z[int(C['rail_on'] * FPS) + 8] > W.RAIL + .15 and z[int(C['land'] * FPS) + 6] < .45 and y[int(C['flap_out'] * FPS) + 6] < 0 < y[int(C['flap_in'] * FPS) + 6] and (O['lid'][int(C['shut'] * FPS) + 2:, 1] > .99).all() and np.linalg.norm(O['orn'][-1, 1] - W.HOARD) < .002, 'beats: on the rail after rail_on, in the snow after land, outside after flap_out, inside after flap_in, ornament on the hoard at the end, eyes shut after shut')
# ---- sound
p = B + '/audio.wav'
if len(sys.argv) > 2 and sys.argv[2] == 'sound':
    w = wave.open(p); n, sr, ch = w.getnframes(), w.getframerate(), w.getnchannels(); a = np.frombuffer(w.readframes(n), '<i2').reshape(-1, ch) / 32768.; say(n == 30 * sr and ch == 2, 'sound: %d channels, %d Hz, %.3f s' % (ch, sr, n / sr)); pk = np.abs(a).max(); run = int(((np.abs(a[1:]) >= .9999) & (np.abs(a[:-1]) >= .9999)).sum())
    say(pk < .98 and run == 0, 'sound: peak %.3f of full scale, %d clipped samples in a row, rms %.4f' % (pk, run, np.sqrt((a ** 2).mean())))
    q = B + '/stems.npz'
    if not os.path.exists(q): say(False, 'sound: no stems.npz (run audio.py BUILD/audio.wav BUILD)')
    else:
        Z = np.load(q); key = [k for k in Z.files if 'paw' in k or 'step' in k]
        if key:
            s = np.abs(Z[key[0]]).sum(1) if Z[key[0]].ndim == 2 else np.abs(Z[key[0]]); env = np.log(np.convolve(s, np.ones(96) / 96, 'same') + 1e-4); d = np.r_[np.zeros(96), env[192:] - env[:-192], np.zeros(96)]     # how fast the stem's 2 ms envelope rises
            pk = np.nonzero((d > 1.) & (d >= np.r_[d[1:], 0]) & (d > np.r_[0, d[:-1]]))[0]; off = np.array([np.abs(pk - ts * sr).min() for ts in S[:, 0]]) / sr * 1000; ok = off < 6      # sharp onsets (the level nearly triples within 4 ms), and the nearest one to every touch
            ch = np.mean([np.abs(pk - q).min() < .006 * sr for q in np.random.default_rng(0).uniform(3, 27, 3000) * sr]); say(ok.mean() > .93, 'sound: %d of %d footfalls have a sharp onset in the paw stem within 6 ms (worst of those %.1f ms; a random moment has one %.0f %% of the time; a paw that lands on top of another one\'s crunch can hide)' % (ok.sum(), len(off), off[ok].max(), 100 * ch))
print('\n%d checks failed' % len(BAD) if BAD else '\nall checks passed'); sys.exit(1 if BAD else 0)
