"""Music for Retriever View: a quiet fingerpicked autumn tune, computed from scratch.

No samples and nobody else's song: plucked strings (Karplus-Strong), a soft whistle and a
warm pad, written out below as notes. It is mixed low, as a background.
Needs only NumPy; run with Blender's own Python so that nothing has to be installed:
    blender -b --factory-startup -P src/retriever_audio.py -- OUT.wav
"""
import math
import sys
import wave

import numpy as np

SR, SECONDS = 48000, 30.
LEVEL = .22                       # peak of the finished track (1 = full scale): background music
BEAT = 60/168                     # an eighth note in 6/8; a bar is six of them (2.14 s), fourteen bars in all
NOTE = {n: i for i, n in enumerate(('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'))}


def hz(name):
    return 440*2**((NOTE[name[:-1]] + 12*(int(name[-1])-4) - 9)/12)


def pluck(f, seconds, rng, bright=.5):
    """A plucked string: a burst of noise going round a delay line that loses its highs."""
    n = int(seconds*SR)
    period = max(2, int(round(SR/f)))
    line = rng.uniform(-1, 1, period)
    line = np.convolve(line, np.ones(3)/3, 'same')*bright + line*(1-bright)*.5
    out = np.empty(n)
    for start in range(0, n, period):                # one trip round the string at a time
        m = min(period, n-start)
        out[start:start+m] = line[:m]
        line = .996*.5*(line + np.roll(line, -1))
    return out*np.minimum(1, np.arange(n)/(SR*.002))


def whistle(f, seconds, vibrato=5.2):
    n = int(seconds*SR)
    t = np.arange(n)/SR
    ph = 2*np.pi*np.cumsum(f*(1 + .004*np.sin(2*np.pi*vibrato*t)*np.minimum(1, t/.25)))/SR
    env = np.minimum(1, t/.07)*np.minimum(1, (seconds-t)/.18)
    return (np.sin(ph) + .22*np.sin(2*ph) + .06*np.sin(3*ph))*env


def pad(notes, seconds):
    n = int(seconds*SR)
    t = np.arange(n)/SR
    env = np.minimum(1, t/.6)*np.minimum(1, (seconds-t)/.8)
    return sum(np.sin(2*np.pi*hz(k)*t*(1+d)) for k in notes for d in (-.0015, .0015))*env/len(notes)


# G major, a falling line in the bass: G, Em, C, D ... ending at home on G.
CHORDS = ['G', 'G', 'Em', 'Em', 'C', 'C', 'D', 'D', 'G', 'Em', 'C', 'D', 'G', 'G']
SHAPES = {'G': ('G2', 'D3', 'G3', 'B3', 'D4', 'G4'), 'Em': ('E2', 'B2', 'E3', 'G3', 'B3', 'E4'),
          'C': ('C3', 'G3', 'C4', 'E4', 'G4', 'C5'), 'D': ('D3', 'A3', 'D4', 'F#4', 'A4', 'D5')}
PICK = (0, 2, 3, 4, 3, 2)          # which string on each eighth of the bar
# The tune: (bar, eighth, length in eighths, note). It waits for the dog to set off, and rests on the last bar.
TUNE = [(2, 0, 3, 'B4'), (2, 3, 3, 'D5'), (3, 0, 4, 'E5'), (3, 4, 2, 'D5'), (4, 0, 3, 'C5'), (4, 3, 3, 'E5'),
        (5, 0, 6, 'G5'), (6, 0, 3, 'F#5'), (6, 3, 3, 'E5'), (7, 0, 6, 'D5'), (8, 0, 3, 'B4'), (8, 3, 3, 'D5'),
        (9, 0, 4, 'G5'), (9, 4, 2, 'E5'), (10, 0, 3, 'E5'), (10, 3, 3, 'C5'), (11, 0, 3, 'D5'), (11, 3, 3, 'A4'),
        (12, 0, 6, 'G4'), (13, 0, 6, 'B4')]


def music():
    rng = np.random.default_rng(10)
    n = int(SECONDS*SR)
    mix = np.zeros((n + SR*4, 2))

    def put(x, t, gain, pan):
        i = int(t*SR)
        mix[i:i+len(x), 0] += x*gain*math.sqrt(.5*(1-pan))
        mix[i:i+len(x), 1] += x*gain*math.sqrt(.5*(1+pan))
    for bar, chord in enumerate(CHORDS):
        t0 = .35 + bar*6*BEAT
        last = bar == len(CHORDS)-1
        strings = SHAPES[chord]
        put(pad(strings[1:4], 6*BEAT + .9), t0, .16, 0.)
        if last:                                         # the last chord is strummed slowly and left to ring
            for k, s in enumerate(strings):
                put(pluck(hz(s), 3.2, rng), t0 + .07*k, .5, -.3 + .12*k)
            continue
        put(pluck(hz(strings[0]), 2.2, rng, .3), t0, .62, -.1)
        for e, s in enumerate(PICK):
            late = rng.normal(0, .006)                   # a player's hand is never quite on the grid
            put(pluck(hz(strings[1+s]), 1.5, rng), t0 + e*BEAT + late, .40*(1.15 if e in (0, 3) else .9)*rng.uniform(.85, 1.05), -.35 + .16*s)
    for bar, e, length, name in TUNE:
        put(whistle(hz(name), length*BEAT*.96), .35 + (bar*6 + e)*BEAT, .15, .18)
    # A small wooden room round it.
    k = int(.9*SR)
    tail = rng.normal(size=(k, 2))*np.exp(-np.arange(k)/(SR*.22))[:, None]
    tail[:int(.012*SR)] = 0
    wet = _reverb(mix, tail)
    mix = (mix + .0016*wet)[:n]
    t = np.arange(n)/SR
    mix *= (np.minimum(1, t/1.2)*np.minimum(1, (SECONDS-t)/2.2))[:, None]
    return mix*LEVEL/np.abs(mix).max()


def _reverb(x, tail):
    m = 1 << int(np.ceil(np.log2(len(x)+len(tail))))
    return np.stack([np.fft.irfft(np.fft.rfft(x[:, c], m)*np.fft.rfft(tail[:, c], m), m)[:len(x)] for c in range(2)], 1)


def write(path):
    y = music()
    dither = np.random.default_rng(1).triangular(-1, 0, 1, y.shape)/32767
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y+dither, -1, 1)*32767).astype('<i2').tobytes())
    print('music: %.3f s, peak %.3f, rms %.4f' % (len(y)/SR, np.abs(y).max(), math.sqrt((y**2).mean())), flush=True)


if __name__ == '__main__':
    write(sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else sys.argv[1])
