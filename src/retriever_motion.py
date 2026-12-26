"""World-space footfalls and blocking in metres. No Blender dependency."""
import math
from functools import lru_cache
from typing import NamedTuple

FPS, FRAMES = 30, 900
CONTACT = 508 / FPS
RADIUS = .034
GRIP = (.274, 0., -.112)
PICK_PITCH = .82
PICK_REACH = .47
# Local shoulder/hip abscissa, stance width, height, cycle offset.
LEGS = [('front L', .285, .113, .57, 0.), ('front R', .285, -.113, .57, .5),
        ('hind L', -.39, .11, .55, .54), ('hind R', -.39, -.11, .55, .04)]
WALKS = ((2.3, 8.7, .51), (12.6, 15.7, .53), (17.3, 27.1, .49))
# The trunk in the dog's own vertical plane, (forward, up): the hips it bows
# about, the root of the neck in the chest, and the pivot of the skull.
HIPS = (-.39, .55)
NECK = (.224, .542)
SKULL = (.373, .746)
# A bow is a lean of the trunk: nose-down pitch, shift forward, lift of the hips.
# The nose stays wary of the pumpkin, so the weight hangs back from it. For the
# ball the chest goes down and forward between the forelegs, over the paws.
SNIFF_LEAN, SNIFF_HEAD, SNIFF_PITCH = (.085, -.034, 0.), (.419, .476), .80
PICK_LEAN = (.165, .032, .006)


def clamp(x):
    return max(0., min(1., x))


def smooth(a, b, t):
    u = clamp((t - a) / (b - a))
    return u*u*(3 - 2*u)


def window(a, b, c, d, t):
    return smooth(a, b, t) * (1 - smooth(c, d, t))


def glide(a, b, t):
    """Minimum-jerk ease. Heavy parts start and stop without a kink in the force."""
    u = clamp((t - a) / (b - a))
    return u*u*u*(10 - 15*u + 6*u*u)


def swell(a, b, c, d, t):
    return glide(a, b, t) * (1 - glide(c, d, t))


def progress(t, a, b, ramp):
    """Integral of a raised cosine velocity ramp, with a cruising interval."""
    elapsed = max(0., min(t - a, b - a))
    def ease(s):
        return .5 * (s - ramp / math.pi * math.sin(math.pi*s/ramp))
    if elapsed < ramp:
        dist = ease(elapsed)
    elif b - t < ramp:
        dist = b - a - ramp - ease(b - a - elapsed)
    else:
        dist = elapsed - .5*ramp
    return dist / (b - a - ramp)


def arc(u, p, q, r, s):
    """Cubic Bezier position and tangent. Heading stays continuous past -pi."""
    v = 1-u
    def axis(a, b, c, d):
        return (v**3*a + 3*v*v*u*b + 3*v*u*u*c + u**3*d,
                v*v*(b-a) + 2*v*u*(c-b) + u*u*(d-c))
    (x, dx), (y, dy) = map(lambda k: axis(*k), zip(p, q, r, s))
    yaw = math.atan2(dy, dx)
    if yaw > math.pi/2:
        yaw -= math.tau
    return x, y, yaw


HOME = (-1.58, 1.80)
PATCH = (3.13, .60)
FETCH = (3.18, -.74)
OUT = (HOME, (.02, 1.56), (1.74, .60), PATCH)
IN = (FETCH, (1.16, -.74), (-.51, -.12), HOME)


@lru_cache(maxsize=8192)
def route(t):
    if t < 3.9:
        heading = math.radians(-55)
        return *HOME, heading + (arc(0., *OUT)[2]-heading)*smooth(2.3, 3.9, t)
    if t <= 8.7:
        return arc(progress(t, 3.9, 8.7, .62), *OUT)
    if t < 13.8:
        return *PATCH, -.5*math.pi*smooth(12.6, 13.8, t)
    if t < 15.7:
        u = progress(t, 13.8, 15.7, .46)
        return arc(u, PATCH, (3.13, .15), (3.18, -.29), FETCH)
    if t < 19.0:
        return *FETCH, -.5*math.pi*(1 + smooth(17.3, 19., t))
    if t <= 25.:
        return arc(progress(t, 19., 25., .70), *IN)
    start = arc(1., *IN)[2]
    return *HOME, start + (math.radians(-142) - start)*smooth(25., 27.1, t)


def ground(x, y):
    if abs(x) <= .83 and -5.55 <= y <= 2.65:
        return .020
    if 3.305 <= x <= 5.955 and .01 <= y <= 2.29:
        return .008
    return 0.


def gait(t):
    for a, b, cycle in WALKS:
        if a - cycle <= t <= b + cycle:
            return (t-a)/cycle, window(a-.1, a+.4, b-.4, b+.1, t)
    return 0., 0.


def anchor(t, leg):
    x, y, yaw = route(t)
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = x + c*leg[1] - s*leg[2], y + s*leg[1] + c*leg[2]
    # Test the toe as well as the heel at the lip of the walk.
    z = max(ground(x+dx*c, y+dx*s) for dx in (-.035, 0., .085))
    return x, y, z+.050, yaw


def foot(t, leg):
    """Lock position AND yaw until toe-off, including the first/last stride.
    Return (x,y,z,yaw, toe pitch, in stance). Swing has zero end velocities.
    """
    for a, b, cycle in WALKS:
        if a-cycle <= t <= b+cycle:
            phase = (t-a)/cycle + leg[-1]
            duty = .58
            mid = a + (math.floor(phase)-leg[-1]+duty*.5)*cycle
            p, q = anchor(mid, leg), anchor(mid+cycle, leg)
            u = clamp((phase % 1 - duty)/(1-duty))
            if not u or p == q:
                return *p, 0., True
            w = u*u*(3-2*u)
            x, y, z, yaw = (i + w*(j-i) for i, j in zip(p, q))
            step = math.hypot(q[0]-p[0], q[1]-p[1])
            lift = math.sin(math.pi*u)**2
            z += (.079 * min(1., step/.41)**.5 + .012*min(1., step/.05))*lift
            return x, y, z, yaw, .39*lift*(1.35-2*u)*min(1., step/.25), False
    return *anchor(t, leg), 0., True


def trunk(p, lean):
    """Where a point (forward, up) of the standing dog goes when the trunk leans."""
    pitch, shift, lift = lean
    c, s = math.cos(pitch), math.sin(pitch)
    x, z = p[0]-HIPS[0], p[1]-HIPS[1]
    return HIPS[0] + x*c + z*s + shift, HIPS[1] + z*c - x*s + lift


def carry(skull, lean):
    """Length and elevation of the neck which holds the skull there."""
    base = trunk(NECK, lean)
    dx, dz = skull[0]-base[0], skull[1]-base[1]
    return math.hypot(dx, dz), math.atan2(dz, dx)


def target():
    """Compute the contact pose once from the same grip as the animated head."""
    x, y, yaw = route(CONTACT)
    c, s = math.cos(PICK_PITCH), math.sin(PICK_PITCH)
    reach = PICK_REACH + GRIP[0]*c + GRIP[2]*s
    height = RADIUS + GRIP[0]*s - GRIP[2]*c
    return (x + reach*math.cos(yaw), y + reach*math.sin(yaw), RADIUS), height


PICK_POINT, PICK_HEIGHT = target()
ROLL = (.68, -.16)
NECK_REST, NECK_UP = carry(SKULL, (0., 0., 0.))
SNIFF_NECK = carry(SNIFF_HEAD, SNIFF_LEAN)
PICK_NECK = carry((PICK_REACH, PICK_HEIGHT), PICK_LEAN)
SEARCH_NECK = (.91*NECK_REST, math.radians(32.5))


def beats(t):
    """Shares of the sniff and of the pickup in the (trunk, neck, face).

    Going down the neck leads and the shoulders follow. Coming up the forelegs
    push first and the head, with its ball, trails. All are 1 at the contact.
    """
    sniff = (swell(8.92, 9.84, 11.40, 12.22, t), swell(8.70, 9.66, 11.54, 12.50, t),
             swell(8.76, 9.58, 11.60, 12.56, t))
    # The last tenth of the way is the snatch, from a hover with open jaws.
    dive = .90*glide(15.50, 16.74, t) + .10*glide(16.60, CONTACT, t)
    pick = (glide(15.84, 16.90, t)*(1-glide(16.98, 17.70, t)),
            dive*(1-glide(17.02, 17.88, t)),
            glide(15.62, 16.80, t)*(1-glide(17.06, 17.96, t)))
    return sniff, pick


def bow(t):
    """The trunk's lean, the neck's (length, elevation), then beats()."""
    sniff, pick = beats(t)
    lean = [sniff[0]*a + pick[0]*b for a, b in zip(SNIFF_LEAN, PICK_LEAN)]
    # Weight rocks back onto the haunches before the forehand gives way.
    rock = swell(15.56, 15.82, 15.82, 16.16, t)
    lean[0] -= .012*rock
    lean[1] -= .012*rock
    search = window(12.5, 13.95, 15.48, 16.83, t)
    neck = NECK_REST, NECK_UP
    for share, pose in ((search, SEARCH_NECK), (sniff[1], SNIFF_NECK), (pick[1], PICK_NECK)):
        neck = tuple(a + share*(b-a) for a, b in zip(neck, pose))
    return tuple(lean), neck, sniff, pick


def skull(lean, neck):
    """Swing the neck about its root. It bends down there and does not telescope."""
    x, z = trunk(NECK, lean)
    return x + neck[0]*math.cos(neck[1]), z + neck[0]*math.sin(neck[1])


class Carriage(NamedTuple):
    """How the dog carries itself, in the level frame which turns with the route."""
    stride: float
    amp: float
    breath: float
    attentive: float
    settle: float
    rise: float     # the root above the ground
    sway: float     # and to its left
    lean: tuple     # of the trunk about the hips
    head: tuple     # pivot of the skull from the root: forward, left, up
    look: tuple     # its yaw, nose-down pitch and tilt
    sniff: tuple
    pick: tuple


def carriage(t):
    stride, amp = gait(t)
    phase = math.tau*stride
    lean, neck, sniff, pick = bow(t)
    settle = smooth(26.65, 28.52, t)
    attentive = window(1.35, 2.34, 2.83, 3.72, t)
    search = window(12.5, 13.95, 15.48, 16.83, t)
    # Two pairs of short nasal draws with different amplitude, followed by a look up.
    draw = sum(a*math.exp(-((t-b)/.104)**2) for a, b in
               ((.9, 9.8), (1., 10.17), (.64, 10.77), (.51, 11.04)))
    breath = math.sin(3.24*t + .19*math.sin(t))
    bob = .013*amp*math.sin(2*phase-.39)
    rise = bob + .0038*breath
    # Look towards movement before the shoulders rotate. No procedural
    # offsets at grip closure: the pickup has a single solved pose.
    free = 1-pick[2]
    yaw = (route(t+.27)[2]-route(t)[2] + .19*attentive + .047*sniff[1]*math.sin(5.3*t)
           + .13*search + .029*math.sin(2.25*t))*free
    tilt = (.15*attentive + .13*window(27.31, 28.08, 28.84, 29.59, t)
            + .028*amp*math.sin(phase-.55))*free
    pitch = .105 + .028*breath + .024*amp*math.sin(2*phase-.92) + .47*search - .17*settle
    pitch += (SNIFF_PITCH-pitch)*sniff[2]
    pitch += (PICK_PITCH-pitch)*pick[2] + .025*draw
    # The chin comes up with the prize and settles again.
    pitch -= .05*swell(17.50, 17.96, 17.96, 18.40, t)
    x, z = skull(lean, neck)
    # The neck takes up part of the stride. The ball lies on the ground, whatever the ribs do.
    head = (x + .009*draw, .036*math.sin(yaw),
            z - .007*draw + .014*settle - .55*bob*(1-pick[1]) - rise*pick[1])
    return Carriage(stride, amp, breath, attentive, settle, rise, .012*amp*math.sin(phase+.3),
                    lean, head, (yaw, pitch, tilt), sniff, pick)


def swing(t):
    """What a bow adds to a hanging ear: a damped pendulum behind the head.

    The filter remembers half a second, so the ear settles after the head does.
    """
    dt = 1/FPS
    total = drag = 0.
    for i in range(1, 16):
        s = i*dt
        weight = math.exp(-5.2*s)*math.sin(11.5*s)*(1-i/16)
        total += weight
        drag += weight*hang(t-s)
    return drag/total - .34*nod(t)


def nod(t):
    """How far a bow has tipped the head past its carriage."""
    sniff, pick = beats(t)
    return sniff[2]*(SNIFF_PITCH-.105) + pick[2]*(PICK_PITCH-.105)


@lru_cache(maxsize=8192)
def hang(t):
    """Where the ear would rest: almost plumb, pushed by its accelerating root."""
    dt = 1/FPS
    before, now, after = (skull(*bow(s)[:2])[0] if any(beats(s)[0]+beats(s)[1]) else None
                          for s in (t-dt, t, t+dt))
    if None in (before, now, after):
        return .12*nod(t)
    return .12*nod(t) + .8*(before-2*now+after)/dt/dt/9.81


def rolling_ball(t):
    # Turf drag slows the ball to rest well before contact.
    u = clamp((t-12.8)/2.5)
    remaining = (1-u)**2
    return (PICK_POINT[0]+ROLL[0]*remaining, PICK_POINT[1]+ROLL[1]*remaining,
            RADIUS), (1-remaining)*math.hypot(*ROLL)/RADIUS
