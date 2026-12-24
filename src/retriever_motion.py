"""World-space footfalls and blocking in metres. No Blender dependency."""
import math
from functools import lru_cache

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


def clamp(x):
    return max(0., min(1., x))


def smooth(a, b, t):
    u = clamp((t - a) / (b - a))
    return u*u*(3 - 2*u)


def window(a, b, c, d, t):
    return smooth(a, b, t) * (1 - smooth(c, d, t))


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


def target():
    """Compute the contact pose once from the same grip as the animated head."""
    x, y, yaw = route(CONTACT)
    c, s = math.cos(PICK_PITCH), math.sin(PICK_PITCH)
    reach = PICK_REACH + GRIP[0]*c + GRIP[2]*s
    height = RADIUS + GRIP[0]*s - GRIP[2]*c
    return (x + reach*math.cos(yaw), y + reach*math.sin(yaw), RADIUS), height


PICK_POINT, PICK_HEIGHT = target()
ROLL = (.68, -.16)


def rolling_ball(t):
    # Turf drag slows the ball to rest well before contact.
    u = clamp((t-12.8)/2.5)
    remaining = (1-u)**2
    return (PICK_POINT[0]+ROLL[0]*remaining, PICK_POINT[1]+ROLL[1]*remaining,
            RADIUS), (1-remaining)*math.hypot(*ROLL)/RADIUS
