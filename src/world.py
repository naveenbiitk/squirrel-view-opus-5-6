"""Shared analytic description of the set (metres, z up, lawn soil at z = 0). The house fronts the street: its front wall is the plane y = 0, the street lies towards -y,
+x is to the right for someone who looks at the house from the street. Used by the set builders, the lights, the cat's path, the sound and the finishing."""
import numpy as np
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# ------------------------------------------------------------------ the house
FLOOR = .60                                                         # top of the porch deck and of the hall floor
HOUSE = (-6.5, 0., 6.5, 9.)                                         # footprint x0, y0, x1, y1 of the two-storey block
WALL = .16; CEIL = 3.05; EAVE = 5.70; RIDGE = 8.40; OVER = .45      # wall thickness, hall ceiling, eave and ridge heights (ridge runs along x above y = 4.5), roof overhang
GARAGE = (6.5, 1.5, 12.5, 8.5); G_EAVE = 2.90; G_RIDGE = 4.70       # its gable faces the street, ridge along y above x = 9.5; the door is x 7.3 .. 11.7, z 0 .. 2.2 in the wall y = 1.5
PORCH = (-6.2, -1.5, 1.6, 0.); P_ROOF = (3.40, 2.95); P_EAVE = -1.95   # deck footprint; shed roof: height at the wall and at its eave line y = P_EAVE
POSTS = (-6.2, -1.8, -.2, 1.6); POST = .12                          # square porch posts on the line y = -1.5, deck to roof
RAIL = 1.50; RAIL_W = .14; RAIL_Y = -1.5                            # top of the wooden hand rail (a flat 4 x 14 cm board on balusters); spans between the posts except the step opening, and both short sides
RAIL_SPANS = ((-6.2, -1.8), (-.2, 1.6))
STEP_X = (-1.8, -.2); STEP_D = .28; STEP_Z = (.45, .30, .15)        # three treads below the deck, each STEP_D deep: tread k lies between y = -1.5 - k * STEP_D and y = -1.5 - (k + 1) * STEP_D
DOOR = dict(x=-1., w=.92, h=2.05, t=.045)                           # front door in the wall plane, hinged on its +x side, opens inwards (it stays shut)
FLAP = dict(x=-1., z0=.68, w=.17, h=.21)                            # cat flap: the opening in the door; a clear panel hinged along its top edge
SIDELIGHTS = ((-1.80, -1.52), (-.48, -.20)); SIDE_Z = (.68, 2.60)   # narrow full-length panes left and right of the door
WINDOWS = [(-5.4, -2.9, 1.25, 2.75, 'living'), (3.1, 5.3, 1.35, 2.75, 'den'), (-5.0, -3.4, 3.85, 5.15, 'up'), (-1.7, -.3, 3.85, 5.15, 'up'), (3.4, 5.0, 3.85, 5.15, 'up')]   # x0, x1, z0, z1 in the front wall
HALL = (-6.34, .16, 1.5, 5.0)                                       # the one room that exists inside: hall and living room, floor FLOOR, ceiling CEIL
BED = dict(x=-1.85, y=.60, r=.26, rim=.11, pad=.035)                # round cat bed on the hall floor behind the west sidelight: outer radius, rim height, thickness of the cushion in the middle
ORN_R = .033                                                        # radius of a glass ornament
HOARD = np.array([-1.97, .74, FLOOR + .035 + .030])                 # centre of the red ornament once it lies with the stolen ones in the bed (geo_hoard.py settles the others round this place)
TREE_IN = dict(x=-4.2, y=1.55, h=2.10, r=.72)                       # the Christmas tree behind the living-room window

# ------------------------------------------------------------------ yard and street
WALK = (-1.6, -.4, -10.2, -2.34)                                    # shovelled front walk x0, x1, y0, y1 (steps to sidewalk)
SIDEWALK = (-11.5, -10.2); CURB = -13.0; STREET = (-20., -13.0)     # y ranges
DRIVE = (7.2, 11.8)                                                 # driveway x range, from the garage door to the street
LAND = np.array([-5.60, -3.95]); ORN = np.array([-2.60, -9.00])     # where the cat comes down from the rail; where the ornament lies. The run across the lawn joins them
SNOWMAN = np.array([-5.05, -7.05]); REINDEER = np.array([-3.50, -5.05]); SLED = dict(p=np.array([-3.61, -7.30]), az=np.radians(31.), l=1.15, w=.42)   # sled: centre, direction of its long axis, length, width; it lies across the run under a hump of snow
YARD_TREE = dict(x=-3.45, y=-9.70, h=2.3, r=.75)                    # small spruce with lights and glass ornaments; the red one in the snow fell from it
SHRUBS = [(-5.5, -2.25, .52, .80), (-4.45, -2.30, .58, .92), (-3.35, -2.25, .50, .78), (-2.40, -2.20, .40, .62), (.45, -2.20, .45, .70), (1.35, -2.25, .52, .85), (3.2, -.75, .60, .95), (4.6, -.80, .65, 1.05), (5.8, -.70, .5, .8)]   # x, y, radius, height of the evergreens before porch and house
MAILBOX = np.array([6.55, -12.45]); LAMP = np.array([-7.6, -12.3]); LAMP_H = 5.2
FENCE = dict(x=-10.5, y0=-10.0, y1=9.0, h=1.75); DOG = np.array([-12.5, -6.0, .5])   # board fence on the west boundary and the dog that barks behind it
CANES = [(sx, y) for y in np.arange(-3.3, -9.8, -1.25) for sx in (-1.82, -.18)]     # candy-cane stakes along both edges of the walk
BARE_TREES = [(-8.2, -6.4, 1.0), (5.2, -7.6, 1.15), (15.5, -4.0, .9), (-15.0, 3.0, 1.1)]   # x, y, scale of the leafless deciduous trees
EVERGREENS = [(-9.3, 2.5, 5.5), (-8.9, 6.4, 6.5), (13.8, -2.0, 4.5), (4.4, -9.6, 3.2)]      # x, y, height of snow-laden spruces
NEIGHBOURS = [(-21., 2.0, 0.), (21.5, 1.5, 0.), (-19., -27.5, np.pi), (-1.5, -28.5, np.pi), (17.5, -27.5, np.pi)]   # x, y, facing: other houses with their own lights; the three behind the street face us
CAR = dict(x=-5.2, y0=-25.5, y1=-18.4, on=21.30, go=21.45, turn=22.75, r=4.6, v=4.2)   # the car in the drive opposite: headlights on at `on` (film seconds), full on the yard; it rolls from y0 to y1, then turns left into the street (towards -x) on a circle of radius r

# ------------------------------------------------------------------ snow
SNOW = .17
def ground_z(x, y): return -.12 * ss(CURB + .05, CURB - .10, y) + 0 * np.asarray(x, float)
def _box(x, y, x0, x1, y0, y1): return np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))    # > 0 inside, < 0 outside (not a distance at the corners, good enough for banks)
def sled_hump(x, y):
    c, s = np.cos(SLED['az']), np.sin(SLED['az']); a = (x - SLED['p'][0]) * c + (y - SLED['p'][1]) * s; b = -(x - SLED['p'][0]) * s + (y - SLED['p'][1]) * c
    return .145 * np.exp(-(b / .215) ** 4) * ss(SLED['l'] / 2 + .16, SLED['l'] / 2 - .10, np.abs(a))
def snow_depth(x, y):
    """Depth of snow on open ground. Shovelled walk, sidewalk and drive carry a fresh dusting between banks; the street is ploughed, with a bank along the curb."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    d = SNOW + .022 * np.sin(.9 * x + .3) * np.cos(.7 * y - 1.) + .012 * np.sin(2.3 * x - 1.7 * y + .5) + .005 * np.sin(5.1 * x + 4.3 * y) + .0025 * np.sin(11.3 * x - 9.1 * y + 2.)
    d = d + .07 * np.exp(-np.clip(-1.62 - y, 0, None) / .45) * (x > -6.6) * (x < 2.0) * (y < -1.5)                # drift against the porch
    q = np.maximum.reduce([_box(x, y, WALK[0], WALK[1], WALK[2] - .1, WALK[3] + .9), _box(x, y, -40., 40., *SIDEWALK), _box(x, y, DRIVE[0], DRIVE[1], CURB - .2, 1.5)])
    d = d * (1 - .80 * ss(-.10, .10, q)) + .085 * np.exp(-((q + .30) / .17) ** 2) * (q < 0)                        # cleared, with the shovelled snow thrown up alongside
    st = ss(CURB + .35, CURB - .15, y); d = d * (1 - st) + st * (.022 + .006 * np.sin(1.3 * x) * np.sin(7 * y)); d = d + .20 * np.exp(-((y - CURB - .42) / .30) ** 2) * (1 - ss(DRIVE[0] - .5, DRIVE[0], x) * ss(DRIVE[1] + .5, DRIVE[1], x))   # the plough's bank
    return d
def snow_z(x, y):
    """Top of the snow outdoors, away from the house: what the cat walks on (before its own prints)."""
    return ground_z(x, y) + snow_depth(x, y) + sled_hump(np.asarray(x, float), np.asarray(y, float))
def rail_cap(x, lat=0.):
    """Thickness of the snow that sits on the hand rail, lat = distance from its centre line."""
    x = np.asarray(x, float); return (.050 + .007 * np.sin(7.1 * x + .4) + .004 * np.sin(19. * x + 1.)) * np.clip(1 - (np.asarray(lat, float) / .088) ** 2, 0, 1) ** .5
def deck_snow(x, y):
    """Blown-in dusting on the porch deck: nothing by the wall, a centimetre or two at the open edge."""
    return .018 * ss(-.55, -1.45, y) * (.8 + .2 * np.sin(3.1 * np.asarray(x, float)))
def step_z(y):
    """Wood surface under the cat on the centre line of walk, steps and deck (x = -1), as a function of y."""
    y = np.asarray(y, float); k = np.clip(np.floor((-1.5 - y) / STEP_D), -1, 3); z = np.where(k < 0, FLOOR, np.where(k < 3, np.take(np.array(STEP_Z + (0.,)), np.clip(k, 0, 3).astype(int)), 0.)); return z
def step_snow(y):
    """Snow on the steps: the top one is sheltered by the porch roof."""
    y = np.asarray(y, float); return np.where(y > -1.5, deck_snow(-1., y), np.where(y > -1.5 - 3 * STEP_D, .020 + .030 * ss(-1.6, -2.3, y), snow_depth(-1., y)))

# ------------------------------------------------------------------ solid boxes for clearance tests (x0, y0, z0, x1, y1, z1)
def solids():
    h = HOUSE; d = DOOR; f = FLAP; B = []; dx0, dx1 = d['x'] - d['w'] / 2, d['x'] + d['w'] / 2
    B += [(h[0], 0, 0, SIDELIGHTS[0][0], WALL, EAVE), (SIDELIGHTS[1][1], 0, 0, h[2], WALL, EAVE), (SIDELIGHTS[0][0], 0, FLOOR + d['h'] + .55, SIDELIGHTS[1][1], WALL, EAVE)]      # front wall round the entrance
    B += [(s[0], .05, FLOOR, s[1], .075, SIDE_Z[1]) for s in SIDELIGHTS] + [(SIDELIGHTS[0][1], 0, FLOOR, dx0, WALL, 2.7), (dx1, 0, FLOOR, SIDELIGHTS[1][0], WALL, 2.7)]              # sidelight glass, door jambs
    B += [(dx0, 0, FLOOR, f['x'] - f['w'] / 2, d['t'], FLOOR + d['h']), (f['x'] + f['w'] / 2, 0, FLOOR, dx1, d['t'], FLOOR + d['h']), (dx0, 0, FLOOR, dx1, d['t'], f['z0']), (dx0, 0, f['z0'] + f['h'], dx1, d['t'], FLOOR + d['h'])]   # the door round the flap
    B += [(h[0], h[1], -1, h[2], h[3], FLOOR), (PORCH[0], PORCH[1], -1, PORCH[2], PORCH[3], FLOOR)] + [(x - POST / 2, RAIL_Y - POST / 2, FLOOR, x + POST / 2, RAIL_Y + POST / 2, P_ROOF[1]) for x in POSTS]
    B += [(a, RAIL_Y - RAIL_W / 2, RAIL - .04, b, RAIL_Y + RAIL_W / 2, RAIL) for a, b in RAIL_SPANS] + [(a, RAIL_Y - .02, FLOOR + .08, b, RAIL_Y + .02, RAIL - .04) for a, b in RAIL_SPANS]
    B += [(STEP_X[0], -1.5 - (k + 1) * STEP_D, -1, STEP_X[1], -1.5 - k * STEP_D, z) for k, z in enumerate(STEP_Z)] + [(HALL[0], HALL[1], CEIL, HALL[2], HALL[3], CEIL + .3)]
    return np.array(B, float)
def box_dist(P, B=None):
    """Distance of points P (n, 3) to the nearest solid box (0 inside one)."""
    B = solids() if B is None else B; d = np.maximum(np.maximum(B[None, :, :3] - P[:, None], P[:, None] - B[None, :, 3:]), 0); return np.linalg.norm(d, axis=-1).min(1)

# ------------------------------------------------------------------ the car opposite
def _car():
    c = CAR; t = np.arange(0, 31, 1 / 240); v = c['v'] * ss(c['go'], c['go'] + .9, t); s = np.cumsum(v) / 240; s0 = c['y1'] - c['y0']; a = np.clip((s - s0) / c['r'], 0, np.pi / 2)     # distance rolled; angle turned
    x = c['x'] - c['r'] * (1 - np.cos(a)) - np.clip(s - s0 - c['r'] * np.pi / 2, 0, None); y = c['y0'] + np.minimum(s, s0) + c['r'] * np.sin(a); return t, x, y, a
_CAR = _car()
def car(t):
    """Centre of the car's front bumper (x, y), its heading (radians from +x, counter-clockwise) and how far its headlights are on (0..1), at film time t (seconds; scalar or array)."""
    T, x, y, a = _CAR; t = np.asarray(t, float); return np.interp(t, T, x), np.interp(t, T, y), np.pi / 2 + np.interp(t, T, a), ss(CAR['on'], CAR['on'] + .07, t)
