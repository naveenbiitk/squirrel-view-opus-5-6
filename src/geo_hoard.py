"""The stolen ornaments in the cat bed: glass balls dropped into the bowl with rigid-body physics (x20 scale), the red one's place kept free.
blender -b --python-exit-code 1 -P geo_hoard.py -- SEED N   ->  build/geo/hoard.npz"""
import bpy, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutils import Matrix, Euler
import world as W
from geo_set import bed_top
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); seed, n = (int(a) for a in sys.argv[sys.argv.index('--') + 1:][:2]); K = 20.; B = W.BED; O = np.array([B['x'], B['y'], W.FLOOR]); NFR = 260
bpy.ops.wm.read_factory_settings(use_empty=True); g = np.random.default_rng(seed)
# --- the bowl: the bed's own surface of revolution, closed down to the floor on the outside
rb = np.concatenate([[1e-3], np.linspace(.03, B['r'] - 1e-4, 60)]); prof = np.concatenate([np.stack([rb, bed_top(rb)], 1), [(B['r'], 0)]]); ri = B['r'] - .058      # the soft wall starts to rise here
m = 72; a = np.arange(m) * 2 * np.pi / m; bv = np.stack([prof[:, :1] * np.cos(a), prof[:, :1] * np.sin(a), np.repeat(prof[:, 1:], m, 1)], -1).reshape(-1, 3); i, j = np.arange(len(prof) - 1)[:, None], np.arange(m)[None]; p = i * m + j; q = i * m + (j + 1) % m; bf = np.stack([p, q, q + m, p + m], -1).reshape(-1, 4)
sc = bpy.context.scene; bpy.ops.rigidbody.world_add(); w = sc.rigidbody_world; w.substeps_per_frame = 12; w.solver_iterations = 40; sc.frame_end = NFR; w.point_cache.frame_end = NFR; co = bpy.data.collections.new('rb'); w.collection = co
def me(name, v, f=()): d = bpy.data.meshes.new(name); d.from_pydata([tuple(p) for p in np.asarray(v) * K], [], [tuple(map(int, q)) for q in f]); d.update(); return d
def add(d, name, kind, shape, M=None, **p):
    o = bpy.data.objects.new(name, d); sc.collection.objects.link(o); co.objects.link(o)
    if M is not None: o.matrix_world = M
    r = o.rigid_body; r.type = kind; r.collision_shape = shape; r.use_margin = True; r.collision_margin = .004
    for k, v in p.items(): setattr(r, k, v)
    return o
def sph(r, cap=True):
    t, a = np.meshgrid(np.linspace(0, np.pi, 17), np.arange(24) * np.pi / 12, indexing='ij'); v = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1).reshape(-1, 3) * r; a = np.arange(10) * np.pi / 5; return np.concatenate([v, np.stack([.26 * r * np.cos(a), .26 * r * np.sin(a), 0 * a + 1.15 * r], 1), np.stack([.09 * r * np.cos(a), .02 * r * np.sin(a), 0 * a + 1.46 * r], 1)]) if cap else v
add(me('bowl', bv, bf), 'bowl', 'PASSIVE', 'MESH', friction=1.); hero = W.HOARD - O; add(me('hero', sph(W.ORN_R, False)), 'hero', 'PASSIVE', 'CONVEX_HULL', Matrix.Translation(hero * K), friction=.6)
EYE = np.array([-.03, -.01, .11]); add(me('head', sph(.092, False)), 'head', 'PASSIVE', 'CONVEX_HULL', Matrix.Translation(EYE * K), friction=.3)      # where the cat sleeps: head and curled body
add(me('body', sph(1., False) * [.135, .125, .10]), 'body', 'PASSIVE', 'CONVEX_HULL', Matrix.Translation(np.array([.045, -.055, .085]) * K), friction=.3)
R = np.array([.030, .0285, .031, .027, .0300, .0275, .0260, .0285])[:n]; az0 = np.arctan2(hero[1], hero[0]); slot = np.radians([-21, 21, -42, 42, -63, 63, 0, 84])[:n]; obs = []
for i in range(n):
    rr = ri - R[i] - .002 if i != 6 else .118; a = az0 + slot[i] + g.normal(0, .02); p = np.array([rr * np.cos(a), rr * np.sin(a), B['pad'] + R[i] + .020 + (.012 * i if i != 6 else .07)]); obs.append(add(me(f'b{i}', sph(R[i], i != 5)), f'b{i}', 'ACTIVE', 'CONVEX_HULL', Matrix.Translation(p * K) @ Euler((g.uniform(-1.9, 1.9), g.uniform(-1.9, 1.9), g.uniform(0, 6.28))).to_matrix().to_4x4(), friction=.9, mass=1., linear_damping=.35, angular_damping=.90, restitution=0.))
def mats(): dg = bpy.context.evaluated_depsgraph_get(); M = np.array([np.array(o.evaluated_get(dg).matrix_world) for o in obs]); M[:, :3, 3] = M[:, :3, 3] / K + O; return M
for f in range(1, NFR + 1):
    sc.frame_set(f)
    if f == NFR - 10: M0 = mats()
M = mats(); M[:, :3, :3] /= np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True); P = M[:, :3, 3]; d = np.linalg.norm(P[:, None] - P[None], axis=-1) - R[:, None] - R[None] + 9 * np.eye(n); style = np.array([0, 1, 2, 3, 4, 5, 6, 0])[:n]
print('SEED', seed, 'moved in the last 10 frames, mm', round(float(np.abs(M0 - M)[:, :3, 3].max() * 1000), 3), 'clear of the red one, mm', ((np.linalg.norm(P - W.HOARD, axis=1) - R - W.ORN_R) * 1000).round(1), 'clear of the eye, mm', ((np.linalg.norm(P - O - EYE, axis=1) - R) * 1000).round(1), 'of each other', round(float(d.min() * 1000), 2))
print('height above the floor', (P[:, 2] - W.FLOOR).round(3), 'distance from the middle', np.linalg.norm((P - O)[:, :2], axis=1).round(3), 'azimuth', np.degrees(np.arctan2(P[:, 1] - O[1], P[:, 0] - O[0])).round(), 'cap z', M[:, 2, 2].round(2))
os.makedirs(ROOT + '/build/geo', exist_ok=True); np.savez(ROOT + '/build/geo/hoard.npz', M=M.astype(np.float32), r=R.astype(np.float32), style=style.astype(np.int32))
