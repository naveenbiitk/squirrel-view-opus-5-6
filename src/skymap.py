"""blender -b -P skymap.py
Height of the highest surface above every point of the ground round the house, found by casting rays straight down into the finished set: roofs, porch, trees, fence.
post.py uses it so that the falling snow stays out of the house and from under the porch roof. Needs no GPU.   ->  build/skymap.npz"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
X0, Y0, X1, Y1, CELL, TOP = -24., -32., 24., 14., .08, 40.           # the part of the world the eye comes within sight of, the grid, where the rays start
if __name__ == '__main__':
    F = Film(1, gpu=False); F.set(0); sc = F.sc; dg = bpy.context.evaluated_depsgraph_get(); mine = {o.name for p in F.P.values() for o in p.parts} | {o.name for o in F.self}
    for o in sc.objects: o.hide_viewport = o.name in mine or o.type not in ('MESH',)       # the cat itself and anything that is not a surface do not count
    dg.update(); xs = np.arange(X0, X1, CELL); ys = np.arange(Y0, Y1, CELL); top = np.full((len(ys), len(xs)), -1., np.float32); down = Vector((0, 0, -1))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            hit, p, *_ = sc.ray_cast(dg, Vector((x, y, TOP)), down)
            if hit: top[j, i] = p.z
    np.savez_compressed(ROOT + '/build/skymap.npz', top=top, x0=X0, y0=Y0, cell=CELL); print('@@ skymap', top.shape, 'highest %.2f m, under a roof or a tree (over 2 m): %.1f %%' % (top.max(), 100 * (top > 2).mean()), flush=True)
