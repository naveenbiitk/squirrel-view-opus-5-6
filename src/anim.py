"""The baked performance (build/track.npz, build/cues.json) and the helpers that turn it into Blender animation: linear f-curves at the three shutter times of every frame."""
from bl import *
import json
from bpy_extras import anim_utils
FPS, NF = 30, 900
TR = dict(np.load(ROOT + '/build/track.npz')); CUE = json.load(open(ROOT + '/build/cues.json')); F3 = (np.arange(NF)[:, None] + np.array([-.25, 0, .25])).ravel(); TAU = TR['tau']
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def animate(o, path, frames, vals):
    """Linear f-curves for a whole property at once (frames n, vals n x k). o: an object or any other ID (light, material node tree ...)."""
    ad = o.animation_data or o.animation_data_create()
    if not ad.action: act = bpy.data.actions.new(o.name); slot = act.slots.new(id_type=o.id_type, name=o.name); ad.action = act; ad.action_slot = slot
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot); vals = np.asarray(vals, float).reshape(len(frames), -1)
    for k in range(vals.shape[1]):
        fc = cb.fcurves.new(path, index=k); fc.keyframe_points.add(len(frames)); fc.keyframe_points.foreach_set('co', np.stack([frames, vals[:, k]], 1).ravel()); fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), 1, np.int32)); fc.extrapolation = 'CONSTANT'; fc.update()
def qcont(q):                                                       # neighbouring quaternions on the same hemisphere
    q = q.copy(); s = np.sign((q[1:] * q[:-1]).sum(1)); s[s == 0] = 1; q[1:] *= np.cumprod(s)[:, None]; return q
def drive(o, frames, loc=None, quat=None, scale=None):
    o.rotation_mode = 'QUATERNION'
    if loc is not None: animate(o, 'location', frames, loc)
    if quat is not None: animate(o, 'rotation_quaternion', frames, qcont(np.asarray(quat, float)))
    if scale is not None: animate(o, 'scale', frames, scale)
def quats(M): return np.array([list(Matrix(m).to_quaternion()) for m in M])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def at_frames(v):
    """A film-time function sampled at the three shutter times of every frame: v(t seconds, array) -> flat array of 2700 rows, in the order of F3."""
    return v(F3 / FPS)
