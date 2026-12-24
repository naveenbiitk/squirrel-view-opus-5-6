"""Numpy mesh helpers: every asset is a dict of vertices, quads, per-vertex uv and a per-vertex random tint."""
import numpy as np

def norm(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)

def grid_faces(n, m, wrap=False):
    """n rows x m columns of vertices -> quads."""
    i = np.arange(n - 1)[:, None]; j = np.arange(m if wrap else m - 1)[None]
    a = i * m + j; b = i * m + (j + 1) % m
    return np.stack([a, b, b + m, a + m], -1).reshape(-1, 4)

def frames(P, up=(0, 0, 1)):
    """Parallel-transport frames along a polyline."""
    T = norm(np.gradient(P, axis=0)); n = len(P); N = np.zeros_like(P)
    u = np.array(up, float)
    if abs(T[0] @ u) > .95: u = np.array([1., 0, 0])
    N[0] = norm(u - T[0] * (T[0] @ u))
    for i in range(1, n):
        v = N[i - 1] - T[i] * (N[i - 1] @ T[i]); N[i] = v / (np.linalg.norm(v) + 1e-12)
    return T, N, np.cross(T, N)

def tube(P, r, m=8, vscale=1.0, u=1.0, tint=0.0, cap=False):
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),))
    T, N, B = frames(P); a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    V = P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays(np.linspace(0, u, m, endpoint=False)[None], (L * vscale)[:, None]), -1)
    return dict(v=V.reshape(-1, 3), f=grid_faces(len(P), m, True), uv=uv.reshape(-1, 2), c=np.full(len(P) * m, tint))

def merge(ms):
    o = 0; V, F, U, Cc = [], [], [], []
    for m in ms:
        V.append(m['v']); F.append(m['f'] + o); U.append(m['uv']); Cc.append(m['c']); o += len(m['v'])
    return dict(v=np.concatenate(V), f=np.concatenate(F), uv=np.concatenate(U), c=np.concatenate(Cc))

def save(path, **parts):
    d = {}
    for k, m in parts.items():
        d[k + '_v'] = m['v'].astype(np.float32); d[k + '_f'] = m['f'].astype(np.int32); d[k + '_uv'] = m['uv'].astype(np.float32); d[k + '_c'] = m['c'].astype(np.float32)
        for e in m:
            if e not in 'v f uv c'.split(): d[k + '_x_' + e] = np.asarray(m[e], np.float32)
    np.savez(path, **d)
    print(path.split('/')[-1], {k: len(m['f']) for k, m in parts.items()}, flush=True)
