"""Pure numpy forelimb posing: two-bone arm IK, toe flexion, claws in and out, linear-blend skin, fur that follows its root triangle."""
import numpy as np
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def rotm(ax, a):
    x, y, z = unit(np.asarray(ax, float)); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
def frame(x, z):
    """Right-handed frame (columns) with x-axis x and z-axis close to z."""
    x = unit(np.asarray(x, float)); y = unit(np.cross(z, x)); return np.stack([x, y, np.cross(x, y)], 1)
def arc(a, b):
    """Shortest rotation that takes unit vector a to b."""
    c = np.cross(a, b); k = np.linalg.norm(c); return rotm(c / k, np.arctan2(k, a @ b)) if k > 1e-6 else np.eye(3)
UPPER, FORE, METACARPAL, PAD, STAND = .098, .108, .040, .008, np.radians(65)                 # elbow-shoulder, elbow-wrist, wrist-knuckles; height of the knuckle joints over the ground and pitch of the metacarpus when standing
def scapula(S, W, f, u, w=1.):
    """The shoulder blade slides after a far-reaching paw, and swings back and up out of the way of one that passes close beneath it."""
    q = np.clip((.150 - np.linalg.norm(W - S)) / .100, 0, 1); S = S + w * q * q * (3 - 2 * q) * (u * .042 - f * .030); d = W - S; L = np.linalg.norm(d); return S + d / (L + 1e-9) * .036 * (1 - np.exp(-max(L - .178, 0) / .055))
def elbow_ik(S, W, pole):
    """Two bones; beyond full reach both give in proportion, so the arm always spans shoulder to wrist."""
    d = W - S; L = np.linalg.norm(d); k = max(1., L / (.98 * (UPPER + FORE))); U, F = UPPER * k, FORE * k; L2 = min(max(L, abs(U - F) + 1e-4), U + F - 1e-4); u = d / (L + 1e-9); a = (U ** 2 - F ** 2 + L2 ** 2) / (2 * L2); h = np.sqrt(max(U ** 2 - a * a, 0)); p = pole - u * (pole @ u); return S + u * a + unit(p) * h
def stretch(x, k): return np.eye(3) + (k - 1) * np.outer(x, x)
# Toe flexion in degrees from the rest pose, where the toes stand 30 deg up from the metacarpus: -35 lays them flat on the ground when it is pitched by STAND, +30 brings them in line with it. (flex, splay, claw)
POSE = dict(stand=([(-35, 0, 0)] * 4, (0, 0, 0, 0), 0), press=([(-36, 2, 1), (-35, 0, 1), (-35, 0, 1), (-36, 2, 1)], (6, 2, -2, -6), 0), reach=([(3, 3, 5), (1, 2, 4), (1, 2, 4), (3, 4, 5)], (8, 2.5, -2.5, -8), 0), tuck=([(44, 38, 24), (48, 40, 24), (48, 40, 24), (44, 38, 24)], (-3, -1, 1, 3), 0), relax=([(14, 18, 12), (16, 20, 12), (16, 20, 12), (15, 19, 12)], (0, 0, 0, 0), 0),
            spread=([(-38, 6, 3), (-37, 4, 3), (-37, 4, 3), (-38, 6, 3)], (19, 6.5, -6.5, -19), 1), hook=([(2, 40, 34), (4, 42, 36), (4, 42, 36), (2, 40, 34)], (7, 2, -2, -7), 1), pat=([(-26, 4, 3)] * 4, (-1.5, -.5, .5, 1.5), 0), knead=([(-24, 22, 16), (-22, 24, 18), (-22, 24, 18), (-24, 22, 16)], (13, 4.5, -4.5, -13), .5))
def flexes(k): f, s, c = POSE[k]; return np.radians(np.array(f, float)), np.radians(np.array(s, float)), float(c)

class Paw:
    """Bones: 0 forearm, 1-4 metacarpals, 5-16 phalanges, 17 upper arm, 18 metacarpal pad (tilts with the toes), 19 dewclaw, 20-24 claws."""
    def __init__(s, path, side):
        d = dict(np.load(path)); s.side = side; m = np.array([1, side, 1.]); V, F, ti, ba, loc = d['V'].astype(float), d['F'], d['ti'], d['ba'].astype(float), d['loc'].astype(float)
        L = s._tri(V, F, ti); root = (V[F[ti]] * ba[..., None]).sum(1); pts = root[:, None] + np.einsum('nki,nij->nkj', loc, L)
        s.V = V * m; s.F = F if side > 0 else F[:, [1, 0, 2]]; s.ba = ba if side > 0 else ba[:, [1, 0, 2]]; s.ti = ti; s.W = d['W'].astype(float); s.H, s.T, s.PAR, s.NT = d['H'] * m, d['T'] * m, d['PAR'], d['NT']; s.CV = d['CV'] * m; s.CF = d['CF'] if side > 0 else d['CF'][:, ::-1]; s.CB = d['CB']; s.CC = d['CC']; s.pad = d['pad']
        L = s._tri(s.V, s.F, ti); root = (s.V[s.F[ti]] * s.ba[..., None]).sum(1); s.loc = np.einsum('nkj,nij->nki', pts * m - root[:, None], L); s.nz = [np.nonzero(s.W[:, b] > 0)[0] for b in range(s.W.shape[1])]; s.hx, s.hz, s.hue, s.band, s.mit = (d[k] for k in ('hx', 'hz', 'hue', 'band', 'mit'))
    @staticmethod
    def _tri(V, F, ti):
        a, b, c = V[F[ti, 0]], V[F[ti, 1]], V[F[ti, 2]]; e = unit(b - a); n = unit(np.cross(b - a, c - a)); return np.stack([e, np.cross(n, e), n], 1)
    def bones(s, wrist, R, elbow, flex, splay, shoulder=None, claw=0.):
        """Bone matrices; forearm and upper arm are fitted between the joints. s.rot, s.mid: their pure rotations and centres (for motion blur)."""
        nb = len(s.PAR); A = np.zeros((nb, 3, 3)); t = np.zeros((nb, 3)); x0, x7 = s.T[0] - s.H[0], s.T[17] - s.H[17]; l0, l7 = np.linalg.norm(x0), np.linalg.norm(x7); Q = arc(R @ (x0 / l0), unit(wrist - elbow)) @ R; A[0] = Q @ stretch(x0 / l0, np.linalg.norm(wrist - elbow) / l0); t[0] = wrist - A[0] @ s.T[0]
        J = elbow; e = J + unit(J - wrist) * l7 if shoulder is None else np.asarray(shoulder, float); a = Q @ (x7 / l7); b = unit(e - J); Q7 = arc(a, b) @ Q; A[17] = Q7 @ stretch(x7 / l7, np.linalg.norm(e - J) / l7); t[17] = J - A[17] @ s.H[17]
        s.rot, s.mid = {0: Q, 1: R, 17: Q7}, {0: (wrist + J) / 2, 1: wrist + R[:, 0] * .035, 17: (J + e) / 2}; y = np.array([0, 1., 0])
        def turn(b, L): p = s.PAR[b]; A[b] = A[p] @ L; t[b] = A[p] @ s.H[b] + t[p] - A[b] @ s.H[b]
        A[1:5] = R; t[1:5] = wrist; turn(18, rotm(y, np.mean(flex[:, 0]))); turn(19, rotm([0, 0, 1.], .30 * float(claw) * s.side))
        for i in range(4):                                                                                                    # the knuckles hinge about one common axis and splay in the plane of the toes
            for j in range(3): b = 5 + 3 * i + j; turn(b, rotm(y, flex[i, 0]) @ rotm(s.NT, splay[i] * s.side) if j == 0 else rotm(np.cross(s.NT, s.T[b] - s.H[b]), flex[i, j]))
        q = 1 - float(claw)
        for b in range(20, nb): p = s.PAR[b]; d = unit(s.T[p] - s.H[p]); n = unit(s.NT - d * (d @ s.NT)); turn(b, rotm(np.cross(n, d), -SHEATH[0] * q)); t[b] += A[p] @ (d * SHEATH[1] + n * SHEATH[2]) * q
        return A, t
    def pose(s, wrist, R, elbow, flex, splay, shoulder=None, claw=0.):
        A, t = s.bones(np.asarray(wrist, float), R, np.asarray(elbow, float), flex, splay, shoulder, claw); X = np.zeros_like(s.V)
        for b, i in enumerate(s.nz): X[i] += s.W[i, b][:, None] * (s.V[i] @ A[b].T + t[b])
        C = np.einsum('nij,nj->ni', A[s.CB], s.CV) + t[s.CB]; L = s._tri(X, s.F, s.ti); r = (X[s.F[s.ti]] * s.ba[..., None]).sum(1); return X, C, r[:, None] + np.einsum('nki,nij->nkj', s.loc, L)
SHEATH = (np.radians(26), -.0042, -.0040)                                                    # a sheathed claw: tipped up about the last joint, drawn back along the toe, sunk into it
