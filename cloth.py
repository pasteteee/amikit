"""A flat piece held by its middle and let fall on the table: a comforter's blanket.

Every other flat piece lies ON something: an applique follows the piece it is sewn to, a kerchief falls from its band.
A blanket is held only where the head is sewn on it, and the rest of it falls by its own weight. A ring round the middle
has less way to go round once the cloth hangs, but the cloth does not get shorter, so it stands in folds while its
corners come to lie on the table.

fall() lets a sheet of stitches fall: a grid of points kept their distance apart (the fabric hardly stretches, goes
askew a little, and is too thick for a sharp crease), pulled down until it rests on the table. A Cloth says where every
point of the flat piece is then. The rows, the counts and the written pattern know nothing of it: the blanket is
crocheted flat.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree

GRID_MM, GRID_MOST = 4.5, 45    # the points of the sheet are this far apart; at most so many along one side
DROP_MM = 40.0                  # how high the middle is held when the entry does not say
STEPS, SWEEPS = 180, 8          # moments of the fall, and how often the threads pull in each ...
REST_SWEEPS = 60                # ... and once it lies still, until every thread has its length again
PULL_MM = 0.13                  # how much faster it falls every moment
STILL = 0.965                   # the share of its speed a point keeps (air, and the cloth's own friction)
SHEAR, BEND = 0.35, 0.5         # how hard the fabric resists going askew and creasing (stretching: fully)
SHORT = 0.985                   # two points two steps apart may come this close (a share of the flat distance)
GRIP = 0.45                     # how much of a slide the table takes away
RIPPLE_MM = 0.7                 # the unevenness the folds start from
PRESSED = 70                    # what lies on it presses it down: so many moments more
UNDER_MM, BESIDE = 1.5, 5.0     # seen from above, a piece is over the points this close to it; farther from it they may
#                                 stand so many mm higher for every mm (a fold beside an arm stays)
SPREAD = 3                      # past the edge the sheet goes straight on for so many points of the grid


class Cloth:
    """Where the points of a flat piece are once it has fallen: call it with local points (x, y in the piece's plane,
    z off it); stands in for Instance.to_world."""

    def __init__(self, xg, yg, Q, centre):
        self.centre = np.asarray(centre, float)
        self.lay(xg, yg, Q)

    def lay(self, xg, yg, Q):
        self.lim = (float(xg[0]), float(xg[-1])), (float(yg[0]), float(yg[-1]))
        self.sheet = [RectBivariateSpline(xg, yg, Q[..., c]) for c in range(3)]
        self.low = float(Q[..., 1].min())                           # (between its points the sheet stays on the table too)

    def __call__(self, local):
        L = np.asarray(local, float)
        x = np.clip(L[..., 0] - self.centre[0], *self.lim[0])
        y = np.clip(L[..., 1] - self.centre[1], *self.lim[1])

        def at(**kw):
            return np.stack([s.ev(x, y, **kw) for s in self.sheet], -1)
        n = np.cross(at(dx=1), at(dy=1))
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        P = at()
        P[..., 1] = np.maximum(P[..., 1], self.low)
        return P + L[..., 2:3] * n


class Sewn:
    """A patch sewn flat on a blanket before that fell: its points are the blanket's, so it lies in the same folds.
    at: the point of the blanket (local) its middle is sewn to; R: its axes in the blanket's own."""

    def __init__(self, blanket, at, R):
        self.blanket, self.at, self.R = blanket, np.asarray(at, float), np.asarray(R, float)

    def __call__(self, local):
        return self.blanket(np.asarray(local, float) @ self.R.T + self.at)


def fall(rim, drop, hold, thick, seed=0):
    """Let a sheet fall. rim: its outline (its middle at 0, 0); drop: how high the middle is held over the table, over a
    round of radius `hold`. Returns (xg, yg, Q): the grid and where its points (x, y, height) came to rest."""
    rim = np.asarray(rim, float)
    return _fallen(rim.tobytes(), float(drop), float(hold), float(thick), int(seed))


def press(rim, fallen, hold, thick, S):
    """The fallen sheet with something lying on it: no part of it comes higher than the underside of the solids whose
    points are S (x, y, height). Its threads keep their length, so a fold that stood in the way moves aside."""
    xg, yg, Q = fallen
    return xg, yg, _pressed(np.asarray(rim, float).tobytes(), xg.tobytes(), yg.tobytes(), Q.tobytes(), float(hold),
                            float(thick), np.round(np.asarray(S, float), 3).tobytes())


@lru_cache(maxsize=16)
def _pressed(rim, xg, yg, Q, hold, thick, S):
    xg, yg = np.frombuffer(xg), np.frombuffer(yg)
    X, Y = np.meshgrid(xg, yg, indexing="ij")
    held = np.hypot(X, Y) <= hold
    on = _inside(np.frombuffer(rim).reshape(-1, 2), X, Y) | held
    P, S = np.frombuffer(Q).reshape(*X.shape, 3).copy(), np.frombuffer(S).reshape(-1, 3)
    tree = cKDTree(S[:, :2])
    height = np.append(S[:, 2], np.inf)

    def under(P):
        d, i = tree.query(P[..., :2].reshape(-1, 2), k=16, distance_upper_bound=4 * UNDER_MM)
        most = (height[i] + BESIDE * np.maximum(np.where(np.isfinite(d), d, 0.0) - UNDER_MM, 0.0)).min(axis=1)
        return np.where(held, np.inf, most.reshape(X.shape) - 0.6 * thick)
    Q = _come_to_rest(P, on, held, xg[1] - xg[0], thick, PRESSED, under)
    Q.setflags(write=False)
    return Q


@lru_cache(maxsize=16)               # (a pattern read back is built once for every step of its assembly)
def _fallen(rim, drop, hold, thick, seed):
    rim = np.frombuffer(rim).reshape(-1, 2)
    size = np.abs(rim).max(0)
    step = max(GRID_MM, 2 * float(size.max()) / (GRID_MOST - 1))
    n = [int(np.ceil(s / step)) + 1 for s in size]
    xg, yg = (np.arange(-k, k + 1) * step for k in n)
    X, Y = np.meshgrid(xg, yg, indexing="ij")
    r = np.hypot(X, Y)
    on = _inside(rim, X, Y) | (r <= hold)
    held = r <= hold
    P = np.stack([X, Y, drop + np.where(held, 0.0, _ripple(X, Y, seed))], -1)
    out = xg, yg, _come_to_rest(P, on, held, step, thick, STEPS)
    for a in out:
        a.setflags(write=False)
    return out


def _come_to_rest(P, on, held, step, thick, steps, under=None):
    """The sheet P (changed in place) falls for so many moments and lies still. under: how high its points may be."""
    free = (on & ~held).astype(float)
    threads = _threads(P, on, free, step)
    low, speed, most = 0.5 * thick, np.zeros_like(P), np.inf
    for _ in range(steps):
        old = P.copy()
        speed *= STILL
        speed[..., 2] -= PULL_MM
        P += speed * free[..., None]
        if under is not None:
            most = np.maximum(under(P), low)
        for _ in range(SWEEPS):
            np.minimum(P[..., 2], most, out=P[..., 2])
            _pull(threads)
        down = P[..., 2] < low
        P[down, 2] = low
        P[down, :2] -= GRIP * (P - old)[down, :2]
        speed = P - old
    for _ in range(REST_SWEEPS):
        _pull(threads)
        np.clip(P[..., 2], low, most, out=P[..., 2])
    Q = _spread(P, on)
    np.maximum(Q[..., 2], low, out=Q[..., 2])
    return Q


def _inside(rim, X, Y):
    """Which grid points lie within the outline (crossings of a line to one side)."""
    a, b = rim, np.roll(rim, -1, axis=0)
    y = Y[..., None]
    cross = (a[:, 1] > y) != (b[:, 1] > y)
    slope = (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1])
    return ((cross & (X[..., None] < a[:, 0] + (y - a[:, 1]) * slope)).sum(-1) % 2).astype(bool)


def _ripple(X, Y, seed):
    """A slight unevenness to start from: a perfectly even sheet would not know where to fold."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X)
    for _ in range(9):
        a, length = rng.uniform(0, 2 * np.pi), rng.uniform(26.0, 60.0)
        out += np.sin((X * np.cos(a) + Y * np.sin(a)) * 2 * np.pi / length + rng.uniform(0, 2 * np.pi))
    return out * RIPPLE_MM / 2


def _threads(P, on, free, step):
    """The pairs of points of P that hold each other: (the ones, the others, the share each gives way, their distance,
    stiffness, only when closer). No point is twice in one entry, so an entry is pulled in one go."""
    out = []

    def add(a, b, rest, stiff, crease=False):
        both = on[a] & on[b]
        wa, wb = free[a] * both, free[b] * both
        s = np.maximum(wa + wb, 1.0)
        if both.any():
            out.append((P[a], P[b], (wa / s)[..., None], (wb / s)[..., None], rest, stiff, crease))
    I, J = on.shape
    every = slice(None)
    for k in (0, 1):
        add((slice(k, I - 1, 2), every), (slice(k + 1, I, 2), every), step, 1.0)
        add((every, slice(k, J - 1, 2)), (every, slice(k + 1, J, 2)), step, 1.0)
    for k in (0, 1):
        for a, b in ((slice(0, J - 1), slice(1, J)), (slice(1, J), slice(0, J - 1))):
            add((slice(k, I - 1, 2), a), (slice(k + 1, I, 2), b), step * np.sqrt(2.0), SHEAR)
    for k in range(4):
        add((slice(k, I - 2, 4), every), (slice(k + 2, I, 4), every), 2 * step * SHORT, BEND, True)
        add((every, slice(k, J - 2, 4)), (every, slice(k + 2, J, 4)), 2 * step * SHORT, BEND, True)
    return out


def _pull(threads):
    for a, b, wa, wb, rest, stiff, crease in threads:
        d = b - a
        c = stiff - stiff * rest / (np.sqrt(np.einsum("ijk,ijk->ij", d, d)) + 1e-9)
        if crease:
            np.minimum(c, 0.0, out=c)
        d *= c[..., None]
        a += wa * d
        b -= wb * d


def _spread(P, on):
    """The sheet carried on past the piece's edge (straight on for a few points, then no further), so that the edge itself
    can be read off the grid."""
    P, on, ring = P.copy(), on.copy(), 0
    while not on.all():
        S, W = np.zeros_like(P), np.zeros(on.shape)
        for ax in (0, 1):
            for way in (1, -1):
                near, next_ = (np.roll(P, k * way, ax) for k in (1, 2))
                has, more = (np.roll(on, k * way, ax) for k in (1, 2))
                rim = [slice(None)] * 2                          # (np.roll brings the other side round: not a neighbour)
                for k, x in ((1, has), (2, more)):
                    rim[ax] = slice(0, k) if way == 1 else slice(-k, None)
                    x[tuple(rim)] = False
                straight = ~on & has & more
                S[straight] += (2 * near - next_)[straight] if ring < SPREAD else near[straight]
                W[straight] += 1
                lone = ~on & has & ~more
                S[lone] += 0.01 * near[lone]
                W[lone] += 0.01
        new = W > 0
        P[new] = S[new] / W[new][:, None]
        on |= new
        ring += 1
    return P
