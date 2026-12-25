"""The face as a drawing: a flat sheet in millimetres laid over the front of a toy, from the point between its eyes.

A face mark drawn in rounds and degrees fits one kind of head. On a head worked from the crown the rounds run across the
face, on a one-piece toy they run the other way up, and on a loaf or a cushion worked from the nose they run round it: the
same numbers give a mask on the first, a moustache on the last. Here the mark is drawn where the designer sees it (x mm to
the toy's left, y mm down, along the surface) and every point of its outline is looked up on the piece itself.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from . import coats, custom
from .toy import BARE


class Face:
    """`u` = half the distance between the eyes, `d` = an eye's size, `lid` = how far down an eye reaches (a closed one is a
    stitched line that hangs), `nose` and `mouth` = how far under the eyes the middle of the nose (or of a sewn muzzle) and the
    lowest of the face are, `snout` = half the width of a sewn muzzle (0 without one) and `rim` = how far under the eyes its
    upper edge is, `side` = how far out beside the eyes the face goes before it turns away; all mm along the surface."""

    def __init__(self, spec):
        self.spec = spec
        self.host, er, eaz, *_ = coats.face_frame(spec)
        self.part = custom._part(spec, self.host)
        if any("runs" in z for z in self.part.get("colours", [])):
            raise ValueError("this face has a fixed colour chart")
        toy = custom._toy(spec)
        inst = next(i for i in toy.inst.values() if i.p.id == self.host)
        rows, turns = np.linspace(0.05, inst.p.M - 0.05, 4 * int(inst.p.M) + 1), 4 * max(inst.p.counts)
        T, TH = np.meshgrid(rows, np.arange(turns) * 2 * np.pi / turns, indexing="ij")
        G = inst.base(T, TH).reshape(-1, 3)
        self._toy, self._fabric = toy, {"V": G, "_kd": cKDTree(G), "tops": BARE}
        self._round, self._az = T.reshape(-1) + 0.5, np.asarray(inst.az_of_theta(TH)).reshape(-1)
        left, right = (inst.point(er, s * eaz)[0] for s in (1.0, -1.0))
        half = 0.5 * float(np.linalg.norm(left - right))
        self.u = inst.p.max_radius() * float(np.arcsin(min(half / inst.p.max_radius(), 0.95)))
        self.d = custom._eye_d(spec)
        _, P, N = inst.signed_distance(0.5 * (left + right)[None])
        self._at, self._out, self._left = P[0], N[0], (left - right) / max(2.0 * half, 1e-9)
        self._left = self._left - (self._left @ self._out) * self._out
        self._left /= np.linalg.norm(self._left)
        self._up = np.cross(self._out, self._left)
        down = np.arange(0.0, 2.2 * inst.p.max_radius(), 0.5)
        self._line = down, self._walk(np.zeros_like(down), down)
        nose, mouth, self.snout, self.rim = [], [], 0.0, float("inf")
        closed = [q for f in coats.eye_items(spec) for q in f.get("points", [])]
        self.lid = max([self._depth(inst.point(float(r), float(a))[0]) for r, a, *_ in closed] or [0.5 * self.d])
        for f in spec.get("face", []):
            if coats._host_id(spec, f.get("on")) != self.host or f.get("type") in ("blush", "fringe", "strap", "safety_eye", "eye"):
                continue
            name = str(f.get("role") or f.get("id") or "")
            if name.startswith(("nose", "mouth", "smile", "line", "tongue", "muzzle")) or f.get("type") == "safety_nose":
                spots = [(f["at"]["round"], f["at"].get("az", 0.0))] if "at" in f else f.get("points", [])
                deep = [self._depth(inst.point(float(r), float(a))[0]) for r, a in spots]
                (nose if "nose" in name or f.get("type") == "safety_nose" else mouth).extend(deep)
        for o in toy.inst.values():
            if custom.role_of(o.p.id) == "muzzle" and o.name != inst.name:
                rim = o.base(np.full(24, float(o.p.N)), np.linspace(0, 2 * np.pi, 24, endpoint=False))
                nose = nose or [self._depth(rim.mean(axis=0))]
                deep = [self._depth(p) for p in rim]
                mouth.append(max(deep))
                self.rim = min([self.rim, *deep])
                self.snout = max(self.snout, 0.5 * float(np.ptp(rim @ self._left)))
        self.nose = float(np.mean(nose)) if nose else 0.45 * self.u
        self.mouth = max([*mouth, self.nose + 0.25 * self.d])
        across = np.arange(0.0, 2.2 * inst.p.max_radius(), 0.5)
        reach = (self._walk(across, np.zeros_like(across)) - self._at) @ self._left
        self.side = float(across[int(np.argmax(reach))])
        self.zones = []

    def _walk(self, x, y):
        return self._toy._wrap_drawing(self._fabric, self._at, self._out, self._left, self._up, np.asarray(x, float),
                                       -np.asarray(y, float))[0]

    def _depth(self, P):
        """How far under the eyes a point of the face is."""
        down, line = self._line
        return float(down[int(np.argmin(np.linalg.norm(line - P, axis=1)))])

    def chin(self):
        """How far under the eyes the face turns away under the chin, or a toy in one piece comes to the floor."""
        down, line = self._line
        steep = -np.gradient(line @ self._up, down)
        under = np.nonzero((down > 0.5 * self.d) & (steep < 0.45))[0]
        return float(down[under[0]] if len(under) else down[-1])

    def area(self, beside, above, below, step=2.5):
        """Points all over the middle of the face, in space: `beside` mm to each side, from `above` mm over the eyes to
        `below` mm under them."""
        x, y = np.meshgrid(np.arange(-beside, beside + step, step), np.arange(-above, below + step, step))
        return self._walk(x.ravel(), y.ravel())

    def _where(self, P, step=2.5):
        """The (x, y) in mm of the place on the sheet nearest to a point in space (where an ear is sewn on): the best of every
        fourth line of a grid, then of the lines round it."""
        reach = 1.25 * self.side + self.u
        xs, ys = np.arange(-reach, reach + step, step), np.arange(-4.5 * self.u, 2.0 * self.u + step, step)

        def nearest(i, j):
            x, y = (g.ravel() for g in np.meshgrid(xs[i], ys[j]))
            k = int(np.argmin(np.linalg.norm(self._walk(x, y) - P, axis=1)))
            return int(i[k % len(i)]), int(j[k // len(i)])

        i, j = nearest(np.arange(2, len(xs), 4), np.arange(2, len(ys), 4))
        i, j = nearest(np.arange(max(i - 4, 0), min(i + 5, len(xs))), np.arange(max(j - 4, 0), min(j + 5, len(ys))))
        return float(xs[i]), float(ys[j])

    def ears(self):
        """Where the ears are sewn on: [(x, y, half the width of the ear)] in mm of the sheet."""
        out = []
        for inst in self._toy.inst.values():
            if custom.role_of(inst.p.id) != "ear" or getattr(inst.p, "motif", None) is not None:
                continue
            rim = inst.base(np.full(24, float(inst.p.N)), np.linspace(0, 2 * np.pi, 24, endpoint=False))
            half = 0.5 * float(np.linalg.norm(rim[:, None] - rim[None], axis=2).max())
            out.append((*self._where(rim.mean(axis=0)), half))
        return out

    def places(self, points):
        """The [round, az] of points (x, y) of the sheet, az running on past 180 where the outline goes round."""
        P = np.asarray(points, float)
        i = self._fabric["_kd"].query(self._walk(P[:, 0], P[:, 1]))[1]
        az = np.unwrap((self._az[i] + 180.0) % 360.0 - 180.0, period=360.0)
        return [[round(float(r), 2), round(float(a), 1)] for r, a in zip(self._round[i], az)]

    def put_blush(self, beside, below):
        """The toy's blush to both cheeks: `beside` the middle of the face and `below` the eyes, in half distances between them."""
        r, az = self.places([(beside * self.u, below * self.u)])[0]
        for f in self.spec["face"]:
            if f.get("type") == "blush" and coats._host_id(self.spec, f.get("on")) == self.host:
                f["at"] = {"round": r, "az": az if f.get("mirror") or f["at"].get("az", 0.0) > 0 else -az}

    def outline(self, points):
        """A closed outline through the points of the sheet, its corners rounded, as the polygon of a colour zone. One
        that goes round the piece's first round holds that round too."""
        shape = self.places(rounded(np.asarray(points, float)))
        turn = shape[-1][1] - shape[0][1]
        if abs(turn) > 180.0:
            way = 360.0 if turn > 0 else -360.0
            first = [shape[0][0], round(shape[0][1] + way, 1)]
            pole = 0.0 if np.mean([r for r, _ in shape]) < 0.5 * self._round.max() else round(float(self._round.max()) + 1.0, 1)
            shape = shape + [first, [pole, first[1]], [pole, shape[0][1]]]
        return shape

    def paint(self, zid, colour, half):
        """An area of colour, `half` = its outline on the toy's left in units of `u`. An outline that starts and ends
        on the middle line is one area across the face, any other is a pair."""
        P = np.asarray(half, float) * self.u
        if abs(P[0, 0]) < 1e-6 and abs(P[-1, 0]) < 1e-6:
            sides = [np.vstack([P, (P * [-1.0, 1.0])[-2:0:-1]])]
        else:
            sides = [P, P * [-1.0, 1.0]]
        for side in sides:
            self.zones.append({"id": zid, "colour": colour, "shape": self.outline(side)})

    def patch(self, zid, colour, circles):
        """A soft patch that holds every circle (x, y, radius) mm of the sheet."""
        t = np.arange(10) * np.pi / 5
        P = np.concatenate([np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1) for x, y, r in circles])
        self.zones.append({"id": zid, "colour": colour, "shape": self.outline(P[ConvexHull(P).vertices])})

    def done(self):
        """Lay the areas on the face, under the stitches of the features and over the coat (redrawing replaces)."""
        ids = {z["id"] for z in self.zones}
        old = [z for z in self.part.get("colours", []) if z.get("id") not in ids]
        self.part["colours"] = old + self.zones

    def sew(self, fid, colour, x, y, width, height, turn=0.0, shape="oval", mirror=True):
        """A mark in satin stitch, sizes and place in units of `u`; `turn` = degrees clockwise as you look at it."""
        r, az = self.places([(x * self.u, y * self.u)])[0]
        item = {"type": "satin", "on": self.host, "at": {"round": r, "az": az}, "colour": colour, "id": fid,
                "shape": shape, "width_mm": round(width * self.u, 1), "height_mm": round(height * self.u, 1)}
        if turn:
            item["rotate"] = float(turn)
        if mirror and x:
            item["mirror"] = True
        self.spec.setdefault("face", []).append(item)

    def line(self, fid, colour, points, thick):
        """A back-stitched line on both sides of the face."""
        self.spec.setdefault("face", []).append(
            {"type": "stitch", "on": self.host, "points": self.places(np.asarray(points, float) * self.u),
             "colour": colour, "thickness_mm": round(thick * self.u, 1), "mirror": True, "id": fid})


def rounded(P, step=5):
    """A closed outline through the points P with its corners rounded off (a Catmull-Rom curve)."""
    a, b, c, d = np.roll(P, 1, 0), P, np.roll(P, -1, 0), np.roll(P, -2, 0)
    t = (np.arange(step) / step)[:, None, None]
    Q = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    return Q.transpose(1, 0, 2).reshape(-1, 2)
