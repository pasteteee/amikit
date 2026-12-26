"""What a toy holds in its paws: a heart, a ball, a strawberry, a carrot, a mushroom, an acorn, a fish, a cup of coffee, a sign,
a toy knife. Each is a small stuffed piece worked in rounds from the bottom up (its leaves and fins are little flat pieces sewn
on), as wide as suits the toy that holds it, sewn to the belly by the middle of its back.

- The preset `held_prop` is the thing itself: {"id": "heart", "preset": "held_prop", "kind": "heart"}, its entry `on` the body.
- The op `hold` gives it to a toy: {"op": "hold", "kind": "heart"}. The thing takes the free place between the lap and the
  chin, the arms are sewn on where they reach it and turned until the paws lie on its sides.
  A toy with its face low on its only ball (a keychain) has no room there: the thing stands at its side, in the left paw.
- An arm's entry says `holds`: the id of the thing. Whatever size either of them is given later, the toy turns the arm about
  its seam, as little as it takes, until its paw lies on that piece (`take_hold`). The pattern says to catch the paw there.
"""
from __future__ import annotations

import copy
import functools
import json
import re

import numpy as np
from scipy.spatial import cKDTree

from .rounds import counts, girth

KINDS = ("heart", "ball", "strawberry", "carrot", "mushroom", "acorn", "fish", "coffee", "sign", "knife")
# its width in stitches (round the widest place, a sign's chain) as a share of the stitches round the belly, and the widths it
# comes in
WIDTHS = {"heart": (0.44, range(12, 31, 3)), "ball": (0.54, (12, 15, 18, 24, 30, 36)), "strawberry": (0.44, range(12, 31, 3)),
          "carrot": (0.36, range(12, 25, 3)), "mushroom": (0.50, range(16, 33, 4)), "acorn": (0.54, range(16, 33, 4)),
          "fish": (0.45, range(14, 31, 4)), "coffee": (0.42, range(12, 28, 3)), "sign": (0.25, range(6, 17)),
          "knife": (0.28, range(8, 19, 2))}
COLOURS = {"heart": "red", "ball": "red", "strawberry": "red", "carrot": "orange", "mushroom": "red", "acorn": "tan",
           "fish": "sky", "coffee": "cream", "sign": "cream", "knife": "silver"}
NAMES = {"heart": ("Heart", "Сердечко"), "ball": ("Ball", "Мячик"), "strawberry": ("Strawberry", "Клубничка"),
         "carrot": ("Carrot", "Морковка"), "mushroom": ("Mushroom", "Грибок"), "acorn": ("Acorn", "Жёлудь"),
         "fish": ("Fish", "Рыбка"), "coffee": ("Coffee cup", "Стаканчик кофе"), "sign": ("Sign", "Табличка"),
         "knife": ("Toy knife", "Игрушечный ножик")}


def _norm2(v):
    """The lean of a direction in the plane of the toy's front: (sideways, up) of unit length."""
    length = float(np.hypot(v[0], v[1])) or 1.0
    return v[0] / length, v[1] / length


def _taper(a, b, n):
    """n rounds that go evenly from a to b stitches."""
    return [str(int(round(a + (b - a) * k / (n - 1)))) for k in range(n)]


# ------------------------------------------------------------------------------------------------ the things themselves
class _Thing:
    """One held thing being drawn: its rounds, what is sewn on it, its embroidery."""

    def __init__(self, p, spec, n, w):
        self.p, self.spec, self.n, self.k = p, spec, n, w / 4.0      # (k: how much bigger than in DK cotton)
        self.id = p["id"]
        self.zones, self.extra, self.face = [], [], []

    def colour(self, key, default):
        from .presets import _ensure_colour
        return _ensure_colour(self.spec, self.p.get(key) or (self.p.get("accent") if key != "stem_colour" else None) or default)

    def sew(self, suffix, names, part, entry):
        pid = f"{self.id}_{suffix}"
        self.extra.append((dict(part, id=pid, name_en=names[0], name_ru=names[1], layer="accessory", group=self.id),
                           dict({"part": pid, "on": self.id}, **entry)))

    def stitch(self, suffix, kind, **keys):
        self.face.append(dict({"id": f"{self.id}_{suffix}", "type": kind, "on": self.id, "layer": "accessory"}, **keys))

    def dot(self, suffix, rnd, az, wide, high, colour, **keys):
        self.stitch(suffix, "satin", at={"round": rnd, "az": round((az + 180.0) % 360.0 - 180.0, 1)},
                    width_mm=round(wide * self.k, 1), height_mm=round(high * self.k, 1), shape="oval", colour=colour, **keys)


def _heart(t):
    n = t.n
    t.p.setdefault("flatten", 0.5)
    t.p.setdefault("cleft", round(0.25 * n * t.k, 1))
    return ["mr 4", *(str(k) for k in range(6, n + 1, 3)), f"even {1 if n < 24 else 2}", str(2 * n // 3), str(n // 3)]


# the rounds of a ball and the ones of its stripe, half way up it (the first rounds lie flat: that is above the middle one)
BALLS = {12: (["mr 6", "12", "even 2", "6"], [3, 3]), 15: (["mr 5", "10", "15", "even 2", "10", "5"], [4, 5]),
         18: (["mr 6", "12", "18", "even 3", "12", "6"], [5, 6]), 24: (["mr 6", "12", "18", "24", "even 5", "18", "12", "6"], [6, 8]),
         30: (["mr 6", "12", "18", "24", "30", "even 6", "24", "18", "12", "6"], [7, 9]),
         36: (["mr 6", "12", "18", "24", "30", "33", "36", "even 6", "33", "30", "24", "18", "12", "6"], [9, 11])}


def _ball(t):
    steps, stripe = BALLS[t.n]
    t.zones.append({"rounds": list(stripe), "colour": t.colour("stripe_colour", "cream")})
    return steps


def _strawberry(t):
    n = t.n
    steps = ["mr 6", *(str(k) for k in range(9, n + 1, 3)), f"even {2 if n < 24 else 3}", str(2 * n // 3), str(n // 3)]
    leaf, seed = t.colour("leaf_colour", "green"), t.p.get("seed_colour") or t.p.get("accent") or "yellow"
    from .presets import _ensure_colour
    seed = _ensure_colour(t.spec, seed)
    top = (n - 6) // 3 + (3 if n < 24 else 4)                       # its last round of n stitches
    rows = np.linspace(2.7, top - 0.6, 3 if n < 21 else 4)
    for i, r in enumerate(rows):
        m = 3 + i + (n >= 21)
        for j in range(m):
            t.dot(f"seed{i + 1}_{j + 1}", round(float(r), 1), (j + 0.5 * (i % 2)) * 360.0 / m, 1.8, 2.6, seed)
    t.sew("calyx", ("Strawberry leaves", "Листики клубнички"),
          {"motif": {"kind": "star", "points": 5, "length": 3 if n < 21 else 4, "tall": "hdc"}, "colour": leaf},
          {"at": {"round": "end"}, "applique": True, "drape": True, "drape_over": False, "lift": round(1.3 * t.k, 1)})
    t.sew("stem", ("Strawberry stalk", "Черешок клубнички"),
          {"cord": {"length_mm": round(6.5 * t.k, 1), "thickness_mm": round(2.6 * t.k, 1), "curl_deg": 30}, "colour": leaf},
          {"at": {"round": "end"}, "dir": [0.12, 1, 0.05]})
    return steps


def _carrot(t):
    n = t.n
    L = round(0.72 * n)
    steps = ["mr 5", *_taper(6, n, L), "even 1", str(2 * n // 3), "6" if n < 18 else str(n // 3)]
    N = L + 4
    line = t.colour("line_colour", "rust")
    for i, (q, az, wide) in enumerate(((0.40, -24, 34), (0.56, 26, 30), (0.70, -22, 30), (0.28, 16, 40), (0.63, 150, 30),
                                       (0.45, -150, 30)), start=1):
        r = round(q * N, 1)
        t.stitch(f"line{i}", "stitch", points=[[r, az - wide / 2], [r, az + wide / 2]], colour=line,
                 thickness_mm=round(1.1 * t.k, 2))
    leaf = t.colour("leaf_colour", "green")
    c = 5 + (n >= 15) + (n >= 18) + (n >= 21)
    t.sew("top", ("Carrot leaf, middle", "Листик морковки, средний"),
          {"motif": {"kind": "leaf", "chain": c + 1, "tall": "dc", "tip": "none"}, "colour": leaf},
          {"at": {"round": "end"}, "attach": "edge", "dir": [0, 1, -0.12], "face": [0, 0, 1], "sink": 0.8})
    t.sew("leaf", ("Carrot leaf, side", "Листик морковки, боковой"),
          {"motif": {"kind": "leaf", "chain": c, "tall": "dc", "tip": "none"}, "colour": leaf},
          {"at": {"round": N - 0.6, "az": 80}, "attach": "edge", "dir": [0.62, 1, 0.05], "face": [0, 0, 1], "mirror": True,
           "sink": 0.8})
    return steps


MUSHROOMS = {16: (["mr 6", "10", "13", "15", "16", "16", "11", "8", "8", "9", "6"], 7),
             20: (["mr 6", "10", "14", "17", "19", "20", "20", "14", "9", "9", "10", "11", "6"], 8),
             24: (["mr 6", "12", "16", "20", "22", "24", "24", "17", "11", "10", "10", "12", "12", "6"], 8),
             28: (["mr 6", "12", "18", "22", "25", "27", "28", "28", "20", "13", "12", "12", "13", "14", "7"], 9),
             32: (["mr 6", "12", "18", "24", "27", "30", "32", "32", "32", "22", "14", "13", "13", "14", "16", "8"], 10)}


def _mushroom(t):
    steps, stalk = MUSHROOMS[t.n]
    cream = t.colour("dot_colour", "cream")
    t.zones.append({"rounds": [stalk, len(steps)], "colour": cream})
    d = 3.2 + 0.05 * (t.n - 16)
    for i, (r, az) in enumerate(((0.8, 0), (0.55, 38), (0.5, -44), (0.18, 0), (0.75, 88), (0.75, -88), (0.5, 128), (0.5, -128),
                                 (0.8, 172)), start=1):
        t.dot(f"dot{i}", round(1.0 + r * (stalk - 2.2), 1), az, d, 0.92 * d, cream)
    return steps


def _acorn(t):
    n = t.n
    nut = 3 * n // 4
    up = [k for k in (6, 9 if nut < 18 else 8, 12, 15, 18, 21, 24) if k <= nut]
    body = [f"mr {up[0]}", *(str(k) for k in up[1:]), f"even {2 + (n >= 20) + (n >= 28)}"]
    first = len(counts(body)) + 1
    steps = [*body, f"flo {n}", f"even {1 if n < 28 else 2}", str(3 * n // 4), str(n // 2), "6" if n < 24 else str(n // 4)]
    cap = t.colour("cap_colour", "brown")
    t.zones.append({"rounds": [first, len(counts(steps))], "colour": cap})
    t.sew("stem", ("Acorn stalk", "Черешок жёлудя"),
          {"cord": {"length_mm": round(7.0 * t.k, 1), "thickness_mm": round(3.0 * t.k, 1), "curl_deg": 25}, "colour": cap},
          {"at": {"round": "end"}, "dir": [0.1, 1, 0]})
    return steps


FISHES = {14: ["mr 6", "10", "14", "even 2", "12", "9", "6"], 18: ["mr 6", "10", "14", "18", "even 3", "15", "12", "9", "6"],
          22: ["mr 6", "11", "16", "20", "22", "even 4", "19", "15", "11", "7"],
          26: ["mr 6", "12", "18", "22", "26", "even 5", "23", "19", "15", "11", "7"],
          30: ["mr 6", "12", "18", "24", "27", "30", "even 6", "27", "23", "18", "13", "8"]}


def _fish(t):
    steps = FISHES[t.n]
    c = counts(steps)
    fin = t.colour("fin_colour", "blue")
    t.p.setdefault("flatten", 0.42)
    wide = c.index(max(c)) + 1
    t.zones += [{"rounds": [wide + k, wide + k], "colour": fin} for k in ((1, 3) if t.n > 14 else (1,))]
    t.sew("tail", ("Fish tail", "Хвостик рыбки"),
          {"motif": {"kind": "heart", "rounds": 0 if t.n < 26 else 1, "sew": "base"}, "colour": fin},
          {"at": {"round": "end"}, "attach": "edge", "sink": round(1.0 * t.k, 1)})
    from .presets import _ensure_colour
    t.dot("eye", round(0.42 * wide + 1.2, 1), 0.0, 3.1, 3.5, _ensure_colour(t.spec, "black"))
    return steps


def _coffee(t):
    n = t.n
    foot = n - 3
    disc = ["mr 6", *(str(k) for k in range(12, foot, 6)), *([str(foot)] if foot > 9 else [])]
    wall = [f"blo {foot}", "even 1", str(foot + 1), "even 1", str(n), f"even {1 if n < 18 else 2}"]
    lid = [f"flo {n + 3}", "even 1", f"blo {n - 1}", str(2 * n // 3), str(n // 3)]
    a, b = len(counts(disc)), len(counts(disc + wall))
    t.zones += [{"rounds": [a + 2, b - 1], "colour": t.colour("sleeve_colour", "tan")},
                {"rounds": [b + 1, len(counts(disc + wall + lid))], "colour": t.colour("lid_colour", "brown")}]
    t.stitch("logo", "satin", at={"round": round((a + b + 1) / 2 + 0.7, 1), "az": 0.0}, width_mm=round(7.0 * t.k, 1),
             height_mm=round(6.4 * t.k, 1), shape="heart", colour=t.p["colour"])
    return [*disc, *wall, *lid]


def _sign(t):
    n = t.n
    high = max(4, round(0.62 * n))
    t.p.setdefault("flatten", 0.3)
    t.p.setdefault("stuff", "light")
    detail, ink = str(t.p.get("sign_detail") or "heart").lower(), t.colour("accent_colour", "red")
    if detail in ("lines", "text"):
        for i, (q, w) in enumerate(((0.72, 34.0), (0.5, 40.0), (0.28, 26.0)), start=1):
            r = round(1 + q * high, 1)
            t.stitch(f"line{i}", "stitch", points=[[r, -w], [r, w]], colour=ink, thickness_mm=round(1.4 * t.k, 2))
    elif detail != "none":
        t.sew("heart", ("Heart for the sign", "Сердечко на табличку"), {"motif": {"kind": "heart", "rounds": 0}, "colour": ink},
              {"at": {"round": round(0.5 * high + 1.2, 1), "az": 0}, "applique": True, "lift": round(1.2 * t.k, 1)})
    return [f"ch {n}", f"even {high}"]


def _knife(t):
    n = t.n
    grip = n - 3
    handle = [f"mr {min(6, grip)}", *(["12"] if grip > 12 else []), *([str(grip)] if grip > 6 else []), f"even {2 + n // 4}"]
    a = len(counts(handle))
    blade = [f"blo {n}", str(n + 1), f"even {n // 4 + 1}", str(n), str(n - 1), str(n - 2), *(str(k) for k in range(n - 4, 3, -2))]
    t.zones.append({"rounds": [1, a], "colour": t.colour("handle_colour", "charcoal")})
    t.p.setdefault("flatten", 0.55)
    return [*handle, *blade]


DRAW = {"heart": _heart, "ball": _ball, "strawberry": _strawberry, "carrot": _carrot, "mushroom": _mushroom, "acorn": _acorn,
        "fish": _fish, "coffee": _coffee, "sign": _sign, "knife": _knife}
# how it stands in the paws: which way its rounds go from the first one, and how it leans
STANDS = {"ball": [0.28, 1, 0], "carrot": [0.22, 1, 0], "mushroom": [0.08, -1, 0], "fish": [-0.55, -1, 0], "knife": [-0.5, 1, 0]}
LIES = {"carrot": [1, 0.3, 0], "fish": [-1, 0.12, 0], "knife": [-1, 0.35, 0]}      # held across where it has no room upright


def held_prop(p, entry, spec):
    """The preset `held_prop`: (rounds, colour zones, [(part, entry)] sewn on it, embroidery) of the thing `kind`, `size` 1 =
    as wide as suits the piece it is sewn to. Its own keys: `colour`, `accent` or one of leaf_colour, seed_colour, cap_colour,
    stripe_colour, dot_colour, fin_colour, sleeve_colour, lid_colour, handle_colour, `sign_detail` (heart | lines | none)."""
    from .presets import _arm_round, _az, _ensure_colour, _host_info
    kind = str(p.get("kind") or "heart").lower()
    if kind not in KINDS:
        raise ValueError(f"part {p['id']}: held_prop kind {kind!r} (one of {', '.join(KINDS)})")
    info = _host_info(spec, entry, default_on="body")
    share, widths = WIDTHS[kind]
    size = min(max(float(p.get("size") or 1.0), 0.4), 1.8)
    n = min(widths, key=lambda q: abs(q - share * girth(info["cp"]) * size))
    p["colour"] = _ensure_colour(spec, p.get("colour") or COLOURS[kind])
    p.setdefault("layer", "accessory")
    p.setdefault("group", p["id"])
    p.setdefault("name_en", NAMES[kind][0])
    p.setdefault("name_ru", NAMES[kind][1])
    p.setdefault("end", "closed")
    thing = _Thing(p, spec, n, info["sw"])
    steps = DRAW[kind](thing)
    p.setdefault("stuff", "firm")
    lying = info["horizontal"]
    entry.setdefault("at", {"round": round(0.75 * info["N"], 1) if lying else _arm_round(spec, info["on"], info["N"]),
                            "az": _az(info["a0"] + (180.0 if lying else 0.0))})
    if "attach" not in entry:
        entry.setdefault("across", "body")
        entry.setdefault("dir", list(STANDS.get(kind, [0, 1, 0])))
        entry.setdefault("face", [0, 0, 1])
        entry.setdefault("sink", 0.0)
    out, up = _norm2(entry.get("dir") or [0, 1, 0])
    for q, e in thing.extra:                                         # (what is sewn on it leans as it does)
        if q["id"].endswith("_tail"):
            e.update(dir=[round(float(v), 3) for v in entry["dir"]], face=[0, 0, 1])
        elif isinstance(e.get("dir"), list) and not e.get("mirror"):
            x, y, z = e["dir"]
            e["dir"] = [round(up * x + out * y, 3), round(up * y - out * x, 3), z]
    return steps, thing.zones, thing.extra, thing.face


# ------------------------------------------------------------------------------------------------ the paws on it
PRESS = 0.6                  # mm a paw is pressed into the thing it holds
TOUCH, DEEP = 1.0, -3.0      # a paw that ends this near to it, and no deeper in it than this, lies on it already (in DK cotton)
REACH_TURN = 100.0           # degrees an arm is turned about its seam at the most
TURN_ALONE = 30.0            # and the second one of a pair from where it is the mirror image of the first


def gap(inst, X):
    """How far the points X are from the surface of a placed piece (< 0 inside it), and the points of the surface next to them."""
    tree, P, N, _ = inst.kd()
    d, i = tree.query(X.reshape(-1, 3))
    # (beside the open end of a leg the nearest loop looks away from a point that is not in the leg at all)
    inside = (np.einsum("ij,ij->i", X.reshape(-1, 3) - P[i], N[i]) < -0.5 * d) & (d < 1.2 * inst.p.max_radius())
    return np.where(inside, -d, d).reshape(X.shape[:-1]), P[i].reshape(X.shape)


def touching(inst, thing, both=False):
    """The gap between the free half of a limb and the piece it holds (< 0 where it is pressed in). `both`: halfway between this
    and the gap its mirror image leaves (a crocheted ball is a little lopsided, each round climbs)."""
    X, N, T = inst.samples(per_round=4, per_stitch=2)
    Y, free, gaps = thing.samples(per_round=4, per_stitch=2)[0], T < 0.5 * inst.p.M, []
    for side in ([1.0, 1.0, 1.0], [-1.0, 1.0, 1.0])[:2 if both else 1]:
        near = gap(thing, X[free] * side)[0].min()
        # (a thin end that is inside the paw altogether, the tip of a blade, meets none of the paw's loops)
        d, i = cKDTree(X).query(Y * side)
        within = (np.einsum("ij,ij->i", Y * side - X[i], N[i]) < -0.5 * d) & (d < 1.2 * inst.p.max_radius()) & free[i]
        gaps.append(min(near, -d[within].max()) if within.any() else near)
    return float(np.mean(gaps))


def lies_on(inst, thing):
    """Does the free half of a limb touch the piece it holds, and is it pressed in no deeper than soft pieces are?"""
    k = max(0.7, inst.p.w / 4.0)
    return DEEP * k <= touching(inst, thing) <= TOUCH * k


class Limb:
    """A limb turned about its seam: where its centre line runs for any direction, and how near it comes to the pieces round
    it. `P`: the point it is sewn to; `toward`: the side it is bent to."""

    def __init__(self, inst, P, toward=None, p=None):
        self.p, self.P = p or inst.p, np.asarray(P, float)
        M = float(self.p.M)
        self.t = np.linspace(0.35, 0.72 * M, 13)                     # (its free part, from the end up)
        bend = self.p.bend or {}
        if toward is None:
            toward = bend.get("toward", (0.0, 0.0, 1.0))
        self.toward = np.asarray(toward, float)
        line = np.array([self.p.anchor(t, bend_phi=0.0, bend_free_start=True) for t in [*self.t, M]])
        self.along, self.aside = line[-1, 2] - line[:-1, 2], line[:-1, 0] - line[-1, 0]
        self.r = np.array([self.p.local_points(np.full(24, t), np.linspace(0, 2 * np.pi, 24, endpoint=False)) for t in self.t])
        self.r = 0.5 * np.sqrt(np.ptp(self.r[..., 0], axis=1) * np.ptp(self.r[..., 1], axis=1))
        self.lies = 1.0 + 3.0 * np.clip((self.t / M - 0.4) / 0.32, 0.0, 1.0)      # (an arm lies on the body near its seam)

    def line(self, D):
        """The centre line (n, 13, 3) of the free part for the directions D (n, 3)."""
        side = self.toward - (D @ self.toward)[:, None] * D
        side = side / np.maximum(np.linalg.norm(side, axis=1), 1e-6)[:, None]
        return self.P + self.along[None, :, None] * D[:, None] + self.aside[None, :, None] * side[:, None]

    def paw(self):
        """Which points of the centre line are its paw."""
        return self.t <= max(1.2, min(4.0, 0.42 * self.p.M))

    def paws_gap(self, thing, C):
        """How far the paw of the centre lines C (n, 13, 3) is from the thing (< 0 where it is pressed in), and the points of the
        thing next to its rounds: one behind the paw, beside the forearm, is no nearer to it than the paw's last round."""
        paw = self.paw()
        g, Q = gap(thing, C[:, paw])
        along = np.gradient(C, axis=1)[:, paw]
        step = np.linalg.norm(along, axis=-1)
        ahead = np.einsum("nki,nki->nk", Q - C[:, paw], along) / np.maximum(step, 1e-6)
        aside = np.sqrt(np.maximum(((Q - C[:, paw]) ** 2).sum(axis=-1) - ahead ** 2, 0.0)) - self.r[paw]
        off = np.maximum(np.abs(ahead) - 0.5 * step, 0.0)
        return np.where((g < 0) | (off == 0) & (aside < 0), np.minimum(g, np.hypot(ahead, aside + self.r[paw])) - self.r[paw],
                        np.hypot(off, np.maximum(aside, 0.0))), Q


def directions(step=7.0):
    """Unit vectors all over the sphere, about `step` degrees apart."""
    n = int(round(4 * np.pi / np.radians(step) ** 2))
    k = np.arange(n) + 0.5
    y, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - y * y)
    return np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1)


def cone(d, deg, n=40):
    """n unit vectors within `deg` degrees of d, d itself the first."""
    k = np.arange(n)
    th, a = np.radians(deg) * np.sqrt(k / max(n - 1, 1)), np.pi * (3 - 5 ** 0.5) * k
    e1 = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    return np.cos(th)[:, None] * d + np.sin(th)[:, None] * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)


def _over(x, most):
    """How far x is over `most`, squared."""
    return np.maximum(x - most, 0.0) ** 2


def reach(limb, thing, others, D, like=None, both=False, press=PRESS, face=(), front=None, hidden=0.0):
    """What each of the directions D costs a limb that is to hold `thing`: its paw lies on it (pressed in `press` mm), its free
    part goes through none of the pieces `others` = [(piece, how deep it may press into it)]. `like(D, Q)` = what else counts,
    Q the point of the thing next to the paw. `both`: the other limb of the pair, its mirror image, has to reach it too. `face`:
    what the limb must not be seen in front of (`_face`); `front`: points of the thing's front, most of which stay in sight
    (the share `hidden` of them is behind something else already)."""
    C, r, paw = limb.line(D), limb.r, limb.paw()
    g, Q = limb.paws_gap(thing, C)
    k = g.argmin(axis=1)
    g, Q = g[np.arange(len(D)), k], Q[np.arange(len(D)), k]
    cost = 3.0 * _over(np.abs(g + press), 0.25)
    if both:
        m = limb.paws_gap(thing, C * [-1.0, 1.0, 1.0])[0].min(axis=1)
        cost = cost + 3.0 * _over(np.abs(m + press), 0.6)
    # (the forearm lies beside the thing or on it, not through it)
    cost = cost + 0.6 * _over(-(gap(thing, C[:, ~paw])[0] - r[~paw]).min(axis=1), 1.5)
    for piece, deep in others:
        cost = cost + 0.8 * _over(-(gap(piece, C)[0] - r) - deep * limb.lies, 0.0).max(axis=1)
    if len(face):
        cost = cost + hides(limb, D, face)
    if front is not None:
        cost = cost + 15.0 * _over(hidden + (2.0 if both else 1.0) * covers(limb, D, front), 0.1)
    return (cost if like is None else cost + like(D, Q)), g


def hides(limb, D, face):
    """What it costs that the limb is seen in front of the eyes or the mouth: `face` as `_face` gives it."""
    C, cost = limb.line(D), np.zeros(len(D))
    for q, r, _ in face:
        deep = limb.r + r + 0.4 - np.linalg.norm(C[..., :2] - q[:2], axis=-1)
        cost += 0.8 * _over(np.where(C[..., 2] + limb.r > q[2], deep, 0.0), 0.0).max(axis=1)
    return cost


def covers(limb, D, front):
    """The share of the points `front` that the limb is seen in front of."""
    C = limb.line(D)
    d = (C[:, :, None, 0] - front[None, None, :, 0]) ** 2 + (C[:, :, None, 1] - front[None, None, :, 1]) ** 2
    return ((d < limb.r[None, :, None] ** 2) & (C[:, :, None, 2] > front[None, None, :, 2])).any(axis=1).mean(axis=1)


def _best(limb, thing, others, D, **keys):
    """The cheapest of the directions D, looked for closer and closer round the best ones."""
    cost, g = reach(limb, thing, others, D, **keys)
    for deg in (6.0, 2.5, 1.0, 0.4):
        near = np.concatenate([cone(D[k], deg, 24) for k in np.argsort(cost)[:3]])
        c, h = reach(limb, thing, others, near, **keys)
        D, cost, g = np.concatenate([D, near]), np.concatenate([cost, c]), np.concatenate([g, h])
    k = int(np.argmin(cost))
    return D[k], float(cost[k]), float(g[k])


def _in_the_way(toy, names):
    """The stuffed pieces a limb must not go through, with how deep it may press into each: all but the pieces `names`."""
    out = []
    for q in toy.inst.values():
        if q.name in names or not q.placed or q.app is not None or q.p.stuff == "none" or getattr(q.p, "motif", None) is not None:
            continue
        out.append((q, 1.2 if q.p.id.startswith(("body", "tube")) else 0.8))
    return out


def _turn_onto(toy, e, thing, pair, most):
    """The arm of the entry e turned about its seam, as little as it takes and `most` degrees at most, until its paw lies on the
    thing. `pair`: the arms that go that way, this one and its mirror image."""
    inst, both = toy.inst[e["name"]], len(pair) > 1
    d0 = np.asarray(getattr(inst, "avoid_dir", e.get("dir", e["_nP"])), float)
    d0 = d0 / np.linalg.norm(d0)
    P = inst.to_world(inst.p.anchor(float(inst.p.M), **inst.lp)[None])[0]
    toward = e.get("bend_toward")
    if toward is None and inst.mirror and inst.p.bend:
        x, y, z = inst.p.bend.get("toward", (0.0, 0.0, 1.0))
        toward = (-x, y, z)
    limb = Limb(inst, P, toward)
    others = _in_the_way(toy, {e["holds"], thing.name, *(q.name for q in pair), *(x["name"] for q in pair for _, x in toy._sewn_on(q.name)),
                               *(x["name"] for _, x in toy._sewn_on(thing.name))})
    far = lambda D, Q: (np.degrees(np.arccos(np.clip(D @ d0, -1, 1))) / 30.0) ** 2
    D, press, tried = cone(d0, most, 420), PRESS, []
    for _ in range(4):
        d, _, _ = _best(limb, thing, others, D, like=far, both=both, press=press)
        toy._place_again(e, dir=[round(float(v), 3) for v in d], avoid=False, _turned_to=e["holds"])
        g = touching(toy.inst[e["name"]], thing, both=both)
        tried.append((abs(g + PRESS), e["dir"]))
        if tried[-1][0] < 0.25:
            break
        press, D = press + g + PRESS, cone(d, 12.0, 60)
    toy._place_again(e, dir=min(tried, key=lambda q: q[0])[1])
    toy._sew_on_again(e["name"])


def take_hold(toy):
    """Every arm whose entry says `holds` is turned about its seam, as little as it takes, until its paw lies on the piece it
    names; one that lies on it already stays. The second arm of a pair goes the same way, and on to its own side of a thing that
    leans where that is not enough. An arm too short for it is flagged."""
    for e in list(toy.entries):
        held = e.get("holds")
        inst = toy.inst.get(e.get("name"))
        if not held or inst is None or e.get("attach", "end") != "end" or e.get("_nP") is None:
            continue
        thing = next((q for q in toy.inst.values() if held in (q.name, q.p.id)), None)
        if thing is None:
            toy.flags.append(f"{inst.name}: holds {held!r}, a piece this toy does not have")
            continue
        left = next((x for x in toy.entries if x.get("name") == e.get("_pair_left")), None)
        second = left is not None and bool(left.get("holds"))
        if second and "_turned_to" in left:
            toy._place_again(e, dir=[-left["dir"][0], *left["dir"][1:]], avoid=False)
            toy._sew_on_again(e["name"])
        inst = toy.inst[e["name"]]
        if lies_on(inst, thing):
            continue
        right = next((x for x in toy.entries if x.get("_pair_left") == e["name"]), None)
        other = [toy.inst[right["name"]]] if right is not None and right["name"] in toy.inst else []
        _turn_onto(toy, e, thing, [inst, *other], TURN_ALONE if second else REACH_TURN)
        inst = toy.inst[e["name"]]
        short = touching(inst, thing)
        if short > 0 and not lies_on(inst, thing):
            toy.flags.append(f"{inst.name}: its end stops {short:.0f} mm short of the {thing.p.id} it holds")


# ------------------------------------------------------------------------------------------------ the op `hold`
ARMS = ("arm", "wing", "hand", "flipper")
FRONT = (66.0, 53.0, 40.0)   # an arm that holds something may be sewn on nearer to the front (degrees round from it)
LONGER = (2, 4)              # rounds a short arm gets
BENDS = (45.0, 75.0, 100.0)  # what an arm longer than its way to the thing is bent at the elbow
SHARP, LONG_ARM = 125.0, 20  # and one of so many rounds, which else goes through the lap with a thing before the belly
SIZES = (1.0, 0.86, 0.74, 0.62, 0.5)
GRIPS = {"mushroom": 0.3, "knife": 0.2, "acorn": 0.42, "carrot": 0.55, "sign": 0.42}      # how high up the thing the paws are
BELLY_GIVES = 2.0            # mm the belly is pressed in behind the thing
CLOTH = 2.5                  # mm a garment holds the thing off the belly
PLACES = 10                  # so many places on the belly are tried at the most
CLOSER = 3                   # so many ways to hold it are looked at closer at the most, for every place the thing could have
CLEAR = 1.2                  # the cost of a good hold
SMALLER, BENT = 0.7, 0.8     # of every size smaller, and of the best hold there is with a bent arm
SOSO = 4.0                   # of one that calls for the thing to lie across instead, if it is of that kind
NO_ROOM = 16.0               # and of what is no hold at all
IN_FRONT = 4.0               # what is held in front at such a cost may as well be at the side, with one paw on it:
FACE_LOW, HEAD_UP = -3.0, 2.0          # rather there if the toy's face is on its body, where it hides the smile, else rather not
BESIDE = (50.0, 57.0, 64.0, 71.0)      # how far round from the front it is there (degrees)
UPRIGHT = {"carrot": [0.3, 1, 0], "mushroom": [0.1, -1, 0], "fish": [-0.3, -1, 0], "knife": [0.35, 1, 0]}      # how it stands there
LOOKS = [0.35, 0, 1]         # and which way it faces: to where the picture of the toy is taken from
SEEN_FROM = (0.0, 15.0)      # from the front and from there (degrees) the eyes and the mouth stay in sight


def _arms_of(spec, body):
    """The entries of the arms sewn to the body by their end, a chick's stuffed wings among them (a flat wing holds nothing)."""
    from .custom import is_worn
    parts = {p["id"]: p for p in spec["parts"]}
    out = []
    for e in spec.get("assembly", []):
        p = parts.get(e["part"], {})
        words = re.findall("[a-z]+", re.sub("([A-Z])", r"_\1", e["part"]).lower())
        if (e.get("on") == body and set(words) & set(ARMS) and p.get("rounds") and p.get("stuff") != "none" and not is_worn(p)
                and e.get("attach", "end") == "end" and not e.get("applique") and not e.get("around")):
            out.append(e)
    return out


def _feature(f):
    """What an eye or a piece of embroidery is on a face: "eye", "mouth" (a nose and a beak too), or None."""
    name = f"{f.get('id', '')} {f.get('role', '')} {f['type']}".lower()
    return "eye" if "eye" in name else "mouth" if re.search("mouth|smile|nose|beak", name) else None


def _face(toy):
    """[(place, mm around it, "eye" or "mouth")] of what has to stay in sight: the eyes, the nose, the mouth, a beak."""
    out = []
    for f in toy.spec.get("face", []):
        what, at, wide = _feature(f), f.get("at") or {}, f.get("size_mm") or f.get("width_mm") or 0.0
        spots = f.get("points") or ([(at["round"], at.get("az", 0.0))] if isinstance(at.get("round"), (int, float)) else [])
        if what is None or f.get("layer") == "accessory":
            continue
        paired = f["on"] in toy.pairs or f"{f['on']}_L" in toy.inst
        for side, sign in ((("L", 1.0), ("R", -1.0)) if f.get("mirror") else ((None, 1.0),)):
            inst = toy.inst.get(toy._side(f["on"], side if paired else None))
            if inst is not None:
                out += [(inst.point(float(r), (1.0 if paired else sign) * float(az))[0], 0.4 * float(np.max(wide)), what)
                        for r, az in spots]
    for inst in toy.inst.values():
        named = re.match("(eye|beak|bill|muzzle|snout)", inst.p.id)
        if named:
            X = inst.samples(per_round=2, per_stitch=1)[0]
            low, high = X.min(axis=0), X.max(axis=0)
            if named[1] != "muzzle" or not any(np.all(q > low - 2) and np.all(q < high + 2) for q, _, w in out if w == "mouth"):
                out.append((np.array([*(0.5 * (low + high))[:2], high[2]]), 0.3 * float((high - low)[:2].min()),
                            "eye" if named[1] == "eye" else "mouth"))
    return out


def _seen_from(deg):
    """Points (or normals) times this are seen from the front as they are from `deg` degrees to the side."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class _Scene:
    """The toy with the thing on its belly, or `beside` it for one paw, for trying where the thing and the arms go."""

    def __init__(self, spec, pid, body, beside=False):
        from .toy import Toy
        bare = _undressed(spec, pid)
        # (what it wears round its belly is left off: the thing is sewn on over it)
        self.cloth = CLOTH if any(e.get("on") == body and (e.get("around") or e.get("conform")) and e not in bare["assembly"]
                                  for e in spec["assembly"]) else 0.0
        entry = next(e for e in bare["assembly"] if e["part"] == pid)
        if beside:                                                   # (it stands upright: the slope of the belly does not turn it)
            entry["across_round"] = round(0.5 * len(counts(next(p for p in bare["parts"] if p["id"] == pid)["rounds"])), 1)
        self.beside, self.lies = beside, {k: copy.deepcopy(entry[k]) for k in ("dir", "face") if k in entry}
        self.toy = toy = Toy(bare)
        self.pid, self.body = pid, toy.inst[body]
        self.entry = next(e for e in toy.entries if e["part"] == pid)
        ids = {e["part"] for e in _arms_of(spec, body)}
        self.arms = [e for e in toy.entries if e["name"] in toy.inst and e["part"] in ids
                     and not (beside and float((e.get("at") or {}).get("az", 0.0)) < 0)]
        self.long_arms = any(toy.inst[e["name"]].p.N >= LONG_ARM for e in self.arms)
        self.own = {pid, *(x["name"] for _, x in toy._sewn_on(pid))}
        for e in self.arms:
            self.own |= {e["name"], *(x["name"] for _, x in toy._sewn_on(e["name"]))}
        self.solid = [q for q, _ in _in_the_way(toy, self.own | {body})]
        self.face, self.table = _face(toy), toy._table(self.own)
        # (what is seen in the way: its z by 4 mm of the picture; a thing beside the toy is behind a leg only in the picture)
        self.turn, self.near = _seen_from(SEEN_FROM[1] if beside else 0.0), {}
        X = np.concatenate([q.samples(per_round=2, per_stitch=1)[0] for q in self.solid] or [np.zeros((0, 3))]) @ self.turn
        for (i, j), z in zip(np.floor(X[:, :2] / 4.0).astype(int).tolist(), X[:, 2].tolist()):
            self.near[i, j] = max(z, self.near.get((i, j), -1e9))
        if beside:
            at = self.arms[0]["at"]
            self.shoulder = self.body.point(at["round"], at.get("az", 0.0))[0][1]
            self.free = self._round_the_side(self.seats())
        else:
            self._to_the_middle()
            self.free = self._up_and_down(self.seats())

    @property
    def thing(self):
        return self.toy.inst[self.pid]

    def _up_and_down(self, seats):
        """The five cheapest of these places, and more of the good ones on a body that is long beside the thing: the cheapest are
        all at the throat there, and long arms do not take hold of it so high up."""
        good = [q for q in seats if q[0] < seats[0][0] + 2.0]
        out = good[:5]
        tall = float(np.ptp(self.thing.samples(per_round=2, per_stitch=1)[0][:, 1])) / self.body.p.h
        while out and len(out) < PLACES:
            apart, far = max((min(abs(q[1][0] - s[1][0]) for s in out), q) for q in good)
            if apart < 0.2 * tall:
                break
            out.append(far)
        return out

    def _round_the_side(self, seats):
        """The cheapest of these places, no two of them next to each other."""
        out = []
        for cost, (rnd, sink, az) in seats:
            if len(out) < PLACES and all(az != a or abs(rnd - r) > 0.8 for _, (r, _, a) in out):
                out.append((cost, (rnd, sink, az)))
        return out

    def _to_the_middle(self):
        """A thing that leans is sewn on a little to one side: its middle is before the middle of the belly then."""
        at = self.entry["at"]
        r, az = 0.5 * self.body.p.N, float(at.get("az", 0.0))
        self.seat(r, 0.0)
        X = self.thing.samples(per_round=2, per_stitch=1)[0]
        front, back = (self.body.point(r, a)[0] for a in (az, az + 180.0))
        aside = 0.5 * (X[:, 0].min() + X[:, 0].max()) - 0.5 * (front[0] + back[0])
        at["az"] = round(az - float(np.degrees(np.arcsin(np.clip(aside / (0.5 * np.linalg.norm(front - back)), -0.5, 0.5)))), 1)

    def seat(self, rnd, sink=None, az=None):
        """Sew the thing on at this round of the body: its back presses the belly in a little where it is the thickest."""
        at = {"round": round(float(rnd), 1), "az": self.entry["at"].get("az", 0.0) if az is None else az}
        for key in ("dir", "face"):                      # (these were laid along the belly at the place it had before)
            self.entry.pop(key, None)
        self.toy._place_again(self.entry, at=at, sink=sink or 0.0, **self.lies)
        if sink is None:
            X = self.thing.samples(per_round=2, per_stitch=1)[0]
            gives = min(BELLY_GIVES, 0.25 * float(np.ptp(X[:, 2]))) - self.cloth
            sink = round(float(np.clip(gives + gap(self.body, X)[0].min(), -8.0, BELLY_GIVES)), 1)
            self.toy._place_again(self.entry, sink=sink)
        self.toy._sew_on_again(self.pid)
        return sink

    def crowded(self):
        """What it costs that the thing is where it is: in the head or in the legs, before the face, under the table."""
        X = self.thing.samples(per_round=2, per_stitch=1)[0]
        seen = np.concatenate([X] + [self.toy.inst[x["name"]].samples(per_round=2, per_stitch=1)[0]
                                     for _, x in self.toy._sewn_on(self.pid) if x["name"] in self.toy.inst])
        low, high = seen[:, 1].min(), X[:, 1].max()
        cost = 4.0 * float(_over(self.table - low, 0.3))
        chin = min([q[1] for q, _, what in self.face if what == "mouth"] or [q[1] for q, _, _ in self.face] or [np.inf])
        if not self.beside:
            cost += 0.6 * float(_over(0.4 * low + 0.6 * high - chin, 0.0))          # (it is held under the chin, not above the eyes)
            cost += 0.6 * float(np.clip((chin - high) / 15.0, 0.0, 1.0))           # (but rather there than down in the lap)
        else:
            cost += 0.1 * float(_over(0.5 * (X[:, 1].min() + high) - self.shoulder, 0.0))       # (no higher than the paw is)
        for q in self.solid:
            legs = bool(re.match("(?:hind_)?(?:leg|foot|feet|paw)", q.p.id))
            cost += (0.5 if legs else 1.5) * float(_over(-gap(q, X)[0].min(), 1.5 if legs else 0.4))
        for turn in (_seen_from(deg) for deg in (SEEN_FROM if self.beside else SEEN_FROM[:1])):
            shown = seen @ turn
            for what in ("eye", "mouth"):
                over = [((np.abs(shown[:, :2] - (q @ turn)[:2]) < 2.2 + r).all(axis=1) & (shown[:, 2] > (q @ turn)[2] - 1.0)).any()
                        for q, r, w in self.face if w == what]
                cost += 12.0 * float(np.mean(over or [0.0]))
        return cost

    def front(self):
        """Points of the thing's front and the share of them that something else is seen before."""
        X, N, _ = self.thing.samples(per_round=1, per_stitch=0.7)
        X = X[(N @ self.turn)[:, 2] > 0.25]
        X = X[:: 1 + len(X) // 48]
        shown = X @ self.turn
        cells = np.floor(shown[:, :2] / 4.0).astype(int).tolist()
        return X, float(np.mean([self.near.get((i, j), -1e9) > z + 1.0 for (i, j), z in zip(cells, shown[:, 2])] or [1.0]))

    def seats(self):
        """[(cost, (round, sink, az))] of the places the thing could have, the free ones first: down the belly, or down its side."""
        N, step = self.body.p.N, max(1.0, self.body.p.N / 16.0)
        out = []
        for az in BESIDE if self.beside else (self.entry["at"].get("az", 0.0),):
            for r in np.arange(2.0, N - 0.5, step):
                n = self.body.point(float(r), az)[1]
                if (np.hypot(n[0], n[2]) if self.beside else n[2]) > 0.62:
                    sink = self.seat(r, az=az)
                    out.append((self.crowded(), (round(float(r), 1), sink, az)))
        for _, (r, sink, az) in sorted(out)[:3]:
            for r2, off in ((r - step / 3, 0.0), (r + step / 3, 0.0), (r, 1.5), (r, 3.0)):      # (or a little before the belly)
                self.seat(r2, sink - off, az)
                out.append((self.crowded() + 0.4 * (off / 1.5) ** 2, (round(float(r2), 1), round(sink - off, 1), az)))
        return sorted(out)


def _like(thing, grip, beside=False):
    """Where on the thing the paw is best: at its side, a little to the front, `grip` of the way up; nearer to the middle of a
    thing that lies across. (The only paw on it has to be seen there: it stays closer to that place.)"""
    X = thing.samples(per_round=3, per_stitch=1)[0]
    low, high = X.min(axis=0), X.max(axis=0)
    mid, half = 0.5 * (low + high), 0.5 * (high - low)
    side = 72.0 if beside or half[0] < 1.2 * half[1] else 42.0

    def cost(D, Q):
        up = (Q[:, 1] - low[1]) / (2 * half[1])
        round_ = np.degrees(np.arctan2((Q[:, 0] - mid[0]) / half[0], (Q[:, 2] - mid[2]) / half[2]))
        return 0.5 * ((up - grip) / 0.25) ** 2 + 0.5 * ((round_ - side) / (20.0 if beside else 32.0)) ** 2
    return cost


def _own(p, yarn):
    """The arm as it is: [(PieceDef, rounds added, its bend or None, what that costs)]."""
    return [(p, 0, None, 0.0)]


def _longer(p, yarn):
    """The arm a few rounds longer."""
    from .piece import PieceDef
    if p.bend:
        return []
    return [(PieceDef(p.id, dict(p.d, rounds=[*p.d["rounds"][:-1], f"even {k}", p.d["rounds"][-1]]), yarn), k, None, 0.4 * k)
            for k in LONGER]


def _made_to_fit(p, yarn):
    """The arm a few rounds longer, or bent at the elbow."""
    from .piece import PieceDef
    out = _longer(p, yarn)
    if p.N >= 10:
        for deg in (*BENDS, SHARP) if p.N >= LONG_ARM else BENDS:
            bend = {"deg": deg, "at": round(0.52 * p.N), "over": max(4, p.N // 3), "toward": [-0.6, 0.15, 1.0]}
            out.append((PieceDef(p.id, dict(p.d, bend=bend), yarn), 0, bend, 0.3 + deg / 200.0))
    return out


def _any_way(p, yarn):
    """The arm as it is and made to fit: a long one hangs down past the thing."""
    return _own(p, yarn) + _made_to_fit(p, yarn)


def _straight(p, yarn):
    """The arm as it is or a little longer. (An elbow would be the other arm's too, and it hangs there free.)"""
    return _own(p, yarn) + _longer(p, yarn)[:1]


def _search(scene, shapes, grip, dear, best):
    """The cheapest way to hold the thing of this scene with an arm of one of the `shapes`, or `best` where that is cheaper."""
    e = next((q for q in scene.arms if float((q.get("at") or {}).get("az", 0.0)) >= 0), None)
    free = [q for q in scene.free if best is None or q[0] + dear < best["cost"]]
    if e is None or not free:
        return best
    inst, here = scene.toy.inst[e["name"]], float(e["at"].get("az", 0.0))
    D = directions(12.0)
    D = D[(D[:, 2] > -0.2) & (D[:, 1] < 0.5)]
    limbs = [(c1 + 0.6 * ((here - az) / 40.0) ** 2, Limb(inst, scene.body.point(e["at"]["round"], az)[0], bend and bend["toward"], p),
              {"az": az, "more": more, "bend": bend})
             for p, more, bend, c1 in shapes(inst.p, scene.toy.yarn)
             for az in [here, *(a for a in FRONT if a < here - 5.0 and not scene.beside)]]
    tried = []
    for c0, place in free:
        scene.seat(*place)
        front, hidden = scene.front()
        keys = dict(like=_like(scene.thing, grip, scene.beside), both=not scene.beside, face=scene.face, front=front, hidden=hidden)
        for c1, limb, arm in limbs:
            cost = reach(limb, scene.thing, [], D, **keys)[0]
            first = np.argsort(cost)[:12]
            tried.append((dear + c0 + c1 + float(cost[first[0]]), dear + c0 + c1, place, limb, D[first], keys, arm))
    closer = {}
    for quick, c, place, limb, first, keys, arm in sorted(tried, key=lambda q: q[0]):
        # (the best way at every place, and more of them while they promise something)
        k = closer.setdefault(place, 0)
        if k and (k == CLOSER or best is not None and quick >= best["cost"]):
            continue
        closer[place] = k + 1
        scene.seat(*place)
        d, c2, _ = _best(limb, scene.thing, _in_the_way(scene.toy, scene.own), first, **keys)
        if best is None or c + c2 < best["cost"]:
            sewn = {k: scene.entry[k] for k in ("at", "sink", "across_round") if k in scene.entry}
            best = dict(arm, cost=c + c2, sewn=dict(sewn, **scene.leans), dir=[round(float(v), 3) for v in d], size=scene.size,
                        beside=scene.beside)
    return best


def _undressed(spec, pid):
    """The spec without what the toy wears and the flat pieces sewn on it: they are soft and take long to lay on it."""
    from .custom import is_worn
    parts = {p["id"]: p for p in spec["parts"]}
    keep = {pid, *(q for q, p in parts.items() if p.get("group") == pid)}
    off = {q for q, p in parts.items() if (is_worn(p) or "flat" in p) and q not in keep}
    off |= {e["part"] for e in spec["assembly"] if (e.get("around") or e.get("wear")) and e["part"] not in keep}
    names = set()
    while len(names) < len(off | names):
        names |= off | {e["name"] for e in spec["assembly"] if e["part"] in off and e.get("name")}
        off |= {e["part"] for e in spec["assembly"] if e.get("on") in names}
    return dict(spec, parts=[p for p in spec["parts"] if p["id"] not in off],
                assembly=[e for e in spec["assembly"] if e["part"] not in off],
                face=[f for f in spec.get("face", []) if f.get("on") not in names])


@functools.lru_cache(maxsize=64)
def _best_way(text):
    """How a toy holds a thing best: `text` = [its spec with the thing sewn on, the thing's id, the body's id, the size wished
    for] as JSON. A dict: what the hold costs, how the thing is sewn on and its size, the arm's place, direction, bend and rounds
    added, and whether it is `beside` the toy in one paw. None where nothing fits."""
    best = _before_the_belly(*json.loads(text))
    if best is None or best["cost"] > IN_FRONT:
        spec, pid, body, wish = json.loads(text)
        dear = FACE_LOW if any(f["on"] == body and _feature(f) for f in spec.get("face", [])) else HEAD_UP
        side = _at_the_side(spec, pid, body, wish)
        if side is not None and (best is None or side["cost"] + dear < best["cost"]):
            return side
    return best


def _scene(spec, pid, body, size, dear, seen, leans=None, beside=False):
    """The toy with the thing of this size sewn on, leaning as `leans` says. None where a size tried before gave the same rounds
    (`seen`: those)."""
    from .presets import expand
    next(p for p in spec["parts"] if p["id"] == pid)["size"] = size
    next(e for e in spec["assembly"] if e["part"] == pid).update(copy.deepcopy(leans or {}))
    whole = expand(copy.deepcopy(spec), keep=())
    rounds = str(next(p["rounds"] for p in whole["parts"] if p["id"] == pid))
    if rounds in seen:
        return None
    seen[rounds] = scene = _Scene(whole, pid, body, beside)
    scene.size, scene.leans, scene.dear = size, leans or {}, dear
    return scene


def _at_the_side(spec, pid, body, wish):
    """The best way to hold the thing beside the toy with its left paw, or None."""
    kind = next(p["kind"] for p in spec["parts"] if p["id"] == pid)
    leans, scenes, best = {"dir": UPRIGHT.get(kind, [0, 1, 0]), "face": LOOKS}, {}, None
    if not _pair(spec, body):
        return None
    for k, size in enumerate(SIZES):
        if best is not None and best["cost"] < SMALLER * k:
            break
        scene = _scene(spec, pid, body, round(wish * size, 2), SMALLER * k, scenes, leans, beside=True)
        if scene is not None:
            best = _search(scene, _straight, GRIPS.get(kind, 0.48), scene.dear, best)
    return best


def _before_the_belly(spec, pid, body, wish):
    """The best way to hold the thing before the belly, a paw on each side of it, or None."""
    kind = next(p["kind"] for p in spec["parts"] if p["id"] == pid)
    grip, best = GRIPS.get(kind, 0.48), None
    for lean, dear in ((None, 0.0), (LIES.get(kind), 1.0)):
        if dear and (lean is None or best is not None and best["cost"] < SOSO):
            break
        scenes, long_arms = {}, False
        for k, size in enumerate(SIZES):                             # (first the arms as they are, a smaller thing if need be)
            if long_arms and best is not None and best["cost"] < dear + SMALLER * k + BENT:
                break
            scene = _scene(spec, pid, body, round(wish * size, 2), dear + SMALLER * k, scenes, lean and {"dir": lean})
            if scene is None:
                continue
            long_arms = scene.long_arms
            best = _search(scene, _any_way if long_arms else _own, grip, scene.dear, best)
            if best is not None and best["cost"] < CLEAR + dear:
                return best
        for scene in scenes.values():
            if not scene.long_arms:
                best = _search(scene, _made_to_fit, grip, scene.dear, best)
            if best is not None and best["cost"] < CLEAR + dear:
                return best
    return best


def holder(spec):
    """The body of a toy that can hold something before its belly: one that stands up, with arms or wings on it. None: it cannot."""
    from .custom import role_of
    root = next((e for e in spec.get("assembly", []) if "on" not in e), {})
    body, axis = str(root.get("part")), np.asarray(root.get("axis") or [0, 1, 0], float)
    if role_of(body) != "body" or abs(axis[1]) < 0.8 * np.linalg.norm(axis) or not _arms_of(spec, body):
        return None
    return body


def _pair(spec, body):
    """The entries of a toy's two arms that can be sewn on one by one, the left one first: [the mirrored entry], or the two of
    them. [] where they are not such a pair."""
    arms = _arms_of(spec, body)
    if len(arms) == 1 and arms[0].get("mirror") and "name_r" not in arms[0]:
        return arms
    left = [e for e in arms if float((e.get("at") or {}).get("az", 0.0)) >= 0]
    return left + [e for e in arms if e not in left] if len(arms) == 2 and len(left) == 1 and arms[0]["part"] == arms[1]["part"] else []


def _hang(e):
    """The entry of an arm that let go of what it held: it hangs beside the body."""
    side = -1.0 if float(e["at"].get("az", 0.0)) < 0 else 1.0
    e.update(at=dict(e["at"], az=side * 84.0), dir=[side * 0.8, -0.6, 0.3], avoid=True)


def _parted(spec, e):
    """The mirrored entry of the arms made two, the left one and its mirror image, so that they need not do the same."""
    from .custom import _part
    name, i = e.get("name", e["part"]), spec["assembly"].index(e)
    left, right = ({k: copy.deepcopy(v) for k, v in e.items() if k != "mirror"} for _ in range(2))
    bend = _part(spec, e["part"]).get("bend")
    if bend and "bend_toward" not in right:
        right["bend_toward"] = list(bend.get("toward", (0.0, 0.0, 1.0)))
    for key in ("dir", "front", "seam_line", "bend_toward", "toward", "face", "avoid_toward", "sink_dir"):
        if isinstance(right.get(key), list):
            right[key] = [-right[key][0], *right[key][1:]]
    if "roll" in right:
        right["roll"] = -right["roll"]
    right["at"] = dict(e["at"], az=-float(e["at"].get("az", 0.0)))
    left["name"], right["name"] = f"{name}_L", f"{name}_R"
    spec["assembly"][i:i + 1] = [left, right]
    return [left, right]


def in_the_paws(spec):
    """The ids of what a toy holds, the heart that a pocket hug holds from the start among them (a snowman's carrot is on its
    head: its nose)."""
    there = {e["part"] for e in spec.get("assembly", []) if str(e.get("on")).startswith(("body", "tube"))}
    return [p["id"] for p in spec["parts"]
            if p["id"] in there and (p.get("preset") == "held_prop" or p["id"].removeprefix("held_") in KINDS)]


def op_hold(spec, op):
    """{"op": "hold", "kind": "heart", "colour": C, "size": 1.0}: the toy holds the thing before its belly, a paw on each side of
    it (what it held before, and a bow on its chest, are taken off). The thing gets the place where the head, the legs and the
    arms leave it free, the arms the direction, the place at the shoulder, the bend or the few rounds more that take them there.
    Where it would hide the face of a toy that is little more than a head, it is at the toy's side, with the left paw on it."""
    from . import custom
    kind, body = str(op.get("kind") or "heart").lower(), holder(spec)
    if kind not in KINDS:
        raise ValueError(f"the toy can hold: {', '.join(KINDS)} (got {kind!r})")
    if body is None:
        raise ValueError("this toy has no arms to hold something with")
    now = next((p for p in spec["parts"] if p.get("preset") == "held_prop" and p.get("kind", "heart") == kind
                and any(e.get("holds") == p["id"] for e in spec["assembly"])), None)
    if now is not None and "size" not in op:                         # (it holds one already: that may get another colour)
        if op.get("colour"):
            now["colour"] = custom.colour_name(spec, op["colour"])
        return None
    was = copy.deepcopy({k: spec[k] for k in ("parts", "assembly", "face", "palette") if k in spec})
    bows = [e["part"] for e in spec["assembly"] if e.get("on") == body and custom._part(spec, e["part"]).get("preset") == "bow"]
    for e in _arms_of(spec, body):
        if e.get("holds"):
            _hang(e)
    custom._remove_parts(spec, in_the_paws(spec) + bows)
    pid = kind if all(p["id"] != kind for p in spec["parts"]) else f"held_{kind}"
    part, entry = {"id": pid, "preset": "held_prop", "kind": kind}, {"part": pid, "on": body}
    if op.get("colour"):
        part["colour"] = custom.colour_name(spec, op["colour"])
    arms = _arms_of(spec, body)
    spec["parts"].append(part)
    spec["assembly"].insert(min(spec["assembly"].index(e) for e in arms), entry)
    way = _best_way(json.dumps([{k: v for k, v in spec.items() if k != "starter"}, pid, body, float(op.get("size") or 1.0)],
                               default=float))
    if way is None or way["cost"] > NO_ROOM:
        spec.update(was)
        raise ValueError(f"there is no room for the {kind} under the face of this toy or beside it")
    if way["size"] != 1.0:
        part["size"] = way["size"]
    entry.update(copy.deepcopy(way["sewn"]))
    if way["beside"]:
        arms = _pair(spec, body)
        arms = (arms if len(arms) == 2 else _parted(spec, arms[0]))[:1]
    shaped = set()
    for e in arms:
        side = -1.0 if float(e["at"].get("az", 0.0)) < 0 else 1.0
        x, y, z = way["dir"]
        e.update(at=dict(e["at"], az=round(side * way["az"], 1)), dir=[side * x, y, z], avoid=False, holds=pid)
        for key in ("avoid_toward", "contact", "max_turn", "bend_toward"):
            e.pop(key, None)
        p = custom._part(spec, e["part"])
        if p["id"] in shaped:
            continue
        shaped.add(p["id"])
        if way["bend"] is not None:
            p["bend"] = dict(way["bend"])
        if way["more"]:
            last, more = len(counts(p["rounds"])), way["more"]
            p["rounds"] = [*p["rounds"][:-1], f"even {more}", p["rounds"][-1]]
            custom.remap_rounds(spec, p["id"], lambda r: r if r < last - 0.5 else r + more)
    return way
