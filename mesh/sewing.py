"""Coordinate frames and placement of seams on a stitch grid."""

from math import asin, cos, pi, sin

import numpy as np

from .core import join


def count(p, r):
    return len(p["rows"][r - 1]["colors"])


def level(p, y):
    return int(np.argmin(np.abs(np.asarray(p["y"]) - y))) + 1


def stitch(p, r, s):
    return [p["name"], r, (int(s) - 1) % count(p, r) + 1]


def at(p, r, phi, offset=0):
    """Azimuth in radians from centre front, positive to viewer right."""
    r = min(max(int(r), 1), len(p["rows"]))
    n = count(p, r)
    sign = 1 if p["name"] == "Head" else -1
    return stitch(p, r, int(n * (0.5 + sign * phi / (2 * pi)) + offset) + 1)


def angle(p, r, x, w):
    return asin(np.clip(x * 2 * pi / (count(p, r) * w), -0.96, 0.96))


def rim(plan, child, host, r, phi, note, squash=1.0):
    """Map an open rim to a small ellipse on the parent's row/column grid."""
    last = len(child["rows"])
    n = count(child, last)
    w, h = plan["gauge"]
    pairs = []
    for j in range(n):
        a = 2 * pi * (j + 0.5) / n
        dr = round(squash * n * w * cos(a) / (2 * pi * h))
        pairs.append(
            [stitch(child, last, j + 1), at(host, r + dr, phi, n * sin(a) / (2 * pi))]
        )
    join(plan, "SEW", pairs, note)
