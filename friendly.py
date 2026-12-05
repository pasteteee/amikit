"""A friendly face for generated toys: the face details the owner-approved AI previews carry (2026-12-04,
`ai-previews/STYLE.md`) and that the style generators did not write.

    friendly_face(spec) -> spec (a copy)

What it adds, only where the spec has nothing of that kind yet:
- relaxed brows: a short, shallow embroidered arc over each safety eye, a little above the eye, never slanted up
  in the middle (that reads worried);
- soft cheeks: an embroidered-look `blush` under and outside each eye (diffuse, not a hard coloured patch);
- a dark brown iris on plain black safety eyes (a photo's "black" safety eye is a very dark brown dome that
  glows warm on the side away from the light), with one printed catchlight.

All of it is real: embroidery thread, blush (powder / pastel on the yarn, listed in the materials) and the eyes
the materials list buys. Positions are found on the built piece, so "up" is the toy's up whichever end a piece
was started from.
"""
from __future__ import annotations

import copy

import numpy as np

BROW = "#4a2c22"
IRIS = "#3b1d10"
BLUSH = "#f2a58f"


def _eyes(spec):
    return [f for f in spec.get("face", []) if f.get("type") in ("safety_eye", "eye") and "at" in f]


def _has(spec, kind, host):
    for f in spec.get("face", []):
        if f.get("on") != host:
            continue
        if kind == "blush" and f.get("type") == "blush":
            return True
        if kind == "brow" and f.get("type") in ("stitch", "embroidery", "line") and f.get("role") == "brow":
            return True
    return False


def _round_up(toy, host, rnd, az):
    """+1 when a higher round number is higher on the toy (a piece started at the bottom), else -1."""
    inst = toy.inst.get(host) or toy.inst.get(host + "_L")
    if inst is None:
        return -1.0
    p0, _ = inst.point(rnd - 0.5, az)
    p1, _ = inst.point(rnd + 0.5, az)
    return 1.0 if float(np.asarray(p1)[1] - np.asarray(p0)[1]) > 0 else -1.0


def friendly_face(spec: dict, brows: bool = True, blush: bool = True, iris: bool = True) -> dict:
    from .toy import Toy

    s = copy.deepcopy(spec)
    eyes = _eyes(s)
    if not eyes:
        return s
    cols = s.setdefault("colours", {})
    try:
        toy = Toy(s)
    except Exception:
        return s
    round_mm = float(s.get("yarn", {}).get("round_mm", 3.6))
    stitch_mm = float(s.get("yarn", {}).get("stitch_mm", 4.0))
    added = []
    for e in eyes:
        host = e["on"]
        rnd = float(e["at"]["round"])
        az = float(e["at"].get("az", 0.0))
        size = float(e.get("size_mm", 10.0))
        up = _round_up(toy, host, rnd, az)
        inst = toy.inst.get(host) or toy.inst.get(host + "_L")
        # degrees per mm round this eye's round (the piece's circumference there)
        n = inst.p.counts[min(max(int(round(rnd)), 1), inst.p.N) - 1] if inst is not None else 48
        deg_mm = 360.0 / (n * stitch_mm)
        side = 1.0 if az >= 0 else -1.0
        r_eye = size / 2 / round_mm
        if iris and not e.get("iris") and str(e.get("colour", "black")) in ("black", "#151313", "#121213", "#111111"):
            cols.setdefault("eye_brown", IRIS)
            e["iris"] = "eye_brown"
            e["pupil"] = e.get("pupil", 0.62)
            e.setdefault("highlight", True)
        if brows and not _has(s, "brow", host):
            cols.setdefault("brow", BROW)
            rb = rnd + up * (r_eye + 1.25)
            half = size * 0.42 * deg_mm
            dip = 0.32
            pts = [[rb, az - half], [rb + up * dip * 0.75, az - half * 0.5], [rb + up * dip, az],
                   [rb + up * dip * 0.75, az + half * 0.5], [rb, az + half]]
            added.append({"type": "stitch", "on": host, "role": "brow", "points": [[round(a, 2), round(b, 1)] for a, b in pts],
                          "colour": "brow", "thickness_mm": 1.1, **({"mirror": True} if e.get("mirror") else {})})
        if blush and not _has(s, "blush", host):
            cols.setdefault("cheek", BLUSH)
            rc = rnd - up * (r_eye + 1.0)
            ac = az + side * size * 0.75 * deg_mm
            added.append({"type": "blush", "on": host, "at": {"round": round(rc, 2), "az": round(ac, 1)},
                          "size_mm": round(size * 1.05, 1), "colour": "cheek", "strength": 0.55,
                          **({"mirror": True} if e.get("mirror") else {})})
    # one brow / blush pair per host
    seen = set()
    for f in added:
        k = (f["type"], f["on"])
        if k in seen:
            continue
        seen.add(k)
        s["face"].append(f)
    names = s.setdefault("colour_names_ru", {})
    names.setdefault("brow", "тёмно-коричневый")
    names.setdefault("cheek", "розовый (румяна)")
    names.setdefault("eye_brown", "тёмно-коричневый")
    return s
