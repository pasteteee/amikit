"""Transfer measured positions from the AI picture onto an engine spec, 1:1 (amikit.shapefit/1 -> spec).

The old engine places the face and the limbs from templates ("eyes at round 18, az 25"). The picture's own numbers
are measured (amikit.shapefit/1: face items in (s_mm along the part from its start, az_deg) and every part's
attach point and axis in the toy frame). This pass writes them into the spec, in the spec's own terms:

  face   eyes, nose, mouth, brows, blush: round = where the part reaches the same fraction of its length, az as
         measured (left and right averaged: a toy is symmetric, the picture's head is often tilted), sizes scaled
         by the toy's height ratio; the mouth and brow lines keep their drawn shape and move as a whole
  limbs  `at` (round, az on the parent) from the measured attach point, `dir` from the measured axis

    from amikit.transfer import transfer
    spec2, log = transfer(spec, shapefit)
"""
from __future__ import annotations

import copy

import numpy as np

from .piece import PieceDef


def _pd(spec, pid):
    part = next(p for p in spec["parts"] if p["id"] == pid)
    return PieceDef(pid, part, spec.get("yarn"))


def round_at(pd, f):
    """The round (1-based, fractional) where the piece reaches fraction f of its axial length from its start."""
    t = np.linspace(0, pd.M, 400)
    z = pd.z_t(t); z = (z - z[0]) / max(z[-1] - z[0], 1e-9)
    if z[-1] < z[0]:
        z = 1 - z
    return float(np.interp(np.clip(f, 0, 1), z, t)) + 0.5


def frac_of_round(pd, r):
    t = np.linspace(0, pd.M, 400)
    z = pd.z_t(t); z = (z - z[0]) / max(z[-1] - z[0], 1e-9)
    return float(np.interp(float(r) - 0.5, t, z))


def _sym(items):
    """Mean s and mean |az| of a left/right pair."""
    s = float(np.mean([i["s_mm"] for i in items])); az = float(np.mean([abs(i["az_deg"]) for i in items]))
    return s, az


def transfer_face(spec, sf, part="head", log=None):
    sp = copy.deepcopy(spec)
    L = next(p for p in sf["parts"] if p["id"] == part)["length_mm"]
    pd = _pd(sp, part)
    face = [f for f in sf.get("face", []) if f.get("on") == part]
    k = _height(sp) / float(sf.get("height_mm", 200.0))
    say = log or (lambda *a: None)
    eyes = [f for f in face if f["type"] == "safety_eye"]
    if eyes:
        s, az = _sym(eyes); r = round_at(pd, s / L)
        size = float(np.mean([e["size_mm"] for e in eyes])) * k
        for f in sp.get("face", []):
            if f.get("type") == "safety_eye" and f.get("on") == part:
                say(f"eyes: round {f['at']['round']} az {f['at']['az']} {f.get('size_mm')} mm -> round {r:.1f} az {az:.1f} {size:.1f} mm")
                f["at"] = {"round": round(r, 2), "az": round(az, 1)}; f["size_mm"] = round(size, 1)
    nose = [f for f in face if f["type"] == "nose"]
    nose_dr = 0.0
    if nose:
        r = round_at(pd, nose[0]["s_mm"] / L)
        for a in sp["assembly"]:
            if a.get("on") == part and "nose" in a["part"]:
                nose_dr = r - float(a["at"]["round"])
                say(f"nose: round {a['at']['round']} -> {r:.1f}")
                a["at"] = {"round": round(r, 2), "az": 0}
    mouth = [f for f in face if f["type"] == "mouth"]
    lines = [f for f in sp.get("face", []) if f.get("type") == "stitch" and f.get("on") == part and f.get("role") != "brow"]
    if lines:
        top = min(p[0] for f in lines for p in f["points"])
        if mouth:
            ss = [p[0] for p in mouth[0]["line"]]
            target = round_at(pd, (min(ss) + 0.35 * (max(ss) - min(ss))) / L)
        else:
            target = top + nose_dr
        d = target - top
        say(f"mouth: top round {top:.1f} -> {target:.1f}")
        for f in lines:
            f["points"] = [[round(p[0] + d, 2), p[1]] for p in f["points"]]
    brows_m = [f for f in face if f["type"] == "brow"]
    brows = [f for f in sp.get("face", []) if f.get("role") == "brow" and f.get("on") == part]
    if brows_m and brows:
        s = float(np.mean([np.mean([p[0] for p in b["line"]]) for b in brows_m]))
        az = float(np.mean([np.mean([abs(p[1]) for p in b["line"]]) for b in brows_m]))
        r = round_at(pd, s / L)
        for b in brows:
            r0 = float(np.mean([p[0] for p in b["points"]])); a0 = float(np.mean([abs(p[1]) for p in b["points"]]))
            say(f"brows: round {r0:.1f} az {a0:.1f} -> {r:.1f} az {az:.1f}")
            b["points"] = [[round(p[0] + r - r0, 2), round(np.sign(p[1] or 1) * (abs(p[1]) + az - a0), 1)]
                           for p in b["points"]]
    blush = [f for f in face if f["type"] == "blush"]
    if blush:
        s, az = _sym(blush); r = round_at(pd, s / L)
        for f in sp.get("face", []):
            if f.get("type") == "blush" and f.get("on") == part:
                say(f"blush: round {f['at']['round']} az {f['at']['az']} -> {r:.1f} az {az:.1f}")
                f["at"] = {"round": round(r, 2), "az": round(az, 1)}
    return sp


def _height(spec):
    from .toy import Toy
    ps = Toy(spec).build(ku=2, kv=2)
    V = np.concatenate([p["V"] for p in ps])
    return float(V[:, 1].max() - V[:, 1].min())
