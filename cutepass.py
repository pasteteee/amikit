"""The 'cute' finishing pass: run after the rows-from-shape step (shapefit_build) on a spec. It changes only the face
(what is sewn or set on the surface) and placements (pose), never a piece's rounds, so the written pattern stays the
exact model of what is built.

    from amikit.cutepass import cute
    spec = cute(spec, {"eyes": True, "head_roll_deg": 7, ...})

Knobs (spec["cute"] or the opts dict; every one optional, the defaults below):
  eyes          big round safety eyes set a bit low and wide, brown iris, highlight       (True)
  eye_scale     eye size x                                                                  (1.2)
  nose          a small rounded bead nose (safety nose, oval)                               (True)
  smile         a short curved W smile under the nose                                       (True)
  blush         soft oval blush under the eyes                                              (True)
  brows         keep short brows                                                            (False)
  head_roll_deg the head leans sideways about the neck (toward the toy's left = +)          (7)
  head_sink_mm  the head sits that much deeper on the body so the neck disappears          (3)
  feet_out_deg  the feet turn out, each away from the middle                                (12)
"""
from __future__ import annotations

import copy

import numpy as np

DEFAULTS = {"eyes": True, "eye_scale": 1.2, "nose": True, "smile": True, "blush": True, "brows": False,
            "head_roll_deg": 7.0, "head_len_mm": 90.0, "head_sink_mm": 3.0, "feet_out_deg": 12.0, "iris": "#5a3420"}


def _rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _s_az(f):
    at = f.get("at") or {}
    return at.get("s_mm"), at.get("az")


def cute(spec, opts=None):
    o = dict(DEFAULTS, **(spec.get("cute") or {}), **(opts or {}))
    spec = copy.deepcopy(spec)
    spec.pop("cute", None)
    face = spec.get("face", [])
    eyes = [f for f in face if f.get("type") == "safety_eye" and _s_az(f)[0] is not None]
    if len(eyes) == 2:
        on = eyes[0].get("on", "head")
        s_e = float(np.mean([_s_az(f)[0] for f in eyes]))
        azs = sorted(float(_s_az(f)[1]) for f in eyes)
        az_c, half = 0.5 * (azs[0] + azs[1]), 0.5 * (azs[1] - azs[0])
        size = float(np.mean([f.get("size_mm", 12) for f in eyes]))
        keep = []
        for f in face:
            t = f.get("type")
            if f.get("on", "head") != on:
                keep.append(f); continue
            if t == "safety_eye" and o["eyes"]:
                continue
            if t in ("satin", "safety_nose") and o["nose"]:
                continue
            if t == "stitch" and (o["smile"] or not o["brows"]):
                # (the old mouth and brows: replaced by the smile, brows dropped unless asked)
                ss = [p[0] for p in f.get("points_s", [])]
                if ss and (np.mean(ss) > s_e and o["smile"] or np.mean(ss) < s_e and not o["brows"]):
                    continue
            if t == "blush" and o["blush"]:
                continue
            keep.append(f)
        face = keep
        if o["eyes"]:
            size2 = size * float(o["eye_scale"])
            s2 = s_e + 0.2 * size            # a bit lower
            half2 = half * 1.08              # a bit wider
            for sg in (-1, 1):
                face.append({"type": "safety_eye", "on": on, "at": {"s_mm": round(s2, 2), "az": round(az_c + sg * half2, 2)},
                             "size_mm": round(size2, 1), "iris": o["iris"], "pupil": 0.55, "highlight": True,
                             "sink": 0.45})
            s_e, size, half = s2, size2, half2
        s_n = s_e + 0.62 * size
        if o["nose"]:
            face.append({"type": "safety_nose", "on": on, "at": {"s_mm": round(s_n, 2), "az": round(az_c, 2)},
                         "size_mm": [round(0.62 * size, 1), round(0.46 * size, 1)], "shape": "oval",
                         "colour": "brown"})
        if o["smile"]:
            s_m = s_n + 0.42 * size
            wa = 0.32 * half
            for sg in (-1, 1):
                # each half a little U: from under the nose, down and out, curling back up
                pts = [[s_m - 0.1 * size, az_c], [s_m + 0.12 * size, az_c + sg * 0.35 * wa],
                       [s_m + 0.16 * size, az_c + sg * 0.7 * wa], [s_m + 0.06 * size, az_c + sg * wa],
                       [s_m - 0.08 * size, az_c + sg * 1.15 * wa]]
                face.append({"type": "stitch", "on": on, "colour": "brown", "thickness_mm": 1.6,
                             "points_s": [[round(s, 2), round(a, 2)] for s, a in pts]})
            face.append({"type": "stitch", "on": on, "colour": "brown", "thickness_mm": 1.6,
                         "points_s": [[round(s_n + 0.15 * size, 2), round(az_c, 2)], [round(s_m - 0.1 * size, 2), round(az_c, 2)]]})
        if o["blush"]:
            old_b = [f.get("size_mm", 0) for f in spec.get("face", []) if f.get("type") == "blush" and f.get("on", "head") == on]
            bsz = max([0.75 * size] + [float(x) for x in old_b if isinstance(x, (int, float))])
            for sg in (-1, 1):
                face.append({"type": "blush", "on": on, "at": {"s_mm": round(s_e + 0.75 * size, 2),
                                                                 "az": round(az_c + sg * half * 1.45, 2)},
                             "size_mm": round(bsz, 1), "aspect": 0.65, "colour": "blush", "strength": 0.8})
    spec["face"] = face
    # pose
    asm = spec.get("assembly", [])
    by = {e["part"]: e for e in asm}
    head = by.get("head")
    if head is not None and head.get("start_mm") is not None:
        start = np.asarray(head["start_mm"], float)
        d = np.asarray(head["dir"], float); d /= np.linalg.norm(d)
        fr = np.asarray(head.get("front", [0, 0, 1]), float)
        # the neck point: one head length down the head's axis from its top (dir points from the end to the start)
        neck = start - d * float(o.get("head_len_mm", 90.0))
        R = _rot(fr, -float(o["head_roll_deg"]))
        new_start = neck + R @ (start - neck) - np.array([0, float(o["head_sink_mm"]), 0])
        head["start_mm"] = [round(float(x), 2) for x in new_start]
        head["dir"] = [round(float(x), 4) for x in R @ d]
        head["front"] = [round(float(x), 4) for x in R @ fr]
        # what rides on the head (ears) turns with it
        for e in asm:
            if e.get("on") == "head" and e.get("start_mm") is not None:
                p = np.asarray(e["start_mm"], float)
                e["start_mm"] = [round(float(x), 2) for x in neck + R @ (p - neck) - np.array([0, float(o["head_sink_mm"]), 0])]
                for k in ("dir", "front"):
                    if e.get(k) is not None:
                        e[k] = [round(float(x), 4) for x in R @ np.asarray(e[k], float)]
    for e in asm:
        if e["part"].startswith("leg") and e.get("start_mm") is not None and o["feet_out_deg"]:
            side = 1.0 if float(e["start_mm"][0]) >= 0 else -1.0
            R = _rot([0, 1, 0], side * float(o["feet_out_deg"]))
            for k in ("dir", "front"):
                if e.get(k) is not None:
                    e[k] = [round(float(x), 4) for x in R @ np.asarray(e[k], float)]
    return spec
