"""Hard shapes for the engine: toys whose pieces are given as measured forms (slices along a centre line, as the
outline reconstruction writes them) and built from the rounds amikit/formfit.py fits to them.

    python -m amikit.hardshapes OUT_DIR [--only kitten_shark] [--fast]

Writes toys/hard_shapes/<name>.json (the source specs, forms included), and for each toy OUT_DIR/<name>/ (the usual
build: views, sheet, pattern, flags) plus OUT_DIR/report.md: per piece the fitted rounds and how far the written
piece is from the measured form (max / 95 % / mean, mm; flagged over one stitch).

The suite covers what round-only specs could not say directly:
- kitten_shark: clothing layered over a body: a worn hood shaped like the head (a dome, not a tube) with the shark
  teeth on the hood's rim and a flat, swept-back fin on the hood; the kitten's face is on its own head inside;
- giraffe: a long neck that curves forward at the top, a head longer than wide (oval slices), flat ears;
- elephant: big flat ears with a D-shaped outline, a trunk that curls up at the tip;
- piglet: a curled (coiled) tail, a flat oval snout, flat pointed ears folding forward.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SPECS = HERE / "toys" / "hard_shapes"
YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}


# ---------------------------------------------------------------------------------------------------------------
# profile helpers (rows [s_mm, rx (side), ry (front), cx, cy])

def dome(R, L, rx=1.0, ry=1.0, n=24, end_r=None):
    """A ball-ended piece: a hemisphere from the start pole, then to end radius `end_r` at length L (None: closed
    ball of length L)."""
    rows = []
    for u in np.linspace(0, 1, n):
        s = u * L
        if end_r is None:
            # an ellipsoid of revolution along s
            r = R * math.sqrt(max(0.0, 1 - ((s - L / 2) / (L / 2)) ** 2))
        elif s <= R:
            r = math.sqrt(max(0.0, R * R - (R - s) ** 2))
        else:
            f = (s - R) / max(L - R, 1e-6)
            r = R + (end_r - R) * (f ** 1.6)
        rows.append([round(s, 2), round(r * rx, 2), round(r * ry, 2)])
    return rows


def taper(L, r0, r1, n=12, start_pole=True, p=1.0, tip=None):
    """A tube from radius r0 (or a pole) to r1 over L: a horn, a leg, an ear's radius profile."""
    rows = []
    for u in np.linspace(0, 1, n):
        s = u * L
        if start_pole:
            r = (tip or r0) * math.sqrt(min(1.0, s / max(r0, 1e-6))) if s < r0 else r0 + (r1 - r0) * (
                ((s - r0) / max(L - r0, 1e-6)) ** p)
            if u == 0:
                r = 0.0
        else:
            r = r0 + (r1 - r0) * u ** p
        rows.append([round(s, 2), round(r, 2), round(r, 2)])
    return rows


def flat(rows, thick):
    """A flat piece: keep each slice's width (rx), the depth is the fabric (thickness/2)."""
    return [[s, rx, min(ry, thick / 2) if rx > 0 else 0.0] + list(rest) for s, rx, ry, *rest in rows]


def head_part(pid, colour, M, oval=False):
    from .presets import head_rounds
    return {"id": pid, "rounds": head_rounds(M, oval), "colour": colour, "end": "closed", "stuff": "firm"}


def eyes_face(on, rnd, az, size, nose=None, mouth=None, blush=True, brows=None, nose_colour="dark"):
    f = [{"type": "safety_eye", "on": on, "at": {"round": rnd, "az": az}, "size_mm": size, "mirror": True,
          "highlight": True, "sink": 0.45}]
    if nose:
        f.append({"type": "satin", "on": on, "at": {"round": nose[0], "az": 0}, "width_mm": nose[1],
                  "height_mm": nose[2], "shape": nose[3] if len(nose) > 3 else "oval", "colour": nose_colour})
    if mouth:
        r0, w = mouth
        f.append({"type": "stitch", "on": on, "points": [[r0, -w], [r0 + 0.6, -w / 2], [r0, 0], [r0 + 0.6, w / 2],
                                                         [r0, w]], "colour": "dark", "thickness_mm": 1.2})
    if blush:
        f.append({"type": "blush", "on": on, "at": {"round": rnd + 2.0, "az": az + 16}, "size_mm": size * 1.05,
                  "colour": "blush", "mirror": True})
    return f


# ---------------------------------------------------------------------------------------------------------------
# the toys


def kitten_shark():
    """A ginger kitten in a shark hoodie: the hood is a separate worn piece shaped like the head, the teeth are sewn
    on the hood's rim (not on the kitten), the fin is a flat swept-back piece on the hood."""
    # the head as built (cute_head 54: 35 mm half-width, 25.5 mm half-height); the hood stands ~6 mm off it (a real hood is roomy)
    a_side, a_up, a_deep = 35.2 + 8.0, 25.5 + 8.0, 35.2 + 7.0
    # hood: worked from a magic ring at the back of the head toward the face: half an ellipsoid round the head,
    # then drawn in to the rim that frames the face, past the head's equator
    hood_rows = []
    L = 1.58 * a_deep
    for u in np.linspace(0, 1, 28):
        s = u * L
        f = math.sqrt(max(0.0, 1 - ((s - a_deep) / a_deep) ** 2))
        hood_rows.append([round(s, 2), round(a_side * f, 2), round(a_up * f, 2)])
    # fin: tip (magic ring) -> base (sewn on the hood); flat, its long side front-to-back; swept back: the tip is
    # behind the base. Local frame of the fin as placed (front = toy's side): x = side, y = toy's front, z = down
    Lf = 38.0
    fin_rows = []
    for u in np.linspace(0, 1, 16):
        s = u * Lf
        wv = 0.0 if u == 0 else 3.5 + 23.0 * u ** 1.1
        fin_rows.append([round(s, 2), round(wv, 2), 3.2 if u > 0 else 0.0])
    spine = [[0.0, round(-20.0 * (1 - u) ** 1.8, 2), round(Lf * u, 2)] for u in np.linspace(0, 1, 16)]
    spec = {
        "name": "kitten_shark", "title": "Kitten in a shark hoodie", "title_ru": "Котёнок в костюме акулы",
        "subject": "cat", "yarn": YARN,
        "colours": {"ginger": "#f0b27a", "shark": "#8b98a6", "shark_light": "#f4f2ee", "nose": "#f2a0b4",
                    "blush": "#f19a9a", "dark": "#2b201c"},
        "parts": [
            {"id": "body", "rounds": ["mr 6", "inc 6 to 36", "blo 36", "even 5", "33", "even 1", "30", "even 1"],
             "colour": "shark", "end": "open", "stuff": "firm",
             "colours": [{"ellipse": {"center": [7.7, 0], "radii": [5.8, 44]}, "colour": "shark_light"}]},
            head_part("head", "ginger", 54),
            {"id": "arm", "rounds": ["mr 6", "9", "even 2", "8", "even 3"], "colour": "shark", "end": "open",
             "stuff": "medium", "colours": [{"rounds": [1, 2], "colour": "ginger"}]},
            {"id": "leg", "rounds": ["mr 6", "12", "even 1", "10", "even 3"], "colour": "shark", "end": "open",
             "stuff": "medium", "colours": [{"rounds": [1, 2], "colour": "ginger"}]},
            {"id": "hood", "rounds": "auto", "colour": "shark", "end": "open", "stuff": "light",
             "form": {"profile": hood_rows, "end": "open", "stuff": "light"}},
            {"id": "tooth", "rounds": ["mr 3", "5", "7", "9"], "colour": "shark_light", "end": "open",
             "stuff": "light", "squash": 0.55},
            {"id": "fin", "rounds": "auto", "colour": "shark", "end": "open", "stuff": "light",
             "form": {"profile": fin_rows, "spine": spine, "thickness_mm": 6.0, "end": "open", "stuff": "light"}},
            {"id": "tailfin", "rounds": ["mr 4", "8", "12", "16", "even 2", "14", "12"], "colour": "shark",
             "end": "open", "stuff": "light", "flatten": 0.7},
        ],
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.06], "sink": 11,
             "sink_dir": "axis"},
            {"part": "arm", "on": "body", "at": {"round": 14.5, "az": 78}, "dir": [0.35, -1.0, 0.45], "mirror": True,
             "seam": "flat", "avoid": True, "contact": 0.6},
            {"part": "leg", "on": "body", "at": {"round": 8.2, "az": 30}, "dir": [0.32, 0.0, 1.0], "mirror": True,
             "seam": "flat", "seam_line": [1, 0, 0]},
            {"part": "hood", "on": "head", "at": {"round": 12.0, "az": 180}, "wear": True, "dir": [0, -0.05, 1.0],
             "pad": 2.0},
            {"part": "fin", "on": "hood", "at": {"s_mm": 0.42 * L, "az": 0}, "dir": [0, 1, 0], "front": [1, 0, 0]},
            {"part": "tailfin", "on": "body", "at": {"round": 8.5, "az": 180}, "dir": [0, 0.4, -1],
             "front": [1, 0, 0]},
        ],
        "face": eyes_face("head", 11.5, 24, 10.5, nose=(13.0, 7.3, 5.2, "triangle"), mouth=(14.0, 7),
                          nose_colour="nose") + [
            {"type": "stitch", "on": "head", "points": [[12.9, 45], [12.5, 55]], "colour": "dark",
             "thickness_mm": 0.75, "mirror": True},
            {"type": "stitch", "on": "head", "points": [[13.8, 45], [14.0, 55]], "colour": "dark",
             "thickness_mm": 0.75, "mirror": True}],
    }
    # the teeth go on the hood's rim (the hood's last rounds), across the top half of the face opening
    for i, az in enumerate((10, 28, 46)):
        spec["assembly"].append({"part": "tooth", "name": f"tooth{i}", "on": "hood",
                                 "at": {"s_mm": L - 4.0, "az": az}, "dir": [0.06 * (i - 1), -0.95, 0.35],
                                 "mirror": True, "sink": 1.0})
    return spec


def _sit_body(colour, belly=None, M=36):
    p = {"id": "body", "rounds": ["mr 6", f"inc 6 to {M}", f"blo {M}", "even 5", f"{M - 3}", "even 1",
                                  f"{M - 6}", "even 1", "dec 6 to 6"],
         "colour": colour, "end": "closed", "stuff": "firm"}
    if belly:
        p["colours"] = [{"ellipse": {"center": [7.7, 0], "radii": [5.8, 44]}, "colour": belly}]
    return p


def _limbs(colour, tip, arm=True):
    out = [{"id": "leg", "rounds": ["mr 6", "12", "even 1", "10", "even 3"], "colour": colour, "end": "open",
            "stuff": "medium", "colours": [{"rounds": [1, 2], "colour": tip}]}]
    ent = [{"part": "leg", "on": "body", "at": {"round": 8.2, "az": 30}, "dir": [0.32, 0.0, 1.0], "mirror": True,
            "seam": "flat", "seam_line": [1, 0, 0]}]
    if arm:
        out.append({"id": "arm", "rounds": ["mr 6", "9", "even 2", "8", "even 3"], "colour": colour, "end": "open",
                    "stuff": "medium", "colours": [{"rounds": [1, 2], "colour": tip}]})
        ent.append({"part": "arm", "on": "body", "at": {"round": 14.5, "az": 78}, "dir": [0.35, -1.0, 0.45],
                    "mirror": True, "seam": "flat", "avoid": True, "contact": 0.6})
    return out, ent


def giraffe():
    """A sitting giraffe: a long neck that curves forward at the top (a bent centre line), a head longer than it
    is wide with a muzzle (oval slices, worked back to front), flat ears standing out sideways, spots."""
    Ln = 62.0
    neck = []
    for u in np.linspace(0, 1, 18):
        s = u * Ln
        r = 13.5 * math.sqrt(min(1.0, s / 9.0)) if s < 9 else 13.0 + 4.5 * ((s - 9) / (Ln - 9)) ** 2
        neck.append([round(s, 2), round(r, 2), round(r * 0.95, 2)])
    neck_spine = [[round(16.0 * (1 - u) ** 2.2, 2), 0.0, round(Ln * u, 2)] for u in np.linspace(0, 1, 18)]
    Lh = 64.0
    head = []
    for u in np.linspace(0, 1, 24):
        s = u * Lh
        if s < 26:
            r = 27.0 * math.sqrt(max(0.0, 1 - ((26 - s) / 26) ** 2))
        else:
            f = (s - 26) / (Lh - 26)
            r = 27.0 - 7.5 * f ** 1.2
            if f > 0.82:
                r *= math.sqrt(max(0.0, 1 - ((f - 0.82) / 0.18) ** 2))
        head.append([round(s, 2), round(r, 2), round(r * 0.9, 2)])
    ear = flat([[0, 0, 0], [3, 4.5, 3], [8, 7.5, 3], [14, 8.5, 3], [19, 7.0, 3], [23, 5.0, 3]], 5.0)
    ossi = taper(14.0, 4.5, 4.0, n=8)
    ossi[1] = [ossi[1][0], 5.5, 5.5]
    tail = taper(30.0, 2.5, 3.2, n=8)
    limbs, lent = _limbs("yellow", "brown")
    spots = [{"ellipse": {"center_s": [s_, az], "radii_s": [6.0, 22]}, "colour": "brown"}
             for s_, az in ((14, 40), (30, -35), (44, 20), (22, 150), (40, -150), (52, 90))]
    spec = {
        "name": "giraffe", "title": "Giraffe with a curved neck", "title_ru": "Жираф с изогнутой шеей",
        "subject": "giraffe", "yarn": YARN,
        "colours": {"yellow": "#f2c45a", "brown": "#9a5a2e", "cream": "#f7e8cc", "blush": "#f19a9a",
                    "dark": "#2b201c"},
        "parts": [
            _sit_body("yellow", "cream"),
            {"id": "neck", "rounds": "auto", "colour": "yellow", "end": "open", "stuff": "firm", "colours": spots,
             "form": {"profile": neck, "spine": neck_spine, "end": "open", "stuff": "firm"}},
            {"id": "head", "rounds": "auto", "colour": "yellow", "end": "closed", "stuff": "firm",
             "colours": [{"s_mm": [46, 64], "colour": "cream"}],
             "form": {"profile": head, "end": "closed", "stuff": "firm"}},
            {"id": "ear", "rounds": "auto", "colour": "yellow", "end": "open", "stuff": "none",
             "form": {"profile": ear, "thickness_mm": 5.0, "end": "open", "stuff": "none"}},
            {"id": "ossicone", "rounds": "auto", "colour": "yellow", "end": "open", "stuff": "firm",
             "colours": [{"s_mm": [0, 5], "colour": "brown"}],
             "form": {"profile": ossi, "end": "open", "stuff": "firm"}},
            {"id": "tail", "rounds": "auto", "colour": "yellow", "end": "open", "stuff": "none",
             "colours": [{"s_mm": [0, 8], "colour": "brown"}],
             "form": {"profile": tail, "end": "open", "stuff": "none"}},
        ] + limbs,
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "neck", "on": "body", "at": {"round": "end"}, "dir": [0, 1, 0.12], "sink": 3},
            {"part": "head", "on": "neck", "at": {"round": "start"}, "attach": "start", "dir": [0, -0.12, 1],
             "sink": 9},
            {"part": "ear", "on": "head", "at": {"s_mm": 20, "az": 78}, "dir": [1, 0.25, -0.2], "mirror": True,
             "front": [0, 0.3, 1], "seam": "flat"},
            {"part": "ossicone", "on": "head", "at": {"s_mm": 15, "az": 32}, "dir": [0.25, 1, -0.15],
             "mirror": True},
            {"part": "tail", "on": "body", "at": {"round": 6.5, "az": 180}, "dir": [0, -0.4, -1]},
        ] + lent,
        "face": [
            {"type": "safety_eye", "on": "head", "at": {"s_mm": 33, "az": 52}, "size_mm": 10, "mirror": True,
             "highlight": True, "sink": 0.45},
            {"type": "stitch", "on": "head", "points_s": [[57, 24], [58.5, 30]], "colour": "dark",
             "thickness_mm": 1.4, "mirror": True},
            {"type": "stitch", "on": "head", "points_s": [[54, 150], [56.5, 165], [57.5, 180], [56.5, 195],
                                                          [54, 210]], "colour": "dark", "thickness_mm": 1.2},
            {"type": "blush", "on": "head", "at": {"s_mm": 42, "az": 78}, "size_mm": 11, "colour": "blush",
             "mirror": True},
        ],
    }
    return spec


def elephant():
    """A sitting elephant: big flat ears with a D-shaped outline (a pressed piece much wider than long), a trunk
    that hangs and curls up at the tip (a bent centre line)."""
    Lt = 46.0
    trunk = []
    for u in np.linspace(0, 1, 16):
        s = u * Lt
        r = 0.0 if u == 0 else 7.0 + 6.5 * u ** 1.4
        if 0 < s < 4:
            r = 7.0 * math.sqrt(s / 4)
        trunk.append([round(s, 2), round(r, 2), round(r, 2)])
    ear = flat([[0, 0, 0], [3, 12, 3], [8, 21, 3], [14, 25, 3], [22, 25, 3], [30, 21, 3], [36, 15, 3]], 6.0)
    limbs, lent = _limbs("grey", "pink_pad")
    spec = {
        "name": "elephant", "title": "Elephant with flat ears", "title_ru": "Слонёнок с плоскими ушами",
        "subject": "elephant", "yarn": YARN,
        "colours": {"grey": "#a9b4c2", "pink": "#f2b8c6", "pink_pad": "#c9d0da", "blush": "#f19a9a",
                    "dark": "#2b201c"},
        "parts": [
            _sit_body("grey"),
            head_part("head", "grey", 54),
            {"id": "trunk", "rounds": "auto", "colour": "grey", "end": "open", "stuff": "medium",
             "form": {"profile": trunk, "bends": [[16.0, 75.0, 180.0]], "end": "open", "stuff": "medium"}},
            {"id": "ear", "rounds": "auto", "colour": "grey", "end": "open", "stuff": "none",
             "colours": [{"inner": True, "colour": "pink"}],
             "form": {"profile": ear, "thickness_mm": 6.0, "end": "open", "stuff": "none"}},
        ] + limbs,
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.06],
             "sink": 11, "sink_dir": "axis"},
            {"part": "trunk", "on": "head", "at": {"round": 14.5, "az": 0}, "dir": [0, -0.35, 1]},
            {"part": "ear", "on": "head", "at": {"round": 11.0, "az": 80}, "dir": [1, 0.1, -0.35], "mirror": True,
             "front": [0, 0, 1], "seam": "flat"},
        ] + lent,
        "face": eyes_face("head", 11.5, 30, 10.0, blush=True),
    }
    return spec


def piglet():
    """A piglet: a curled (coiled) tail, a flat oval snout (a chain-oval piece much wider than deep), pointed flat
    ears that fold forward at the tip."""
    tail_spine = []
    for t in np.linspace(0, 1, 50):
        a = -t * 2.3 * math.pi
        rr = 4.0 + 6.0 * t
        tail_spine.append([round(rr * math.cos(a) - 4.0, 2), round(0.0 + 6.0 * t, 2), round(rr * math.sin(a), 2)])
    tail = [[0, 0, 0], [1.5, 2.4, 2.4], [6, 2.8, 2.8], [60, 3.2, 3.2]]
    snout = [[0, 0, 0], [1.5, 9.5, 6.5], [3, 12.0, 8.3], [5, 12.5, 8.6], [9, 12.5, 8.6], [12, 12.0, 8.2]]
    ear = flat([[0, 0, 0], [4, 3.5, 3], [10, 7.5, 3], [16, 10.5, 3], [21, 11.5, 3]], 5.0)
    limbs, lent = _limbs("pink", "rose")
    spec = {
        "name": "piglet", "title": "Piglet with a curly tail", "title_ru": "Поросёнок с хвостиком-завитком",
        "subject": "pig", "yarn": YARN,
        "colours": {"pink": "#f6b9c4", "rose": "#e58a9e", "blush": "#ee7f95", "dark": "#2b201c"},
        "parts": [
            _sit_body("pink"),
            head_part("head", "pink", 54),
            {"id": "snout", "rounds": "auto", "colour": "rose", "end": "open", "stuff": "light",
             "form": {"profile": snout, "end": "open", "stuff": "light"}},
            {"id": "ear", "rounds": "auto", "colour": "pink", "end": "open", "stuff": "none",
             "form": {"profile": ear, "thickness_mm": 5.0, "bends": [[7.0, -55.0, 0.0]], "end": "open",
                      "stuff": "none"}},
            {"id": "tail", "rounds": "auto", "colour": "pink", "end": "open", "stuff": "none",
             "form": {"profile": tail, "spine": tail_spine, "end": "open", "stuff": "none"}},
        ] + limbs,
        "assembly": [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.06],
             "sink": 11, "sink_dir": "axis"},
            {"part": "snout", "on": "head", "at": {"round": 14.0, "az": 0}, "dir": [0, -0.1, 1]},
            {"part": "ear", "on": "head", "at": {"round": 5.5, "az": 58}, "dir": [0.55, 1, 0.15], "mirror": True,
             "front": [0, 0, 1], "seam": "flat"},
            {"part": "tail", "on": "body", "at": {"round": 7.0, "az": 180}, "dir": [0, 0.3, -1]},
        ] + lent,
        "face": eyes_face("head", 11.0, 30, 10.0, blush=True) + [
            {"type": "stitch", "on": "snout", "points": [[1.0, 50], [1.6, 50]], "colour": "dark",
             "thickness_mm": 2.2},
            {"type": "stitch", "on": "snout", "points": [[1.0, -50], [1.6, -50]], "colour": "dark",
             "thickness_mm": 2.2}],
    }
    return spec


TOYS = {"kitten_shark": kitten_shark, "giraffe": giraffe, "elephant": elephant, "piglet": piglet}


def report_rows(name, toy):
    out = []
    for pid, rep in toy.form_reports.items():
        part = next(p for p in toy.spec["parts"] if p["id"] == pid)
        out.append(f"| {name} | {pid} | {', '.join(part['rounds'])} | "
                   + " ".join(f"{k}={part[k]}" for k in ("flatten", "oval_axis") if k in part)
                   + (f" bend {part['bend']['deg']}°" + (" coil" if part['bend'].get('coil') else "")
                      if part.get("bend") else "")
                   + f" | {rep['max_mm']} / {rep['p95_mm']} / {rep['mean_mm']} | {'**over 1 st**' if rep['flag'] else 'ok'} |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.hardshapes")
    ap.add_argument("out")
    ap.add_argument("--only")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    from .toy import Toy
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    SPECS.mkdir(parents=True, exist_ok=True)
    rows = ["| toy | piece | fitted rounds | techniques | off the form, mm: max / 95 % / mean | |",
            "|---|---|---|---|---|---|"]
    for name, fn in TOYS.items():
        if a.only and name not in a.only.split(","):
            continue
        spec = fn()
        p = SPECS / f"{name}.json"
        p.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
        toy = Toy(spec)
        rows += report_rows(name, toy)
        cmd = [sys.executable, "-m", "amikit.build", str(p), str(out / name)] + (["--fast"] if a.fast else [])
        subprocess.run(cmd, check=True)
    (out / "report.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
