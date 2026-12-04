"""amikit.shapefit/1 (pieces measured from the AI views) -> a normal amikit spec whose pieces are fitted rounds.

    python -m amikit.shapefit_build shapefit.json out_spec.json [--yarn worsted] [--name fox_fit]

Input (written by the outline reconstruction): toy space mm, x = the toy's left, y = up, z = front; per part
`frame` {origin_mm (the start end), axis (start -> end), front (az 0)}, `profile` rows [s_mm, rx, ry, cx, cy]
(rx along left = axis x front, ry along front), `start` (top | bottom | tip), `parent`, `attach_mm` (the end's
point on the parent), optional `thickness_mm` (flat), `bends` [[s_mm, deg, toward_az]], `colour`,
`colour_zones` {main_colour, zones: [{colour, shape: [[[s, az], ...]], ...]}; top-level `face` items in (s_mm,
az_deg) on a part, and `palette`.

Every part becomes `"rounds": "auto"` + `form` (amikit/formfit.py fits rounds and techniques; the 3D piece is what
those rounds make, and its distance from the measured form is reported). The pieces are placed where the
reconstruction saw them: the root at its frame, every child sewn on its parent at the round / az nearest to
`attach_mm` on the parent as built, pointing away along -axis with its front reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

YARNS = {
    "DK": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9},
    # the chunky look of the AI previews (guide fox): ~60-72 st round the head
    "worsted": {"weight": "worsted", "hook_mm": 3.5, "stitch_mm": 5.6, "round_mm": 5.0, "thickness_mm": 2.7},
}
CLOSED_END = {"head", "nose", "muzzle"}          # kinds whose end (at the parent) is closed, not an opening


def _form(p):
    ls = _local_sign(p)
    prof = [list(map(float, r)) + [0.0] * (5 - len(r)) for r in p["profile"]]
    for r in prof:
        r[3] *= ls
    prof.sort(key=lambda r: r[0])
    kind = p.get("kind", p["id"])
    # where a piece goes into its parent the outline is cut by the parent: the last slices jump sideways (their
    # centre is the middle of whatever is still visible) and a flat piece's slices collapse. Those are not the
    # piece's shape: the centre line keeps its course there, and a flat piece (an ear) keeps its widest base
    if len(prof) > 4:
        L = prof[-1][0] - prof[0][0]
        for i in range(1, len(prof)):
            if prof[i][0] - prof[0][0] < 0.8 * L:
                continue
            ds = max(prof[i][0] - prof[i - 1][0], 1e-6)
            r = max(min(prof[i][1], prof[i][2]), 1.0)
            for k in (3, 4):
                if abs(prof[i][k] - prof[i - 1][k]) > 0.25 * ds + 0.1 * r:
                    prof[i][k] = prof[i - 1][k]
        if kind in ("ear",) or (p.get("thickness_mm") and kind not in ("clothing", "scarf", "bandana")):
            rmax = max(max(r[1], r[2]) for r in prof)
            imax = max(range(len(prof)), key=lambda i: max(prof[i][1], prof[i][2]))
            for i in range(imax + 1, len(prof)):
                if max(prof[i][1], prof[i][2]) < 0.75 * rmax and prof[i][0] - prof[0][0] > 0.8 * L:
                    prof = prof[:i]
                    break
    # the start (top / bottom / tip) is a magic ring: a pole at s = 0
    if prof[0][1] + prof[0][2] > 0.6:
        prof.insert(0, [0.0, 0.0, 0.0, prof[0][3], prof[0][4]])
    closed_end = kind in CLOSED_END
    if closed_end and prof[-1][1] + prof[-1][2] > 0.6:
        ds = max(1.0, 0.1 * min(prof[-1][1], prof[-1][2]))   # the hidden neck closes where it was measured
        prof.append([prof[-1][0] + ds, 0.0, 0.0, prof[-1][3], prof[-1][4]])
    f = {"profile": [[round(x, 2) for x in r] for r in prof], "end": "closed" if closed_end else "open"}
    pr = np.asarray(prof, float)
    big = np.maximum(pr[:, 1], pr[:, 2]) > 1.0
    q = float(np.median(np.minimum(pr[big, 1], pr[big, 2]) / np.maximum(pr[big, 1], pr[big, 2]))) if big.any() else 1.0
    if p.get("thickness_mm") and q > 0.45:
        # a shell (a hoodie, a costume, a hood): thickness_mm is its fabric, not a flat piece's depth; it is built as
        # the solid it covers or rounds, lightly stuffed (what is under it fills it)
        f["stuff"] = "light"
    elif p.get("thickness_mm"):
        f["thickness_mm"] = float(p["thickness_mm"])
        f["stuff"] = "none" if kind in ("clothing", "scarf", "bandana") else "light"
    elif kind in ("wing",):
        # a wing is a flat double layer, whatever its outline's depth guess says
        f["thickness_mm"] = 4.0
        f["stuff"] = "light"
    elif kind in ("ear",):
        f["stuff"] = "light"
    else:
        f["stuff"] = "firm"
    if p.get("bends"):
        f["bends"] = [[b[0], b[1], ls * b[2]] for b in p["bends"]]
    return f


def _sign(p):
    """shapefit's az runs toward axis x front; the spec's toward the toy's left: -1 where they differ (a piece
    whose axis points down: head from the top, ears and arms from the tip)."""
    from .formfit import frame_az_sign
    fr = p["frame"]
    if "left" in fr:                      # (since 2026-12-04 16:30 shapefit writes az +90 = frame.left = toy's left)
        return 1.0
    return frame_az_sign(fr["axis"], fr.get("front"))


def _local_sign(p):
    """The sign that takes shapefit's left-going quantities (cx, bend az) into the piece's own frame (y = axis x
    front), in which formfit works."""
    from .formfit import frame_az_sign
    fr = p["frame"]
    return frame_az_sign(fr["axis"], fr.get("front")) if "left" in fr else 1.0


def _zones(p):
    cz = p.get("colour_zones") or {}
    out = []
    sg = _sign(p)
    for z in cz.get("zones", []):
        shapes = z.get("shape") or []
        if shapes and isinstance(shapes[0][0], (int, float)):
            shapes = [shapes]
        for poly in shapes:
            if len(poly) >= 3:
                out.append({"shape_s": [[float(s), sg * float(a)] for s, a in poly], "colour": z["colour"]})
    return out


def _stubby_leg(p):
    """A standing leg as designers make it: a short upright stub on an oval sole (longer front to back), the size of
    the measured leg, standing on the ground under where the measured foot is. The one-view outline of a leg is a
    foot seen at a slant; a stub with a flat oval sole is what reads as that foot."""
    from . import shapefit as SF
    P = SF.surface(p).reshape(-1, 3)
    prof = np.asarray(p["profile"], float)
    r = float(np.percentile(np.maximum(prof[:, 1], prof[:, 2]), 90))
    ground = float(P[:, 1].min())
    low = P[P[:, 1] < ground + 0.5 * r]
    cxz = low.mean(0)
    top = float(P[:, 1].max())
    L = max(top - ground, 1.4 * r)
    fr = np.asarray(p["frame"]["front"], float)
    fr = np.array([fr[0], 0.0, fr[2]]); fr /= max(np.linalg.norm(fr), 1e-9)
    ax = np.array([0.0, 1.0, 0.0])
    q = dict(p)
    q["frame"] = {"origin_mm": [float(cxz[0]), ground, float(cxz[2])], "axis": ax.tolist(), "front": fr.tolist(),
                  "left": np.cross(ax, fr).tolist()}
    q["profile"] = [[0.0, 0.0, 0.0, 0.0, 0.0], [1.2, 0.85 * r, 1.05 * r, 0.0, 0.0], [3.0, 0.95 * r, 1.15 * r, 0.0, 0.0],
                    [0.35 * L, 0.95 * r, 1.1 * r, 0.0, 0.0], [L, 0.85 * r, 0.9 * r, 0.0, 0.0]]
    return q


SHADING = {"grey", "gray", "white", "black", "shadow"}


def _normalise_parts(sf):
    """What a shapefit leaves to the engine:
    - a body that is never seen (a hoodie covers it in every view): the worn piece that covers it is built as the
      body (a stuffed root), and what was on the body goes on it;
    - main colours read off as shading (grey / white on a coloured toy) or missing: the colour most of its sibling
      pieces of the same kind have, else its parent's."""
    import copy
    parts = copy.deepcopy(sf["parts"])
    ids = {p["id"] for p in parts}
    missing = {p.get("parent") for p in parts if p.get("parent") and p.get("parent") not in ids}
    for m in missing:
        cover = [p for p in parts if p.get("parent") == m and p.get("attach") == "worn" and p.get("profile")]
        if not cover:
            continue
        c = max(cover, key=lambda p: max(max(r[1], r[2]) for r in p["profile"]) * p["profile"][-1][0])
        c["parent"] = None
        c["attach"] = "root"
        c["kind"] = "body"
        c.pop("thickness_mm", None)
        for p in parts:
            if p.get("parent") == m:
                p["parent"] = c["id"]
        for p in parts:
            if p.get("attach") == "part_of":
                p["attach"] = "sewn"
    by = {p["id"]: p for p in parts}

    def main(p):
        return (p.get("colour_zones") or {}).get("main_colour") or p.get("colour")
    for p in parts:
        mc = main(p)
        if mc and mc not in SHADING:
            continue
        sib = [main(q) for q in parts if q is not p and q.get("kind") == p.get("kind") and q.get("parent") == p.get("parent")]
        sib = [c for c in sib if c and c not in SHADING]
        if sib:
            new = max(set(sib), key=sib.count)
        else:
            par = by.get(p.get("parent"))
            new = main(par) if par else None
        if new:
            p.setdefault("colour_zones", {})["main_colour"] = new
    # roots first in the list (the first part without a parent is placed by its frame)
    parts.sort(key=lambda p: 0 if not p.get("parent") else 1)
    return parts


def _albedo(hx, k=1.15):
    if not (isinstance(hx, str) and hx.startswith("#") and len(hx) == 7):
        return hx
    c = np.array([min(255.0, int(hx[i:i + 2], 16) * k) for i in (1, 3, 5)])
    if c.mean() > 200:
        # a light yarn picks up the warm light and the surroundings in the picture: it is whiter than it looks
        c = c + 0.45 * (c.mean() - c)
    return "#%02x%02x%02x" % tuple(int(round(x)) for x in c)


def _ellipse_poly(sc, ac, rs, ra, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [[round(float(sc + rs * np.sin(a)), 2), round(float(ac + ra * np.cos(a)), 2)] for a in t]


def _measured_extent(p, colour):
    """(s_min, s_max, az_min, az_max) of a measured zone of that colour, or None."""
    pts = []
    for z in (p.get("colour_zones") or {}).get("zones", []):
        if z.get("colour") != colour:
            continue
        sh = z.get("shape") or []
        sh = [sh] if sh and isinstance(sh[0][0], (int, float)) else sh
        for poly in sh:
            if len(poly) >= 3:
                pts += poly
    if len(pts) < 3:
        return None
    a = np.asarray(pts, float)
    return float(a[:, 0].min()), float(a[:, 0].max()), float(a[:, 1].min()), float(a[:, 1].max())


def _designed_zones(p, face, light="sand", dark="chocolate", pal_names=()):
    """Clean, symmetric colour zones in the places the measured (one-view, noisy) zones show, drawn the way a
    designer writes them: a face mask = a cheek band from the eyes' height to the chin with a narrow V of the main
    colour coming down to the nose; a belly = a wide oval; an ear = a dark tip and a light inner triangle on its
    front; an arm = dark paw below, main colour above; a tail = a light tip. Returns None to keep the measured."""
    kind = p.get("kind", p["id"])
    L = float(max(r[0] for r in p["profile"]))
    if kind == "head":
        ext = _measured_extent(p, light)
        eyes = [f for f in face if f.get("type") == "safety_eye" and f.get("on", "head") == p["id"]]
        if ext is None or len(eyes) < 2:
            return None
        s_e = float(np.mean([f["s_mm"] for f in eyes]))
        size = float(np.mean([f.get("size_mm", 12) for f in eyes]))
        half = 0.5 * abs(eyes[0]["az_deg"] - eyes[1]["az_deg"])
        s_top, s_bot = s_e - 0.6 * size, min(L - 1.0, ext[1])
        s_nose = s_e + 0.55 * size
        A_top, A_bot = half + 40, half + 75
        v = 0.4 * half
        poly = [[s_top, -A_top], [s_top, -v], [s_nose, 0.0], [s_top, v], [s_top, A_top],
                [0.5 * (s_top + s_bot), 0.5 * (A_top + A_bot) + 10], [s_bot, A_bot], [s_bot, -A_bot],
                [0.5 * (s_top + s_bot), -0.5 * (A_top + A_bot) - 10]]
        return [{"shape_s": [[round(s, 2), round(a, 2)] for s, a in poly], "colour": light}]
    if kind == "body":
        ext = _measured_extent(p, light)
        if ext is None or (ext[1] - ext[0]) < 0.3 * L or (ext[3] - ext[2]) < 50:
            return []                       # no belly patch (a cheek or a highlight is not one)
        s0, s1 = min(ext[0], 0.1 * L), max(ext[1], 0.92 * L)
        ra = max(abs(ext[2]), abs(ext[3]), 60.0)
        return [{"shape_s": _ellipse_poly(0.5 * (s0 + s1), 0.0, 0.5 * (s1 - s0), ra), "colour": light}]
    if kind == "ear":
        return [{"s_mm": [0.0, 0.3 * L], "colour": dark},
                {"shape_s": [[0.28 * L, -18.0], [0.28 * L, 18.0], [0.95 * L, 70.0], [0.95 * L, -70.0]], "colour": light}]
    if kind == "arm":
        # a paw: the free end (the start, at the tip) in the dark colour, the rest in the arm's main colour
        main = (p.get("colour_zones") or {}).get("main_colour", "orange")
        if main == dark:
            zs = (p.get("colour_zones") or {}).get("zones") or [{}]
            return [{"s_mm": [0.45 * L, L], "colour": zs[0].get("colour", "orange")}]
        return [{"s_mm": [0.0, 0.42 * L], "colour": dark}]
    if kind == "tail":
        ext = _measured_extent(p, light)
        return [{"s_mm": [0.0, min(ext[1], 0.3 * L) if ext else 0.3 * L], "colour": light}]
    if kind in ("clothing",) and "yellow" in [z.get("colour") for z in (p.get("colour_zones") or {}).get("zones", [])] \
            and any(c in pal_names for c in ("black", "chocolate")):
        # a bee costume: even yellow / black stripes, a few rounds each, over the middle of the piece
        blk = "black" if "black" in pal_names else "chocolate"
        n = max(3, int(round(0.8 * L / 11.0)))
        a, b = 0.1 * L, 0.9 * L
        edges = np.linspace(a, b, n + 1)
        return [{"s_mm": [round(float(edges[i]), 1), round(float(edges[i + 1]), 1)], "colour": "yellow" if i % 2 == 0 else blk}
                for i in range(n)]
    if "mushroom" in p["id"] or kind == "mushroom":
        prof = np.asarray(p["profile"], float)
        r = np.maximum(prof[:, 1], prof[:, 2])
        s_cap0 = float(prof[int(np.argmax(r)), 0]) - 0.25 * L
        cap_at_end = float(prof[int(np.argmax(r)), 0]) > 0.5 * L
        lo, hi = (max(0.0, s_cap0), L) if cap_at_end else (0.0, min(L, s_cap0 + 0.5 * L))
        red = (p.get("colour_zones") or {}).get("main_colour", "red")
        out = [{"s_mm": [0.0, L], "colour": light}, {"s_mm": [round(lo, 1), round(hi, 1)], "colour": red}]
        sc = 0.5 * (lo + hi)
        for az in (0, 72, 144, -72, -144, 36):
            out.append({"shape_s": _ellipse_poly(sc + (0.12 * (hi - lo) if az % 72 else 0), az, 0.12 * (hi - lo), 14, 12),
                        "colour": light})
        return out
    if kind in ("clothing", "scarf", "bandana", "leg"):
        return []
    return None


def _face(items, byid, stitch_mm=5.6):
    """Face items -> spec. Eyes, blush and nose come from the measured positions; the embroidered mouth and brows
    are drawn from the eyes (a small smile under the nose, short relaxed arcs over the eyes), because traced
    mouth / brow lines from an AI picture are point clouds, not stitch paths."""
    out = []
    eyes = [f for f in items if f.get("type") == "safety_eye"]
    sg = {pid: _sign(p) for pid, p in byid.items()}
    items = [dict(f, az_deg=sg.get(f.get("on", "head"), 1.0) * float(f["az_deg"])) if "az_deg" in f else f
             for f in items]
    if len(eyes) == 2:
        on = eyes[0].get("on", "head")
        e = sorted([f for f in items if f.get("type") == "safety_eye"], key=lambda f: f["az_deg"])
        az_c = 0.5 * (e[0]["az_deg"] + e[1]["az_deg"])
        s_e = 0.5 * (e[0]["s_mm"] + e[1]["s_mm"])
        size = 0.5 * (e[0].get("size_mm", 12) + e[1].get("size_mm", 12))
        half = 0.5 * abs(e[1]["az_deg"] - e[0]["az_deg"])
        # both eyes at one height, symmetric about the face's centre line (a cute face is calm and even)
        items = [f for f in items if f.get("type") not in ("safety_eye", "brow", "mouth")]
        for k, sgn in ((0, -1), (1, 1)):
            items.append({"type": "safety_eye", "on": on, "s_mm": s_e, "az_deg": az_c + sgn * half,
                          "size_mm": size})
        s_n = s_e + 0.75 * size
        if not any(f.get("type") == "nose" for f in items):
            items.append({"type": "nose", "on": on, "s_mm": s_n, "az_deg": az_c, "size_mm": 0.8 * size,
                          "colour": "brown"})
        s_m = s_n + 0.55 * size
        wa = 0.45 * half
        items.append({"type": "mouth", "on": on, "colour": "brown",
                      "line": [[s_m - 0.15 * size, az_c - wa], [s_m + 0.12 * size, az_c - wa / 2],
                               [s_m - 0.05 * size, az_c], [s_m + 0.12 * size, az_c + wa / 2],
                               [s_m - 0.15 * size, az_c + wa]]})
        items.append({"type": "mouth", "on": on, "colour": "brown",
                      "line": [[s_n + 0.2 * size, az_c], [s_m - 0.05 * size, az_c]]})
        for k, sgn in ((0, -1), (1, 1)):
            ea = az_c + sgn * half
            bw = 0.28 * half
            items.append({"type": "brow", "on": on, "colour": "brown",
                          "line": [[s_e - 1.05 * size, ea - bw], [s_e - 1.18 * size, ea],
                                   [s_e - 1.05 * size, ea + bw]]})
        if not any(f.get("type") == "blush" for f in items):
            for sgn in (-1, 1):
                items.append({"type": "blush", "on": on, "s_mm": s_e + 0.8 * size,
                              "az_deg": az_c + sgn * half * 1.55, "size_mm": 0.55 * size})
    for f in items:
        t = f.get("type")
        on = f.get("on", "head")
        if t == "safety_eye":
            out.append({"type": "safety_eye", "on": on, "at": {"s_mm": f["s_mm"], "az": f["az_deg"]},
                        "size_mm": f.get("size_mm", 12), "highlight": True, "sink": 0.45})
        elif t in ("brow", "mouth", "line", "stitch", "embroidered_eye"):
            pts = f.get("line") or []
            if len(pts) >= 2:
                out.append({"type": "stitch", "on": on, "points_s": [[float(s), float(a)] for s, a in pts],
                            "colour": f.get("colour", "dark"), "thickness_mm": 1.5})
        elif t == "blush":
            out.append({"type": "blush", "on": on, "at": {"s_mm": f["s_mm"], "az": f["az_deg"]},
                        "size_mm": max(8.0, 2.2 * f.get("size_mm", 8)), "colour": "blush", "strength": 0.9})
        elif t == "nose":
            out.append({"type": "satin", "on": on, "at": {"s_mm": f["s_mm"], "az": f["az_deg"]},
                        "width_mm": f.get("size_mm", 10), "height_mm": 0.7 * f.get("size_mm", 10),
                        "shape": "triangle", "colour": f.get("colour", "dark")})
    return out


def convert(sf, yarn="worsted", name=None, clean_zones=True, tie_point=True, stubby_legs=True):
    """shapefit/1 dict -> amikit spec (parts with `form` + `"rounds": "auto"`, placed as measured)."""
    from .toy import Toy
    Y = YARNS.get(yarn, yarn) if isinstance(yarn, str) else yarn
    parts = _normalise_parts(sf)
    byid = {p["id"]: p for p in parts}
    # the palette is measured from shaded pixels of the picture: the yarn itself is lighter (the renderer shades it
    # again); lifted by the ratio the hand-tuned fox's colours have to the same measured pixels (~1.15)
    # (shapefit now samples the lit pixels: no lift then)
    lift = 1.0 if sf.get("palette_lit", True) else 1.15
    colours = {k: _albedo(v, lift) if lift != 1.0 else v for k, v in sf.get("palette", {}).items()}

    def lum(h):
        return sum(int(h[i:i + 2], 16) * w for i, w in ((1, .3), (3, .59), (5, .11)))
    pal = {k: v for k, v in colours.items() if isinstance(v, str) and v.startswith("#")}
    def shading(k):
        # a grey-ish light colour named white / grey is how a picture's highlights and shadows read, not a yarn
        h = pal[k]
        c = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
        return k in SHADING and (max(c) - min(c) < 20 and lum(h) < 238)
    cand = [k for k in pal if not shading(k)] or list(pal)
    light = max(cand, key=lambda k: lum(pal[k])) if pal else "sand"
    dark = min(pal, key=lambda k: lum(pal[k])) if pal else "chocolate"
    colours.setdefault("blush", "#f19a9a")
    colours.setdefault("dark", "#2b201c")
    if "brown" not in colours:
        colours["brown"] = colours.get("chocolate", "#46241a")
    extra_motifs = []
    spec = {"name": name or "shapefit_toy", "title": name or "Toy from the AI views", "yarn": Y,
            "colours": colours, "parts": [], "assembly": [], "face": []}
    legs = [p for p in parts if p.get("kind") == "leg" and p.get("profile")]
    if stubby_legs and len(legs) == 2:
        # (two standing legs; eight tentacles stay as measured)
        parts = [_stubby_leg(p) if p.get("kind") == "leg" and p.get("profile") else p for p in parts]
        byid = {p["id"]: p for p in parts}
    for p in parts:
        cz = p.get("colour_zones") or {}
        if p.get("kind") == "clothing" and p.get("attach") == "worn" and p.get("thickness_mm") and not p.get("profile"):
            # a kerchief / bandana: a crocheted triangle laid over the chest like cloth (SPEC.md motifs), not a
            # pressed tube; the foundation chain about as long as the measured piece
            W = int(np.clip(round(float(p.get("length_mm", 60)) / float(Y["stitch_mm"])), 7, 21))
            spec["parts"].append({"id": p["id"], "motif": {"kind": "triangle", "width": W},
                                  "colour": cz.get("main_colour", p.get("colour", "main"))})
            continue
        if p.get("kind") == "clothing" and p.get("attach") == "worn" and p.get("thickness_mm") and tie_point:
            # a kerchief seen as a band round the neck: the band as measured, plus its point hanging on the chest
            # (the one-view outline cannot separate the point from the band behind the chin)
            W = int(np.clip(round(0.85 * float(p.get("length_mm", 60)) / float(Y["stitch_mm"])), 7, 15))
            spec["parts"].append({"id": p["id"] + "_point", "motif": {"kind": "triangle", "width": W},
                                  "colour": cz.get("main_colour", p.get("colour", "main"))})
            extra_motifs.append((p["id"] + "_point", p.get("parent", "body")))
        part = {"id": p["id"], "rounds": "auto", "colour": cz.get("main_colour", p.get("colour", "main")),
                "form": _form(p)}
        part["end"] = part["form"]["end"]
        part["stuff"] = part["form"]["stuff"]
        z = _designed_zones(p, sf.get("face", []), light=light, dark=dark, pal_names=tuple(colours)) if clean_zones else None
        if z is None:
            z = _zones(p)
        if z:
            part["colours"] = z
        spec["parts"].append(part)
    # placement, parents first
    depth = {}

    def dep(pid):
        if pid not in depth:
            par = byid[pid].get("parent")
            depth[pid] = 0 if not par or par not in byid else dep(par) + 1
        return depth[pid]
    order = sorted(byid, key=dep)
    root = order[0]
    fr = byid[root]["frame"]
    spec["assembly"].append({"part": root, "axis": fr["axis"], "pos": fr["origin_mm"], "front": fr["front"]})
    for lvl in range(1, max(depth.values()) + 1):
        placed = [e["part"] for e in spec["assembly"]]
        sub = dict(spec, parts=[q for q in spec["parts"] if q["id"] in placed], face=[],
                   assembly=list(spec["assembly"]))
        toy = Toy(sub)
        for pid in order:
            if depth[pid] != lvl:
                continue
            p = byid[pid]
            fr = p["frame"]
            par = p["parent"]
            X = np.array(p.get("attach_mm") or (np.array(fr["origin_mm"]) +
                                               np.array(fr["axis"]) * float(p["profile"][-1][0])), float)
            at = toy._locate_on(toy.inst[par], X)
            if any(q["id"] == pid and "motif" in q for q in spec["parts"]):
                # the kerchief's long edge round the neck, its point down the chest, centred on the front
                top = toy.inst[par].p.N
                spec["assembly"].append({"part": pid, "on": par, "at": {"round": round(top - 1.2, 2), "az": 0},
                                         "applique": True, "drape": True, "roll": 180})
                continue
            # placed as measured: the magic ring at the measured start, the piece along the measured axis (the
            # fitted rounds and bend live in that same frame); `at` is the seam the pattern names
            ax = np.asarray(fr["axis"], float); fo = np.asarray(fr["front"], float)
            le = np.asarray(fr.get("left", np.cross(ax, fo)), float)
            r0 = sorted(p["profile"], key=lambda r: r[0])[0]
            cx0 = float(r0[3]) if len(r0) > 3 else 0.0
            cy0 = float(r0[4]) if len(r0) > 4 else 0.0
            start = np.asarray(fr["origin_mm"], float) + cx0 * le + cy0 * fo
            e = {"part": pid, "on": par, "at": at, "dir": [round(-float(x), 4) for x in ax],
                 "front": [float(x) for x in fr["front"]], "start_mm": [round(float(x), 2) for x in start]}
            spec["assembly"].append(e)
    for mid, par in extra_motifs:
        top = Toy(dict(spec, face=[])).inst[par].p.N
        spec["assembly"].append({"part": mid, "on": par, "at": {"round": round(top - 3.5, 2), "az": 0},
                                 "applique": True, "drape": True, "roll": 180})
    spec["face"] = _face(sf.get("face", []), byid, float(Y["stitch_mm"]))
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.shapefit_build")
    ap.add_argument("shapefit")
    ap.add_argument("out")
    ap.add_argument("--yarn", default="worsted")
    ap.add_argument("--name")
    ap.add_argument("--no-cute", action="store_true", help="skip the cute finishing pass (face + pose)")
    a = ap.parse_args(argv)
    sf = json.load(open(a.shapefit))
    spec = convert(sf, a.yarn, a.name or Path(a.out).stem)
    if not a.no_cute:
        from .cutepass import cute
        hd = next((p for p in sf["parts"] if p.get("kind") == "head"), None)
        # the pose was measured from the picture: only the face is finished here (pose knobs stay available)
        spec = cute(spec, {"head_len_mm": float(max(r[0] for r in hd["profile"])) if hd else 90.0,
                           "head_roll_deg": 0.0, "head_sink_mm": 0.0, "feet_out_deg": 0.0})
    Path(a.out).write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    from .toy import Toy
    toy = Toy(spec)
    for pid, rep in toy.form_reports.items():
        print(f"{pid:10s} {rep['rounds']:3d} rounds  off the form max {rep['max_mm']:5.1f}  p95 {rep['p95_mm']:5.1f}  "
              f"mean {rep['mean_mm']:4.1f} mm{'   OVER 1 STITCH' if rep['flag'] else ''}")
    for f in toy.flags:
        print("flag:", f)


if __name__ == "__main__":
    main()
