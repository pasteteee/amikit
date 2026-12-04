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
    prof = [list(map(float, r)) + [0.0] * (5 - len(r)) for r in p["profile"]]
    prof.sort(key=lambda r: r[0])
    kind = p.get("kind", p["id"])
    # the start (top / bottom / tip) is a magic ring: a pole at s = 0
    if prof[0][1] + prof[0][2] > 0.6:
        prof.insert(0, [0.0, 0.0, 0.0, prof[0][3], prof[0][4]])
    closed_end = kind in CLOSED_END
    if closed_end and prof[-1][1] + prof[-1][2] > 0.6:
        ds = max(1.0, 0.5 * min(prof[-1][1], prof[-1][2]))
        prof.append([prof[-1][0] + ds, 0.0, 0.0, prof[-1][3], prof[-1][4]])
    f = {"profile": [[round(x, 2) for x in r] for r in prof], "end": "closed" if closed_end else "open"}
    if p.get("thickness_mm"):
        f["thickness_mm"] = float(p["thickness_mm"])
        f["stuff"] = "none" if kind in ("clothing", "scarf", "bandana") else "light"
    elif kind in ("ear",):
        f["stuff"] = "light"
    else:
        f["stuff"] = "firm"
    if p.get("bends"):
        f["bends"] = p["bends"]
    return f


def _zones(p):
    cz = p.get("colour_zones") or {}
    out = []
    for z in cz.get("zones", []):
        shapes = z.get("shape") or []
        if shapes and isinstance(shapes[0][0], (int, float)):
            shapes = [shapes]
        for poly in shapes:
            if len(poly) >= 3:
                out.append({"shape_s": [[float(s), float(a)] for s, a in poly], "colour": z["colour"]})
    return out


def _face(items):
    out = []
    for f in items:
        t = f.get("type")
        on = f.get("on", "head")
        if t == "safety_eye":
            out.append({"type": "safety_eye", "on": on, "at": {"s_mm": f["s_mm"], "az": f["az_deg"]},
                        "size_mm": f.get("size_mm", 12), "highlight": True, "sink": 0.45})
        elif t in ("brow", "mouth", "line", "stitch"):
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


def convert(sf, yarn="worsted", name=None):
    """shapefit/1 dict -> amikit spec (parts with `form` + `"rounds": "auto"`, placed as measured)."""
    from .toy import Toy
    Y = YARNS.get(yarn, yarn) if isinstance(yarn, str) else yarn
    parts = sf["parts"]
    byid = {p["id"]: p for p in parts}
    colours = dict(sf.get("palette", {}))
    colours.setdefault("blush", "#f19a9a")
    colours.setdefault("dark", "#2b201c")
    if "brown" not in colours:
        colours["brown"] = colours.get("chocolate", "#46241a")
    spec = {"name": name or "shapefit_toy", "title": name or "Toy from the AI views", "yarn": Y,
            "colours": colours, "parts": [], "assembly": [], "face": []}
    for p in parts:
        cz = p.get("colour_zones") or {}
        part = {"id": p["id"], "rounds": "auto", "colour": cz.get("main_colour", p.get("colour", "main")),
                "form": _form(p)}
        part["end"] = part["form"]["end"]
        part["stuff"] = part["form"]["stuff"]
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
            e = {"part": pid, "on": par, "at": at, "dir": [-float(x) for x in fr["axis"]],
                 "front": [float(x) for x in fr["front"]]}
            if p.get("attach") == "worn":
                e["notes"] = "worn clothing measured as a flat piece"
            spec["assembly"].append(e)
    spec["face"] = _face(sf.get("face", []))
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.shapefit_build")
    ap.add_argument("shapefit")
    ap.add_argument("out")
    ap.add_argument("--yarn", default="worsted")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    sf = json.load(open(a.shapefit))
    spec = convert(sf, a.yarn, a.name or Path(a.out).stem)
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
