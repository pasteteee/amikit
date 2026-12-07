"""Test stand: close-up contact sheets of the organic constructions (folded ears, bat wings, bandanas, horns, toes,
tail tips, spike crests) on small test toys, to be looked at by eye.

    python -m amikit.stand <out_dir> [--fast]          # every stand toy -> <out_dir>/stand_<name>.png + stand.png
    python -m amikit.stand <out_dir> --spec toy.json --focus ear_L,head --views 0,60,180

A tile is one camera: (label, azimuth, elevation, the instances it frames or None for the whole toy, zoom).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .toy import Toy
from .render import Renderer

YARN = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 3.8, "round_mm": 3.4, "thickness_mm": 1.8}
COLOURS = {"mint": "#8fd0b6", "cream": "#f3e6c4", "peach": "#f2a391", "yellow": "#e8b830", "brown": "#8a5a36",
           "ginger": "#de8a37", "red": "#c8443c", "black": "#1a1a1a"}


def dragon(bandana=True, tie_pos="back"):
    """A sitting dragon with every new construction: folded ears, ribbed horns, bat wings, a bandana with a knot
    and two ends, front legs with three toes, a tapering tail with a spade tip and a crest of spikes."""
    parts = [
        {"id": "head", "preset": "cute_head", "max": 54, "colour": "mint", "end": "closed"},
        {"id": "body", "rounds": ["mr 6", "inc 6 to 48", "even 9", "dec 6 to 24", "even 1"], "colour": "mint",
         "end": "open", "stuff": "firm",
         "colours": [{"ellipse": {"center": [9, 0], "radii": [7, 42]}, "colour": "cream"}]},
        {"id": "muzzle", "rounds": ["mr 6", "inc 6 to 24", "even 3"], "colour": "mint", "end": "open",
         "stuff": "firm"},
        {"id": "ear", "preset": "ear", "kind": "folded", "colour": "mint", "inner": "peach"},
        {"id": "horn", "preset": "horn", "colour": "yellow", "ribbed": True},
        {"id": "wing", "preset": "dragon_wing", "colour": "peach"},
        {"id": "fleg", "rounds": ["mr 6", "inc 6 to 18", "blo 18", "even 9"], "colour": "mint", "end": "open",
         "stuff": "firm", "toes": {"count": 3, "colour": "yellow", "kind": "bead"}},
        {"id": "thigh", "rounds": ["mr 6", "inc 6 to 24", "even 4", "dec 6 to 18"], "colour": "mint", "end": "open",
         "stuff": "firm"},
        {"id": "tail", "rounds": ["mr 4", "6", "even 2", "8", "even 2", "10", "even 2", "12", "even 2", "15",
                                  "even 2", "18", "even 2"], "colour": "mint", "end": "open", "stuff": "firm",
         "bend": {"deg": 35, "at": 8, "over": 6, "toward": [0, 1, 0]}, "tip": "spade"},
        {"id": "spike", "preset": "spine_spikes", "colour": "mint", "max": 8},
    ]
    asm = [
        {"part": "body", "axis": [0, 1, 0]},
        {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 5},
        {"part": "muzzle", "on": "head", "at": {"round": 15, "az": 0}, "dir": [0, -0.05, 1]},
        {"part": "ear", "on": "head", "mirror": True},
        {"part": "horn", "on": "head", "mirror": True},
        {"part": "fleg", "on": "body", "at": {"round": 14, "az": 38}, "dir": [0.1, -1, 0.35], "mirror": True},
        {"part": "thigh", "on": "body", "at": {"round": 6, "az": 100}, "dir": [1, -0.3, 0.3], "mirror": True},
        {"part": "tail", "on": "body", "at": {"round": 5, "az": 180}, "dir": [0, -0.1, -1]},
        {"part": "wing", "on": "body", "mirror": True},
        {"part": "spike", "on": "body", "at": {"az": 180}, "rounds": [17, 7], "count": 4},
        {"part": "spike", "name": "tspike", "on": "tail", "at": {"az": 0}, "rounds": [16, 5], "count": 5,
         "taper": True},
    ]
    if bandana:
        parts.append({"id": "bandana", "preset": "bandana", "colour": "brown", "tie_pos": tie_pos})
        asm.append({"part": "bandana", "on": "body", "at": {"round": "end"}})
    return {"name": "stand_dragon", "title": "Stand dragon", "subject": "dragon", "yarn": dict(YARN),
            "colours": dict(COLOURS), "parts": parts, "assembly": asm,
            "face": [{"type": "safety_eye", "on": "head", "at": {"round": 14, "az": 30}, "size_mm": 10,
                      "mirror": True}]}


def biped(tie_pos="back"):
    """An upright toy (a head on a standing body, arms, legs) in a bandana."""
    return {"name": "stand_biped", "title": "Stand biped", "yarn": dict(YARN), "colours": dict(COLOURS),
            "parts": [
                {"id": "head", "preset": "cute_head", "max": 54, "colour": "cream", "end": "closed"},
                {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 8", "dec 6 to 24", "even 2"],
                 "colour": "cream", "end": "open", "stuff": "firm"},
                {"id": "arm", "rounds": ["mr 6", "12", "even 7", "9"], "colour": "cream", "end": "open",
                 "stuff": "light"},
                {"id": "leg", "rounds": ["mr 6", "inc 6 to 18", "blo 18", "even 1", "dec 6 to 12", "even 5"],
                 "colour": "cream", "end": "open", "stuff": "firm",
                 "toes": {"count": 3, "colour": "brown", "kind": "stitch"}},
                {"id": "ear", "preset": "ear", "kind": "round", "colour": "cream"},
                {"id": "bandana", "preset": "bandana", "colour": "red", "tie_pos": tie_pos}],
            "assembly": [
                {"part": "body", "axis": [0, 1, 0]},
                {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 5},
                {"part": "ear", "on": "head", "at": {"round": 5, "az": 62}, "mirror": True},
                {"part": "leg", "on": "body", "at": {"round": 3, "az": 68}, "dir": [0.12, -1, 0.04], "mirror": True},
                {"part": "arm", "on": "body", "at": {"round": 16, "az": 80}, "dir": [0.3, -1, 0.15], "mirror": True},
                {"part": "bandana", "on": "body", "at": {"round": "end"}}],
            "face": [{"type": "safety_eye", "on": "head", "at": {"round": 15, "az": 24}, "size_mm": 10,
                      "mirror": True}]}


def loaf(tie_pos="back"):
    """A quadruped with a lying body (a corgi loaf) in a bandana round its head's neck."""
    return {"name": "stand_loaf", "title": "Stand loaf", "yarn": dict(YARN), "colours": dict(COLOURS),
            "parts": [
                {"id": "head", "preset": "cute_head", "max": 48, "colour": "ginger", "end": "closed"},
                {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "even 12", "dec 6 to 6"], "colour": "ginger",
                 "end": "closed", "stuff": "firm"},
                {"id": "paw", "rounds": ["mr 6", "12", "blo 12", "15", "even 4", "12"], "colour": "ginger",
                 "end": "open", "stuff": "firm", "toes": {"count": 3, "colour": "cream", "kind": "bobble"}},
                {"id": "ear", "preset": "ear", "kind": "folded", "colour": "ginger", "inner": "cream", "fold": 0.6},
                {"id": "tail", "rounds": ["mr 6", "12", "even 1", "9"], "colour": "ginger", "end": "open"},
                {"id": "bandana", "preset": "bandana", "colour": "red", "tie_pos": tie_pos}],
            "assembly": [
                {"part": "body", "axis": [0, 0, 1]},
                {"part": "head", "on": "body", "at": {"round": 19, "az": 0}, "attach": "end", "dir": [0, 1, 0.1],
                 "sink": 10, "sink_dir": "axis"},
                {"part": "ear", "on": "head", "at": {"round": 5, "az": 62}, "dir": [0.5, 1, 0], "mirror": True},
                {"part": "paw", "name": "front_paw", "on": "body", "at": {"round": 17, "az": 140},
                 "dir": [0.3, -1, 0.4], "mirror": True},
                {"part": "paw", "name": "hind_paw", "on": "body", "at": {"round": 7, "az": 140},
                 "dir": [0.3, -1, -0.15], "mirror": True},
                {"part": "tail", "on": "body", "at": {"round": 4, "az": 0}, "dir": [0, 0.5, -1]},
                {"part": "bandana", "on": "head", "at": {"round": "end"}}],
            "face": [{"type": "safety_eye", "on": "head", "at": {"round": 14, "az": 24}, "size_mm": 9,
                      "mirror": True}]}


# stand sheets: name -> (spec, [(label, az, elev, focus instances | None, zoom)])
def stands():
    return {
        "dragon": (dragon(), [("front", 0, 8, None, 1.0), ("3/4", 35, 10, None, 1.0), ("side", 90, 8, None, 1.0),
                              ("back", 180, 10, None, 1.0)]),
        "ear": (dragon(), [("ear front", 0, 8, ["ear_L"], 1.5), ("ear 3/4", 50, 12, ["ear_L"], 1.5),
                           ("ear side", 90, 8, ["ear_L"], 1.5), ("ear back", 200, 10, ["ear_L"], 1.5)]),
        "wing": (dragon(), [("wing front", 0, 8, ["wing_L", "wing_R", "body"], 1.15),
                            ("wing side", 90, 8, ["wing_L", "body"], 1.15),
                            ("wing back", 180, 12, ["wing_L", "wing_R", "body"], 1.15),
                            ("wing top", 150, 55, ["wing_L", "wing_R", "body"], 1.15)]),
        "bandana_dragon": (dragon(), [("front", 0, 5, ["bandana", "bandana_bib", "head", "body"], 1.25),
                                      ("side", 90, 5, ["bandana", "bandana_bib", "head", "body"], 1.25),
                                      ("back", 180, 12, ["bandana", "bandana_bib", "head", "body"], 1.25),
                                      ("3/4 back", 140, 20, ["bandana", "bandana_bib", "head", "body"], 1.25)]),
        "bandana_biped": (biped(), [("front", 0, 5, None, 1.0), ("side", 90, 5, None, 1.0),
                                    ("back", 180, 10, None, 1.0), ("neck", 30, 12, ["bandana", "bandana_bib"], 2.2)]),
        "bandana_loaf": (loaf(), [("front", 0, 5, None, 1.0), ("side", 90, 5, None, 1.0),
                                  ("back", 180, 12, None, 1.0), ("neck", 35, 15, ["bandana", "bandana_bib"], 2.2)]),
        "details": (dragon(), [("paw toes", 20, 25, ["fleg_L"], 1.6), ("horn", 30, 10, ["horn_L", "horn_R"], 2.0),
                               ("tail + crest", 155, 42, ["tail", "tail_tip"], 1.15), ("crest top", 180, 50, ["tail", "body"], 1.1)]),
    }


def tiles(spec, views, size=520, fast=False):
    """Rendered tiles of one toy: a list of PIL images, and the toy (its flags)."""
    toy = Toy(spec)
    parts = toy.build(ku=4 if fast else 6, kv=3 if fast else 5)
    r = Renderer(size=size, ssaa=2)
    r.set_scene(parts, ao_dirs=48 if fast else 96)
    by = {}
    for m in parts:
        by.setdefault(m["name"], []).append(m["V"])
    out = []
    for label, az, elev, focus, zoom in views:
        kw = {}
        if focus:
            V = np.vstack([v for nm in focus for v in by.get(nm, [])] or [np.zeros((1, 3))])
            c = (V.min(0) + V.max(0)) / 2
            kw = {"target": c, "radius": float(np.linalg.norm(V.max(0) - V.min(0))) / 2 * 1.25 / zoom}
        elif zoom != 1.0:
            kw = {"fit": 1.0 / zoom}
        im = r.render(float(az), float(elev), **kw).convert("RGB")
        ImageDraw.Draw(im).text((10, 8), label, fill=(60, 50, 40))
        out.append(im)
    r.release()
    return out, toy


def sheet(ims, cols=4):
    w, h = ims[0].size
    rows = -(-len(ims) // cols)
    S = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(ims):
        S.paste(im, ((i % cols) * w, (i // cols) * h))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", help="comma-separated stand names")
    ap.add_argument("--spec"); ap.add_argument("--focus"); ap.add_argument("--views", default="0,35,90,180")
    ap.add_argument("--zoom", type=float, default=1.5); ap.add_argument("--elev", type=float, default=10.0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.spec:
        spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
        focus = a.focus.split(",") if a.focus else None
        vs = [(f"az {v}", float(v), a.elev, focus, a.zoom if focus else 1.0) for v in a.views.split(",")]
        ims, toy = tiles(spec, vs, fast=a.fast)
        sheet(ims).save(out / "stand_spec.png")
        print("\n".join(toy.flags) or "(no flags)")
        return
    allims = []
    for name, (spec, vs) in stands().items():
        if a.only and name not in a.only.split(","):
            continue
        ims, toy = tiles(spec, vs, fast=a.fast)
        sheet(ims).save(out / f"stand_{name}.png")
        allims += ims
        print(name, "flags:", toy.flags or "(none)")
    if allims and not a.only:
        sheet(allims).save(out / "stand.png")


if __name__ == "__main__":
    main()
