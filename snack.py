"""An animal that is something to eat (style 05): an op changes the animal, not the food.

A slice of toast with a cat's ears is a slice of toast. The bread, the crust, the rice, the nori, the berry and the butter keep
their own colours whatever animal the toy is asked to be; the breed shows in what is the animal's: the ears, the horns, the
muzzle, the eyes, the tail and the few dark marks that make its face, drawn on the crumb inside the crust. Long hair, a mane
and a fleece grow from the crust.
"""
from __future__ import annotations

import copy
import re

import numpy as np

from . import custom

FOOD = ("crust", "nori", "berry")                                  # colours only a snack is worked in
SERVED = FOOD + ("topping", "butter", "leaf")                      # ... and those of what lies on it
ANIMAL = ("ear", "inner_ear", "tail", "muzzle")                    # pieces that are the animal's, crust-coloured or not
FACES = {"raccoon": ("mask",), "red_panda": ("tears",), "sloth": ("eye_stripes",), "eye_patch": ("eye_patch",)}
COAT_MARK = re.compile(r"blaze|coat_patch|spot|fawn_\d")           # marks sewn on or embroidered all over a coat
HAIR, FRINGE = 0.09, 0.24                                          # the longest hair of a crust, a share of its width


def served(spec) -> bool:
    return "_snack" not in spec and any(c in spec.get("colours", {}) for c in FOOD)


def apply(spec, op):
    """Apply one op to the animal of the snack, in place."""
    from . import coats
    was = copy.deepcopy(spec)
    food = {p["id"]: p for p in was["parts"] if custom.role_of(p["id"]) not in ANIMAL
            and (custom.role_of(p["id"]) == "body" or p.get("colour") in SERVED)}
    if op["op"] == "shape" and set(custom._parts(spec, op["target"])) & set(food):
        raise ValueError("food keeps its shape")
    if op["op"] == "ears" and float(op.get("size", 1.0)) < 1.0:
        op = {**op, "size": 1.0}                                   # (they are small already, beside the crust)
    coat = next((p.get("colour") for p in was["parts"] if custom.role_of(p["id"]) == "ear"), None)
    for p in spec["parts"]:
        if coat and p["id"] in food and custom.role_of(p["id"]) == "body":
            p["colour"] = coat                                     # what the op makes, it makes in the animal's colour
    spec["_snack"] = True
    try:
        custom.apply_op(spec, op)
    finally:
        spec.pop("_snack")
    keep = FACES.get(op.get("kind"), ())
    for p in spec["parts"]:
        if p["id"] in food:
            own, now = food[p["id"]], copy.deepcopy(p)
            p.clear()
            p.update(copy.deepcopy(own))
            _marks(p, [z for z in now.get("colours", []) if z.get("id") in keep], keep)
            _hair(p, now.get("fluff"), own.get("fluff"))
    _clean_face(spec, was, food)
    _butter(spec)
    coats.eye_contrast(spec)
    if all(spec[k] == was[k] for k in ("parts", "face", "assembly")):
        raise ValueError("that is no part of the animal on a snack")


def _marks(p, marks, ids):
    """The marks of the face on the crumb: under the crust and the nori, which run over them."""
    if marks:
        zones = [z for z in p.get("colours", []) if z.get("id") not in ids]
        crust = [z for z in zones if z.get("colour") in FOOD]
        p["colours"] = [z for z in zones if z not in crust] + marks + crust


def _hair(p, hair, own):
    """The hair an op gave the piece grows from its crust."""
    crust = [z["colour"] for z in p.get("colours", []) if z.get("colour") == "crust"]
    if crust and isinstance(hair, dict) and hair != own:
        from .rounds import counts
        wide = max(counts(p["rounds"])) * 4.0 / 3.14159
        longest = (FRINGE if hair.get("comb") == "crown" else HAIR) * wide
        p["fluff"] = {**hair, "only": ["crust"]}
        if "length_mm" in hair:
            p["fluff"]["length_mm"] = round(min(float(hair["length_mm"]), longest), 1)


def _clean_face(spec, was, food):
    """Off with the marks an op sewed on the food; the stitches of the face keep the thread that shows on it."""
    old = {e["part"] for e in was["assembly"]}
    custom._remove_parts(spec, {e["part"] for e in spec["assembly"] if e.get("on") in food and e["part"] not in old
                                and COAT_MARK.match(e["part"])})
    before = {(f.get("on"), f.get("id")): f for f in was.get("face", [])}
    face = []
    for f in spec.get("face", []):
        first = before.get((f.get("on"), f.get("id")))
        if f.get("on") in food:
            if first is None and (custom.role_of(f["on"]) != "body" or COAT_MARK.match(str(f.get("id", "")))):
                continue
            if first and f.get("type") == "stitch":
                f["colour"] = first["colour"]
            elif first and "white_mm" in f and "white_mm" not in first:
                f.pop("white_mm")
        face.append(f)
    spec["face"] = face


def _butter(spec):
    """The pat of butter lies on the crumb, clear of the eyes, the brows, the marks and the hair on the forehead."""
    from . import coats
    from .rounds import counts
    entry = next((e for e in spec["assembly"] if e["part"] == "butter"), None)
    if entry is None:
        return
    _, er, *_ = coats.face_frame(spec)
    host = custom._part(spec, entry["on"])
    round_mm, top = float(spec.get("yarn", {}).get("round_mm", 3.6)), len(counts(host["rounds"])) - 5.0
    marks = []
    for f in spec.get("face", []):
        if f.get("on") != entry["on"] or f.get("type") == "blush":
            continue
        tall = float(f.get("height_mm") or (f.get("size_mm", 0.0) if np.isscalar(f.get("size_mm", 0.0)) else f["size_mm"][0]))
        spots = [(f["at"]["round"], f["at"].get("az", 0.0))] if "at" in f else [q[:2] for q in f.get("points", [])]
        marks += [(float(r) + 0.5 * tall / round_mm, abs(float(az))) for r, az in spots if float(r) > er - 0.5]
    needs = {}
    for az in (13, 28, 36):
        needs[az] = max([float(entry["at"]["round"])] + [r + 2.0 for r, a in marks if abs(a - az) < 14.0])
        if needs[az] <= top:
            break
    az = min(needs, key=lambda a: (needs[a] > top, a))
    entry["at"].update(round=round(min(needs[az], top), 1), az=az)
