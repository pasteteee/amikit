"""An animal in a costume (style 11): an op changes the animal inside, not the suit it wears.

The suit is worked as the toy's own head, body and limbs. Of the animal there is the face in the opening of the hood, the
snout, the paws that peek out of the sleeves and, with a hood that has none of its own, the ears. So "a beagle" dyes the face
and the paws, sews on its blaze and its white muzzle, and leaves the shark grey. An op works on the toy with the suit's pieces
renamed out of its sight; then what it drew on the head is cut to the opening, and what it put outside of it is taken off.
"""
from __future__ import annotations

import copy

from . import custom

SUIT = "costume"                       # the name of the suit's colour in the spec
PAWS = ("paws", "legs", "front_legs", "hind_legs", "arms")
SOCKS = ("socks", "mittens", "paws")
HOOFED = ("cow", "horse", "unicorn", "goat", "sheep")


def _opening(spec):
    """The colour zone on the head that is the face in the hood's opening, None on a toy without a snug hood."""
    head = next((p for p in spec.get("parts", []) if custom.role_of(p["id"]) == "head"), None)
    if head is None or head.get("colour") != SUIT:
        return None
    return next((z for z in head.get("colours", []) if "ellipse" in z), None)


def worn(spec) -> bool:
    body = next((p for p in spec.get("parts", []) if custom.role_of(p["id"]) == "body"), None)
    return body is not None and body.get("colour") == SUIT and SUIT in spec.get("colours", {})


def _inside(opening, r, az):
    (rc, ac), (rr, ar) = opening["ellipse"]["center"], opening["ellipse"]["radii"]
    turn = (az - ac + 180.0) % 360.0 - 180.0
    return ((r - rc) / rr) ** 2 + (turn / ar) ** 2 <= 1.0


def _paws(spec):
    """The rounds of the sleeves worked in the animal's own colour."""
    return [z for p in spec["parts"] if custom.role_of(p["id"]) in ("front_leg", "hind_leg") and p.get("colour") == SUIT
            for z in p.get("colours", []) if "rounds" in z]


def _dye(zones, colour):
    if not zones:
        raise ValueError("no paws peek out of this costume")
    for z in zones:
        z["colour"] = colour


def apply(spec, op):
    """Apply one op to the animal in the costume, in place."""
    kind, target = op["op"], op.get("target")
    if kind in ("coat", "wool") or kind == "shape" and target != "ears":
        raise ValueError("that is under the costume")
    if kind == "hooves" or kind == "colour" and target in PAWS or kind == "marking" and op.get("kind") in SOCKS:
        return _dye(_paws(spec), custom.colour_name(spec, op.get("colour", "charcoal")))
    opening = _opening(spec)
    head = next(p for p in spec["parts"] if custom.role_of(p["id"]) == "head")
    coat = opening["colour"] if opening else head.get("colour", "main")
    own = {"head", "muzzle", "ear", "inner_ear"}
    hidden = {p["id"]: f"suit{i}" for i, p in enumerate(spec["parts"]) if custom.role_of(p["id"]) not in own | {None}}
    _rename(spec, hidden)
    before = {p["id"] for p in spec["parts"]}, copy.deepcopy(spec["face"])
    if opening:
        marks = [z for z in head["colours"] if z is not opening]
        head["colour"], head["colours"] = coat, marks
        spec["_hood"] = opening["ellipse"]                 # (a snout for a face in a hood is small, its eyes stay where they are)
    try:
        custom.apply_op(spec, op)
        if opening:
            _cut(spec, head["id"], opening, *before)
    finally:
        spec.pop("_hood", None)
        head = custom._part(spec, head["id"])
        if opening:
            coat = head["colour"]
            head["colours"] = [dict(opening, colour=coat)] + [dict(z, within=opening["ellipse"]) for z in head.get("colours", [])]
            head["colour"] = SUIT
        else:
            coat = head.get("colour", coat)
        _rename(spec, {new: old for old, new in hidden.items()})
    if kind == "colour" and target in ("all", "coat"):
        for z in _paws(spec):
            z["colour"] = coat
    if kind == "animal" and op.get("kind") in HOOFED:
        from .farm import HOOVES
        for z in _paws(spec):
            z["colour"] = custom.colour_name(spec, op.get("hoof", HOOVES.get(op["kind"], "charcoal")))


def _rename(spec, names):
    for p in spec["parts"]:
        p["id"] = names.get(p["id"], p["id"])
    for item in spec.get("assembly", []) + spec.get("face", []):
        for key in ("part", "on", "name"):
            if item.get(key) in names:
                item[key] = names[item[key]]


def _cut(spec, head, opening, parts, face):
    """Take off what the op put on the hood: horns, a mane, spots outside the opening; end a blaze under the hood's rim."""
    from .coats import blaze
    from .facemap import Face
    gone = {e["part"] for e in spec["assembly"] if e.get("on") == head and e["part"] not in parts and e["part"] != "blaze"
            and custom.role_of(e["part"]) != "muzzle" and isinstance((e.get("at") or {}).get("round"), (int, float))
            and not _inside(opening, float(e["at"]["round"]), float(e["at"].get("az", 0.0)))}
    custom._remove_parts(spec, gone)
    kept = []
    for f in spec["face"]:
        if f.get("on") == head and f.get("type") not in ("strap", "safety_eye", "eye", "blush") and f not in face:
            if isinstance(f.get("at"), dict) and isinstance(f["at"].get("round"), (int, float)):
                if not _inside(opening, float(f["at"]["round"]), float(f["at"].get("az", 0.0))):
                    continue
            elif f.get("points"):
                f["points"] = [q for q in f["points"] if _inside(opening, float(q[0]), float(q[1]))]
                if len(f["points"]) < 2:
                    continue
        kept.append(f)
    spec["face"] = kept
    sewn = next((p for p in spec["parts"] if p["id"] == "blaze"), None)
    if sewn:
        sheet = Face(spec)
        rh = float(spec.get("yarn", {}).get("round_mm", 3.6))
        room = (custom._eye_rounds(spec)[0] - opening["ellipse"]["center"][0] + opening["ellipse"]["radii"][0] - 0.6) * rh
        length = room / (1.75 * sheet.u)
        if length < 1.0:
            blaze(spec, {"colour": sewn["colour"], "length": max(0.3, length), "muzzle": False})
