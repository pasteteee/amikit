"""House cats: the coats people know their own cat by, drawn for a toy.

As in wild.py the face is drafted on a flat sheet (facemap.Face), so one drawing fits every style; what is a narrow or a
round mark is a piece of its own (a plump muzzle, a sewn blaze, a satin stripe) and only the large areas are colour changes.

    points    Siamese, Birman, Ragdoll: a dark mask that holds both eyes and the nose, dark ears, paws and tail. `amount` = the
              size of the mask; `mask: false` = ears, paws and tail alone; `paws: false` leaves the paws for white gloves
    van       Turkish Van: white, with colour round the ears and on the tail alone
    calico    white with patches of two colours: one ear and the eye under it (`colour`), the other ear (`dark`), a few sewn on
              the back, a two-coloured tail
    bicolor   a tuxedo cat: a white muzzle, a blaze, chest, belly and paws (`amount` = how much white)
    tabby     what `stripes` is on a cat: three stripes on the forehead, two on each cheek, wedges round the back and the
              flanks, a ringed tail
"""
from __future__ import annotations

import numpy as np

from . import coats, custom, wild
from .custom import _part, colour_name, roles
from .facemap import Face
from .presets import expand
from .rounds import counts

MARKINGS = ("points", "van", "calico", "bicolor")
LIMBS = ("arm", "leg", "front_leg", "hind_leg", "paw", "foot", "hind_foot", "front_paw", "hind_paw")


def is_cat(spec) -> bool:
    return str(spec.get("subject", "")).lower() in ("cat", "kitten")


def tabby(spec, op):
    """Stripes as a cat wears them; `on` (with "face" in it) = only the marks of the face and rounds of colour on those pieces."""
    colour = colour_name(spec, op["colour"])
    on = op.get("on", [])
    others = [t for t in ([on] if isinstance(on, str) else on) if t != "face"]
    if others:
        custom.op_marking(spec, dict(op, on=others))
    elif "on" not in op:
        wild._stripes(spec, colour)
    forehead(spec, colour)


def forehead(spec, colour):
    """The M of a tabby as a toy shows it: three short stripes over the eyes, two at the end of each cheek."""
    wild._drop(spec, "tabby_")
    face = Face(spec)
    k = float(np.clip(face.d / face.u, 0.45, 0.8)) / 0.62
    face.sew("tabby_brow", colour, 0, -1.55, 0.2 * k, 0.95, shape="wedge")
    face.sew("tabby_side", colour, 0.44, -1.62, 0.18 * k, 0.72, turn=12, shape="wedge")
    side = min(2.25, face.side / face.u - 0.35)
    face.sew("tabby_cheek", colour, side, 0.12, 0.18 * k, 0.72, turn=98, shape="wedge")
    face.sew("tabby_jaw", colour, side - 0.14, 0.62, 0.17 * k, 0.6, turn=80, shape="wedge")


def _recolour(spec, role, colour):
    for pid in roles(spec).get(role, []):
        p = _part(spec, pid)
        p["colour"] = colour
        lining = [z for z in p.get("colours", []) if z.get("inner")] if role == "ear" else []
        p.pop("colours", None)
        if lining:
            p["colours"] = lining


def _points(spec, op):
    dark = colour_name(spec, op["colour"])
    if op.get("mask", True):
        for pid in roles(spec).get("muzzle", []):
            _part(spec, pid)["colour"] = dark
        face = Face(spec)
        a = 0.5 if op.get("amount") is None else float(op["amount"])
        k, m = 0.86 + 0.28 * a, max(1.6, face.mouth / face.u + 0.4)
        face.paint("mask", dark, [(k * x, y if y > 0 else k * y) for x, y in
                                  [(0, -0.98), (0.55, -0.92), (1.1, -0.82), (1.58, -0.42), (1.7, 0.18), (1.46, 0.5 * m),
                                   (1.0, 0.8 * m), (0.5, 0.97 * m), (0, m)]])
        face.done()
    _recolour(spec, "ear", dark)
    for pid in roles(spec).get("ear", []):               # (the ears of a Siamese are dark inside as well)
        _part(spec, pid).pop("colours", None)
    _recolour(spec, "tail", dark)
    if op.get("paws", True):
        try:
            custom.op_marking(spec, {"kind": "socks", "colour": op["colour"], "amount": op.get("paws_amount", 0.5)})
        except ValueError:
            pass
        limbs = {pid for r in LIMBS for pid in roles(spec).get(r, [])}
        for p in spec["parts"]:                          # a held heart or toy is not a paw (the pocket style)
            if p["id"] not in limbs and any(z.get("id") == "socks" for z in p.get("colours", [])):
                p["colours"] = [z for z in p["colours"] if z.get("id") != "socks"]
    coats.eye_contrast(spec)


def _ears(face):
    if not (ears := face.ears()):
        raise ValueError("this toy has no ears to colour the coat round")
    return ears


def _van(spec, op):
    colour = colour_name(spec, op["colour"])
    face = Face(spec)
    for x, y, half in _ears(face):
        face.patch("van", colour, [(x, y, 1.15 * half)])
    face.done()
    _recolour(spec, "ear", colour)
    _recolour(spec, "tail", colour)


def _calico(spec, op):
    warm, dark = colour_name(spec, op["colour"]), colour_name(spec, op.get("dark", "#2b2626"))
    face = Face(spec)
    for x, y, half in _ears(face):
        if x > 0:
            face.patch("calico", warm, [(x, y, 1.1 * half), (1.12 * face.u, -0.05 * face.u, 0.82 * face.u)])
        else:
            face.patch("calico", dark, [(x, y, 1.2 * half)])
    face.done()
    for pid in roles(spec).get("ear", []):
        p = _part(spec, pid)
        ear = dict(expand({"parts": [p]})["parts"][0])   # (the lining of a preset's ear goes over the two colours)
        p.clear()
        p.update(ear)
        whole = {"rounds": [1, len(counts(p["rounds"]))], "id": "calico"}
        p["colours"] = [dict(whole, colour=warm, side="L"), dict(whole, colour=dark, side="R")] + [
            z for z in p.get("colours", []) if z.get("id") != "calico"]
    for colour, count, seed in ((warm, 2, 3), (dark, 2, 8)):
        try:
            coats.spots(spec, {"colour": colour, "count": count, "on": "body", "seed": seed})
        except ValueError:
            pass                                         # (a face alone has no back)
    _recolour(spec, "tail", warm)
    try:
        custom.op_marking(spec, {"kind": "tail_tip", "colour": dark, "amount": 0.4})
    except ValueError:
        pass
    coats.eye_contrast(spec)


def _bicolor(spec, op):
    white = op.get("white") or op["colour"]
    a = 0.5 if op.get("amount") is None else float(np.clip(float(op["amount"]), 0.2, 0.9))
    if is_cat(spec) or roles(spec).get("muzzle"):
        wild._snout(spec, colour_name(spec, white))
    else:
        coats.muzzle_patch(spec, {"colour": white})
    coats.blaze(spec, {"colour": white, "amount": 0.15 + 0.5 * a, "length": 0.5 + 0.7 * a})
    for kind, amount in (("chest", 0.55 + 0.5 * a), ("belly", 0.5 + 0.5 * a), ("socks", 0.3 + 0.5 * a)):
        if kind != "chest" or roles(spec).get("head"):   # (on a toy in one piece the chest bib is the whole face)
            try:
                custom.op_marking(spec, {"kind": kind, "colour": white, "amount": amount})
            except ValueError:
                pass
    coats.eye_contrast(spec)


_DRAW = {"points": _points, "van": _van, "calico": _calico, "bicolor": _bicolor}


def marking(spec, kind, op):
    _DRAW[kind](spec, op)
