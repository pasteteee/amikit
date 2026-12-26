"""Creatures without fur: the pieces that make a frog, an axolotl, an octopus or a ghost of a toy that was a cat, a bear or a
rabbit. (A style draws only some of the animals; for any other one of its own stands in, see starter.PLAIN.)

Like birds.py, fish.py and reptiles.py every op writes ordinary pieces, sized from the toy's own face and body, so one op
fits a keychain, a chibi and a mochi ball, and the written pattern still makes exactly this model. What is put on the face is
drawn on the sheet of the face (facemap.Face), so it also fits a toy that lies or is nothing but a face.

  {"op": "smile", "width": f, "colour": C, "tooth": true}
        a plain curved smile of thread under the eyes, `tooth` = with one little fang. The nose, the whiskers and the snout or
        beak that were there go, and eyes on a frog's bumps come down to the head.
  {"op": "eye_bumps", "colour": C, "size": f}
        a frog's eyes: on two half balls on top of the head, and a wide smile. The ears go.
  {"op": "gills", "colour": C, "size": f}
        an axolotl's: three plump leaves fan out on each side of the head. The ears go.
  {"op": "tentacles", "colour": C, "under": C2, "size": f}
        an octopus: the head is the whole toy, on a ring of eight arms that curl up at the tips; `under` = the colour of
        their underside.
  {"op": "ghost", "colour": C, "size": f}
        a ghost: a bell with a scalloped hem, two little arms and the face of the toy.
  {"op": "spout", "colour": C, "size": f}
        a whale's: two jets of water that part on top of the head and curl down to its sides.
  {"op": "dragon_wings", "colour": C, "size": f}
        a pair of ribbed wings on the back (a dragon's, a bat's).
"""
from __future__ import annotations

import numpy as np

from .birds import _at_of, _colour, _counts, _drop, _entries, _even, _grid, _inst, _num, _part, _ru, body_id, face_host
from .fish import head_as_body
from .stylegen.species import GILLS, gill

FACE_IDS = ("nose", "mouth", "smile", "line", "whisk", "tooth", "tongue", "nostril", "emo_")
FUR_IDS = ("brow", "claw", "whisk", "tabby")


# ------------------------------------------------------------------------------------------------ helpers
def _known(name, op, known):
    extra = set(op) - set(known)
    if extra:
        raise ValueError(f"{name} takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")


def _no_ears(spec):
    """A bare head: no ears, and no frog's bumps (their eyes come down to it)."""
    from .reptiles import _strip
    _strip(spec, face_host(spec), ids=("bump",))


def _bare_face(spec):
    """Take off the nose, the mouth, the whiskers and a sewn snout or beak."""
    from .custom import roles
    for pid in roles(spec).get("muzzle", []) + ["beak"]:
        if _part(spec, pid):
            _drop(spec, pid)
    spec["face"] = [f for f in spec.get("face", []) if f.get("type") != "safety_nose" and not str(
        f.get("id", "")).startswith(FACE_IDS) and f.get("role") != "nose"]


def _facing(spec, pid, d):
    """(round, az) of the stitch of a piece that looks along d: the furthest one that way."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    s = P @ np.asarray(d, float)
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmax(s)), s.shape))


def _beside(spec, pid, d):
    """(round, az) of the stitch of a piece that is seen along d from the middle of its head, which is the ball at its upper end
    where the piece is taller than it is wide."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    middle = 0.5 * (lo + hi)
    middle[1] = max(middle[1], hi[1] - 0.5 * (hi[0] - lo[0]))
    way = P - middle
    s = way @ np.asarray(d, float) / np.maximum(np.linalg.norm(way, axis=-1), 1e-6)
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmax(s)), s.shape))


def _dark(spec):
    """The dark thread a style stitches its mouths in (in some of them "dark" is a shade of a white coat)."""
    from .coats import DARK_L, lightness
    return "dark" if "dark" in spec.get("colours", {}) and lightness(spec, "dark") < DARK_L else "black"


def _alike(spec, a, b):
    """Are two colours of the spec too close to tell apart in stitches of the same piece?"""
    from .custom import OWN_SHADE, PALETTE, _lab
    x, y = (_lab(spec["colours"].get(c) or OWN_SHADE.get(c) or PALETTE[c][0]) for c in (a, b))
    return float(np.linalg.norm(x - y)) < 22.0


def _smooth(spec):
    """No fur: no brows, no claws and no stripes on the forehead. (The marks over the eyes that were asked for stay: a
    rockhopper's yellow ones.)"""
    from .custom import BROW_DOT
    spec["face"] = [f for f in spec.get("face", []) if str(f.get("id", "")).startswith(BROW_DOT)
                    or not any(w in str(f.get("id", "")) for w in FUR_IDS)]


def _curve(spec, face, half, y, dip, colour):
    """A smile on the sheet of the face: `half` its width, its corners `y` under the eyes, its middle `dip` lower. Its two
    sides are the same to the stitch."""
    corner, side, (r, az) = face.places([(half, y), (0.55 * half, y + 0.7 * dip), (0.0, y + dip)])
    points = [[corner[0], -corner[1]], [side[0], -side[1]], [r, 0 if abs(az) < 90 else 180], list(side), list(corner)]
    spec["face"].append({"type": "stitch", "on": face.host, "points": points, "colour": colour, "id": "mouth",
                         "thickness_mm": round(max(0.9, 0.11 * face.d), 2)})


def op_smile(spec, op):
    from .facemap import Face
    from .reptiles import _strip
    _known("smile", op, ("width", "colour", "tooth"))
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    face, k = Face(spec), _num(op.get("width"))
    _bare_face(spec)
    colour = _colour(spec, op.get("colour"), _dark(spec))
    y, dip = min(0.55 * face.u, 0.6 * face.chin()), min(0.26 * face.u, 0.28 * face.chin())
    _curve(spec, face, 0.5 * k * face.u, y, dip, colour)
    if op.get("tooth"):
        wide = max(2.2, 0.3 * face.d)
        r, az = face.places([(0.24 * k * face.u, y + 0.77 * dip + 0.5 * wide)])[0]
        spec["face"].append({"type": "satin", "on": face.host, "at": {"round": r, "az": az}, "width_mm": round(wide, 1),
                             "height_mm": round(1.2 * wide, 1), "shape": "triangle", "colour": "white", "thickness_mm": 1.1,
                             "id": "tooth"})
    return spec


# ------------------------------------------------------------------------------------------------- a frog's eyes
def _on_top(face, x, up):
    """How far up the sheet of the face the piece has turned `up` (the height of its normal) at x mm beside the middle."""
    y = np.arange(0.0, 4.0 * face.u, 1.0)
    P = face._walk(np.full_like(y, x), -y)
    inst = next(i for i in face._toy.inst.values() if i.p.id == face.host)
    turned = np.nonzero(inst.signed_distance(P)[2][:, 1] >= up)[0]
    return -float(y[turned[0]] if len(turned) else y[-1])


def _clear_of(spec, host, pid, radius):
    """Move the small things sewn flat on a head (a wreath of flowers) out from under a pair of pieces of this radius (mm), down
    the front of it."""
    from .custom import _toy
    inst = _toy(spec).inst
    sewn = _entries(spec, pid)[0]["at"]
    seats = [inst[host].point(sewn["round"], side * sewn["az"])[0] for side in (1, -1)]
    for e in spec["assembly"]:
        flat = inst.get(e.get("name", e["part"]))
        if e.get("on") != host or not e.get("applique") or flat is None or e.get("mirror"):
            continue
        apart = radius + 0.55 * float(flat.p.max_radius())
        P = inst[host].point(e["at"]["round"], e["at"].get("az", 0.0))[0]
        if min(np.linalg.norm(P - Q) for Q in seats) >= apart:
            continue
        for down in np.arange(1.0, 40.0, 1.0):
            at = _nearest(spec, host, P + down * np.array([0.0, -0.6, 0.5]))
            if min(np.linalg.norm(inst[host].point(at["round"], at["az"])[0] - Q) for Q in seats) >= apart:
                e["at"] = at
                break


def op_eye_bumps(spec, op):
    from . import coats
    from .custom import roles
    from .facemap import Face
    from .reptiles import _strip
    _known("eye_bumps", op, ("colour", "size"))
    if _part(spec, "bump"):                                 # (a frog gets them anew)
        _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    face, k = Face(spec), _num(op.get("size"))
    host = face.host
    stitch = float(spec["yarn"]["stitch_mm"])
    M = max(_counts(_part(spec, host)))
    eyes = coats.eye_items(spec)
    if not eyes:
        raise ValueError("this toy has no eyes to put on the bumps")
    for pid in ("inner_ear", "ear", "bump"):
        for q in roles(spec).get(pid, [pid] if _part(spec, pid) else []):
            if _part(spec, q):
                _drop(spec, q)
    _bare_face(spec)
    _smooth(spec)
    b = max(12, 6 * int(round(max(0.32 * M, 3.3 * face.d / stitch) * k / 6.0)))
    if M < 30:                                              # (on a head of 24 stitches two of 12 grow into one)
        b, rounds = 9, ["mr 6", "9", "even 2"]
    elif b == 12:
        rounds = ["mr 6", "12", "even 2", "9"]
    else:
        rounds = ["mr 6", f"inc 6 to {b}", "even 2", str(b - 3), str(b - 6)]
    colour = _colour(spec, op.get("colour"), _part(spec, host).get("colour", "main"))
    spec["parts"].append({"id": "bump", "rounds": rounds, "colour": colour, "end": "open", "stuff": "firm"})
    apart = 1.02 * b * stitch / (2 * np.pi)
    r, az = face.places([(apart, _on_top(face, apart, 0.84))])[0]
    spec["assembly"].append({"part": "bump", "on": host, "at": {"round": r, "az": az}, "dir": [0.32, 1, 0.35], "mirror": True})
    _clear_of(spec, host, "bump", b * stitch / (2 * np.pi))
    look = 3.3 if b >= 18 else 2.6 if b >= 12 else 2.2      # (they look to the front, not up)
    eye = eyes[0]
    spec["face"] = [f for f in spec["face"] if not any(f is e for e in eyes)
                    and not str(f.get("id", "")).startswith(("eye", "lash", "lid")) and f.get("role") not in ("eye", "glint")]
    spec["face"].append({**_open_or_closed(eye, "bump", look, 0.0, 36.0), "id": "eye"})
    if eye.get("type") != "stitch":
        spec["face"][-1]["sink"] = 0.48
    # (without the eyes the mouth and the cheeks go up, so that the forehead is not empty)
    _curve(spec, face, 0.62 * face.u, 0.12 * face.u, 0.26 * face.u, _dark(spec))
    face.put_blush(1.3, 0.1)
    spec["subject"] = "frog"
    return spec


# ------------------------------------------------------------------------------------------------- an axolotl's gills
def op_gills(spec, op):
    _known("gills", op, ("colour", "size"))
    k = _num(op.get("size"))
    host = face_host(spec)
    _no_ears(spec)
    _smooth(spec)
    if _part(spec, "gill"):
        _drop(spec, "gill")
    colour = _colour(spec, op.get("colour"), "gill" if "gill" in spec.get("colours", {}) else "#e87c9f")
    steps = gill(max(_counts(_part(spec, host))), k)
    spec["parts"].append(_ru({"id": "gill", "rounds": steps, "colour": colour, "end": "open", "stuff": "light", "flatten": 0.35},
                             "жабра", "gill"))
    for i, (_, d) in enumerate(GILLS):
        spec["assembly"].append({"part": "gill", "on": host, "name": f"gill{i}", "at": _beside(spec, host, d), "dir": list(d),
                                 "mirror": True})
    return spec


# ------------------------------------------------------------------------------------------------- an octopus
ARMS = 8


def op_tentacles(spec, op):
    from .coats import _blend
    from .custom import roles
    from .facemap import Face
    _known("tentacles", op, ("colour", "under", "size"))
    k = _num(op.get("size"))
    _no_ears(spec)
    if _part(spec, "tentacle"):
        _drop(spec, "tentacle")
    legs = [len(_counts(_part(spec, pid))) for pid in roles(spec).get("hind_leg", []) if _part(spec, pid).get("rounds")]
    host = head_as_body(spec)
    _limbless(spec, host)
    _smooth(spec)
    p = _part(spec, host)
    M = max(_counts(p))
    stitch, row = float(spec["yarn"]["stitch_mm"]), float(spec["yarn"]["round_mm"])
    R = M * stitch / (2 * np.pi)
    wide = max(8, _even(0.23 * M * min(1.0, k), 8))
    long = max(5, int(round(1.15 * R * k / row)))
    if legs and max(legs) > 1.4 * long:                      # (a toy with long legs has long arms)
        long = min(max(legs), 2 * long)
    tip = max(2, int(round(1.15 * R / row)) // 3)
    colour = _colour(spec, op.get("colour"), p.get("colour", "main"))
    arm = {"id": "tentacle", "rounds": ["mr 6", f"even {tip - 1}", *(str(n) for n in range(8, wide, 2)), str(wide),
                                        f"even {max(1, long - tip - (wide - 6) // 2)}"],
           "colour": colour, "end": "open", "stuff": "light", "flatten": 0.45,
           "bend": {"deg": 80, "at": round(0.32 * long, 1), "over": max(2, int(round(0.35 * long))), "toward": [0, 1, 0]}}
    if op.get("under"):
        under = _colour(spec, op["under"], colour)
        if _alike(spec, under, colour):                      # (a pink one with a pink underside)
            under = _blend(spec, colour, "white", 0.65)
        arm["colours"] = [{"rounds": [2, len(_counts(arm))], "az": [115, 245], "colour": under}]
    spec["parts"].append(_ru(arm, "щупальце", "tentacle"))
    for i in range(ARMS // 2):
        a = np.radians(22.5 + 45.0 * i)
        d = [round(float(np.sin(a)), 3), -0.28, round(float(np.cos(a)), 3)]
        spec["assembly"].append({"part": "tentacle", "on": host, "name": f"t{i + 1}", "at": _facing(spec, host, [d[0], -0.8, d[2]]),
                                 "dir": d, "front": [0, 1, 0], "mirror": True, "sink": 2})
    # (its mouth is between the eyes, clear of the arms in front)
    _bare_face(spec)
    face = Face(spec)
    _curve(spec, face, 0.32 * face.u, 0.26 * face.u, 0.22 * face.u, _dark(spec))
    spec["subject"] = "octopus"
    return spec


def hood_arms(spec, host, colour, under):
    """An octopus' arms round the hood of a costume: they hang over the shoulders, their tips turned up."""
    M, row = max(_counts(_part(spec, host))), float(spec["yarn"]["round_mm"])
    R = M * float(spec["yarn"]["stitch_mm"]) / (2 * np.pi)
    wide, long = max(8, _even(0.17 * M, 8)), max(6, int(round(0.95 * R / row)))
    arm = {"id": "hood_arm", "rounds": ["mr 6", f"even {long // 3}", *(str(n) for n in range(8, wide, 2)), str(wide),
                                        f"even {max(1, long - long // 3 - (wide - 6) // 2 - 1)}"],
           "colour": colour, "end": "open", "stuff": "light", "flatten": 0.45,
           "bend": {"deg": 95, "at": round(0.4 * long, 1), "over": max(2, int(round(0.4 * long))), "toward": [0, 1, 0]}}
    arm["colours"] = [{"rounds": [2, len(_counts(arm))], "az": [115, 245], "colour": under}]
    spec["parts"].append(_ru(arm, "щупальце капюшона", "tentacle of the hood"))
    for i, turn in enumerate((58.0, 93.0, 128.0, 163.0)):                          # (clear of the face)
        a = np.radians(turn)
        d = [round(float(np.sin(a)), 3), -0.35, round(float(np.cos(a)), 3)]
        spec["assembly"].append({"part": "hood_arm", "on": host, "name": f"hood_arm{i + 1}", "at": _facing(spec, host, [d[0], -0.62, d[2]]),
                                 "dir": d, "front": [0, 1, 0], "mirror": True, "sink": 1})


def whale_tail(spec, host, colour):
    """A whale's tail with its two flukes at the back of a body."""
    from .fish import _lobes, _stalk
    D = 1.15 * max(_counts(_part(spec, host))) * float(spec["yarn"]["stitch_mm"]) / np.pi
    _stalk(spec, host, 1.0, D)
    _part(spec, "tail")["colour"] = colour
    _lobes(spec, "fluke", colour, None, 1.0, D)


def _limbless(spec, host):
    """Only the head is left, and what is worn on it: no paws, tail, horns, wings."""
    from .custom import roles
    rs = roles(spec)
    for role in ("front_leg", "hind_leg", "haunch", "tail", "wing", "fin"):
        for pid in rs.get(role, []):
            if pid != host and _part(spec, pid):
                _drop(spec, pid)


# ------------------------------------------------------------------------------------------------- a whale's spout
def _nearest(spec, pid, point):
    """(round, az) of the stitch of a piece that is nearest to a point in space."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    off = np.linalg.norm(P - np.asarray(point, float), axis=-1)
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmin(off)), off.shape))


def op_spout(spec, op):
    from .custom import lying
    from .reptiles import _over_the_top
    _known("spout", op, ("colour", "size"))
    k = _num(op.get("size"))
    host = face_host(spec)
    if _part(spec, "spout"):
        _drop(spec, "spout")
    M = max(_counts(_part(spec, host)))
    long = max(7, int(round(0.24 * M * k)))
    p = {"id": "spout", "rounds": ["mr 5", f"even {long - 1}"], "colour": _colour(spec, op.get("colour"), "#cfe9f5"),
         "end": "open", "stuff": "light", "bend": {"deg": 165, "at": round(0.38 * long, 1), "over": round(0.6 * long, 1),
                                                   "toward": [1, 0, 0]}}
    spec["parts"].append(_ru(p, "струйка фонтанчика", "jet of the spout"))
    top = _over_the_top(spec, host, 96.0 if lying(spec) else 90.0, 97.0)[0][1]
    spec["assembly"].append({"part": "spout", "on": host, "at": _nearest(spec, host, top + [0.9 * spec["yarn"]["stitch_mm"], 0, 0]),
                             "dir": [0.12, 1, 0], "mirror": True})
    return spec


# ------------------------------------------------------------------------------------------------- a ghost
def op_ghost(spec, op):
    from . import coats, held
    from .anatomy import _sits_in
    from .custom import roles
    from .facemap import Face
    _known("ghost", op, ("colour", "size"))
    _no_ears(spec)
    if "_hood" in spec or _sits_in(spec):                   # (in a costume or a cup its face is all there is to see of it)
        for pid in roles(spec).get("tail", []):
            _drop(spec, pid)
        return op_smile(spec, {})
    k = _num(op.get("size"))
    hugs = next((_part(spec, pid) for pid in held.in_the_paws(spec)), None)
    eyes = coats.eye_items(spec)
    if not eyes:
        raise ValueError("this toy has no eyes for a ghost")
    face, eye = Face(spec), dict(eyes[0])
    host = _part(spec, face.host)
    colour = _colour(spec, op.get("colour"), host.get("colour", "main"))
    blush = next((dict(f) for f in spec["face"] if f.get("type") == "blush"), None)
    M = max(24, 6 * int(round(max(_counts(host)) * k / 6.0)))
    low = M // 6 + 2 + 0.115 * M                            # (the round of the eyes, a little under the dome)
    body = {"id": "body", "rounds": ["mr 6", f"inc 6 to {M - 12}", f"inc 6 to {M} every 2", f"even {int(round(0.27 * M))}",
                                     str(M + 6), "even 1", str(M + 12), "shells 5 every 6"],
            "colour": colour, "end": "open", "stuff": "firm"}
    arm = {"id": "arm", "rounds": ["mr 6", str(max(7, int(round(0.19 * M)))), f"even {max(2, M // 16)}"], "colour": colour,
           "end": "open", "stuff": "light"}
    spec["parts"] = [_ru(body, "тельце-привидение", "ghost body"), _ru(arm, "ручка", "arm")]
    spec["assembly"] = [{"part": "body", "axis": [0, -1, 0]},
                        {"part": "arm", "on": "body", "at": {"round": round(low + 0.0625 * M, 1), "az": 80},
                         "dir": [0.9, 0.05, 0.35], "mirror": True, "seam": "flat"}]
    turn = np.degrees(face.u / (M * float(spec["yarn"]["stitch_mm"]) / (2 * np.pi)))
    spec["face"] = [_open_or_closed(eye, "body", low, turn, 0.55 * np.degrees(face.d / face.u * np.radians(turn)))]
    face = Face(spec)
    _curve(spec, face, 0.5 * face.u, 0.34 * face.u, 0.24 * face.u, _dark(spec))
    if blush:
        r, az = face.places([(1.55 * face.u, 0.45 * face.u)])[0]
        spec["face"].append({**blush, "on": "body", "at": {"round": r, "az": az}, "mirror": True})
    spec["subject"] = "ghost"
    if hugs:
        try:
            held.op_hold(spec, {"kind": hugs.get("kind", hugs["id"].removeprefix("held_")), "colour": hugs.get("colour")})
        except ValueError:                                  # (no room for it under this face)
            pass
    return spec


def _open_or_closed(eye, on, r, az, half):
    """A pair of eyes like `eye` at another place; a closed one is an arc `half` degrees to either side."""
    if eye.get("type") == "stitch":
        return {"type": "stitch", "on": on, "colour": eye.get("colour", "black"), "mirror": True, "id": "eye",
                "thickness_mm": eye.get("thickness_mm", 1.2),
                "points": [[r + 0.45, az - half], [r - 0.25, az - 0.4 * half], [r - 0.25, az + 0.4 * half], [r + 0.45, az + half]]}
    keep = {"type", "size_mm", "highlight", "iris", "pupil", "colour", "id"}
    return {**{q: v for q, v in eye.items() if q in keep}, "on": on, "at": {"round": round(r, 2), "az": round(az, 1)},
            "mirror": True}


# ------------------------------------------------------------------------------------------------- wings on the back
def op_dragon_wings(spec, op):
    from .birds import side_point
    from .custom import lying
    _known("dragon_wings", op, ("colour", "size"))
    body = body_id(spec)
    if _part(spec, "wing"):
        _drop(spec, "wing")
    colour = _colour(spec, op.get("colour"), "#8f7cc0")
    wing = {"id": "wing", "preset": "dragon_wing", "colour": colour, "rows": 9, "size": round(1.2 * _num(op.get("size")), 2)}
    if "_snack" in spec:                                    # (its ribs are in the coat's colour: not in that of a slice of bread)
        wing["rib_colour"] = colour
    spec["parts"].append(wing)
    n = len(_counts(_part(spec, body)))
    alone = body == face_host(spec)                         # (no head of its own in front of it)
    high = ((0.6 if alone else 0.7) * n if lying(spec) else
            side_point(spec, body, 0.66 if alone else 0.78, out=(0.5, 0, -1))["round"])
    spec["assembly"].append({"part": "wing", "on": body, "at": {"round": round(high, 1)}, "mirror": True})
    return spec


# ------------------------------------------------------------------------------------------------- plain animals
def _colour_all(colour):
    return {"op": "colour", "target": "all", "colour": colour}


def _belly(colour, kind="belly", **more):
    return {"op": "marking", "kind": kind, "colour": colour, **more}


def _bird(coat, belly, beak, bill, wings, tail, feet, *more):
    return [_colour_all(coat), belly, {"op": "beak", "kind": beak, "colour": bill},
            {"op": "bird", "wings": wings, "tail": tail, "feet": feet, "feet_colour": bill}, *more]


# what these animals look like where their style has no class for them and a cat, a bear or a rabbit stands in: the ops that
# turn the stand-in into one (starter.PLAIN has the farm animals and the pets)
PLAIN = {
    "frog": [_colour_all("#8db46f"), _belly("#f2e9d3"), {"op": "eye_bumps"}, {"op": "tail", "kind": "none"}],
    "axolotl": [_colour_all("#fbd3da"), _belly("#fff1f0"), {"op": "gills", "colour": "#e87c9f"}, {"op": "smile", "width": 1.55}],
    "octopus": [_colour_all("#8f9fe0"), {"op": "tentacles", "under": "#f3c3d8"}],
    "turtle": [_colour_all("#9ccb7c"), _belly("#f0ebc4"),
               {"op": "shell", "colour": "#8a6242", "scute": "#a97c54", "rim": "#d9b98a"}, {"op": "smile"},
               {"op": "tail", "kind": "none"}],
    "shark": [_colour_all("#8ba3b5"), {"op": "smile", "width": 1.2},
              {"op": "fish", "tail": "crescent", "dorsal": "shark", "fins": "paddle", "gills": True, "mouth": "smile",
               "belly": "#f7f4ee"}],
    "whale": [_colour_all("#7fb2dc"), {"op": "smile"},
              {"op": "fish", "tail": "fluke", "dorsal": "none", "fins": "paddle", "mouth": "smile", "belly": "#f7f4ee",
               "grooves": True}, {"op": "spout"}],
    "fish": [_colour_all("#f0923f"), {"op": "smile"},
             {"op": "fish", "tail": "heart", "dorsal": "sail", "fins": "small", "mouth": "smile", "belly": "#fbe6c4", "tip": "#fbe3c0"}],
    "clownfish": [_colour_all("#f0853a"), {"op": "smile"},
                  {"op": "fish", "tail": "heart", "dorsal": "sail", "fins": "small", "mouth": "smile", "bands": "#faf7f2",
                   "tip": "#3a3230"}],
    "dino": [_colour_all("#86c4a6"), {"op": "ears", "kind": "none"}, _belly("#f8e8b0"), {"op": "smile"},
             {"op": "tail", "kind": "thick", "add": True}, {"op": "spines", "kind": "spikes", "colour": "#f2b24a", "size": 1.3}],
    "dragon": [_colour_all("#6fb99a"), {"op": "ears", "kind": "none"}, _belly("#f3e3b0"),
               {"op": "snout", "kind": "dragon"}, {"op": "horns", "kind": "dragon"}, {"op": "tail", "kind": "thick", "add": True},
               {"op": "spines", "kind": "spikes", "colour": "#ef8f6b", "size": 1.15},
               {"op": "dragon_wings", "colour": "#ef8f6b"}],
    "trex": [_colour_all("#6cb7ad"), {"op": "ears", "kind": "none"}, _belly("#f6ecd0"),
             {"op": "snout", "kind": "lizard", "teeth": True}, {"op": "tail", "kind": "thick", "add": True},
             {"op": "spines", "kind": "spikes", "colour": "#f2a65a", "size": 1.3}],
    "crocodile": [_colour_all("#7fb069"), {"op": "ears", "kind": "none"}, _belly("#e9e6b0"),
                  {"op": "snout", "kind": "croc", "teeth": True}, {"op": "tail", "kind": "thick", "add": True},
                  {"op": "spines", "kind": "ridge", "colour": "#5c8a4c"}],
    "triceratops": [_colour_all("#8fb4d9"), {"op": "ears", "kind": "none"}, {"op": "spines", "kind": "none"}, _belly("#f3ead2"),
                    {"op": "smile"}, {"op": "tail", "kind": "thick", "add": True},
                    {"op": "frill", "colour": "#f6c7a4", "edge": "#ea8f70"}, {"op": "horns", "kind": "three"}],
    "stegosaurus": [_colour_all("#9cc27d"), {"op": "ears", "kind": "none"}, _belly("#f3ead2"), {"op": "smile"},
                    {"op": "tail", "kind": "thick", "add": True}, {"op": "spines", "kind": "plates", "colour": "#ee9a5f"}],
    "hippo": [_colour_all("#a8a0bd"), {"op": "ears", "kind": "round", "size": 0.65, "inner": "#e9b8bf"}, _belly("#c9c2d6"),
              {"op": "snout", "kind": "hippo", "teeth": True}, {"op": "tail", "kind": "stub"}],
    "rhino": [_colour_all("#9aa5b1"), {"op": "ears", "kind": "pointed", "size": 0.65, "inner": "#e2c3c3"}, _belly("#c3cad1"),
              {"op": "snout", "kind": "rhino"}, {"op": "horns", "kind": "nose"}, {"op": "tail", "kind": "stub"}],
    "duck": _bird("#fbcf5c", _belly("#f7e4c3"), "duck", "#f28c38", "stub", "duck", "webbed"),
    "chick": _bird("#f9dc6a", _belly("#fff4c2"), "cone", "#ee8a35", "stub", "duck", "toes"),
    "penguin": _bird("#3f536d", _belly("#faf8f4", amount=1.0), "pointed", "#f2993c", "flipper", "penguin", "webbed",
                     _belly("#faf8f4", "chest", amount=1.0), {"op": "marking", "kind": "penguin", "colour": "#faf8f4"},
                     {"op": "crest", "kind": "none"}),
    "bird": _bird("#7fb4d9", _belly("#f6efe2"), "cone", "#f0a13a", "folded", "feathers", "toes"),
    "owl": _bird("#a9764d", _belly("#efe0c6"), "owl", "#f0a13a", "folded", "feathers", "toes", {"op": "tufts"},
                 {"op": "eye_discs", "colour": "#f3e8d3"}),
    "parrot": _bird("#58b368", _belly("#f3d25b"), "hook", "#6b625c", "folded", "feathers", "toes"),
    "ghost": [_colour_all("#f8f5ef"), {"op": "ghost"}],
    "bat": [_colour_all("#6a5f7d"), {"op": "ears", "kind": "pointed", "size": 1.35, "inner": "#cdbbe6"}, _belly("#b9acd0"),
            {"op": "smile", "tooth": True}, {"op": "tail", "kind": "none"}, {"op": "dragon_wings", "colour": "#4f4660"}],
    "monster": [_colour_all("#b7a3dc"), {"op": "ears", "kind": "none"}, _belly("#efe6fa"), {"op": "smile", "tooth": True},
                {"op": "horns", "kind": "dragon", "colour": "#f7e3a0", "size": 0.9},
                {"op": "marking", "kind": "spots", "colour": "#8f78c4", "count": 9, "size": "small"}],
    "unicorn": [_colour_all("#fbf7f2"), {"op": "animal", "kind": "unicorn"}],
    "strawberrycow": [{"op": "animal", "kind": "cow", "horn": "cream"}, _colour_all("#fdeeee"),
                      {"op": "colour", "target": "muzzle", "colour": "#f6a9b8"},
                      {"op": "marking", "kind": "half_face", "colour": "#ef8fa3", "side": "L"},
                      {"op": "marking", "kind": "spots", "colour": "#ef8fa3", "count": 4},
                      {"op": "colour", "target": "ears", "colour": "#ef8fa3"}, {"op": "tail", "kind": "tuft", "tuft": "#ef8fa3"},
                      {"op": "hooves", "colour": "#b9566b"}],
    "chinchilla": [_colour_all("#a9adb8"), {"op": "ears", "kind": "round", "size": 1.35, "inner": "#f1b7bd"}, _belly("#f7f4f0"),
                   {"op": "colour", "target": "muzzle", "colour": "#f7f4f0"}, {"op": "nose", "colour": "#e58a99"},
                   {"op": "tail", "kind": "bushy", "tip": "#7d828e", "add": True}],
}
BARE = tuple(k for k in PLAIN if k != "chinchilla")     # their colour is that of the yarn, not of a coat (colourways.SKINS)
SMOOTH = ("frog", "axolotl", "octopus", "turtle", "shark", "whale", "fish", "clownfish", "duck", "chick", "penguin", "bird",
          "owl", "parrot", "ghost")     # they have neither fur nor brows


OPS = {"smile": op_smile, "eye_bumps": op_eye_bumps, "gills": op_gills, "tentacles": op_tentacles, "ghost": op_ghost,
       "spout": op_spout, "dragon_wings": op_dragon_wings}
