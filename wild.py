"""Wild animals: the marks, ears and fur that make a toy read as THIS animal - a tiger, a fawn, a raccoon - and not as
the cat, the dog or the bear whose body it was given.

A face is drawn the way a designer drafts it: on a flat sheet laid over the face (facemap.Face), in two lengths only,
half the distance between the eyes and the size of an eye, so the same drawing fits a chibi head, a one-piece mochi and
a jumbo cushion. The areas become colour changes in the rounds, the fine lines are embroidered; nothing new appears in
the spec, and the written pattern tells where each colour starts.

Marking kinds (`{"op": "marking", "kind": K, "colour": C, ...}`), all on top of the coat's own colour:

    tiger      black stripes: three wedges on the forehead, two on each cheek pointing at the eye, wedges round the
               back and the flanks, a ringed tail. `light` (white): the muzzle, a patch over each eye, the chest
    giraffe    big five-cornered patches with even gaps between them, off the face and the belly
    fawn       rows of small dots down the back and the nape
    monkey     a heart-shaped pale face and belly
    raccoon    a dark mask slanting from the nose down over the cheeks, pale brows and muzzle (`light`)
    red_panda  pale brows, cheeks and muzzle (`colour`), a dark tear stripe from each eye to the jaw (`dark`)
    otter      a pale lower face running down into the chest
    wolf       pale cheeks, muzzle, brows and chest under a darker crown
    puff       the plump muzzle of a big cat or a squirrel
    koala      a flat face with the tall spoon of a nose and a small smile
    sloth      a pale face, a dark stripe running down and out from each eye (`dark`), a wide nose and a wide smile
    panda      a dark crocheted patch round each eye, the eye with a warm brown rim
    penguin    a heart of a face: an arch over each eye, the crown coming down to a point between them (a barn owl's and a
               robin's as well)
    ear_patches  an emperor penguin's golden patches, from behind the eyes down to the throat
    tear_lines a cheetah's dark lines from the eyes to the corners of the mouth
    rings      a ringed tail with a tip of the same colour (raccoon, red panda, cheetah)

Other ops: `{"op": "ears", "kind": "fan"}` (an elephant's), `cup` (a monkey's: round, at the sides of the head), `koala`
(big round ones, the middle in the `inner` colour), `small` (a hedgehog's); `{"op": "ear_tufts", "colour": C}` (lynx,
squirrel); `{"op": "ruff", "colour": C}` (a lynx's cheeks).
"""
from __future__ import annotations

import numpy as np

from . import anatomy, coats, custom, facemap
from .custom import _entries, _part, colour_name, roles
from .rounds import counts

MARKINGS = ("tiger", "giraffe", "fawn", "monkey", "raccoon", "red_panda", "otter", "wolf", "puff", "koala", "panda",
            "sloth", "penguin", "ear_patches", "tear_lines", "rings")
EAR_KINDS = ("fan", "cup", "koala", "small")
KOALA_EYE_AZ = 25.0


def _drop(spec, *prefixes):
    """Take away the face items whose id starts with one of these (a mark drawn again replaces itself)."""
    spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith(prefixes)]


def _snout(spec, colour):
    """The toy's sewn muzzle in the colour; a toy without one gets a small plump one, with its nose on it. (A pale patch
    of a few stitches under the nose would end in a row of points: too few of them to draw a round cheek.) Draw the face
    after it: the eyes make room."""
    for pid in roles(spec).get("muzzle") or [custom.add_muzzle(spec, colour=colour)]:
        _part(spec, pid)["colour"] = colour


def muzzle(spec, colour):
    """The muzzle in a colour, also on a toy that has its nose and mouth on the face itself: a small plump one of its own."""
    _snout(spec, colour_name(spec, colour))
    coats.eye_contrast(spec)


def _belly(spec, colour, kind="belly", amount=0.5):
    """The pale front of the body, where the toy has one to colour."""
    try:
        custom.op_marking(spec, {"kind": kind, "colour": colour, "amount": amount})
    except ValueError:
        pass


# ---------------------------------------------------------------------------------------------- stripes and patches
def _free_side(spec, pc):
    """How far from the middle of the front (degrees) the marks of the coat start on a piece: beside the face where
    the face is, beside the belly elsewhere."""
    return pc.face[1] + 34.0 if pc.face is not None else 62.0


def _downward(spec, pc):
    """+1 when the rounds of a piece count toward the toy's feet, -1 when they count up."""
    if pc.face is not None:
        return pc.face[2]
    return 1 if custom.surface_place(spec, pc.id, "bottom")["round"] > 0.5 * pc.N else -1


def _back(spec, pc):
    """Where the back is on a piece: (its az, the first and the last round of it). Behind a toy that sits or stands; on top
    of a body that lies on its belly, and behind the head where the two are one piece."""
    if pc.id not in roles(spec).get("body", []) or not custom.lying(spec) or custom.flat_face(spec):
        return 180.0, 1.0, float(pc.N)
    if pc.face is None:
        return 0.0, 1.0, float(pc.N)
    er, head = pc.face[0], custom.BEHIND_EYES / pc.rh
    return (0.0, 1.0, er - head) if er > 0.5 * pc.N else (0.0, er + head, float(pc.N))


def _stripe(r, wide, point, slant):
    """Half the outline of a stripe along the rounds, two rounds thick at the angle `wide` and running out to a point
    at `point`, `slant` rounds lower there: (its upper edge, its lower edge)."""
    az = np.linspace(wide, point, 6)
    mid = r + slant * np.linspace(0.0, 1.0, 6) ** 1.5
    h = np.array([0.95, 0.95, 0.9, 0.62, 0.52, 0.1])
    return ([[round(q, 2), round(a, 1)] for q, a in zip(mid - h, az)],
            [[round(q, 2), round(a, 1)] for q, a in zip(mid + h, az)])


def _stripes(spec, colour):
    """A tiger's stripes round the back and the flanks: from the spine out to both sides, and between those from the
    flanks up toward the spine, all leaning the same way."""
    rs = roles(spec)
    rng = np.random.default_rng(3)
    for pid in [] if custom.flat_face(spec) else rs.get("head", []) + rs.get("body", []):
        pc = coats._Piece(spec, pid)
        if any("runs" in z for z in pc.p.get("colours", [])):
            continue
        top, first, last = _back(spec, pc)
        front = _free_side(spec, pc) if top else 62.0
        lean = 1.3 * _downward(spec, pc)
        zones, r, spine = [], first + 2.4, True
        while r < last - 1.5:
            if pc.c[int(r)] * pc.sw > 60.0:                      # (no stripe on the few stitches of the poles)
                stray = rng.uniform(-7.0, 7.0)
                if spine:
                    up, low = _stripe(r, 180.0, front + 22.0 + stray, lean)
                    zones.append(up + low[::-1] + [[q, 360.0 - a] for q, a in low[1:]]
                                 + [[q, 360.0 - a] for q, a in up[:0:-1]])
                else:
                    up, low = _stripe(r, front + stray, 146.0, -lean)
                    zones += [up + low[::-1], [[q, -a] for q, a in up + low[::-1]]]
            r, spine = r + 3.0, not spine
        zones = [[[q, round(a + top - 180.0, 1)] for q, a in z] for z in zones]
        coats._zones_add(spec, pid, "stripes", [{"id": "stripes", "colour": colour, "shape": z} for z in zones])
    for pid in rs.get("tail", []):
        _rings(spec, pid, colour)
    for pid in rs.get("front_leg", []) + rs.get("hind_leg", []):
        p = _part(spec, pid)
        n = len(counts(p["rounds"])) if "rounds" in p else 0
        if n >= 13:                                              # (a chibi's stubby paws stay plain)
            _rings(spec, pid, colour, first=0.42, tip=0, gap=3, wide=1)


def _rings(spec, pid, colour, first=0.0, tip=3, gap=2, wide=2):
    """Rings of colour along a tail or a leg, from the share `first` of its rounds up, and `tip` rounds of its end."""
    p = _part(spec, pid)
    if "rounds" not in p or any("runs" in z for z in p.get("colours", [])):
        return
    N = len(counts(p["rounds"]))
    zones = [{"rounds": [1, tip], "colour": colour, "id": "rings"}] if tip else []
    r = max(tip + gap + 1, int(round(first * N)) + 1)
    while r + wide - 1 < N:
        zones.append({"rounds": [r, r + wide - 1], "colour": colour, "id": "rings"})
        r += wide + gap
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") not in ("rings", "tail_tip")] + zones


def _brow_spots(face, colour, x=0.98, y=-0.92, wide=0.62, tall=0.42, turn=14):
    """A pale spot over each eye, sloping down to the outside (a kind look; the other way round frowns)."""
    if face.part.get("colour") != colour:
        face.sew("brow_spot", colour, x, y, wide, tall, turn=turn)


def _tiger(spec, op):
    black, light = colour_name(spec, op["colour"]), colour_name(spec, op.get("light", "white"))
    _drop(spec, "tiger_", "brow")
    _snout(spec, light)
    _stripes(spec, black)
    _belly(spec, light, "chest", 0.6)
    face = facemap.Face(spec)
    _brow_spots(face, light)
    face.sew("tiger_brow", black, 0, -1.72, 0.26, 1.3, shape="wedge")
    face.sew("tiger_side", black, 0.5, -1.86, 0.22, 0.95, turn=13, shape="wedge")
    side = min(2.3, face.side / face.u - 0.35)                    # (inside the rim of a small face)
    face.sew("tiger_cheek", black, side, 0.1, 0.24, 0.95, turn=98, shape="wedge")
    face.sew("tiger_jaw", black, side - 0.16, 0.78, 0.22, 0.8, turn=78, shape="wedge")


def _giraffe(spec, op):
    """Patches in a brickwork of rows, each a rounded polygon a little different from the next."""
    colour = colour_name(spec, op["colour"])
    rng = np.random.default_rng(int(op.get("seed", 5)))
    rs = roles(spec)
    for pid in rs.get("body", []) + rs.get("head", []) + (["neck"] if "neck" in {p["id"] for p in spec["parts"]} else []):
        pc = coats._Piece(spec, pid)
        if any("runs" in z for z in pc.p.get("colours", [])):
            continue
        wide = float(np.clip(0.115 * max(pc.c) * pc.sw, 14.0, 34.0))      # a patch and a gap, mm round the piece
        tall = max(4.0, round(0.86 * wide / pc.rh))                       # ... and rounds
        belly = 180.0 - _back(spec, pc)[0]
        zones, row, r = [], 0, 1.0 + 0.5 * tall
        while r < pc.N - 0.2 * tall:
            round_mm = pc.c[int(np.clip(r - 1, 0, pc.N - 1))] * pc.sw
            n = max(3, int(round(round_mm / wide)))
            for j in range(n):
                a = (j + 0.5 * (row % 2)) * 360.0 / n + rng.uniform(-0.05, 0.05) * 360.0 / n
                a = (a + 180.0) % 360.0 - 180.0
                if pc.in_face(r, a, 1.6) or (pc.face is None and abs((a - belly + 180.0) % 360.0 - 180.0) < 48.0):
                    continue
                turn = rng.uniform(0, 2 * np.pi)
                t = turn + np.arange(5) * 2 * np.pi / 5
                k = rng.uniform(0.88, 1.08, 5)
                x, y = 0.40 * wide * k * np.cos(t), 0.40 * tall * k * np.sin(t)
                P = facemap.rounded(np.stack([r + y, a + x * 360.0 / round_mm], 1), 3)
                zones.append({"id": "patches", "colour": colour,
                              "shape": [[round(pc.clamp_r(q), 2), round(b, 1)] for q, b in P]})
            r, row = r + tall, row + 1
        coats._zones_add(spec, pid, "patches", zones)


def _fawn(spec, op):
    """Rows of small embroidered dots on both sides of the spine, and a few on the forehead."""
    colour = colour_name(spec, op["colour"])
    _drop(spec, "fawn_")
    d = custom._eye_d(spec)
    n = 0
    rs = roles(spec)
    for pid in [] if custom.flat_face(spec) else rs.get("body", []) + rs.get("head", []):
        pc = coats._Piece(spec, pid)
        size = min(0.46 * d, 0.05 * max(pc.c) * pc.sw)
        step = 2.5 * size
        top, first, last = _back(spec, pc)
        front = _free_side(spec, pc) if top else 62.0
        rows = np.arange(first + 1.5, last - 1.0, step / pc.rh)
        for i, r in enumerate(rows):
            round_mm = pc.c[int(np.clip(r - 1, 0, pc.N - 1))] * pc.sw
            if round_mm < 9.0 * size:
                continue
            for j in (0, 1, 2):
                off = (0.62 + j + 0.5 * (i % 2)) * step * 360.0 / round_mm
                if off > 166.0 - front:
                    break
                a = abs(top - off)
                n += 1
                k = 1.0 - 0.16 * j
                spec.setdefault("face", []).append(
                    {"type": "satin", "on": pid, "at": {"round": round(float(r), 1), "az": round(float(a), 1)},
                     "width_mm": round(size * k, 1), "height_mm": round(size * k, 1), "shape": "oval", "colour": colour,
                     "mirror": True, "id": f"fawn_{n}"})
    face = facemap.Face(spec)
    s = 0.36 * face.d / face.u
    for x, y, k in ((0.0, -1.42, 1.0), (0.52, -1.66, 1.0), (0.26, -2.02, 0.85), (0.98, -2.08, 0.75)):
        face.sew("fawn_brow", colour, x, y, k * s, k * s)


# ---------------------------------------------------------------------------------------------- whole faces
def _monkey(spec, op):
    light = colour_name(spec, op["colour"])
    _drop(spec, "brow")
    face = facemap.Face(spec)
    m = max(2.05, face.mouth / face.u + 1.05)
    face.paint("face", light, [(0, -0.42), (0.42, -0.92), (1.0, -1.08), (1.62, -0.72), (1.78, 0.02), (1.58, 0.62),
                               (1.72, 1.15), (1.45, 0.82 * m), (0.8, 0.98 * m), (0, m)])
    face.done()
    for pid in roles(spec).get("muzzle", []):
        _part(spec, pid)["colour"] = light
    _belly(spec, light)


def _plain_eyes(spec):
    """Take the white rings off that dark eyes got on a dark coat, before the face under them is worked in another colour."""
    for f in coats.eye_items(spec):
        if f.get("white_mm") and f["white_mm"] == coats._auto_rim(f, custom._eye_d(spec)):
            r, az = coats._at(f)
            if coats.lightness(spec, coats._zone_colour_at(spec, coats._host_id(spec, f["on"]), r, az)) < coats.DARK_L:
                f.pop("white_mm")


def _penguin(spec, op):
    _plain_eyes(spec)
    face = facemap.Face(spec)
    low = min(max(1.75, face.mouth / face.u + 0.75), max(1.4, 0.95 * face.chin() / face.u))
    face.paint("face", colour_name(spec, op["colour"]), [(0, -0.28), (0.4, -0.92), (1.0, -1.2), (1.6, -0.94), (1.95, -0.2), (1.92, 0.55),
                                                         (1.6, 0.72 * low), (0.85, low), (0, 1.04 * low)])
    face.done()
    coats.eye_contrast(spec)


def _ear_patches(spec, op):
    face = facemap.Face(spec)
    low = min(2.0, max(1.3, 1.05 * face.chin() / face.u))
    face.paint("ear_patch", colour_name(spec, op["colour"]), [(1.72, -0.35), (2.2, -0.45), (2.5, 0.1), (2.3, 0.85), (1.75, 0.95 * low),
                                                              (1.0, 1.1 * low), (1.25, 0.8 * low), (1.62, 0.45)])
    face.done()
    coats.eye_contrast(spec)


def _raccoon(spec, op):
    dark, light = colour_name(spec, op["colour"]), colour_name(spec, op.get("light", "white"))
    _drop(spec, "brow")
    _snout(spec, light)
    face = facemap.Face(spec)
    m = max(1.9, face.mouth / face.u + 0.4)
    face.paint("brows", light, [(0, 0.1), (0.16, -0.5), (0.6, -1.12), (1.35, -1.3), (2.1, -0.95), (2.55, -0.15),
                                (2.72, 0.8), (2.4, 1.5), (1.5, m), (0.7, 1.1 * m), (0, 1.12 * m)])
    face.paint("mask", dark, [(0.2, -0.1), (0.62, -0.66), (1.3, -0.74), (1.9, -0.2), (2.3, 0.72), (2.0, 1.12), (1.4, 0.92),
                              (0.82, 0.62), (0.34, 0.36)])
    face.done()
    coats.eye_contrast(spec)


def _red_panda(spec, op):
    light, dark = colour_name(spec, op["colour"]), colour_name(spec, op.get("dark", "#7a2f16"))
    _drop(spec, "brow")
    _snout(spec, light)
    face = facemap.Face(spec)
    m = max(1.9, face.mouth / face.u + 0.4)
    face.paint("cheeks", light, [(0, 0.12), (0.5, 0.1), (0.95, 0.42), (1.7, 0.3), (2.35, 0.0), (2.75, 0.45), (2.6, 1.2),
                                 (1.7, 0.95 * m), (0.7, 1.12 * m), (0, 1.14 * m)])
    face.paint("tears", dark, [(0.85, 0.2), (1.4, 0.2), (1.8, 0.9), (1.98, 1.75), (1.55, 1.85), (1.2, 1.1)])
    face.done()
    _brow_spots(face, light, y=-0.95, wide=0.78, tall=0.52)


def _otter(spec, op):
    light = colour_name(spec, op["colour"])
    _drop(spec, "brow")
    _snout(spec, light)
    face = facemap.Face(spec)
    low = max(face.mouth / face.u + 0.8, 2.2)
    face.paint("lower_face", light, [(0, 0.3), (0.55, 0.32), (1.0, 0.66), (1.6, 0.56), (2.2, 0.02), (2.7, 0.2), (2.75, 1.2),
                                     (2.1, 0.86 * low), (1.0, low), (0, low)])
    face.done()
    _belly(spec, light, "chest", 0.7)


def _wolf(spec, op):
    light = colour_name(spec, op["colour"])
    _drop(spec, "brow")
    _snout(spec, light)
    face = facemap.Face(spec)
    m = max(1.9, face.mouth / face.u + 0.4)
    face.paint("cheeks", light, [(0, 0.05), (0.5, 0.02), (0.9, 0.5), (1.6, 0.55), (2.1, 0.1), (2.55, 0.15), (2.6, 1.1),
                                 (1.7, 0.95 * m), (0.7, 1.12 * m), (0, 1.14 * m)])
    face.done()
    _brow_spots(face, light, x=0.86, y=-0.86, wide=0.52, tall=0.36, turn=18)
    _belly(spec, light, "chest", 0.6)


def _puff(spec, op):
    _snout(spec, colour_name(spec, op["colour"]))


def _without(spec, pids):
    """Take pieces off the toy, with all that is sewn on them."""
    spec["parts"] = [p for p in spec["parts"] if p["id"] not in pids]
    spec["assembly"] = [e for e in spec.get("assembly", []) if e["part"] not in pids]
    spec["face"] = [f for f in spec.get("face", []) if f.get("on") not in pids]


def _bare_face(spec):
    """Off with the muzzle, the nose and the mouth: this animal's are drawn flat on its face. Eyes that made room for a
    muzzle come back together."""
    flat = roles(spec).get("muzzle", [])
    if flat:
        _without(spec, flat)
        face = facemap.Face(spec) if custom.lying(spec) else None        # (its rounds run round the face: no angle is "beside")
        for f in coats.eye_items(spec):
            if "at" not in f:
                continue
            az = f["at"].get("az", 0)
            if face is None:
                f["at"]["az"] = float(np.copysign(min(abs(az), KOALA_EYE_AZ), az))
            else:
                r, near = face.places([(min(face.u, np.radians(KOALA_EYE_AZ) * 0.5 * custom._size_of(spec, face.host)[0]), 0.0)])[0]
                f["at"].update(round=r, az=float(np.copysign(near, az)))
    _drop(spec, "brow", "nose", "mouth", "smile", "line", "muzzle")


def _koala(spec, op):
    nose = colour_name(spec, op["colour"])
    _bare_face(spec)
    face = facemap.Face(spec)
    r = 0.5 * face.d / face.u                                 # the size of the nose goes by the eyes
    y, tall = 0.95 * r, 2.9 * r
    low = y + 0.5 * tall
    face.sew("nose", nose, 0, y, 2.05 * r, tall, mirror=False)
    face.line("mouth", nose, [(0, low + 0.4 * r), (0.45 * r, low + 0.6 * r), (0.95 * r, low + 0.42 * r)], 0.17 * r)


def _sloth(spec, op):
    light, dark = colour_name(spec, op["colour"]), colour_name(spec, op.get("dark", "#6b4a35"))
    nose = colour_name(spec, "#3a2a24")
    _bare_face(spec)
    face = facemap.Face(spec)
    r = 0.5 * face.d / face.u
    y, m = 0.95 * r, max(1.75, 2.9 * r)
    face.paint("face", light, [(0, -0.72), (0.8, -0.88), (1.6, -0.72), (2.2, -0.12), (2.35, 0.7), (1.9, 0.8 * m),
                               (1.0, 1.02 * m), (0, 1.06 * m)])
    face.paint("eye_stripes", dark, [(0.52, -0.02), (0.82, -0.42), (1.3, -0.36), (1.85, 0.12), (2.4, 0.86), (2.2, 1.1),
                                     (1.6, 0.72), (0.86, 0.36)])
    face.done()
    face.sew("nose", nose, 0, y, 1.5 * r, 1.2 * r, mirror=False)
    face.line("mouth", nose, [(0, y + 1.2 * r), (0.7 * r, y + 1.12 * r), (1.25 * r, y + 0.72 * r)], 0.17 * r)
    coats.eye_contrast(spec)


def _panda(spec, op):
    dark = colour_name(spec, op["colour"])
    old = next((e for e in spec.get("assembly", []) if e["part"] == "eye_patch"), None)
    for f in coats.eye_items(spec) if old else ():
        if f["on"] == "eye_patch":                           # (closed eyes on the patches it had: back on the face for now)
            r, az = old["at"]["round"], old["at"]["az"]
            f.update(on=old["on"], points=[[r + 0.3, az - 3], [r - 0.4, az], [r + 0.3, az + 3]])
    _without(spec, ["eye_patch"])
    face = facemap.Face(spec)
    face.part["colours"] = [z for z in face.part.get("colours", []) if z.get("colour") != dark]
    _drop(spec, "eye_patch", "eye_rim", "eye_glint")
    eyes = coats.eye_items(spec)
    ball = [custom._size_of(spec, f["on"])[0] for f in eyes if f.get("on") not in (face.host, "eye_patch")]
    d = min(max([face.d, 0.46 * face.u] + ball), face.u)     # (an eye may be a crocheted ball; two patches never touch)
    x, y = 1.05 * face.u, 0.12 * d
    pc = coats._Piece(spec, face.host)
    rows = int(round(0.76 * d / pc.rh))
    if rows < 2:                                             # (too small to crochet: a patch in satin stitch)
        face.sew("eye_patch", dark, x / face.u, y / face.u, 1.5 * d / face.u, 2.2 * d / face.u, turn=-30)
        spec["face"].insert(spec["face"].index(eyes[0]), spec["face"].pop())
        for f in eyes:
            f["lift_mm"] = 1.4                               # (the eye goes on top)
    else:
        chain = max(3, 1 + int(round((2.3 * d - 2 * rows * pc.rh) / pc.sw)))
        spec["parts"].append({"id": "eye_patch", "name_en": "Eye patch", "name_ru": "Пятно вокруг глаза", "colour": dark,
                              "rounds": [f"ch {chain}"] + [str(2 * chain + 6 * k) for k in range(1, rows)],
                              "end": "open", "stuff": "none"})
        r, az = face.places([(x, y)])[0]
        spec["assembly"].append({"part": "eye_patch", "on": face.host, "at": {"round": r, "az": az}, "applique": True,
                                 "mirror": True, "lift": 0.8, "roll": coats.PATCH_ROLL})
    for f in eyes:
        if f.get("type") == "safety_eye":                    # (brown in the pattern, not the coat's name nearest to it)
            spec["colours"].setdefault("brown", coats.EYE_ON_BLACK[0])
            f.update(iris="brown", pupil=coats.EYE_ON_BLACK[1])
        elif f.get("type") == "satin":                       # embroidered eyes: a pale rim and a stitch of light
            w, h, lift = float(f["width_mm"]), float(f["height_mm"]), float(f.get("lift_mm", 0.9))
            white = colour_name(spec, "#fbfaf6")
            rim, glint = (dict(f, id=f"eye_{role}", role=role, colour=white) for role in ("rim", "glint"))
            rim.update(width_mm=round(1.34 * w, 1), height_mm=round(1.34 * h, 1), lift_mm=lift)
            glint.update(width_mm=round(0.26 * w, 1), height_mm=round(0.26 * w, 1), lift_mm=round(lift + 1.7, 2),
                         offset_mm=[0.0, round(0.2 * h, 1)], thickness_mm=0.8)
            f["lift_mm"] = round(lift + 0.7, 2)
            k = spec["face"].index(f)
            spec["face"][k:k + 1] = [rim, f, glint]
        elif f.get("type") == "stitch":                      # closed eyes: pale lines ...
            f.update(colour=colour_name(spec, "#fbfaf6"))
    lids = [f for f in eyes if f.get("type") == "stitch"]
    if lids and rows >= 2:                                   # ... on the patches themselves, one for the pair
        lids[0].update(id="eye", on="eye_patch", points=coats.patch_lid(spec, "eye_patch", coats.PATCH_ROLL), mirror=True)
        spec["face"] = [f for f in spec["face"] if not any(f is q for q in lids[1:])]
    _dark_ears(spec, dark)


def _dark_ears(spec, dark):
    """The ears in one colour, inside too."""
    rs = roles(spec)
    for pid in rs.get("ear", []) + rs.get("inner_ear", []):
        p = _part(spec, pid)
        p["colour"] = dark
        for key in ("colours", "inner"):
            p.pop(key, None)


def _tail_rings(spec, op):
    tails = roles(spec).get("tail", [])
    if not tails:
        raise ValueError("this toy has no tail")
    for pid in tails:
        _rings(spec, pid, colour_name(spec, op["colour"]))


def _tear_lines(spec, op):
    _drop(spec, "tear_line")
    face, dark = facemap.Face(spec), colour_name(spec, op["colour"])
    r = 0.5 * face.d / face.u
    m = max(face.mouth / face.u, 0.75)
    snout = roles(spec).get("muzzle")                    # (the lines run round the muzzle, not under it)
    side = max(0.6, 0.5 * custom._size_of(spec, snout[0])[0] / face.u + 0.1) if snout else 0.72
    face.line("tear_line", dark, [(1.0 - 0.86 * r, 0.45 * r), (side + 0.03, 0.36 * m), (side, 0.62 * m), (side - 0.07, 0.86 * m)],
              0.075)


_DRAW = {"tiger": _tiger, "giraffe": _giraffe, "fawn": _fawn, "monkey": _monkey, "raccoon": _raccoon,
         "red_panda": _red_panda, "otter": _otter, "wolf": _wolf, "puff": _puff, "koala": _koala,
         "panda": _panda, "sloth": _sloth, "penguin": _penguin, "ear_patches": _ear_patches, "tear_lines": _tear_lines,
         "rings": _tail_rings}


def marking(spec, kind, op):
    """Marking kinds of this module (called by custom.op_marking)."""
    return _DRAW[kind](spec, op)


# ---------------------------------------------------------------------------------------------- ears, tufts, cheeks
EAR_SEAT = {     # kind: (size, a share of the head's widest round; seat, as a share of the head's rounds; how far over the
    #              eyes, as a share of the rounds, on a toy in one piece; az; dir; face)
    "fan": (0.7, 0.44, 0.14, 74, [1.0, 0.16, -0.12], [0.34, 0.02, 1.0]),
    "cup": (0.32, 0.54, 0.08, 84, [1.0, 0.1, -0.05], [0.3, 0.05, 1.0]),
    "koala": (0.42, 0.34, 0.14, 80, [0.95, 0.32, 0.04], [0.22, 0.12, 1.0]),
    "small": (0.24, 0.27, 0.22, 64, [0.6, 1.0, 0.0], [0.1, 0.25, 1.0]),
}


FLAT_EAR_AZ = {"fan": 76, "cup": 80, "koala": 50, "small": 42}       # a face alone: from its top round the rim
LYING_EAR_AZ = {"fan": 72, "cup": 78, "koala": 72, "small": 42}      # a toy that lies: from its back down round the face


def op_side_round_ears(spec, op):
    """Round ears on both sides of the head: `fan` = an elephant's big discs, turned to the front; `cup` = a monkey's
    little cupped ones at the height of the eyes; `koala` = a koala's big ones, pale inside; `small` = a hedgehog's, high on
    the head."""
    ears = roles(spec).get("ear")
    if not ears:
        raise ValueError("this toy has no ears")
    share, seat, over, az, way, look = EAR_SEAT[op["kind"]]
    host = coats.face_frame(spec)[0]
    pc = coats._Piece(spec, host)
    one_piece = not roles(spec).get("head")
    size = float(op.get("size", 1.0)) * (0.82 if one_piece else 1.0)
    M = share * size * max(pc.c)
    M = 9 if M < 10.5 else int(round(M / 6.0)) * 6
    er, down = pc.face[0], pc.face[2]
    if custom.flat_face(spec):                                     # (on the rim of the disc)
        r, az = pc.c.index(max(pc.c)) + 1.0, FLAT_EAR_AZ[op["kind"]]
    elif one_piece and custom.lying(spec):                         # (where the front dome begins, round the face)
        r, az = pc.N - pc.c[::-1].index(max(pc.c)) + 1.0, LYING_EAR_AZ[op["kind"]]
    elif one_piece:                                                # (beside the eyes, a little above them)
        r = er - down * over * pc.N
    else:
        r = seat * pc.N if down > 0 else (1.0 - seat) * pc.N
    for pid in ears:
        lining = custom.lining_off(spec, pid)
        p = _part(spec, pid)
        colour = p.get("colour", "main")
        keep = {k: p[k] for k in ("id", "name_en", "name_ru", "layer", "group") if k in p}
        inner = next((z.get("colour") for z in p.get("colours", []) if z.get("inner")), None) or lining
        p.clear()
        p.update(keep, colour=colour, end="open", stuff="none", dish=0.3 if op["kind"] == "fan" else 0.5,
                 rounds=["mr 5", "9", "8"] if M == 9 else
                 ["mr 6", f"inc 6 to {M}", "even 1", str(M * 7 // 8), str(M * 3 // 4)])
        if inner:
            p["colours"] = [{"inner": True, "colour": inner}]
        R = round(M / 6) * pc.rh
        for e in _entries(spec, pid):
            for key in list(e):
                if key not in ("part", "on", "mirror", "name", "name_r"):
                    e.pop(key)
            e.update(at={"round": round(2 * r) / 2, "az": az}, dir=list(way), face=list(look), attach="edge",
                     sink=round(0.42 * R, 1))
    if op.get("colour"):
        for pid in ears:
            _part(spec, pid)["colour"] = colour_name(spec, op["colour"])
    if op.get("inner"):
        custom.op_marking(spec, {"kind": "inner_ears", "colour": op["inner"]})


def op_ear_tufts(spec, op):
    """A pointed tuft of hair on the tip of each ear (a lynx, a red squirrel): the ear's first rounds worked with a
    strand of fur yarn, combed up into a point."""
    ears = [pid for pid in roles(spec).get("ear", []) if "rounds" in _part(spec, pid)]
    if not ears:
        raise ValueError("this toy has no ears worked in rounds")
    d = custom._eye_d(spec)
    c = colour_name(spec, op.get("colour", "black"))
    for pid in ears:
        p = _part(spec, pid)
        n = 1 if len(counts(p["rounds"])) < 8 else 2
        p["colours"] = [z for z in p.get("colours", []) if z.get("id") != "ear_tuft"] + [
            {"rounds": [1, n], "colour": c, "id": "ear_tuft"}]
        anatomy._pile(spec, pid, 0.95 * d * float(op.get("length", 1.0)), rounds=(1, n), lift=0.35, droop=0.0, density=1.6,
              comb="point")


def op_ruff(spec, op):
    """The long hair of the cheeks (a lynx): the stitches beside and under the face worked with fur yarn."""
    face = facemap.Face(spec)
    c = colour_name(spec, op.get("colour", "white"))
    m = max(1.1, face.mouth / face.u)
    face.paint("ruff", c, [(1.62, 0.42), (1.95, -0.12), (2.6, -0.32), (3.1, 0.15), (3.0, 0.85), (2.3, 0.98 * m), (1.5, 1.0 * m),
                           (1.3, 0.8 * m)])
    face.done()
    anatomy._pile(spec, face.host, 0.8 * face.u * float(op.get("length", 1.0)), only=[c], lift=0.4, droop=0.75, density=1.4)


OPS = {"ear_tufts": op_ear_tufts, "ruff": op_ruff}


REFERENCE = """
Wild-animal ops (amikit/wild.py):
  {"op": "marking", "kind": K, "colour": C}
        K = tiger | giraffe | fawn | monkey | raccoon | red_panda | otter | wolf | puff | koala | panda | sloth: the
            whole face and back of that animal over the coat's own colour, on any style. `light` = the pale areas of a
            tiger or a raccoon, `dark` = the stripes at a red panda's or a sloth's eyes; C is the colour of the others' mark.
        K = penguin: the heart-shaped face with a peak of the crown between the eyes, in the colour C (white on a penguin and a
            barn owl, cream on a sparrow, orange on a robin, red on a bullfinch). The front below it is a `chest` and a `belly`.
        K = ear_patches: an emperor penguin's golden patches, from behind the eyes down to the throat.
        K = tear_lines (a cheetah's, from the eyes to the mouth) | rings (a ringed tail: raccoon, red panda, cheetah)
  {"op": "ears",    "kind": fan|cup|koala|small, "size": f, "colour": C, "inner": C}   round ears at the sides of the
        head: fan = an elephant's big discs, cup = a monkey's, koala = a koala's (pale inside), small = a hedgehog's.
  {"op": "ear_tufts", "colour": C, "length": f}   a brush on the tip of each ear (lynx, squirrel).
  {"op": "ruff", "colour": C, "length": f}        long fur on the cheeks (lynx).
"""


def register():
    """Make the ops known to custom.apply_op and edit.apply (called on import)."""
    from . import edit
    custom.OPS.update(OPS)
    if REFERENCE not in (custom.__doc__ or ""):
        custom.__doc__ = (custom.__doc__ or "") + REFERENCE       # the ops reference the text editor reads
    missing = tuple(k for k in OPS if k not in edit.CUSTOM_OPS)
    if missing:
        edit.CUSTOM_OPS = tuple(edit.CUSTOM_OPS) + missing


register()
