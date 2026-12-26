"""Farm and pet animals the style classes have no species for (horse, sheep, goat, guinea pig, hamster) and the
breed features of farm and pet breeds (manes, horns, beards, wool, hooves, long hair, rosettes).

Every op is a customisation op (custom.py style: it rewrites the spec in the engine's own terms - rounds, colour
zones, fringe, parts and entries), so it goes through edit.apply and the toy is still exactly what its pattern
makes. Ops work on any style's toy: features are placed with `custom.surface_place` on the piece that carries
the face (the head, or the body of a one-piece toy), not at fixed rounds.

    {"op": "animal",  "kind": "horse" | "unicorn" | "sheep" | "goat" | "cow" | "pig" | "guinea_pig" | "hamster"}
        turns the nearest base (dog, bear, mouse ...) into the animal: ears, muzzle, tail, hooves, mane, wool. `horn` = a cow's,
        a goat's or a unicorn's horns in that colour, `muzzle` = the snout's colour (a unicorn has a plain smile without it);
        a horse's or a unicorn's `mane` = a colour (a unicorn's, a list of colours too: it is made of crocheted curls),
        `hoof` = the hooves'.
    {"op": "mane",    "colour": C, "length": 1.0, "curl": 0, "forelock": true, "neck": true}
        of yarn strands; with "kind": "curls", "colours": [C, ..] of crocheted curls, in turn in these colours.
    {"op": "tail_fringe", "colour": C, "length": 1.0}      a tail of strands, or of curls (the same two keys)
    {"op": "horns",   "kind": "goat" | "cow" | "longhorn" | "ram" | "nubs", "colour": C, "size": 1.0}
    {"op": "beard",   "colour": C, "length": 1.0}
    {"op": "wool",    "colour": C, "face": C, "body": true, "cap": true, "length": 1.0}
        a fleece of boucle curls round a smooth face; `face` = the colour of the face, the ears and the legs.
    {"op": "hooves",  "colour": C, "feathers": C}          feathers = Clydesdale / Shire hair over the hoof
    {"op": "coat",    "kind": "long" | "angora" | "teddy" | "rosettes" | "topknot" | "lion", "colour": C, "length": 1.0}
        long = locks combed down (a Yorkie, a long-haired guinea pig), angora = a cloud, teddy = curls all over, topknot = a
        Highland's fringe from the crown to the eyes, lion = a mane.
    {"op": "side_ears", "size": 1.0, "droop": 0.3, "colour": C, "long": false}
    {"op": "cheeks",  "colour": C}                          a hamster's: a stuffed dome on each side of the mouth, blushing
    {"op": "no_tail"}

Every feature of the face keeps clear of the eyes and off the floor in every style: a snout, the cheeks and the pig's or the
cow's ears are placed on the sheet of the face (facemap.Face), and an eye that sits too high for a long face comes down.

The site's starter applies `animal` for the asked animal (starter.FARM) and then the breed preset
(skill/breeds_farm.json).
"""
from __future__ import annotations

import copy
import re

import numpy as np

from . import custom
from .custom import _entries, _part, colour_name, roles
from .held import holder, op_hold
from .rounds import counts
# hooves, mane, horns and hair tails live in anatomy.py (the body-part ops for any animal); same op names
from .anatomy import op_hooves, op_horns, op_mane, op_tail_fringe  # noqa: F401

ANIMALS = ("horse", "unicorn", "sheep", "goat", "cow", "pig", "guinea_pig", "hamster")


# ------------------------------------------------------------------------------------------------ helpers
def _names(spec):
    return {e.get("name", e["part"]): e["part"] for e in spec.get("assembly", [])}


def face_host(spec) -> str:
    """The piece that carries the face: what the eyes (else the ears) are sewn on."""
    named = _names(spec)
    for f in spec.get("face", []):
        if f.get("type") in ("safety_eye", "eye", "felt") and f.get("on"):
            on = named.get(f["on"], f["on"])
            if on in {p["id"] for p in spec["parts"]}:
                if custom.role_of(on) in ("head", "body"):
                    return on
                # eyes on a bump / patch: its parent
                for e in spec.get("assembly", []):
                    if e["part"] == on and e.get("on"):
                        return named.get(e["on"], e["on"])
                return on
    rs = roles(spec)
    if rs.get("ear"):
        for e in _entries(spec, rs["ear"][0]):
            if e.get("on"):
                return named.get(e["on"], e["on"])
    return (rs.get("head") or rs.get("body") or [spec["parts"][0]["id"]])[0]


def body_of(spec) -> str | None:
    rs = roles(spec)
    b = [p for p in rs.get("body", []) if not p.startswith("baby")]
    return b[0] if b else None


def n_rounds(spec, pid) -> int:
    p = _part(spec, pid)
    return len(counts(p["rounds"])) if "rounds" in p else 20


def _max(spec, pid) -> int:
    p = _part(spec, pid)
    return max(counts(p["rounds"])) if "rounds" in p else 36


def _place(spec, pid, where):
    at = custom.head_place(spec, pid, where)
    return float(at["round"]), float(at["az"])


def _mm(spec) -> float:
    return float(spec.get("yarn", {}).get("round_mm", 3.6))


def _remove_part(spec, pid):
    from .edit import apply
    new, _ = apply(spec, [{"op": "remove", "path": f"parts.{pid}"}], validate=False)
    spec.clear(); spec.update(new)


def _add_part(spec, part, entry):
    ids = {p["id"] for p in spec["parts"]}
    pid = part["id"]
    if pid in ids:
        _remove_part(spec, pid)
    spec["parts"].append(part)
    spec.setdefault("assembly", []).append(entry)


# brushed-out yarn (a fan of soft fibres; the pattern says to brush the strands) per kind of fringe
BRUSHED = {"mane": 0.7, "forelock": 0.7, "coat_": 0.85, "knot_": 0.8, "wool": 0.65, "beard": 0.6, "tail": 0.6, "feather": 0.8}


def _fringe(spec, on, points, *, count, length_mm, colour, droop, curl=0, spread=0.3, thick=None, seed=1, fid,
            brushed=None):
    spec["face"] = [f for f in spec.get("face", []) if f.get("id") != fid]
    item = {"type": "fringe", "on": on, "points": [[round(r, 2), round(a, 1)] for r, a in points],
            "count": int(count), "length_mm": round(length_mm, 1), "colours": [colour], "droop": droop,
            "curl": curl, "spread": spread, "seed": seed, "id": fid}
    if thick:
        item["thickness_mm"] = thick
    if brushed is None:
        brushed = next((v for k, v in BRUSHED.items() if fid.startswith(k)), 0)
    if brushed:
        item["brushed"] = brushed
    spec["face"].append(item)


def _ears(spec):
    """The ear pieces only: roles() also counts a pocket style's "heart" as an ear (h-EAR-t)."""
    return [pid for pid in roles(spec).get("ear", []) if re.search(r"(^|_)ears?(_|$)", pid)]


def _bare_ear(spec, pid):
    """Ear `pid`, ready for the rounds of another shape: a lining sewn on it was made to fit the old one, its yarn becomes the
    inside of the new ear."""
    lining = custom.lining_off(spec, pid)
    p = _part(spec, pid)
    if lining:
        p["colours"] = [{"inner": True, "colour": lining}] + p.get("colours", [])
    return p


def _crown_at_start(spec, host) -> bool:
    r_top, _ = _place(spec, host, "top")
    return r_top < 0.5 * n_rounds(spec, host)


def _size_k(spec, host) -> float:
    """Feature scale: 1.0 on a 60-st chibi head in DK."""
    return (_max(spec, host) / 60.0) * (_mm(spec) / 3.6)


def _ru_name(part, ru, en):
    part["name_ru"], part["name_en"] = ru, en
    return part


# ------------------------------------------------------------------------------------------------ features
def op_beard(spec, op):
    host = face_host(spec)
    # the beard hangs where a neck bow sits: drop the style's bow
    for pid in [p["id"] for p in spec["parts"] if p["id"] == "bow"]:
        _remove_part(spec, pid)
    c = colour_name(spec, op.get("colour", "cream"))
    k = _size_k(spec, host) * float(op.get("length", 1.0))
    muz = next((p for p in roles(spec).get("muzzle", [])), None)
    if muz:
        N = n_rounds(spec, muz)
        pts = [(N - 0.4, 160.0), (N - 0.4, 200.0)]
        on = muz
    else:
        r, a = _place(spec, host, "chin")
        pts, on = [(r, -12.0), (r, 12.0)], host
    _fringe(spec, on, pts, count=int(5 * k + 3), length_mm=20 * k, colour=c, droop=1.0, curl=0, spread=0.15,
            thick=3.0 * min(1.3, max(0.7, k)), seed=9, fid="beard")


def _pair_ears(spec):
    """Two ears worked one by one, each in a shape of its own (an ugly-cute animal's), as one piece made twice: the ears a farm
    animal gets are a pair. The left one stays."""
    single = {pid: e[0] for pid in _ears(spec) for e in [_entries(spec, pid)] if len(e) == 1 and not e[0].get("mirror")}
    side = {pid: float((e.get("at") or {}).get("az", 0.0)) for pid, e in single.items()}
    left, right = ([pid for pid in side if way * side[pid] > 0] for way in (1, -1))
    if len(single) != 2 or len(left) != 1 or len(right) != 1 or single[left[0]]["on"] != single[right[0]]["on"]:
        return
    _remove_part(spec, right[0])
    ear, entry = _part(spec, left[0]), _entries(spec, left[0])[0]
    for key in ("name_en", "name_ru"):
        ear.pop(key, None)
    if "ear" not in {p["id"] for p in spec["parts"]}:
        ear["id"] = entry["part"] = "ear"
    entry.pop("name", None)
    entry["mirror"] = True


def op_side_ears(spec, op):
    """Ears that stick out sideways and a little down (sheep, goats, calves), or long hanging ones (Nubian)."""
    if not roles(spec).get("ear"):
        raise ValueError("this toy has no ears")
    _pair_ears(spec)
    host = face_host(spec)
    size = float(op.get("size", 1.0))
    custom.op_ears(spec, {"kind": "pointed", "size": 0.85 * size})
    M = _max(spec, host)
    w = max(8, int(round(0.21 * M * size / 2)) * 2)
    steps, n = ["mr 4"], 4
    while n < w:
        n = min(w, n + 2)
        steps.append(str(n))
    steps.append(f"even {max(1, int(round((5 if op.get('long') else 2) * size * M / 60)))}")
    steps += [str(w - 2), str(max(6, w - 4))]
    for pid in _ears(spec):
        _bare_ear(spec, pid)["rounds"] = list(steps)
    re_, beside = _place(spec, host, "left")
    rt, _ = _place(spec, host, "top")
    # (straight out of a head that stands; up on the rim of a flat face and on the shoulders of a loaf)
    turn = 64.0 if custom.flat_face(spec) else min(86.0, beside - 2.0)
    for pid in _ears(spec):
        p = _part(spec, pid)
        p.pop("spoon", None); p.pop("bend", None); p.pop("hang", None)
        p["flatten"] = 0.8
        if op.get("long"):
            p["bend"] = {"deg": 95, "at": 2, "over": 3, "toward": [0, -1, 0.15]}
        for e in _entries(spec, pid):
            for key in ("seam", "front", "attach", "face", "sink", "roll", "bend_toward", "seat"):
                e.pop(key, None)
            r = rt + 0.62 * (re_ - rt)
            e["at"] = {"round": round(r * 2) / 2, "az": turn}
            droop = float(op.get("droop", 0.3))
            e["dir"] = [1, -droop, 0.25] if not op.get("long") else [1, 0.2, 0.1]
            e["front"] = [0, 0.3, 1]
            e["seam"] = "flat"
            e["mirror"] = True
        if op.get("colour"):
            p["colour"] = colour_name(spec, op["colour"])


def _line_ears(spec, colour):
    """The inside of the ears in another colour, where they have one."""
    for pid in _ears(spec):
        p = _part(spec, pid)
        if p.get("inner"):
            p["inner"] = colour_name(spec, colour)
        for z in p.get("colours", []):
            if z.get("inner") is True:
                z["colour"] = colour_name(spec, colour)


EARS_CROSS = 0.8       # a pig's ears nearer to the middle than this share of half their seam stand across each other


def pig_ears(spec, inside):
    """A pig's ears in place of the toy's own: the broad soft triangles every pig has here, `inside` = their lining, if the
    old ones had one."""
    from .stylegen.species import pig_ear
    if not roles(spec).get("ear"):
        return
    _pair_ears(spec)
    custom.op_ears(spec, {"kind": "pointed"})
    piece, seam = pig_ear(_max(spec, face_host(spec)))
    for pid in _ears(spec):
        p = _bare_ear(spec, pid)
        for key in ("preset", "kind", "max", "dish", "spoon", "cup", "flatten", "hang", "bend"):
            p.pop(key, None)
        p.update(copy.deepcopy(piece))
        for e in _entries(spec, pid):
            for key in ("seam", "seam_line", "attach", "face", "sink", "seat", "roll", "cup"):
                e.pop(key, None)
            e.update(copy.deepcopy(seam))
    _ears_apart(spec)
    _line_ears(spec, inside)


def _ears_apart(spec):
    """Broad ears stand at the two upper corners of the face: where the seams of the two cross on a body that is narrow at the
    top (an ugly-cute one), they go down its sides until there is room between them."""
    host = face_host(spec)
    rt, rl = (_place(spec, host, where)[0] for where in ("top", "left"))
    down = 1.0 if rl > rt else -1.0
    inst = next(i for i in custom._toy(spec).inst.values() if i.p.id == host)
    for pid in _ears(spec):
        half = 0.25 * counts(_part(spec, pid)["rounds"])[-1] * float(spec.get("yarn", {}).get("stitch_mm", 4.0))
        for at in [e["at"] for e in _entries(spec, pid) if isinstance((e.get("at") or {}).get("round"), (int, float))]:
            r, az = float(at["round"]), float(at.get("az", 0.0))
            if abs(inst.point(r, az)[0][0]) > EARS_CROSS * half:
                continue
            while abs(inst.point(r, az)[0][0]) < half + 3.0 and (rl - r) * down > 1.0:
                r += 0.5 * down
            at["round"] = round(r, 1)


def cow_ears(spec, inside, size=1.0):
    """A cow's ears in place of the toy's own: leaves that stand out of the sides of the head."""
    if roles(spec).get("ear"):
        op_side_ears(spec, {"size": size, "droop": 0.05})
        _line_ears(spec, inside)


def op_no_tail(spec, op):
    for t in roles(spec).get("tail", []):
        _remove_part(spec, t)


def op_wool(spec, op):
    """A sheep's fleece: the coat worked in a curly boucle yarn, all but the face, the ears and the legs. On the head the
    face stays smooth, an oval window in the wool. `colour` = the wool, `face` = the face, the ears and the legs, `cap`
    false = no wool on the head, `body` false = none on the body, `length` = how big its curls are."""
    from . import coats
    from .anatomy import _open_face, _neck
    host, body = face_host(spec), body_of(spec)
    rs = roles(spec)
    wool = colour_name(spec, op.get("colour", "white"))
    skin = colour_name(spec, op["face"]) if op.get("face") else _part(spec, host).get("colour", "main")
    if np.linalg.norm(custom._lab(coats._hex(spec, wool)) - custom._lab(coats._hex(spec, skin))) < 8:
        # (a cream sheep has a cream face, a little warmer than its wool: the two are different yarns, and the
        #  pattern and the picture tell them apart by the colour)
        skin = coats._blend(spec, wool, "#d9a27e", 0.3)
    dark = coats.lightness(spec, skin) < 35
    th = float(spec.get("yarn", {}).get("thickness_mm", 0.45 * float(spec.get("yarn", {}).get("stitch_mm", 4.0))))
    curls = {"amount": 1.0, "curl": 1.0, "length_mm": round(3.0 * th * float(op.get("length", 1.0)), 1)}
    # (a loaf's eyes are far apart: as wide a window would leave no wool to see from the front)
    beside, below = (1.45, 0.4) if host == body and custom.lying(spec) and not custom.flat_face(spec) else (1.85, 0.75)
    above, beside, below = (0.6, 1.5, 1.2) if "_hood" in spec else (0.9, beside, below if host == body else 1.6)
    window = _open_face(spec, above, beside, below) if op.get("cap", True) else None

    def fleece(pid):
        p = _part(spec, pid)
        p["colour"], p["fluff"] = wool, dict(curls)
        if any(z.get("inner") for z in p.get("colours", [])):
            p["colours"] = [z for z in p["colours"] if z.get("inner")]
        else:
            p.pop("colours", None)

    for r in ("ear", "front_leg", "hind_leg"):
        for pid in rs.get(r, []):
            p = _part(spec, pid)
            p["colour"] = skin
            if dark:                                   # black-faced breeds (Suffolk, Valais) have dark ears inside too
                for z in p.get("colours", []):
                    if z.get("inner"):
                        z["colour"] = colour_name(spec, "#5a5250")
    for pid in rs.get("muzzle", []):
        _part(spec, pid)["colour"] = colour_name(spec, "#4a4442") if dark else coats._blend(spec, skin, "#ffffff", 0.4)
        for f in spec.get("face", []) if dark else []:
            if f.get("on") == pid and f.get("id") in ("nose", "nostril", "smile", "line"):
                f["colour"] = colour_name(spec, "#c9b8ae")
    if window:
        fleece(host)
        _part(spec, host)["colours"] = [{"shape": window, "colour": skin, "id": "wool_face"}]
        _part(spec, host)["fluff"]["only"] = [wool]
    elif host != body:
        _part(spec, host)["colour"] = skin
    if op.get("body", True):
        for pid in [body] * (body not in (None, host)) + rs.get("tail", []) + rs.get("haunch", []) + [_neck(spec)]:
            if pid and "rounds" in _part(spec, pid):
                fleece(pid)


# a coat's pile: how long it is (a share of the head's width) and how it lies (toy._fluff)
COATS = {
    "long": {"long": 0.42, "comb": "down", "lift": 0.25, "droop": 1.0, "density": 1.5, "locks": 0.8},
    "angora": {"long": 0.17, "lift": 0.65, "droop": 0.35, "density": 1.4},
    "teddy": {"long": 0.075, "curl": 1.0},
    "rosettes": {"long": 0.13, "lift": 0.75, "droop": 0.1, "density": 1.0},
}


def op_coat(spec, op):
    """Long hair, Angora fluff, a teddy curl, rosettes, a Highland's fringe or a lion's mane: a pile on the coat (hair
    brushed out of it or worked in with a strand of fur or boucle yarn), short round the eyes and off the muzzle."""
    kind = op.get("kind", "long")
    if kind == "lion":
        return op_mane(spec, {"kind": "lion", "colour": op.get("colour", "brown"), "length": op.get("length", 1.0)})
    if kind not in COATS and kind != "topknot":
        raise ValueError(f"coat kind: {', '.join([*COATS, 'topknot', 'lion'])} (got {kind!r})")
    from . import coats
    from .anatomy import _pile
    host = face_host(spec)
    rs = roles(spec)
    size = _max(spec, host) * float(spec.get("yarn", {}).get("stitch_mm", 4.0)) / 3.14159 * float(op.get("length", 1.0))
    spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith(("coat_", "knot_"))]
    if kind == "topknot":
        # a Highland's fringe: long hair from the crown down to the eyes (they look out from under it)
        er, _, down = coats.face_frame(spec)[1:4]
        N = n_rounds(spec, host)
        edge = int(round(er - down * 0.13 * N))
        rows = [1, max(3, edge)] if down > 0 else [min(N - 2, edge), N]
        if host == body_of(spec) and custom.lying(spec):
            rows = [int(0.6 * N), edge]
        old = _part(spec, host).get("fluff")
        hair = colour_name(spec, op.get("colour") or _part(spec, host).get("colour", "main"))
        _pile(spec, host, 0.45 * size, rounds=rows, comb="crown", lift=0.4, density=3.0, locks=0.8)
        if hair != _part(spec, host).get("colour"):
            _part(spec, host).setdefault("colours", []).insert(0, {"rounds": rows, "colour": hair, "id": "topknot"})
        if isinstance(old, dict) and body_of(spec) not in (None, host):
            _part(spec, body_of(spec)).setdefault("fluff", old)
        return
    look = COATS[kind]
    coats.worked_in(spec)
    c = colour_name(spec, op["colour"]) if op.get("colour") else None
    for r, share in (("head", 1.0), ("body", 1.0), ("haunch", 1.0), ("tail", 0.9), ("front_leg", 0.55), ("hind_leg", 0.55)):
        for pid in rs.get(r, []):
            p = _part(spec, pid)
            if "rounds" not in p or (r.endswith("leg") and kind not in ("teddy",)):
                continue
            if c and r in ("head", "body") and not p.get("colours"):
                p["colour"] = c
            # (a sheep's smooth face stays smooth)
            only = p["fluff"].get("only") if isinstance(p.get("fluff"), dict) else None
            _pile(spec, pid, share * look["long"] * size, only=only, **{k: v for k, v in look.items() if k != "long"})


def _little_round_ears(spec, share):
    """Round ears no wider than this share of the widest round they are sewn on: a small head has a hamster's, not a
    mouse's."""
    from .presets import ear_rounds
    want = share * _max(spec, face_host(spec))
    for pid in _ears(spec):
        p = _part(spec, pid)
        if "rounds" not in p or max(counts(p["rounds"])) < 1.2 * want:
            continue
        p = _bare_ear(spec, pid)
        p["rounds"] = ear_rounds("round", want) if want > 9.0 else ["mr 8", "even 1"]
        c = counts(p["rounds"])
        for e in _entries(spec, pid):              # (a ring alone stands on its edge: half of it goes into the seam)
            e["sink"] = round((0.55 * (c.index(max(c)) + 1) if want > 9.0 else 1.9) * _mm(spec), 1)


CHEEK = 1.1            # a hamster's cheek: how wide it is, in halves of the distance between the eyes


def _dome(wide, stitch):
    """The rounds of a small dome about `wide` mm across, and how wide it comes out."""
    m = min((8, 10, 12, 15, 18, 24), key=lambda n: abs(n * stitch / np.pi - wide))
    start = {8: ["mr 8"], 10: ["mr 5", "10"], 15: ["mr 5", "10", "15"]}.get(m, ["mr 6", f"inc 6 to {m}"])
    return [*start, "even 1"], m * stitch / np.pi


def op_cheeks(spec, op):
    """A hamster's full cheeks: a soft dome on each side of the mouth, under the eyes, as big as the face has room for."""
    from . import coats
    from .facemap import Face
    face = Face(spec)
    coat = _part(spec, face.host).get("colour", "main")
    c = colour_name(spec, op.get("colour") or (coat if coats.lightness(spec, coat) < 30 else "cream"))
    chin = face.chin()
    rounds, wide = _dome(min(CHEEK * face.u, chin - face.lid), float(spec.get("yarn", {}).get("stitch_mm", 4.0)))
    x = max(1.02 * face.u, face.snout + 0.4 * wide)
    y = max(face.lid + 0.5 * wide, min(face.mouth, chin - 0.45 * wide))
    at = dict(zip(("round", "az"), face.places([(x, y)])[0]))
    _add_part(spec, _ru_name({"id": "cheek_pouch", "rounds": rounds, "colour": c, "end": "open", "stuff": "light"},
                             "щёчка", "cheek pouch"), {"part": "cheek_pouch", "on": face.host, "at": at, "mirror": True})
    # the blush moves onto the pouch
    for f in spec.get("face", []):
        if f.get("type") == "blush" and f.get("on") == face.host:
            f.update(on="cheek_pouch", at={"round": 1.5, "az": 0}, strength=0.45)


# a sewn snout: its width (a share of the head's widest round), its chain, straight rounds, how far the eyes move up for
# it (rounds of a 26-round head)
SNOUTS = {"horse": (0.50, 5, 3, 4.5), "unicorn": (0.42, 5, 1, 2.5), "goat": (0.46, 4, 1, 1.5), "sheep": (0.40, 3, 1, 1.0),
          "guinea": (0.40, 4, 1, 0.5), "cow": (0.54, 6, 2, 1.5), "dragon": (0.50, 5, 3, 1.5), "croc": (0.50, 7, 6, 1.5),
          "lizard": (0.42, 5, 1, 0.5), "hippo": (0.62, 7, 3, 2.0), "rhino": (0.48, 5, 3, 1.5)}


PASTELS = ("#f3a6c5", "#c9b5ef", "#a9dcd6")            # a unicorn's mane
HOOVES = {"unicorn": "#f3b9cb"}                        # (else charcoal)


def _eyes_on(spec, host):
    from .coats import eye_items
    named = _names(spec)
    return [f for f in eye_items(spec) if named.get(f.get("on"), f.get("on")) == host]


EYE_LINE = 0.68        # how high a snout may push the eyes: a share of the head (or the toy in one piece) from the chin up


def _move_eyes(spec, host, by):
    """The eyes, and what belongs to them (felt under them, brows, blush), `by` rounds along the piece they are on: as far
    apart as before, though the rounds near the crown are smaller."""
    eyes = _eyes_on(spec, host)
    c = counts(_part(spec, host)["rounds"])

    def moved(r, az):
        old, new = (float(np.interp(q, np.arange(1, len(c) + 1), c)) for q in (r, r + by))
        side = np.degrees(np.arcsin(np.clip(np.sin(np.radians(az)) * old / new, -0.94, 0.94))) if abs(az) < 80 else az
        return round(r + by, 2), round(float(side), 1)

    for f in spec.get("face", []):
        if f.get("on") != host:
            continue
        if any(f is e for e in eyes) or f.get("type") in ("safety_eye", "eye", "felt", "blush") \
                or f.get("role") in ("eye", "glint") or f.get("id") == "eye_ring" or "brow" in str(f.get("id", "")):
            if isinstance(f.get("at"), dict):
                f["at"]["round"], f["at"]["az"] = moved(float(f["at"]["round"]), float(f["at"].get("az", 0.0)))
            elif isinstance(f.get("points"), list):
                f["points"] = [[*moved(float(q[0]), float(q[1])), *q[2:]] for q in f["points"]]


def _room_above(spec, host, eyes):
    """How far up the eyes may still go for a snout, mm."""
    from .coats import _at
    if "_hood" in spec:
        return 0.0
    head = next(i for i in custom._toy(spec).inst.values() if i.p.id == host)
    r, az = (float(np.mean([_at(f)[k] for f in eyes])) for k in (0, 1))
    skin = head.samples()[0][:, 1]
    return max(0.0, float(skin.min()) + EYE_LINE * float(np.ptp(skin)) - float(head.point(r, az)[0][1]))


def _clear_snout(spec, muz):
    """A snout off the floor under a toy in one piece, and clear of the eyes: they go up for it as far as they may
    (EYE_LINE), then it goes down to the chin, then it is worked a size smaller; on a toy that lies it goes down. Where
    everything is, is read from the placed toy."""
    from .coats import _at
    host = face_host(spec)
    entry, eyes = next(iter(_entries(spec, muz)), None), _eyes_on(spec, host)
    if entry is None or not eyes or not isinstance((entry.get("at") or {}).get("round"), (int, float)):
        return
    alone = custom.role_of(host) == "body"
    lies = alone and custom.lying(spec)
    d = custom._eye_d(spec) if any("at" in f for f in eyes) else 2.0
    for _ in range(4):
        toy = custom._toy(spec)
        head = next(i for i in toy.inst.values() if i.p.id == host)
        snout = next(i for i in toy.inst.values() if i.p.id == muz).samples()[0]
        r, az = (float(np.mean([_at(f)[k] for f in eyes])) for k in (0, 1))
        eye, skin = head.point(r, az)[0], head.samples()[0][:, 1]
        near = snout[np.abs(np.abs(snout[:, 0]) - abs(eye[0])) < 0.35 * d][:, 1]
        over = float(near.max()) - (eye[1] - 0.42 * d) if len(near) else 0.0
        under = float(skin.min()) + (0.06 if alone else -0.03) * float(np.ptp(skin)) - float(snout[:, 1].min())
        if over < 0.4 and under < 0.4:
            return
        at = entry["at"]
        if lies:                                   # (up the sheet of the face or down it, never both)
            from .facemap import Face
            face = Face(spec)
            by = -under if under > 0.4 else min(over, max(0.0, -under))
            if abs(by) < 0.4:
                return
            at["round"], at["az"] = face.places([(0.0, face.nose + by)])[0]
            continue
        climb = head.point(r + 1.0, az)[0][1] - head.point(r - 1.0, az)[0][1]
        step = 2.0 / climb if abs(climb) > 0.5 else 0.0                       # rounds that take it 1 mm up
        up = max(0.0, under)
        rise = min(max(0.0, over + up), _room_above(spec, host, eyes))
        rest = max(0.0, over + up - rise)
        sink = min(rest, max(0.0, -under))
        at["round"] = round(float(at["round"]) + (up - sink) * step, 2)
        _move_eyes(spec, host, rise * step)
        if rest - sink > 0.4:
            _smaller_snout(_part(spec, muz))


def _smaller_snout(p):
    """The oval of a snout worked a round less."""
    ch, wide = (re.fullmatch(k, str(s)) for k, s in zip((r"ch (\d+)", r"inc 6 to (\d+)"), p["rounds"]))
    if ch and wide and int(wide.group(1)) > 2 * int(ch.group(1)) + 6:
        p["rounds"][1] = f"inc 6 to {int(wide.group(1)) - 6}"


def _seat_snout(spec, host, entry, rounds, lift):
    """A snout just under the eyes; on a head that stands the eyes go up for it: a long face."""
    from .coats import _at
    eyes = _eyes_on(spec, host)
    if not eyes:
        return
    gap = 0.75 * rounds + (0.3 if "_hood" in spec else 1.1)
    if custom.role_of(host) == "body" and custom.lying(spec):
        # the rounds run round the face: the seat is looked up under the eyes, on the sheet of the face
        from .facemap import Face
        r, az = Face(spec).places([(0.0, gap * _mm(spec))])[0]
    else:
        rt, _ = _place(spec, host, "top")
        down = 1 if rt < n_rounds(spec, host) / 2 else -1
        _move_eyes(spec, host, -down * min(lift * n_rounds(spec, host) / 26.0, _room_above(spec, host, eyes) / _mm(spec)))
        r, az = float(np.mean([_at(f)[0] for f in eyes])) + down * gap, 0
    # it looks ahead, on a small head (its seat is already under the chin) a little down with the head's own curve:
    # straight ahead its upper edge stood over the eyes
    inst = next(i for i in custom._toy(spec).inst.values() if i.p.id == host)
    lean = float(np.clip(0.7 * inst.point(float(np.clip(r, 1, inst.p.N)), az)[1][1], -0.6, -0.12))
    entry.update(at={"round": round(r, 1), "az": az}, dir=[0, round(lean, 2), 1])
    entry.pop("applique", None)


def _long_snout(spec, kind, size=1.0):
    """Horse / goat / sheep / cow muzzle: a wider, taller oval sewn low on the face, nostrils instead of a nose (a sheep
    and a guinea pig keep a little nose). `size` makes it wider and longer."""
    host = face_host(spec)
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    share, ch, straight, lift = SNOUTS[kind]
    share, straight = share * size, max(1, int(round(straight * size)))
    M = _max(spec, host)
    if kind in WIDE_MOUTHS:                        # (as long and as wide on a small head for its size)
        ch, straight = max(3, int(round(ch * min(M / 50.0, 1.0)))), max(1, int(round(straight * min(M / 60.0, 1.0))))
    elif M < 44:                                   # (few big stitches: a chain made for a big head goes right across it)
        ch, straight = max(3, int(round(ch * M / 44.0))), max(1, straight - (M < 36))
    w = share * M * (0.7 if custom.role_of(host) == "body" else 0.8 if "_hood" in spec else 1.0)
    w = max(2 * ch + 6, int(round((w - 2 * ch) / 6)) * 6 + 2 * ch)
    rounds = [f"ch {ch}", f"inc 6 to {w}", f"even {straight}"]
    colour = None
    if muz:
        p = _part(spec, muz)
        colour = p.get("colour")
        p.update(rounds=rounds, stuff="firm" if kind == "horse" else "light")
        p.pop("colours", None)
        entry = next(iter(_entries(spec, muz)), None)
    else:
        colour = colour_name(spec, "cream")
        muz = "muzzle"
        spec["parts"].append(_ru_name({"id": muz, "rounds": rounds, "colour": colour, "end": "open", "stuff": "light"},
                                      "мордочка", "muzzle"))
        r, a = _place(spec, host, "front")
        entry = {"part": muz, "on": host, "at": {"round": r, "az": 0}, "dir": [0, -0.15, 1], "sink": 1}
        spec["assembly"].append(entry)
    # nostrils + a small smile instead of the nose and mouth on the old muzzle, no husky's brows
    spec["face"] = [f for f in spec.get("face", []) if f.get("id") != "brow_spot" and not (
        f.get("on") == muz and f.get("type") in ("satin", "stitch", "safety_nose") and f.get("role") != "eye")]
    spec["face"] = [f for f in spec["face"] if not (f.get("id") in ("nose", "mouth", "smile", "line", "whisker")
                                                    and f.get("on") == host)]
    if entry is not None:
        _seat_snout(spec, host, entry, len(counts(rounds)), lift)
        _clear_snout(spec, muz)
    if kind in WIDE_MOUTHS:
        _wide_mouth(spec, muz, kind)
        return muz, colour
    n_m = len(counts(_part(spec, muz)["rounds"]))
    dark = colour_name(spec, "charcoal") if kind == "horse" else colour_name(spec, "chocolate")
    nostril = colour_name(spec, "nose_pink") if kind == "unicorn" else dark
    k = _size_k(spec, host)
    a, end = n_m - 0.9, max(1.4, 0.44 * n_m)
    if kind in ("sheep", "guinea"):
        spec["face"].append({"type": "satin", "on": muz, "at": {"round": 1.6, "az": 0}, "width_mm": round(6.5 * k + 1, 1),
                             "height_mm": round(4.2 * k + 1, 1), "shape": "triangle",
                             "colour": colour_name(spec, "nose_pink"), "id": "nose"})
        # (and a smile in two little hooks on a short line, all of it on the front of the muzzle: under its edge it was sulky)
        spec["face"].append({"type": "stitch", "on": muz, "points": [[0.05, 180], [round(end, 2), 180]], "colour": dark,
                             "thickness_mm": 1.0, "id": "line"})
        spec["face"].append({"type": "stitch", "on": muz, "colour": dark, "thickness_mm": 1.0, "id": "smile", "mirror": True,
                             "points": [[round(end, 2), 180], [round(end + 0.85, 2), 156], [round(end + 0.6, 2), 124]]})
        return muz, colour
    else:
        nr = max(1.0, n_m * (0.45 if kind == "horse" else 0.35))
        side = {"horse": 55, "unicorn": 60, "cow": 62, "dragon": 62}.get(kind, 40)
        small = 0.8 if kind == "unicorn" else 1.0
        spec["face"].append({"type": "satin", "on": muz, "at": {"round": round(nr, 1), "az": side},
                             "width_mm": round(small * (3.2 * k + 1), 1), "height_mm": round(small * (4.2 * k + 1), 1),
                             "shape": "oval", "colour": nostril, "mirror": True, "id": "nostril"})
    spec["face"].append({"type": "stitch", "on": muz, "points": [[a, 150], [a + 0.35, 180], [a, 210]],
                         "colour": dark, "thickness_mm": 1.0, "id": "smile"})
    return muz, colour


# snouts with a wide mouth along the lower edge of their front: where the nostrils are (a share of the way from the middle of the
# front to its edge, degrees from the top) and their size
LIPS = {"croc": 1.9, "hippo": 2.0}                             # how many rounds of the front are the lower lip (else 0.9)
WIDE_MOUTHS = {"croc": (0.85, 42, 0.0), "lizard": (0.5, 66, 0.6), "hippo": (0.62, 52, 1.1), "rhino": (0.55, 62, 0.8)}


def _wide_mouth(spec, muz, kind):
    """The nostrils and the mouth of a crocodile's, a lizard's, a hippo's or a rhino's snout, which has no nose on it."""
    c = counts(_part(spec, muz)["rounds"])
    edge = c.index(max(c)) + 1                                    # the round its front ends at
    share, az, size = WIDE_MOUTHS[kind]
    k, dark = _size_k(spec, face_host(spec)), colour_name(spec, "chocolate")
    at = {"round": round(max(1.0, share * edge), 1), "az": az}
    if size:
        spec["face"].append({"type": "satin", "on": muz, "at": at, "width_mm": round(size * (3.2 * k + 1), 1),
                             "height_mm": round(size * (4.2 * k + 1), 1), "shape": "oval", "colour": dark, "mirror": True, "id": "nostril"})
    else:                                                         # (a crocodile's stand up on the tip of its snout)
        _add_part(spec, _ru_name({"id": "nostril", "rounds": ["mr 6", "even 1"], "colour": _part(spec, muz)["colour"], "end": "open",
                                  "stuff": "light"}, "ноздря", "nostril"),
                  {"part": "nostril", "on": muz, "at": at, "dir": [0.2, 1, 0.7], "mirror": True, "sink": 0.6})
        spec["face"].append({"type": "satin", "on": "nostril", "at": {"round": 1, "az": 0}, "width_mm": round(1.6 * k + 0.6, 1),
                             "height_mm": round(1.6 * k + 0.6, 1), "shape": "oval", "colour": dark, "mirror": True, "id": "nostril_dot"})
    low = max(1.0, edge - LIPS.get(kind, 0.9))
    half = [[round(edge - 0.1, 2), 98], [round(low + 0.45, 2), 122], [round(low + 0.08, 2), 150]]
    spec["face"].append({"type": "stitch", "on": muz, "colour": dark, "thickness_mm": 1.1, "id": "smile",
                         "points": [*half, [round(low, 2), 180], *([r, 360 - a] for r, a in reversed(half))]})


def op_animal(spec, op):
    kind = op.get("kind")
    if kind not in ANIMALS:
        raise ValueError(f"animal: {', '.join(ANIMALS)} (got {kind!r})")
    host = face_host(spec)
    _pair_ears(spec)
    rs = roles(spec)
    if kind in ("horse", "unicorn"):
        if rs.get("ear"):
            # tall narrow leaf ears, upright and set high and close
            custom.op_ears(spec, {"kind": "pointed", "size": 0.8})
            M = _max(spec, host)
            ek = float(op.get("ears", 1.0))
            w = max(8, int(round((0.15 if kind == "horse" else 0.22) * M * min(ek, 1.25) / 2)) * 2)
            steps, n = ["mr 4"], 4
            while n < w:
                n = min(w, n + 2); steps.append(str(n))
            steps += [f"even {max(1, int(round(2 * M * ek * ek / 60)))}", str(w - 2)]
            rt, _ = _place(spec, host, "top")
            rl, _ = _place(spec, host, "left")
            for pid in _ears(spec):
                p = _bare_ear(spec, pid)
                p["rounds"] = steps
                for key in ("spoon", "dish", "cup", "bend"):
                    p.pop(key, None)
                p["spoon"] = 0.3
                for e in _entries(spec, pid):
                    for key in ("seat", "attach", "face", "front"):
                        e.pop(key, None)
                    e["at"] = {"round": round((rt + 0.28 * (rl - rt)) * 2) / 2, "az": 38}
                    e["dir"] = [0.35, 1, 0.05]
                    e["front"] = [0, 0, 1]
        main = _part(spec, host).get("colour", "main")
        bare = kind == "unicorn" and not op.get("muzzle")                   # (a snout with nostrils made a piglet of it)
        muz, mc = (None, None) if bare else _long_snout(spec, kind)
        if bare:
            custom.OPS["smile"](spec, {})
        elif op.get("muzzle"):
            _part(spec, muz)["colour"] = colour_name(spec, op["muzzle"])
        elif mc == main or mc is None:
            hexv = spec.get("colours", {}).get(main, "#888888")
            dark = isinstance(hexv, str) and hexv.startswith("#") and sum(int(hexv[i:i + 2], 16) for i in (1, 3, 5)) < 200
            _part(spec, muz)["colour"] = colour_name(spec, "grey" if dark else "cream")
        mane, tail = {"kind": "horse", "colour": op.get("mane", "chocolate")}, "strands"
        if kind == "unicorn":
            given = op.get("mane", PASTELS)
            mane, tail = {"kind": "curls", "colours": [given] if isinstance(given, str) else list(given)}, "curls"
            if roles(spec).get("ear"):
                custom.op_marking(spec, {"kind": "inner_ears", "colour": HOOVES[kind]})
            op_horns(spec, {"kind": "unicorn", "colour": op.get("horn", "#f0c25a")})
        elif any(p["id"] == "horn" for p in spec["parts"]):                 # (a unicorn's: with it the horse was still one)
            _remove_part(spec, "horn")
        op_mane(spec, mane)
        for e in _entries(spec, "bow") if host != body_of(spec) else []:
            # (under the long muzzle a neck bow is out of sight: it goes on by an ear)
            if _names(spec).get(e.get("on"), e.get("on")) == body_of(spec):
                e.update(on=host, at={"round": round(0.23 * n_rounds(spec, host), 1), "az": -50})
        if rs.get("tail") or any(f.get("id") == "tail_strands" for f in spec.get("face", [])):
            op_tail_fringe(spec, {**mane, "kind": tail})
        try:
            op_hooves(spec, {"colour": op.get("hoof", HOOVES.get(kind, "charcoal"))})
        except ValueError:
            pass
        spec["subject"] = kind
    elif kind == "sheep":
        if rs.get("ear"):
            op_side_ears(spec, {"size": 0.9, "droop": 0.35, "colour": op.get("face")})
        _long_snout(spec, "sheep")
        op_wool(spec, {"colour": op.get("wool", "white"), "face": op.get("face")})
        if roles(spec).get("tail"):
            custom.op_tail(spec, {"kind": "stub"})
        try:
            op_hooves(spec, {"colour": op.get("hoof", "charcoal")})
        except ValueError:
            pass
        spec["subject"] = "sheep"
    elif kind == "goat":
        if rs.get("ear"):
            op_side_ears(spec, {"size": 1.0, "droop": 0.15})
        _long_snout(spec, "goat")
        op_horns(spec, {"kind": "goat", "colour": op.get("horn", "sand")})
        op_beard(spec, {"colour": op.get("beard") or _part(spec, host).get("colour", "main")})
        if roles(spec).get("tail"):
            custom.op_tail(spec, {"kind": "up"})
            for t in roles(spec)["tail"]:
                p = _part(spec, t)
                if "rounds" in p:
                    p["rounds"] = ["mr 6", "9", "even 2", "6"]
        try:
            op_hooves(spec, {"colour": "charcoal"})
        except ValueError:
            pass
        spec["subject"] = "goat"
    elif kind == "cow":
        cow_ears(spec, op.get("muzzle", "#f2b9ae"))
        muz, _ = _long_snout(spec, "cow")
        _part(spec, muz)["colour"] = colour_name(spec, op.get("muzzle", "#f2b9ae"))
        if op.get("horn"):
            op_horns(spec, {"kind": "cow", "colour": op["horn"]})
        if roles(spec).get("tail"):
            custom.OPS["tail"](spec, {"op": "tail", "kind": "tuft"})
        try:
            op_hooves(spec, {"colour": op.get("hoof", "charcoal")})
        except ValueError:
            pass
        spec["subject"] = "cow"
    elif kind == "pig":
        if not rs.get("muzzle"):
            custom.add_muzzle(spec)
        op_pig_snout(spec, {})
        muz = roles(spec)["muzzle"][0]                          # (in the yarn of its face, if no other is asked for)
        _part(spec, muz)["colour"] = (colour_name(spec, op["muzzle"]) if op.get("muzzle")
                                      else _part(spec, face_host(spec))["colour"])
        nostrils_follow(spec, muz)
        spec["subject"] = "pig"
        pig_ears(spec, op.get("muzzle", "#ec9aa3"))
        if roles(spec).get("tail"):
            custom.OPS["tail"](spec, {"op": "tail", "kind": "corkscrew"})
    elif kind == "guinea_pig":
        if rs.get("ear"):
            # small petal ears low on the sides of the head, folded forward a little
            M = _max(spec, host)
            w = max(8, int(round(0.2 * M / 2)) * 2)
            rt, _ = _place(spec, host, "top")
            rl, beside = _place(spec, host, "left")
            for pid in _ears(spec):
                p = _bare_ear(spec, pid)
                for key in ("preset", "kind", "max", "dish", "spoon", "hang", "bend", "colours"):
                    p.pop(key, None)
                p["rounds"] = ["mr 6", str(w), "even 1", str(w - 2)]
                p["flatten"] = 0.85
                p["end"], p["stuff"] = "open", "none"
                p["bend"] = {"deg": 35, "at": 2, "over": 2, "toward": [0, -0.3, 1]}
                for e in _entries(spec, pid):
                    for key in ("attach", "face", "sink", "seat", "front", "roll", "cup"):
                        e.pop(key, None)
                    e["at"] = {"round": round((rt + 0.66 * (rl - rt)) * 2) / 2,
                               "az": 64.0 if custom.flat_face(spec) else min(84.0, beside - 2.0)}
                    e["dir"] = [1, 0.15, 0.05]
                    e["seam"] = "flat"
        op_no_tail(spec, {})
        _long_snout(spec, "guinea")
        for f in spec.get("face", []):
            if f.get("id") == "whisker" or "whisk" in str(f.get("id", "")):
                f["_drop"] = True
        spec["face"] = [f for f in spec.get("face", []) if not f.get("_drop")]
        spec["subject"] = "guinea pig"
    elif kind == "hamster":
        if rs.get("ear"):
            custom.op_ears(spec, {"kind": "round", "size": 0.7})
            _little_round_ears(spec, 0.24 if rs.get("head") else 0.19)
        op_cheeks(spec, {"colour": op.get("cheeks")})
        if roles(spec).get("tail"):
            custom.op_tail(spec, {"kind": "stub"})
            for t in roles(spec)["tail"]:
                p = _part(spec, t)
                p["rounds"] = ["mr 6", "even 1"]
        spec["subject"] = "hamster"
    for muz in roles(spec).get("muzzle", [])[:1]:
        custom.tooth_onto(spec, host, muz)


# ------------------------------------------------------------------------------------------------ emotions
EMOTIONS = ("happy", "laughing", "sleepy", "surprised", "wink", "shy", "calm")


def _eye_items(spec, host):
    named = _names(spec)
    return [f for f in spec.get("face", []) if f.get("type") in ("safety_eye", "eye")
            and named.get(f.get("on"), f.get("on")) == host and isinstance(f.get("at"), dict)]


def _closed_eye(spec, host, f, shape, mirror):
    """An embroidered closed eye in place of a safety eye: a soft arc as wide as the eye was."""
    er, ea = float(f["at"]["round"]), float(f["at"].get("az", 25))
    size = float(f.get("size_mm", 10) if not isinstance(f.get("size_mm"), list) else f["size_mm"][0])
    c = counts(_part(spec, host)["rounds"])
    n = c[min(len(c) - 1, max(0, int(er) - 1))]
    st_mm = float(spec.get("yarn", {}).get("stitch_mm", 4.0))
    w = 0.55 * size * 360.0 / (n * st_mm)
    d = 0.32 * size / _mm(spec)
    down = 1 if _crown_at_start(spec, host) else -1
    if shape == "down":          # sleepy / content: a smile-shaped arc
        pts = [[er - down * d * 0.3, ea - w], [er + down * d * 0.6, ea], [er - down * d * 0.3, ea + w]]
    else:                        # laughing: an upturned arc
        pts = [[er + down * d * 0.5, ea - w], [er - down * d * 0.5, ea], [er + down * d * 0.5, ea + w]]
    item = {"type": "stitch", "on": f["on"], "points": [[round(a, 2), round(b, 1)] for a, b in pts],
            "colour": colour_name(spec, "black"), "thickness_mm": round(max(1.2, 0.13 * size), 1), "role": "eye_closed",
            "id": f.get("id", "eye") + "_closed"}
    if mirror:
        item["mirror"] = True
    return item


def _mouth_anchor(spec, host):
    """(piece, round, az, frame) where an open mouth goes: under the muzzle's smile, or under the head's mouth."""
    named = _names(spec)
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    best = None
    for f in spec.get("face", []):
        if f.get("type") != "stitch" or not isinstance(f.get("points"), list) or f.get("role") == "eye_closed":
            continue
        on = named.get(f.get("on"), f.get("on"))
        fid = str(f.get("id", ""))
        if not any(k in fid for k in ("smile", "mouth", "line")):
            continue
        if muz and on == muz:
            r = max(q[0] for q in f["points"])
            nm = len(counts(_part(spec, muz)["rounds"])) if "rounds" in _part(spec, muz) else 4
            rr = min(r + 0.35, 0.72 * nm)
            best = (f["on"], rr, 180.0) if not best or rr > best[1] else best
        elif on == host and best is None:
            r = max(q[0] for q in f["points"]) if _crown_at_start(spec, host) else min(q[0] for q in f["points"])
            down = 1 if _crown_at_start(spec, host) else -1
            best = (f["on"], r + down * 0.5, 0.0)
    if best:
        return best
    eyes = _eye_items(spec, host)
    if eyes:
        down = 1 if _crown_at_start(spec, host) else -1
        return (host, float(eyes[0]["at"]["round"]) + down * 4.0, 0.0)
    r, a = _place(spec, host, "front")
    return (host, r, 0.0)


def op_emotion(spec, op):
    kind = op.get("kind", "happy")
    if kind not in EMOTIONS:
        raise ValueError(f"emotion: {', '.join(EMOTIONS)} (got {kind!r})")
    host = face_host(spec)
    eyes = _eye_items(spec, host)
    k = _size_k(spec, host)
    mouth_c = colour_name(spec, op.get("colour", "#a8424a"))
    face = spec.setdefault("face", [])
    face[:] = [f for f in face if not str(f.get("id", "")).startswith("emo_")]
    if kind in ("sleepy", "laughing", "wink") and not eyes:
        raise ValueError("this toy has no safety eyes to close")
    if kind in ("sleepy", "laughing"):
        for f in eyes:
            face[face.index(f)] = _closed_eye(spec, host, f, "down" if kind == "sleepy" else "up", f.get("mirror"))
    elif kind == "wink":
        f = eyes[0]
        if f.get("mirror"):
            f.pop("mirror")
            twin = copy.deepcopy(f)
            a = abs(float(f["at"].get("az", 25)))
            f["at"]["az"] = a
            twin["at"]["az"] = -a
            twin["id"] = f.get("id", "eye") + "_R"
            face.insert(face.index(f) + 1, _closed_eye(spec, host, twin, "up", False))
        else:
            face[face.index(f)] = _closed_eye(spec, host, f, "up", False)
    elif kind == "surprised":
        for f in eyes:
            if not isinstance(f.get("size_mm"), list):
                f["size_mm"] = round(float(f.get("size_mm", 10)) * 1.12, 1)
    on, r, az = _mouth_anchor(spec, host)
    if kind in ("happy", "laughing", "wink"):
        face.append({"type": "satin", "on": on, "at": {"round": round(r, 2), "az": az},
                     "width_mm": round(7.5 * k + 1.5, 1), "height_mm": round(4.5 * k + 1, 1), "shape": "oval",
                     "colour": mouth_c, "thickness_mm": 1.2, "id": "emo_mouth"})
    elif kind == "surprised":
        for f in face:
            if f.get("type") == "stitch" and any(w in str(f.get("id", "")) for w in ("smile", "mouth")):
                f["_drop"] = True
        face[:] = [f for f in face if not f.get("_drop")]
        face.append({"type": "satin", "on": on, "at": {"round": round(r, 2), "az": az},
                     "width_mm": round(4.0 * k + 1, 1), "height_mm": round(4.6 * k + 1, 1), "shape": "oval",
                     "colour": mouth_c, "thickness_mm": 1.2, "id": "emo_mouth"})
    elif kind == "shy":
        for f in face:
            if f.get("type") == "blush":
                f["size_mm"] = round(float(f.get("size_mm", 10)) * 1.35, 1)
                f["strength"] = min(1.0, float(f.get("strength", 0.6)) + 0.3)
        for f in eyes:
            if not isinstance(f.get("size_mm"), list):
                f["size_mm"] = round(float(f.get("size_mm", 10)) * 0.9, 1)
    if kind in ("laughing", "happy", "shy") and not any(f.get("type") == "blush" for f in face):
        pass


# ------------------------------------------------------------------------------------------------ accessories
ACCESSORIES = ("bell_collar", "collar", "scarf", "bandana", "flower", "crown", "sprout", "carrot", "heart",
               "strawberry", "santa_hat", "glasses", "backpack", "bow")


def op_accessory(spec, op):
    kind = op.get("kind")
    if kind not in ACCESSORIES:
        raise ValueError(f"accessory: {', '.join(ACCESSORIES)} (got {kind!r})")
    host = face_host(spec)
    body = body_of(spec)
    defaults = {"bell_collar": "#c8423b", "collar": "#c8423b", "scarf": "#c8423b", "bandana": "#c8423b",
                "bow": "#f09aa8", "backpack": "#4b83c3"}
    colour = op.get("colour") or defaults.get(kind)
    colour = colour_name(spec, colour) if colour else None
    neck = kind in ("bell_collar", "collar", "scarf", "bandana")
    if neck or kind == "bow":
        for pid in [p["id"] for p in spec["parts"] if p["id"] == "bow"]:
            _remove_part(spec, pid)
    if kind == "bow":
        part = {"id": "bow", "preset": "bow", "colour": colour or "pink", "where": "ear_L"}
        entry = {"part": "bow", "on": host}
    elif neck:                                  # (on a toy in one piece the preset finds the place under its face)
        if kind in ("bell_collar", "collar"):
            part = {"id": "collar", "preset": "collar", "rows": 1, "colour": colour or "red"}
            if kind == "bell_collar":
                part["charm"] = {"kind": "bell", "colour": "gold"}
        elif kind == "scarf":
            part = {"id": "scarf", "preset": "scarf", "colour": colour or "red", "stripe": op.get("stripe", "cream")}
        else:
            part = {"id": "bandana", "preset": "bandana", "colour": colour or "red"}
        entry = {"part": part["id"], "on": body or host, "at": {"round": "end"}}
    elif kind in ("flower", "crown", "sprout"):
        part = {"id": "ornament", "preset": "head_top", "kind": kind}
        if colour:
            part["colour"] = colour
        entry = {"part": "ornament", "on": host}
    elif kind in ("carrot", "heart", "strawberry"):
        if holder(spec):
            op_hold(spec, op)
            return
        part = {"id": "prop", "preset": "held_prop", "kind": kind}
        entry = {"part": "prop", "on": body or host}
    elif kind in ("bucket_hat", "santa_hat"):
        part = {"id": "hat", "preset": "hat", "kind": kind.split("_")[0]}
        if colour:
            part["colour"] = colour
        entry = {"part": "hat", "on": host}
    elif kind == "glasses":
        part = {"id": "glasses", "preset": "glasses", "kind": "round"}
        entry = {"part": "glasses", "on": host}
    else:
        part = {"id": "backpack", "preset": "backpack", "colour": colour or "blue"}
        entry = {"part": "backpack", "on": body or host}
    _add_part(spec, part, entry)


def op_lop_ears(spec, op):
    """Rabbit lop ears from the engine's own lop construction (hangs over the head by its weight)."""
    rs = roles(spec)
    if not rs.get("ear"):
        raise ValueError("this toy has no ears")
    for pid in _ears(spec):
        p = _bare_ear(spec, pid)
        inner = op.get("inner") or next((z.get("colour") for z in p.get("colours", []) if z.get("inner")), None)
        keep = {k: p[k] for k in ("id", "colour", "name_ru", "name_en") if k in p}
        p.clear(); p.update(keep)
        p.update({"preset": "ear", "kind": "lop"})
        if op.get("size"):
            p["max"] = None
        if inner:
            p["inner"] = inner
        if op.get("colour"):
            p["colour"] = colour_name(spec, op["colour"])
        p.pop("max", None)
        for e in _entries(spec, pid):
            for key in ("dir", "front", "seam", "seam_line", "attach", "face", "sink", "seat", "roll", "bend_toward"):
                e.pop(key, None)
            custom.beside_the_eyes(spec, e)
    _off_the_floor(spec, _ears(spec))


LOP_LEAST, LOP_MOST = 9, 0.6   # the shortest lop ear (rounds) and the longest (a share of the toy's height)


def _off_the_floor(spec, ears):
    """Lop ears end above the floor the toy sits on: made to reach a chin they stood a mochi bunny on its ears, and a tiny one's
    were longer than the bunny. How far they hang is read from the placed toy."""
    from .presets import ear_rounds
    for _ in range(3):
        toy = custom._toy(spec)
        hung = [i for i in toy.inst.values() if i.p.id in ears]
        y = np.concatenate([i.samples()[0][:, 1] for i in toy.inst.values() if i.p.id not in ears])
        rh, high = float(spec.get("yarn", {}).get("round_mm", 3.6)), float(np.ptp(y))
        short = max(y.min() + 0.14 * high - min(float(i.samples()[0][:, 1].min()) for i in hung),
                    max(len(i.p.counts) for i in hung) * rh - LOP_MOST * high)
        if short <= 0:
            return
        for pid in ears:
            c = next(i.p.counts for i in hung if i.p.id == pid)
            L = max(LOP_LEAST, len(c) - int(np.ceil(short / rh)))
            _part(spec, pid)["rounds"] = ear_rounds("lop", min(max(c), 2 * L), L)


# the yarns of a pig's nostrils, the first that stands out on its snout: rose on a pale one, plum on a deeper pink, brown on a
# ginger one, a pale pink on a dark one
NOSTRILS = ("#cd6288", "#94465a", "#5b2f2a", "#dd93a0")


def nostrils_follow(spec, muz):
    """The nostrils on a pig's snout in a yarn that stands out on it (another one that was asked for stays)."""
    from .coats import _hex, lightness
    from .colourways import alike
    snout = lightness(spec, _part(spec, muz)["colour"])
    for f in spec.get("face", []):
        if f.get("on") == muz and f.get("id") == "nostril" and any(alike(_hex(spec, f["colour"]), c, 8) for c in NOSTRILS):
            f["colour"] = colour_name(spec, next((c for c in NOSTRILS if abs(lightness(spec, c) - snout) >= 24), NOSTRILS[-1]))


def op_pig_snout(spec, op):
    """The snout the pigs of the styles have, `size` times as wide: a flat disc on a side of `length` rounds (1), two nostrils
    on the flat end, and a smile under it, or on it where the chin is too near."""
    from .stylegen.species import pig_nostrils, pig_snout
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    if not muz:
        raise ValueError("this toy has no snout piece")
    p, size = _part(spec, muz), float(op.get("size", 1.0))
    own = any(str(r).startswith("blo") for r in p["rounds"])               # (a snout already: only another size counts)
    if not own:
        p.update(rounds=pig_snout(size * _max(spec, face_host(spec))), stuff="light")
        for e in _entries(spec, muz):
            e["sink"] = 0.5
        # (a bear's nose and mouth were on it)
        spec["face"] = [f for f in spec.get("face", []) if f.get("on") != muz and f.get("id") not in ("nose", "line", "whisker")]
        spec["face"].append({"on": muz, "colour": colour_name(spec, op.get("nostril", NOSTRILS[1]))})
    elif size != 1.0:
        w = max(12, int(round(max(counts(p["rounds"])) * size / 6)) * 6)
        p["rounds"] = ["mr 6", *(str(n) for n in range(12, w + 1, 6)), f"blo {w}", "even 1"]
    if "length" in op:
        p["rounds"][-1] = f"even {int(op['length'])}"
    for f in spec["face"]:
        if f.get("on") == muz and f.get("id", "nostril") == "nostril":
            f.update(pig_nostrils(p["rounds"], spec["yarn"]["stitch_mm"]))
    _clear_snout(spec, muz)
    if not own:
        _pig_smile(spec, muz)


def _pig_smile(spec, muz):
    from .creatures import _curve, _dark
    from .facemap import Face
    from .stylegen.species import snout_smile
    face, rnd = Face(spec), spec["yarn"]["round_mm"]
    line = next((f["colour"] for f in spec["face"] if f.get("id") == "brow"), None) or _dark(spec)
    if face.chin() - face.mouth > 3 * rnd:
        _curve(spec, face, 0.78 * face.snout, face.mouth + 0.7 * rnd, 0.85 * rnd, line)
    else:
        spec["face"].append({"type": "stitch", "on": muz, "points": snout_smile(_part(spec, muz)["rounds"]), "colour": line,
                             "thickness_mm": round(max(0.8, 0.09 * face.d), 2), "id": "mouth"})


OPS = {"animal": op_animal, "mane": op_mane, "tail_fringe": op_tail_fringe, "horns": op_horns, "beard": op_beard,
       "hooves": op_hooves, "side_ears": op_side_ears, "no_tail": op_no_tail, "wool": op_wool, "coat": op_coat,
       "cheeks": op_cheeks, "emotion": op_emotion, "accessory": op_accessory, "lop_ears": op_lop_ears,
       "pig_snout": op_pig_snout}


def register():
    """Make the farm ops known to custom.apply_op and edit.apply (called on import)."""
    from . import edit
    custom.OPS.update(OPS)
    # engine ops that breed presets use but edit.apply does not list yet (muzzle length)
    missing = tuple(k for k in list(OPS) + [k for k in ("muzzle",) if k in custom.OPS] if k not in edit.CUSTOM_OPS)
    if missing:
        edit.CUSTOM_OPS = tuple(edit.CUSTOM_OPS) + missing


register()
