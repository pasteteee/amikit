"""Farm and pet animals the style classes have no species for (horse, sheep, goat, guinea pig, hamster) and the
breed features of farm and pet breeds (manes, horns, beards, wool, hooves, long hair, rosettes).

Every op is a customisation op (custom.py style: it rewrites the spec in the engine's own terms - rounds, colour
zones, fringe, parts and entries), so it goes through edit.apply and the toy is still exactly what its pattern
makes. Ops work on any style's toy: features are placed with `custom.surface_place` on the piece that carries
the face (the head, or the body of a one-piece toy), not at fixed rounds.

    {"op": "animal",  "kind": "horse" | "sheep" | "goat" | "guinea_pig" | "hamster"}
        turns the nearest base (dog, bear, mouse ...) into the animal: ears, muzzle, tail, hooves, mane, wool.
    {"op": "mane",    "colour": C, "length": 1.0, "curl": 0, "forelock": true, "neck": true}
    {"op": "horns",   "kind": "goat" | "cow" | "longhorn" | "ram" | "nubs", "colour": C, "size": 1.0}
    {"op": "beard",   "colour": C, "length": 1.0}
    {"op": "wool",    "colour": C, "face": C, "body": true, "cap": true, "curl": 240}
    {"op": "hooves",  "colour": C, "feathers": C}          feathers = Clydesdale / Shire fringe over the hoof
    {"op": "coat",    "kind": "lion" | "angora" | "long" | "rosettes" | "teddy", "colour": C, "length": 1.0}
    {"op": "side_ears", "size": 1.0, "droop": 0.3, "colour": C, "long": false}
    {"op": "cheeks",  "colour": C}                          hamster cheek pouches (two stuffed lobes)
    {"op": "no_tail"}

The site's starter applies `animal` for the asked animal (starter.FARM) and then the breed preset
(skill/breeds_farm.json).
"""
from __future__ import annotations

import copy
import re

from . import custom
from .custom import _entries, _part, colour_name, roles, surface_place
from .rounds import counts

ANIMALS = ("horse", "sheep", "goat", "guinea_pig", "hamster")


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
    at = surface_place(spec, pid, where)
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
def op_mane(spec, op):
    host = face_host(spec)
    c = colour_name(spec, op.get("colour", "brown"))
    N = n_rounds(spec, host)
    k = _size_k(spec, host) * float(op.get("length", 1.0))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    rn, _ = _place(spec, host, "nape")
    curl = float(op.get("curl", 0))
    down = 1 if rt < N / 2 else -1
    # the crest: from the forehead over the crown to the nape along the midline
    pts = []
    r0 = rf - down * 0.5
    r1 = rn + down * 2.5
    steps = 6
    for i in range(steps + 1):
        t = i / steps
        if t < 0.5:
            r = r0 + (rt - r0) * (t / 0.5)
            pts.append((r, 0.0))
        else:
            r = rt + (r1 - rt) * ((t - 0.5) / 0.5)
            pts.append((r, 180.0))
    # forehead -> crown at az 0, crown -> nape at az 180 (two lines: a line cannot jump the pole)
    _fringe(spec, host, [p for p in pts if p[1] == 0.0] + [(rt, 0.0)], count=int(10 * k + 4), length_mm=12 * k,
            colour=c, droop=0.75, curl=curl, spread=0.2, thick=3.6 * min(1.3, max(0.7, k)), seed=3, fid="forelock")
    _fringe(spec, host, [(rt, 180.0)] + [p for p in pts if p[1] == 180.0], count=int(34 * k + 8),
            length_mm=26 * k, colour=c, droop=0.95, curl=curl, spread=0.15, thick=3.6 * min(1.3, max(0.7, k)),
            seed=4, fid="mane")
    if op.get("forelock") is False:
        spec["face"] = [f for f in spec["face"] if f.get("id") != "forelock"]
    body = body_of(spec)
    if op.get("neck", True) and body and body != host:
        bN = n_rounds(spec, body)
        rb, _ = _place(spec, body, "back")
        top = bN - 1.0 if not _crown_at_start(spec, body) else 1.0
        _fringe(spec, body, [(top, 180.0), ((top + rb) / 2, 180.0)], count=int(8 * k + 3), length_mm=24 * k,
                colour=c, droop=0.85, curl=curl, spread=0.3, thick=3.2 * min(1.3, max(0.7, k)), seed=5,
                fid="mane_neck")


def op_tail_fringe(spec, op):
    """A yarn-strand tail (horse, Lionhead pom) in place of a crocheted tail."""
    rs = roles(spec)
    body = body_of(spec) or face_host(spec)
    c = colour_name(spec, op.get("colour", "brown"))
    at = None
    for t in rs.get("tail", []):
        es = _entries(spec, t)
        if es and es[0].get("on") and isinstance(es[0].get("at", {}).get("round"), (int, float)):
            at = (float(es[0]["at"]["round"]), float(es[0]["at"].get("az", 180)), _names(spec).get(es[0]["on"], es[0]["on"]))
        _remove_part(spec, t)
    if at is None:
        r, a = _place(spec, body, "rump")
        at = (r, a, body)
    r, a, on = at
    k = _size_k(spec, face_host(spec)) * float(op.get("length", 1.0))
    _fringe(spec, on, [(r - 0.6, a), (r + 0.6, a)], count=int(10 * k + 4), length_mm=46 * k, colour=c,
            droop=0.9, curl=float(op.get("curl", 15)), spread=0.12, thick=3.2 * min(1.3, max(0.7, k)), seed=7,
            fid="tail_strands")


def op_horns(spec, op):
    host = face_host(spec)
    kind = op.get("kind", "goat")
    c = colour_name(spec, op.get("colour", "cream"))
    k = _size_k(spec, host) * float(op.get("size", 1.0))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    down = 1 if rt < n_rounds(spec, host) / 2 else -1
    ids = {p["id"] for p in spec["parts"]}
    for pid in [p for p in ids if p.startswith("horn")]:
        _remove_part(spec, pid)
    L = max(3, int(round({"goat": 7, "cow": 7, "longhorn": 13, "ram": 10, "nubs": 2}[kind] * k)))
    mx = max(6, int(round({"goat": 9, "cow": 12, "longhorn": 11, "ram": 15, "nubs": 9}[kind] * k)))
    steps = ["mr 4"]
    n = 4
    while n < mx:
        n = min(mx, n + (1 if kind in ("goat", "longhorn") else 2))
        steps.append(str(n))
    if L - len(steps) > 0:
        steps.append(f"even {max(1, L - len(steps))}")
    part = {"id": "horn", "rounds": steps, "colour": c, "end": "open", "stuff": "firm"}
    if op.get("ribbed") or kind == "ram":
        part["rounds"] = steps[:1] + [("blo " + s if i % 2 and s.isdigit() else s) for i, s in enumerate(steps[1:])]
    r_h = rt + down * 0.35 * abs(rf - rt)
    if kind == "goat":
        part["bend"] = {"deg": 55, "at": max(2, round(len(counts(steps)) * 0.45)), "over": 3, "toward": [0, -0.2, -1]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 22}, "dir": [0.25, 1, -0.2],
                 "mirror": True}
    elif kind == "nubs":
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 24}, "dir": [0.3, 1, 0.1],
                 "mirror": True}
    elif kind == "cow":
        part["bend"] = {"deg": 60, "at": max(2, round(len(counts(steps)) * 0.5)), "over": 3, "toward": [0, 1, 0]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 45},
                 "dir": [1, 0.45, 0.05], "mirror": True}
    elif kind == "longhorn":
        part["bend"] = {"deg": 45, "at": max(3, round(len(counts(steps)) * 0.6)), "over": 4, "toward": [0, 1, 0.3]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h + down * 0.5, 1), "az": 52},
                 "dir": [1, 0.15, 0.0], "mirror": True}
    else:  # ram: a horn curled down around the ear
        part["bend"] = {"deg": 260, "at": 2, "over": max(4, len(counts(steps)) - 3), "toward": [0, -1, 0.6]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h + down * 1.5, 1), "az": 55},
                 "dir": [0.6, 0.8, -0.3], "mirror": True}
    _ru_name(part, "рожки", "horn")
    _add_part(spec, part, entry)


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


def op_hooves(spec, op):
    c = colour_name(spec, op.get("colour", "charcoal"))
    rs = roles(spec)
    legs = rs.get("hind_leg", []) + rs.get("front_leg", [])
    if not legs:
        raise ValueError("this toy has no legs for hooves")
    for pid in legs:
        p = _part(spec, pid)
        if "rounds" not in p:
            continue
        n = len(counts(p["rounds"]))
        h = 2 if n >= 4 else 1
        zones = [z for z in p.get("colours", []) if z.get("id") != "hoof"]
        zones.append({"rounds": [1, h], "colour": c, "id": "hoof"})
        p["colours"] = zones
        if op.get("feathers"):
            fc = colour_name(spec, op["feathers"])
            spec["face"] = [f for f in spec.get("face", []) if f.get("id") != f"feather_{pid}"]
            spec["face"].append({"type": "fringe", "on": pid, "points": [[h + 0.6, 0], [h + 0.6, 120], [h + 0.6, 240],
                                                                        [h + 0.6, 359]],
                                 "count": 12, "length_mm": 12 * (_mm(spec) / 3.6), "colours": [fc], "droop": 1.0,
                                 "curl": 0, "spread": 0.3, "seed": 11, "id": f"feather_{pid}"})


def op_side_ears(spec, op):
    """Ears that stick out sideways and a little down (sheep, goats, calves), or long hanging ones (Nubian)."""
    rs = roles(spec)
    if not rs.get("ear"):
        raise ValueError("this toy has no ears")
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
        _part(spec, pid)["rounds"] = list(steps)
    re_, _ = _place(spec, host, "left")
    rt, _ = _place(spec, host, "top")
    for pid in _ears(spec):
        p = _part(spec, pid)
        n = len(counts(p["rounds"]))
        p.pop("spoon", None); p.pop("bend", None); p.pop("hang", None)
        p["flatten"] = 0.8
        if op.get("long"):
            p["bend"] = {"deg": 95, "at": 2, "over": 3, "toward": [0, -1, 0.15]}
        for e in _entries(spec, pid):
            for key in ("seam", "front", "attach", "face", "sink", "roll", "bend_toward", "seat"):
                e.pop(key, None)
            r = rt + 0.62 * (re_ - rt)
            e["at"] = {"round": round(r * 2) / 2, "az": 86}
            droop = float(op.get("droop", 0.3))
            e["dir"] = [1, -droop, 0.25] if not op.get("long") else [1, 0.2, 0.1]
            e["front"] = [0, 0.3, 1]
            e["seam"] = "flat"
            e["mirror"] = True
        if op.get("colour"):
            p["colour"] = colour_name(spec, op["colour"])


def op_no_tail(spec, op):
    for t in roles(spec).get("tail", []):
        _remove_part(spec, t)


def op_wool(spec, op):
    """Sheep wool: curled yarn locks on the crown and popcorn rounds on the body; the face keeps a smooth fabric."""
    host = face_host(spec)
    wc = colour_name(spec, op.get("colour", "white"))
    k = _size_k(spec, host)
    curl = float(op.get("curl", 240))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    rn, _ = _place(spec, host, "nape")
    N = n_rounds(spec, host)
    down = 1 if rt < N / 2 else -1
    if op.get("face"):
        fc = colour_name(spec, op["face"])
        hp = _part(spec, host)
        hp["colour"] = fc
        dark = custom._lab(spec.get("colours", {}).get(fc, "#151313") if fc != "black" else "#151313")[0] < 35
        for pid in _ears(spec):
            _part(spec, pid)["colour"] = fc
            if dark:   # black-faced breeds (Suffolk, Valais) have black ears inside too
                for z in _part(spec, pid).get("colours", []):
                    if z.get("inner"):
                        z["colour"] = colour_name(spec, "#5a5250")
        for pid in roles(spec).get("muzzle", []):
            _part(spec, pid)["colour"] = colour_name(spec, "#4a4442") if dark else fc
            if dark:
                for f in spec.get("face", []):
                    if f.get("on") == pid and f.get("id") in ("nostril", "smile"):
                        f["colour"] = colour_name(spec, "#c9b8ae")
    if op.get("cap", True):
        # rows of curled locks from the forehead over the crown to the nape
        spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith("wool")]
        span = abs(rf - rt)
        rows = 4
        for i in range(rows):
            r = rt + down * (span * (0.25 + 0.75 * i / (rows - 1)))
            w = 60 + 30 * i / (rows - 1)
            _fringe(spec, host, [(r, -w), (r, 0), (r, w)], count=int((7 + 2 * i) * k + 3), length_mm=22 * k,
                    colour=wc, droop=0.05, curl=curl, spread=0.45, thick=3.8 * min(1.3, max(0.7, k)),
                    seed=20 + i, fid=f"wool_f{i}")
        back = rn + down * 1.5
        for i, r in enumerate((rt + down * 1.0, (rt + back) / 2, back)):
            _fringe(spec, host, [(r, 100), (r, 180), (r, 260)], count=int(9 * k + 3), length_mm=22 * k,
                    colour=wc, droop=0.05, curl=curl, spread=0.45, thick=3.8 * min(1.3, max(0.7, k)),
                    seed=30 + i, fid=f"wool_b{i}")
    body = body_of(spec)
    if op.get("body", True) and body and body != host:
        bp = _part(spec, body)
        bp["colour"] = wc
        bp.pop("colours", None)
        out, flip = [], 0
        for s in bp["rounds"]:
            t = s.split()
            if t[0] == "even" and len(t) == 2 and t[1].isdigit():
                for _ in range(int(t[1])):
                    out.append(f"popcorns every 3{' from 1' if flip else ''}" if len(out) % 2 == 0 else "even 1")
                    flip ^= 1 if len(out) % 2 == 1 else 0
            else:
                out.append(s)
        bp["rounds"] = out
        for pid in roles(spec).get("front_leg", []):
            p = _part(spec, pid)
            if p.get("colour") == "main" and op.get("face"):
                p["colour"] = colour_name(spec, op["face"])


def op_coat(spec, op):
    """Long hair, a lion mane, Angora fluff, rosettes or a teddy curl, as knotted strands on the coat."""
    kind = op.get("kind", "long")
    host = face_host(spec)
    c = colour_name(spec, op.get("colour") or _part(spec, host).get("colour", "main"))
    k = _size_k(spec, host) * float(op.get("length", 1.0))
    thick = 3.4 * min(1.3, max(0.7, k))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    rl, _ = _place(spec, host, "left")
    rc, _ = _place(spec, host, "chin")
    N = n_rounds(spec, host)
    down = 1 if rt < N / 2 else -1
    body = body_of(spec)
    if kind != "topknot":
        spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith("coat_")]
    if kind == "topknot":
        # Highland bangs: curly locks from the crown falling over the eyes
        for i, (r, w) in enumerate(((rt + down * 0.5 * abs(rf - rt), 55), (rf - down * 0.3, 70))):
            _fringe(spec, host, [(r, -w), (r, 0), (r, w)], count=int(12 * k + 4), length_mm=26 * k, colour=c,
                    droop=0.8, curl=220, spread=0.4, thick=thick * 1.1, seed=45 + i, fid=f"knot_top{i}")
        return
    if kind == "lion":
        # a ring of fluff framing the face: crown and cheeks, behind the ears
        r = rt + down * 0.6 * abs(rl - rt)
        _fringe(spec, host, [(r, -110), (r - down * 1.5, -40), (rt + down * 1.0, 0), (r - down * 1.5, 40), (r, 110)],
                count=int(34 * k + 8), length_mm=18 * k, colour=c, droop=0.15, curl=230, spread=0.5,
                thick=thick * 1.15, seed=41, fid="coat_lion")
        _fringe(spec, host, [(rl + down * 1.5, 95), (rl + down * 1.5, 180), (rl + down * 1.5, 265)],
                count=int(24 * k + 6), length_mm=18 * k, colour=c, droop=0.2, curl=230, spread=0.5,
                thick=thick * 1.15, seed=42, fid="coat_lion_b")
    elif kind in ("angora", "long", "teddy", "rosettes"):
        L = {"angora": 15, "long": 34, "teddy": 12, "rosettes": 11}[kind] * k
        curl = {"angora": 240, "long": 10, "teddy": 300, "rosettes": 280}[kind]
        droop = {"angora": 0.1, "long": 0.95, "teddy": 0.0, "rosettes": 0.3}[kind]
        cnt = {"angora": 1.3, "long": 1.0, "teddy": 0.8, "rosettes": 0.7}[kind]
        # head: crown and cheeks
        for i, r in enumerate((rt + down * 1.0, rt + down * 0.5 * abs(rl - rt), rl)):
            if kind != "long" and i == 2:
                azs = [(r, 70), (r, 125), (r, 180), (r, 235), (r, 290)]
            elif kind == "long" and i == 0:
                azs = [(r, -90), (r, 0), (r, 90)]
            else:
                azs = [(r, 60), (r, 120), (r, 180), (r, 240), (r, 300)]
            if op.get("clear_face"):
                # keep the face readable: no strands in front of the eyes and muzzle
                azs = [(r, a) for r, a in azs if 80 <= a % 360 <= 280] or [(r, 100), (r, 180), (r, 260)]
            _fringe(spec, host, azs, count=int(14 * k * cnt + 4), length_mm=L, colour=c, droop=droop, curl=curl,
                    spread=0.5, thick=thick, seed=50 + i, fid=f"coat_h{i}")
        if kind in ("angora", "teddy") :
            _fringe(spec, host, [(rc, -50), (rc, 0), (rc, 50)], count=int(8 * k * cnt + 3), length_mm=L * 0.8,
                    colour=c, droop=droop, curl=curl, spread=0.5, thick=thick, seed=56, fid="coat_chin")
        if body and body != host:
            bN = n_rounds(spec, body)
            top_first = _crown_at_start(spec, body)
            rows = (0.2, 0.45, 0.7) if kind != "long" else (0.15, 0.4)
            for i, f in enumerate(rows):
                r = (f if top_first else 1 - f) * bN
                _fringe(spec, body, [(r, 30), (r, 105), (r, 180), (r, 255), (r, 330)], count=int(16 * k * cnt + 4),
                        length_mm=L, colour=c, droop=droop, curl=curl, spread=0.5, thick=thick, seed=60 + i,
                        fid=f"coat_b{i}")


def op_cheeks(spec, op):
    host = face_host(spec)
    hc = _part(spec, host).get("colour", "main")
    hx = "#151313" if hc == "black" else spec.get("colours", {}).get(hc, "#ffffff")
    if isinstance(hx, dict):
        hx = hx.get("hex", "#ffffff")
    dark = isinstance(hx, str) and hx.startswith("#") and custom._lab(hx)[0] < 30
    c = colour_name(spec, op.get("colour") or (hc if dark else "cream"))
    k = _size_k(spec, host)
    eyes = custom._eyes(spec)
    if eyes and isinstance(eyes[0].get("at"), dict):
        er, ea = float(eyes[0]["at"]["round"]), abs(float(eyes[0]["at"].get("az", 25)))
    else:
        er, ea = _place(spec, host, "cheek_L")
    rt, _ = _place(spec, host, "top")
    down = 1 if rt < n_rounds(spec, host) / 2 else -1
    m = max(12, int(round(20 * k / 6)) * 6)
    part = _ru_name({"id": "cheek_pouch", "rounds": ["mr 6", f"inc 6 to {m}", "even 1"], "colour": c, "end": "open",
                     "stuff": "light"}, "щёчка", "cheek pouch")
    entry = {"part": "cheek_pouch", "on": host, "at": {"round": round(er + down * 3.8, 1), "az": round(ea + 22, 1)},
             "dir": [0.55, -0.2, 1], "mirror": True}
    _add_part(spec, part, entry)
    # the blush moves onto the pouch
    for f in spec.get("face", []):
        if f.get("type") == "blush" and f.get("on") == host:
            f["on"] = "cheek_pouch"
            f["at"] = {"round": 2.0, "az": 0}


def _long_snout(spec, kind):
    """Horse / goat / sheep muzzle: a wider, taller oval sewn low on the face, nostrils instead of a nose."""
    host = face_host(spec)
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    M = _max(spec, host)
    one_piece = custom.role_of(host) == "body"
    w = {"horse": 0.62, "goat": 0.46, "sheep": 0.42, "guinea": 0.40}[kind] * M * (0.7 if one_piece else 1.0)
    ch = {"horse": 6, "goat": 4, "sheep": 3, "guinea": 4}[kind]
    w = max(2 * ch + 6, int(round((w - 2 * ch) / 6)) * 6 + 2 * ch)
    rounds = [f"ch {ch}", f"inc 6 to {w}", "even 3" if kind == "horse" else "even 1"]
    colour = None
    entry = None
    if muz:
        p = _part(spec, muz)
        colour = p.get("colour")
        p["rounds"] = rounds
        p["stuff"] = "firm" if kind == "horse" else "light"
        p.pop("colours", None)
        es = _entries(spec, muz)
        entry = es[0] if es else None
    else:
        colour = colour_name(spec, "cream")
        p = _ru_name({"id": "muzzle", "rounds": rounds, "colour": colour, "end": "open", "stuff": "light"},
                     "мордочка", "muzzle")
        spec["parts"].append(p)
        r, a = _place(spec, host, "front")
        entry = {"part": "muzzle", "on": host, "at": {"round": r, "az": 0}, "dir": [0, -0.15, 1], "sink": 1}
        spec["assembly"].append(entry)
        muz = "muzzle"
    # eyes up (a long face), the muzzle just under them
    eyes = custom._eyes(spec)
    if entry is not None and eyes and isinstance(eyes[0].get("at"), dict) and eyes[0].get("on") == host:
        rt, _ = _place(spec, host, "top")
        down = 1 if rt < n_rounds(spec, host) / 2 else -1
        lift = {"horse": 2.5, "goat": 1.5, "sheep": 1.0, "guinea": 0.5}[kind] * (n_rounds(spec, host) / 26.0)
        for f in spec.get("face", []):
            if f.get("on") == host and isinstance(f.get("at"), dict) and f.get("type") in (
                    "safety_eye", "eye", "felt", "blush") or (f.get("on") == host and f.get("role") in ("eye", "glint")):
                f["at"]["round"] = round(float(f["at"]["round"]) - down * lift, 2)
            elif f.get("on") == host and "brow" in str(f.get("id", "")) and isinstance(f.get("points"), list):
                f["points"] = [[round(q[0] - down * lift, 2), q[1]] for q in f["points"]]
        er = float(eyes[0]["at"]["round"])
        n_m = len(counts(rounds))
        gap = n_m * 0.72 + 0.9
        entry["at"] = {"round": round(er + down * gap, 1), "az": 0}
        entry["dir"] = [0, -0.12, 1]
        entry.pop("applique", None)
    # nostrils + a small smile instead of the nose and mouth on the old muzzle
    n_m = len(counts(rounds))
    spec["face"] = [f for f in spec.get("face", []) if not (f.get("on") == muz and f.get("type") in ("satin", "stitch")
                                                            and f.get("role") != "eye")]
    spec["face"] = [f for f in spec["face"] if not (f.get("id") in ("nose", "mouth", "smile", "line")
                                                    and f.get("on") == host)]
    dark = colour_name(spec, "charcoal") if kind == "horse" else colour_name(spec, "chocolate")
    nr = max(1.0, n_m * (0.45 if kind == "horse" else 0.35))
    k = _size_k(spec, host)
    if kind != "guinea":
      spec["face"].append({"type": "satin", "on": muz, "at": {"round": round(nr, 1), "az": 55 if kind == "horse" else 40},
                         "width_mm": round(3.2 * k + 1, 1), "height_mm": round(4.2 * k + 1, 1), "shape": "oval",
                         "colour": dark, "mirror": True, "id": "nostril"})
    if kind in ("sheep", "guinea"):
        spec["face"].append({"type": "satin", "on": muz, "at": {"round": 1.0, "az": 0}, "width_mm": round(6 * k + 1, 1),
                             "height_mm": round(4 * k + 1, 1), "shape": "heart" if False else "oval",
                             "colour": colour_name(spec, "nose_pink"), "id": "nose"})
    a = n_m - 0.9
    spec["face"].append({"type": "stitch", "on": muz, "points": [[a, 150], [a + 0.35, 180], [a, 210]],
                         "colour": dark, "thickness_mm": 1.0, "id": "smile"})
    return muz, colour


def op_animal(spec, op):
    kind = op.get("kind")
    if kind not in ANIMALS:
        raise ValueError(f"animal: {', '.join(ANIMALS)} (got {kind!r})")
    host = face_host(spec)
    rs = roles(spec)
    if kind == "horse":
        if rs.get("ear"):
            # tall narrow leaf ears, upright and set high and close
            custom.op_ears(spec, {"kind": "pointed", "size": 0.8})
            M = _max(spec, host)
            ek = float(op.get("ears", 1.0))
            w = max(8, int(round(0.15 * M * min(ek, 1.25) / 2)) * 2)
            steps, n = ["mr 4"], 4
            while n < w:
                n = min(w, n + 2); steps.append(str(n))
            steps += [f"even {max(1, int(round(2 * M * ek * ek / 60)))}", str(w - 2)]
            rt, _ = _place(spec, host, "top")
            rl, _ = _place(spec, host, "left")
            for pid in _ears(spec):
                p = _part(spec, pid)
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
        muz, mc = _long_snout(spec, "horse")
        main = _part(spec, host).get("colour", "main")
        if op.get("muzzle"):
            _part(spec, muz)["colour"] = colour_name(spec, op["muzzle"])
        elif mc == main or mc is None:
            hexv = spec.get("colours", {}).get(main, "#888888")
            dark = isinstance(hexv, str) and hexv.startswith("#") and sum(int(hexv[i:i + 2], 16) for i in (1, 3, 5)) < 200
            _part(spec, muz)["colour"] = colour_name(spec, "grey" if dark else "cream")
        op_mane(spec, {"colour": op.get("mane", "chocolate")})
        if rs.get("tail"):
            op_tail_fringe(spec, {"colour": op.get("mane", "chocolate")})
        try:
            op_hooves(spec, {"colour": "charcoal"})
        except ValueError:
            pass
        spec["subject"] = "horse"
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
    elif kind == "guinea_pig":
        if rs.get("ear"):
            # small petal ears low on the sides of the head, folded forward a little
            M = _max(spec, host)
            w = max(8, int(round(0.2 * M / 2)) * 2)
            rt, _ = _place(spec, host, "top")
            rl, _ = _place(spec, host, "left")
            for pid in _ears(spec):
                p = _part(spec, pid)
                for key in ("preset", "kind", "max", "dish", "spoon", "hang", "bend", "colours"):
                    p.pop(key, None)
                p["rounds"] = ["mr 6", str(w), "even 1", str(w - 2)]
                p["flatten"] = 0.85
                p["end"], p["stuff"] = "open", "none"
                p["bend"] = {"deg": 35, "at": 2, "over": 2, "toward": [0, -0.3, 1]}
                for e in _entries(spec, pid):
                    for key in ("attach", "face", "sink", "seat", "front", "roll", "cup"):
                        e.pop(key, None)
                    e["at"] = {"round": round((rt + 0.66 * (rl - rt)) * 2) / 2, "az": 84}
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
        op_cheeks(spec, {"colour": op.get("cheeks")})
        if roles(spec).get("tail"):
            custom.op_tail(spec, {"kind": "stub"})
            for t in roles(spec)["tail"]:
                p = _part(spec, t)
                p["rounds"] = ["mr 6", "even 1"]
        spec["subject"] = "hamster"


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
        part = {"id": "bow", "preset": "bow", "colour": colour or "pink"}
        r, a = _place(spec, host, "top")
        rf, _ = _place(spec, host, "forehead")
        entry = {"part": "bow", "on": host, "at": {"round": round((r + rf) / 2, 1), "az": 35}}
    elif neck:
        if not body or body == host:
            raise ValueError("this toy has no neck for a collar or scarf")
        if kind in ("bell_collar", "collar"):
            part = {"id": "collar", "preset": "collar", "rows": 1, "colour": colour or "red"}
            if kind == "bell_collar":
                part["charm"] = {"kind": "bell", "colour": "gold"}
        elif kind == "scarf":
            part = {"id": "scarf", "preset": "scarf", "colour": colour or "red", "stripe": op.get("stripe", "cream")}
        else:
            part = {"id": "bandana", "preset": "bandana", "colour": colour or "red"}
        entry = {"part": part["id"], "on": body, "at": {"round": "end"}}
    elif kind in ("flower", "crown", "sprout"):
        part = {"id": "ornament", "preset": "head_top", "kind": kind}
        if colour:
            part["colour"] = colour
        entry = {"part": "ornament", "on": host}
    elif kind in ("carrot", "heart", "strawberry"):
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
        p = _part(spec, pid)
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


def op_pig_snout(spec, op):
    """A pig snout that sticks out: a flat disc on a short tube, two big nostrils on the flat end."""
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    if not muz:
        raise ValueError("this toy has no snout piece")
    p = _part(spec, muz)
    w = max(counts(p["rounds"]))
    w = max(12, int(round(w * float(op.get("size", 1.15)) / 6)) * 6)
    steps, n = ["mr 6"], 6
    while n < w:
        n = min(w, n + 6)
        steps.append(str(n))
    p["rounds"] = steps + [f"blo {w}", f"even {int(op.get('length', 3))}"]
    p["stuff"] = "firm"
    for e in _entries(spec, muz):
        e["sink"] = 0.5
    k = _size_k(spec, face_host(spec))
    for f in spec.get("face", []):
        if f.get("on") == muz and f.get("id") == "nostril":
            f["width_mm"], f["height_mm"] = round(3.4 * k, 2), round(5.2 * k, 2)
            f["at"] = {"round": round(len(steps) * 0.55, 2), "az": 90}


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
