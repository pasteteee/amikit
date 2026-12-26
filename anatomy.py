"""Body parts any animal can have: hooves, manes, horns and antlers, hair and tufted tails, tail shapes, leg and
body proportions. Every op rewrites the spec in the engine's own terms (rounds, colour zones, fringe items, parts
and assembly entries), so the toy is still exactly what its written pattern makes and no new spec keys appear.

Ops (customisation ops, registered into custom.OPS / edit.CUSTOM_OPS on import):

    {"op": "hooves", "colour": C, "feathers": C, "cloven": bool, "size": 1.0}
        every leg starts with a hoof: rounds in the hoof colour, a back-loop round that gives a flat sole with a
        crisp edge, a slight flare; a paw's toe bulb and toe stitches go. `cloven` (cows, goats, sheep, pigs, deer;
        default from the animal) embroiders the split at the front. `feathers` = Clydesdale / Shire hair over the
        hoof (brushed strands round the fetlock).
    {"op": "mane", "colour": C, "length": 1.0, "curl": 0, "forelock": true, "neck": true}
        of yarn strands; with "kind": "curls" of crocheted corkscrew curls, laid to the toy's left from the crown down the
        nape and, as its `forelock`, from the crown to the eye ("colours": [C, ...] = in turn in these: a unicorn's).
    {"op": "horns", "kind": "goat" | "cow" | "longhorn" | "ram" | "nubs", "colour": C, "size": 1.0}
    {"op": "tail_fringe", "colour": C, "length": 1.0, "curl": 15}
        a yarn-strand tail (horse, Lionhead pom) in place of a crocheted tail; with "kind": "curls" a bunch of the mane's curls.

The op names and arguments of hooves / mane / horns / tail_fringe are the ones farm.py introduced (farm breed
presets use them); farm.py imports them from here.
"""
from __future__ import annotations

import copy
import re
from collections import Counter

import numpy as np

from . import custom
from .custom import _entries, _part, colour_name, roles
from .rounds import counts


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
    b = [p for p in roles(spec).get("body", []) if not p.startswith("baby")]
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
    spec.clear()
    spec.update(new)


def _order_assembly(spec):
    """Parents before children (stable): entries whose parent is placed later move after it."""
    todo = list(spec.get("assembly", []))
    placed, out = set(), []
    while todo:
        rest = []
        for e in todo:
            if not e.get("on") or e["on"] in placed:
                out.append(e)
                placed.add(e.get("name", e["part"]))
                placed.add(e["part"])
            else:
                rest.append(e)
        if len(rest) == len(todo):          # an unknown parent: leave the rest as it was (the build reports it)
            out += rest
            break
        todo = rest
    spec["assembly"] = out


def _add_part(spec, part, entry):
    if part["id"] in {p["id"] for p in spec["parts"]}:
        _remove_part(spec, part["id"])
    spec["parts"].append(part)
    spec.setdefault("assembly", []).append(entry)


# brushed-out yarn (a fan of soft fibres; the pattern says to brush the strands) per kind of fringe, by id prefix
BRUSHED = {"mane": 0.7, "forelock": 0.7, "coat_": 0.85, "knot_": 0.8, "wool": 0.65, "beard": 0.6, "tail": 0.6,
           "feather": 0.8}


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


def _crown_at_start(spec, host) -> bool:
    r_top, _ = _place(spec, host, "top")
    return r_top < 0.5 * n_rounds(spec, host)


def _size_k(spec, host) -> float:
    """Feature scale: 1.0 on a 60-st chibi head in DK."""
    return (_max(spec, host) / 60.0) * (_mm(spec) / 3.6)


def _ru_name(part, ru, en):
    part["name_ru"], part["name_en"] = ru, en
    return part


def _words(spec) -> str:
    st = spec.get("starter") or {}
    return " ".join(str(x) for x in (spec.get("subject"), spec.get("name"), spec.get("title"), st.get("species"),
                                     st.get("breed")) if x).lower().replace("_", " ")


def _is_dark(spec, cname) -> bool:
    hx = PALETTE_HEX.get(cname) or spec.get("colours", {}).get(cname)
    if isinstance(hx, dict):
        hx = hx.get("hex")
    if not (isinstance(hx, str) and hx.startswith("#")):
        return cname in ("black", "charcoal", "chocolate", "dark")
    return custom._lab(hx)[0] < 38


PALETTE_HEX = {k: v[0] for k, v in custom.PALETTE.items()}


def _steps(c, blo=()):
    """Counts (round 1 = a magic ring) -> steps; runs of equal rounds become "even k"; `blo` = round indices
    (from 0) worked in back loops only."""
    out, i = [f"mr {c[0]}"], 1
    while i < len(c):
        if i in blo:
            out.append(f"blo {c[i]}")
            i += 1
        elif c[i] == c[i - 1]:
            k = 1
            while i + k < len(c) and c[i + k] == c[i] and (i + k) not in blo:
                k += 1
            out.append(f"even {k}")
            i += k
        else:
            out.append(str(c[i]))
            i += 1
    assert counts(out) == list(c), (out, c)
    return out


# ------------------------------------------------------------------------------------------------ manes, horns, hair tails
def _neck(spec):
    return "neck" if "neck" in {p["id"] for p in spec["parts"]} else None


def op_mane(spec, op):
    """A mane. kind `horse` (default): a forelock and a crest of strands from the crown down the back of the neck,
    falling to the sides; `upright` (Fjord, zebra, Przewalski, a hogged mane): a short stiff brush standing up
    along the crest, no forelock; `lion`: long thick fur all over the head but the open face; `curls`: crocheted curls
    laid to one side (a unicorn's), in turn in the `colours`."""
    kind = op.get("kind", "upright" if op.get("upright") else "curls" if _has_curls(spec, "mane") else "horse")
    if kind not in ("horse", "upright", "lion", "curls"):
        raise ValueError(f"mane kind: horse, upright, lion, curls (got {kind!r})")
    host = face_host(spec)
    c = colour_name(spec, op.get("colour", (op.get("colours") or ["brown"])[0]))
    N = n_rounds(spec, host)
    k = _size_k(spec, host) * float(op.get("length", 1.0))
    thick = 3.6 * min(1.3, max(0.7, k))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    rn, back = _place(spec, host, "nape")                  # (behind the crown: az 180, on a lying toy still its top)
    curl = float(op.get("curl", 0))
    down = 1 if rt < N / 2 else -1
    for fid in ("forelock", "mane", "mane_neck", "mane_ruff"):
        spec["face"] = [f for f in spec.get("face", []) if f.get("id") != fid]
    if kind == "lion":
        _lion_mane(spec, host, c, float(op.get("length", 1.0)))
        return
    for pid in filter(None, (host, _neck(spec))):          # (another mane takes the lion's off)
        p = _part(spec, pid)
        if any(z.get("id") == "mane" for z in p.get("colours", [])):
            p["colours"] = [z for z in p["colours"] if z.get("id") not in ("mane", "mane_face")]
            p.pop("fluff", None)
    if kind == "curls":
        _curly_mane(spec, host, _curl_colours(spec, op), float(op.get("length", 1.0)), op.get("forelock", True) is not False)
        return
    upright = kind == "upright"
    # the crest: from the forehead over the crown to the nape along the midline
    pts = []
    r0 = rf - down * 0.5
    r1 = rn + down * 2.5
    steps = 6
    for i in range(steps + 1):
        t = i / steps
        if t < 0.5:
            pts.append((r0 + (rt - r0) * (t / 0.5), 0.0))
        else:
            pts.append((rt + (r1 - rt) * ((t - 0.5) / 0.5), back))
    # forehead -> crown at az 0, crown -> nape at az 180 (two lines: a line cannot jump the pole)
    if not upright and op.get("forelock", True) is not False:
        _fringe(spec, host, pts[:steps // 2] + [(rt, 0.0)], count=int(10 * k + 4),
                length_mm=12 * k, colour=c, droop=0.75, curl=curl, spread=0.2, thick=thick, seed=3, fid="forelock")
    head_pts = [(rt, back)] + pts[steps // 2:]
    if upright:
        # a hogged / upright mane: short strands brushed straight up from the crest (no gravity)
        _fringe(spec, host, head_pts, count=int(30 * k + 8), length_mm=11 * k, colour=c, droop=0.0, curl=0,
                spread=0.08, thick=thick * 1.15, seed=4, fid="mane", brushed=0.35)
    else:
        _fringe(spec, host, head_pts, count=int(34 * k + 8), length_mm=26 * k, colour=c, droop=0.95, curl=curl,
                spread=0.15, thick=thick, seed=4, fid="mane")
    if op.get("neck", True) is False:
        return
    neck = _neck(spec)
    body = body_of(spec)
    if neck:
        # a standing toy: the crest runs down the back of the neck to the withers
        nN = n_rounds(spec, neck)
        line = [(1.3 + (nN - 2.0) * i / 6, 180.0) for i in range(7)]
        if upright:
            _fringe(spec, neck, line, count=int(34 * k + 8), length_mm=12 * k, colour=c, droop=0.0, curl=0,
                    spread=0.08, thick=thick * 1.15, seed=5, fid="mane_neck", brushed=0.35)
        else:
            _fringe(spec, neck, line, count=int(40 * k + 10), length_mm=24 * k, colour=c, droop=0.9, curl=curl,
                    spread=0.25, thick=thick, seed=5, fid="mane_neck")
    elif body and body != host:
        bN = n_rounds(spec, body)
        seat = next((e["at"]["round"] for e in _entries(spec, host) if isinstance((e.get("at") or {}).get("round"), (int, float))),
                    0.72 * bN)
        if custom.lying(spec):                             # (along the back of a sleeper, from behind its head)
            line = [(seat - 0.2 * bN, 0.0), (0.36 * bN, 0.0)]
        else:
            top = bN - 1.0 if not _crown_at_start(spec, body) else 1.0
            line = [(top, 180.0), ((top + _place(spec, body, "back")[0]) / 2, 180.0)]
        _fringe(spec, body, line, count=int(8 * k + 3),
                length_mm=(12 if upright else 24) * k, colour=c, droop=0.0 if upright else 0.85, curl=curl,
                spread=0.3, thick=thick, seed=5, fid="mane_neck", brushed=0.35 if upright else None)


def _has_curls(spec, fid) -> bool:
    """Is this hair of the toy made of crocheted curls? (So it stays when only its colour is changed.)"""
    return any(f.get("id") == fid and f.get("ringlet") for f in spec.get("face", []))


def _curl_colours(spec, op):
    return [colour_name(spec, q) for q in op.get("colours") or [op.get("colour", "brown")]]


def _curls(spec, on, points, *, count, length_mm, across, colours, fall, fid, seed):
    """A row of crocheted curls sewn on by one end (toy._ringlets)."""
    spec["face"] = [f for f in spec.get("face", []) if f.get("id") != fid]
    line = [[round(float(r), 2), round(float(a), 1)] for r, a in points]
    spec["face"].append({"type": "fringe", "on": on, "points": line, "count": int(count),
                         "length_mm": round(length_mm), "ringlet": round(2 * across) / 2, "colours": colours, "fall": fall,
                         "spread": 0.12, "seed": seed, "id": fid})


def _curly_mane(spec, host, colours, length, forelock=True):
    """Crocheted curls: a `forelock` from beside the crown, which ends over the eye, and a crest from the crown down the nape, all
    laid to the toy's left."""
    from . import coats
    from .birds import _inst
    from .creatures import _beside
    y = spec.get("yarn", {})
    D = _max(spec, host) * float(y.get("stitch_mm", 4.0)) / np.pi
    across = min(2.8 * float(y.get("stitch_mm", 4.0)), 0.165 * D)

    def line(*ways):
        seats = (_beside(spec, host, np.array(d) / np.linalg.norm(d)) for d in ways)
        return [(q["round"], q["az"]) for q in seats]

    how = dict(across=across, colours=colours, fall="left")
    brow, room = line((0.22, 0.95, 0.5), (0.75, 0.75, 0.3)), 0.45 * D * length
    eye = next(iter(coats.eye_items(spec)), None)
    if eye:
        at, inst = coats._at(eye), _inst(spec, host)
        gap = np.linalg.norm(inst.point(*brow[0])[0] - inst.point(at[0], abs(at[1]))[0])
        room = max(0.2 * D, min(room, float(gap) - 0.5 * custom._eye_d(spec) - 0.4 * across))
    if forelock and "_snack" not in spec:                  # (it hung over the butter on a slice of toast)
        _curls(spec, host, brow, count=3, length_mm=room, fid="forelock", seed=3, **how)
    _curls(spec, host, line((0.4, 1.0, -0.12), (0.4, 0.8, -0.6), (0.3, 0.4, -0.9), (0.2, 0.0, -1.0)),
           count=int(np.clip(round(0.95 * D / across), 4, 8)), length_mm=0.8 * D * length, fid="mane", seed=4, **how)


def _pile(spec, pid, length, only=None, rounds=None, **how):
    """Hair on a piece: brushed out of it, or a strand of fur yarn held along with the yarn of the stitches `only` (in
    these colours) or `rounds`."""
    fluff = {"amount": 1.0, "length_mm": round(float(length), 1), **how}
    if only:
        fluff["only"] = list(only)
    if rounds:
        fluff["rounds"] = [int(r) for r in rounds]
    _part(spec, pid)["fluff"] = fluff


def _open_face(spec, above, beside, below):
    """The open face in a coat that covers the rest of the head: the outline (a colour zone's `shape`) of an oval round
    the eyes, the nose and the mouth. How far it goes over the eyes, to each side of the middle and under the mouth is
    given in halves of the distance between the eyes."""
    from .facemap import Face
    face = Face(spec)
    top, bottom = -above * face.u, face.mouth + below * face.u
    t = np.arange(16) * np.pi / 8
    return face.outline(np.stack([beside * face.u * np.sin(t), 0.5 * (top + bottom) - 0.5 * (bottom - top) * np.cos(t)], 1))


def _lion_mane(spec, host, c, length):
    """A lion's mane: the head worked in the mane's colour with a strand of fur yarn, all but the open face; on a toy
    worked in one piece it reaches down to the chin all round, on a standing one it covers the neck."""
    p = _part(spec, host)
    window = _open_face(spec, 1.25, 2.05, 0.9)
    N = n_rounds(spec, host)
    rows, turns = [r for r, _ in window], [az for _, az in window]
    D = _max(spec, host) * float(spec.get("yarn", {}).get("stitch_mm", 4.0)) / 3.14159
    if host != body_of(spec):
        rounds = [1, N]
    elif max(turns) - min(turns) >= 360.0:                         # (a loaf: its rounds run round the face)
        wide = 0.3 * D / float(spec.get("yarn", {}).get("round_mm", 3.6))
        rounds = [1, int(max(rows) + wide)] if min(rows) <= 0 else [int(min(rows) - wide), N]
    else:
        rounds = [1, int(round(max(rows) + 0.5))] if _crown_at_start(spec, host) else [int(round(min(rows) - 0.5)), N]
    coat = p.get("colour", "main")
    p["colours"] = [{"rounds": rounds, "colour": c, "id": "mane"}, {"shape": window, "colour": coat, "id": "mane_face"}] + \
                   [z for z in p.get("colours", []) if z.get("id") not in ("mane", "mane_face")]
    hair = dict(only=[c], lift=0.7, droop=0.2, density=1.5)
    _pile(spec, host, 0.22 * D * length, **hair)
    neck = _neck(spec)
    if neck:
        _part(spec, neck)["colours"] = [{"rounds": [1, n_rounds(spec, neck)], "colour": c, "id": "mane"}]
        _pile(spec, neck, 0.26 * D * length, **hair)


def op_tail_fringe(spec, op):
    """A tail of yarn strands (horse, Lionhead pom) or, kind `curls`, of crocheted curls in place of a crocheted tail."""
    kind = op.get("kind", "curls" if _has_curls(spec, "tail_strands") else "strands")
    if kind not in ("strands", "curls"):
        raise ValueError(f"tail_fringe kind: strands, curls (got {kind!r})")
    rs, body = roles(spec), body_of(spec) or face_host(spec)
    at = None
    for t in rs.get("tail", []):
        es = _entries(spec, t)
        if es and es[0].get("on") and isinstance(es[0].get("at", {}).get("round"), (int, float)):
            at = (float(es[0]["at"]["round"]), float(es[0]["at"].get("az", 180)), _names(spec).get(es[0]["on"], es[0]["on"]))
        _remove_part(spec, t)
    worn = next((f for f in spec.get("face", []) if f.get("id") == "tail_strands"), None)
    if at is None and worn:                                # (another tail of strands stays where this one is)
        at = (*np.mean(worn["points"], axis=0).tolist(), worn["on"])
    if at is None:
        r, a = _place(spec, body, "rump")
        at = (r, a, body)
    r, a, on = at
    k = _size_k(spec, face_host(spec)) * float(op.get("length", 1.0))
    if kind == "curls":                                    # (crocheted, like the mane's)
        y = spec.get("yarn", {})
        D = _max(spec, on) * float(y.get("stitch_mm", 4.0)) / np.pi
        across = min(2.8 * float(y.get("stitch_mm", 4.0)), 0.18 * D)
        turn = np.degrees(across / D)                      # (half a curl to either side of the middle)
        _curls(spec, on, [(r, a - 2 * turn), (r, a + 2 * turn)], count=3, length_mm=0.55 * D * float(op.get("length", 1.0)),
               across=across, colours=_curl_colours(spec, op), fall="back", fid="tail_strands", seed=7)
        return
    _fringe(spec, on, [(r - 0.6, a), (r + 0.6, a)], count=int(10 * k + 4), length_mm=46 * k,
            colour=colour_name(spec, op.get("colour", "brown")), droop=0.9, curl=float(op.get("curl", 15)), spread=0.12,
            thick=3.2 * min(1.3, max(0.7, k)), seed=7, fid="tail_strands")


HORN_KINDS = ("goat", "cow", "longhorn", "ram", "nubs", "spiral", "buffalo", "unicorn", "antlers", "reindeer",
              "moose", "ossicones")


def _horn_counts(L, base, tip=4):
    """A horn worked from its tip (round 1) to the open base: a smooth taper (the curve of a real horn), never more
    than +6 a round."""
    L = max(3, int(L))
    c = [tip]
    for i in range(1, L):
        want = tip + (base - tip) * (i / (L - 1)) ** 0.75
        c.append(int(max(c[-1], min(c[-1] + 6, 2 * c[-1], round(want)))))
    return c


def _horn_steps(c, ribbed=False):
    out = [f"mr {c[0]}"]
    for i, n in enumerate(c[1:], start=1):
        out.append(f"blo {n}" if ribbed and i % 2 == 0 else str(n))
    assert counts(out) == list(c)
    return out


def _horns_mammal(spec, op):
    """Horns or antlers on the head. kind:
      goat (back-swept), cow (short, out and up), longhorn (wide, out to the sides, tips up), buffalo (a crescent
      sweeping back), nubs (calves), ram (thick ribbed horns coiled round the ear), spiral (long corkscrew horns:
      Jacob / Racka sheep, markhor, kudu), unicorn (one ribbed horn on the forehead), ossicones (giraffe: short
      knobbed stalks), antlers (deer: a beam with tines), reindeer (long beams curving forward, more tines),
      moose (a flat palm with points). `size` scales, `colour`, `tip` (tip colour; longhorns and buffalo get
      dark tips unless `tip` is false)."""
    host = face_host(spec)
    kind = op.get("kind", "goat")
    if kind not in HORN_KINDS:
        raise ValueError(f"horns kind: {', '.join(HORN_KINDS)} (got {kind!r})")
    default = {"antlers": "tan", "reindeer": "tan", "moose": "sand", "ossicones": None}.get(kind, "cream")
    c = colour_name(spec, op.get("colour") or default or _part(spec, host).get("colour", "main"))
    k = _size_k(spec, host) * float(op.get("size", 1.0))
    rt, _ = _place(spec, host, "top")
    rf, _ = _place(spec, host, "forehead")
    rl, _ = _place(spec, host, "left")
    down = 1 if rt < n_rounds(spec, host) / 2 else -1
    for pid in [p["id"] for p in spec["parts"] if p["id"].startswith(("horn", "antler", "ossicone"))]:
        if pid in {p["id"] for p in spec["parts"]}:
            _remove_part(spec, pid)
    r_h = rt + down * 0.35 * abs(rf - rt)
    k_mm, k = k, k * 3.6 / _mm(spec)                        # (in stitches and rounds: a thick yarn's are bigger, not more)
    if kind in ("antlers", "reindeer", "moose"):
        _antlers(spec, host, kind, c, k, rt, rl, down)
        return
    if kind == "ossicones":
        L = max(4, int(round(6 * k)))
        w = max(6, int(round(8 * k / 2)) * 2)
        knob = max(w + 2, int(round(w * 1.5)))
        ball = [6] + list(range(12, knob, 6)) + [knob, knob]
        tipc = colour_name(spec, op.get("tip", "chocolate"))
        part = {"id": "ossicone", "rounds": _steps(ball + [w] * max(3, L - len(ball))), "colour": c,
                "colours": [{"rounds": [1, len(ball)], "colour": tipc, "id": "knob"}], "end": "open", "stuff": "firm"}
        _ru_name(part, "оссиконы", "ossicone")
        _add_part(spec, part, {"part": "ossicone", "on": host, "at": {"round": round(r_h, 1), "az": 26},
                               "dir": [0.28, 1, -0.2], "mirror": True})
        return
    y = spec.get("yarn", {})
    kl = (_max(spec, host) * float(y.get("stitch_mm", 4.0)) / 3.14159 / float(y.get("round_mm", 3.6)) / 21.2
          * float(op.get("size", 1.0)))                     # lengths in rounds follow the head's size in rounds
    L = max(3, int(round({"goat": 8, "cow": 7, "longhorn": 24, "ram": 15, "nubs": 2, "spiral": 22, "buffalo": 15,
                          "unicorn": 10}[kind] * kl)))
    mx = max(6, int(round({"goat": 9, "cow": 11, "longhorn": 11, "ram": 16, "nubs": 9, "spiral": 9, "buffalo": 16,
                           "unicorn": 11}[kind] * k)))
    if kind == "unicorn":                                 # (slender in thick yarn too)
        L = max(6, L)
        mx = min(mx, L + 2)
    if kind == "nubs":
        steps = ["mr 4"]
        n = 4
        while n < mx:
            n = min(mx, n + 2)
            steps.append(str(n))
    else:
        steps = _horn_steps(_horn_counts(L, mx, tip=4 if kind != "ram" else 5),
                            ribbed=op.get("ribbed", kind in ("ram", "spiral", "unicorn")))
    part = {"id": "horn", "rounds": steps, "colour": c, "end": "open", "stuff": "firm"}
    N = len(counts(steps))
    tip = op.get("tip", "chocolate" if kind in ("longhorn", "buffalo") and not _is_dark(spec, c) else None)
    if tip:                                                  # darker tips (Texas Longhorn, Watusi, buffalo)
        part["colours"] = [{"rounds": [1, max(2, int(round(N * 0.25)))], "colour": colour_name(spec, tip),
                            "id": "horn_tip"}]
    if kind == "goat":
        part["bend"] = {"deg": 60, "at": max(2, round(N * 0.55)), "over": round(N * 0.5), "toward": [0, -0.2, -1]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 22}, "dir": [0.25, 1, -0.15],
                 "mirror": True}
    elif kind == "nubs":
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 24}, "dir": [0.3, 1, 0.1],
                 "mirror": True}
    elif kind == "cow":
        part["bend"] = {"deg": 65, "at": max(2, round(N * 0.6)), "over": round(N * 0.5), "toward": [0, 1, 0.1]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h, 1), "az": 45},
                 "dir": [1, 0.4, 0.05], "mirror": True}
    elif kind == "longhorn":
        part["bend"] = {"deg": 55, "at": max(3, round(N * 0.4)), "over": round(N * 0.35), "toward": [0, 1, 0.2]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h + down * 0.5, 1), "az": 52},
                 "dir": [1, 0.08, 0.0], "mirror": True}
    elif kind == "buffalo":
        part["bend"] = {"deg": 110, "at": max(3, round(N * 0.75)), "over": round(N * 0.7), "toward": [0, 0.35, -1]}
        entry = {"part": "horn", "on": host, "at": {"round": round(r_h + down * 0.5, 1), "az": 50},
                 "dir": [1, 0.15, 0.1], "mirror": True}
    elif kind == "ram":
        # thick ribbed horns that grow back from the crown and coil down and forward round the ear
        part["bend"] = {"deg": 380, "at": N - 1.5, "over": N - 2.5, "toward": [0, -1, 0.35], "coil": 2.0,
                        "pitch_mm": round(5.5 * k_mm, 1)}
        entry = {"part": "horn", "on": host, "at": {"round": round(rt + down * 0.55 * abs(rl - rt), 1), "az": 72},
                 "dir": [0.85, 0.55, -0.35], "mirror": True}
    elif kind == "spiral":
        # long corkscrew horns standing up and out (Jacob, Racka, markhor)
        part["bend"] = {"deg": 330, "at": N - 2.5, "over": N - 3, "toward": [1, 0, 0], "coil": 1.05,
                        "pitch_mm": round(26 * k_mm, 1)}
        entry = {"part": "horn", "on": host, "at": {"round": round(rt + down * 0.4 * abs(rl - rt), 1), "az": 50},
                 "dir": [0.6, 1, -0.2], "mirror": True}
    else:  # unicorn: one horn on the forehead
        part["colours"] = [{"rounds": [1, N], "colour": c, "id": "horn"}]
        entry = {"part": "horn", "on": host, "at": {"round": round(rt + down * 0.6 * abs(rf - rt), 1), "az": 0},
                 "dir": [0, 1, 0.5]}
    _ru_name(part, "рожки" if kind not in ("unicorn",) else "рог", "horn")
    _add_part(spec, part, entry)


def _antlers(spec, host, kind, c, k, rt, rl, down):
    """Antlers: a main beam (a thin firm tube) with tines sewn on along it; moose: a flat palm with points."""
    r_h = rt + down * 0.3 * abs(rl - rt)
    w = max(6, int(round(8 * k / 2)) * 2)
    if kind == "moose":
        beam = {"id": "antler", "rounds": _steps([6, w] + [w] * max(2, int(round(3 * k)))), "colour": c,
                "end": "open", "stuff": "firm"}
        _add_part(spec, _ru_name(beam, "рога", "antler"), {
            "part": "antler", "on": host, "at": {"round": round(r_h, 1), "az": 55}, "dir": [1, 0.35, -0.1],
            "mirror": True})
        P = max(24, int(round(42 * k / 6)) * 6)
        palm = {"id": "antler_palm", "rounds": ["mr 6", f"inc 6 to {P}", f"even {max(2, int(round(3 * k)))}",
                                                  f"{P - 6}"],
                "colour": c, "end": "open", "stuff": "light", "flatten": 0.85}
        _add_part(spec, _ru_name(palm, "лопата рогов", "antler palm"), {
            "part": "antler_palm", "on": "antler", "at": {"round": 1.5, "az": 0}, "dir": [0.7, 0.8, -0.1],
            "front": [0, 0.2, 1], "mirror": True})
        tine = {"id": "antler_tine", "rounds": ["mr 6", f"even {max(2, int(round(3 * k)))}"], "colour": c,
                "end": "open", "stuff": "firm"}
        _add_part(spec, _ru_name(tine, "отросток рогов", "antler tine"), {
            "part": "antler_tine", "on": "antler_palm", "at": {"round": 2.0, "az": 90}, "dir": [0.2, 1, 0.2],
            "mirror": True})
        return
    L = max(6, int(round((16 if kind == "reindeer" else 12) * k)))
    beam = {"id": "antler", "rounds": _steps([6] + [w] * (L - 1)), "colour": c, "end": "open", "stuff": "firm",
            "bend": {"deg": 55 if kind == "reindeer" else 35, "at": round(0.55 * L, 1), "over": round(0.5 * L, 1),
                     "toward": [0, 0.4, 1] if kind == "reindeer" else [0, 0.6, -1]}}
    _add_part(spec, _ru_name(beam, "рога", "antler"), {
        "part": "antler", "on": host, "at": {"round": round(r_h, 1), "az": 38},
        "dir": [0.55, 1, -0.35] if kind == "reindeer" else [0.5, 1, -0.15], "mirror": True})
    tl = max(2, int(round(4 * k)))
    tine = {"id": "antler_tine", "rounds": ["mr 6", f"even {tl}"], "colour": c, "end": "open", "stuff": "firm"}
    _ru_name(tine, "отросток рогов", "antler tine")
    spec["parts"].append(tine)
    spots = ((0.62, 0, [0.2, 0.8, 1]), (0.32, 20, [0.3, 1, 0.6])) if kind == "antlers" else (
        (0.8, 0, [0.1, 0.4, 1]), (0.5, 10, [0.2, 1, 0.8]), (0.25, 30, [0.4, 1, 0.3]))
    for i, (t, az, d) in enumerate(spots):
        spec["assembly"].append({"part": "antler_tine", "name": f"antler_tine{i}", "on": "antler",
                                 "at": {"round": round(t * L, 1), "az": az}, "dir": d, "mirror": True})


# ------------------------------------------------------------------------------------------------ hooves
HORSE_WORDS = ("horse", "pony", "donkey", "zebra", "mule", "foal", "unicorn")
CLOVEN_WORDS = ("cow", "calf", "bull", "ox", "cattle", "goat", "sheep", "lamb", "ram", "pig", "piglet", "deer",
                "fawn", "reindeer", "moose", "elk", "bison", "buffalo", "yak", "antelope", "gazelle", "giraffe",
                "camel", "llama", "alpaca", "boar")


def _cloven_default(spec) -> bool:
    w = " " + _words(spec) + " "
    if any(f" {k}" in w for k in HORSE_WORDS):
        return False
    return any(f" {k}" in w for k in CLOVEN_WORDS)


def _legs(spec):
    rs = roles(spec)
    return [pid for pid in rs.get("front_leg", []) + rs.get("hind_leg", [])
            if "rounds" in _part(spec, pid) and str(_part(spec, pid)["rounds"][0]).startswith("mr")]


def hoof_counts(c, size=1.0):
    """A leg's counts (round 1 = the tip of the foot) -> (new counts, index of the back-loop sole round, hoof
    rounds). The paw (a wide toe bulb narrowing to the leg) becomes a hoof as wide as the leg plus a slight flare;
    the leg above keeps its rounds; the piece keeps its length where the foot allows."""
    n = len(c)
    look = max(2, int(0.7 * n))
    w = max(range(look), key=lambda i: (c[i], -i))
    # a toe bulb: the count drops clearly after the widest round and the leg runs on above it
    j = next((k for k in range(w + 1, n) if c[k] <= 0.85 * c[w]), None)
    if j is not None and n - j >= 2:
        s = c[j]
        rest = c[j + 1:]
        foot = j + 1
    else:
        s = c[w]
        rest = c[w + 1:]
        foot = w + 1
    b = min(max(c[w], s), max(s, int(round(s * 1.18)))) if s >= 9 else s
    g = [c[0]]
    while g[-1] < b:
        g.append(min(b, g[-1] + 6, 2 * g[-1]))
    even = (0 if n <= 6 else 1 if n <= 10 else 2)
    even = max(0, int(round(even * size)))
    hoof = g + [b] + [b] * even + ([s] if b > s else [])
    sole = len(g)
    extra = len(hoof) - foot
    rest = list(rest)
    while extra > 0 and len(rest) > 1 and rest[0] == s:
        rest.pop(0)
        extra -= 1
    h = len(g) + 1 + even                     # hoof colour rounds (the narrowing round is leg colour)
    return hoof + rest, sole, h


def op_hooves(spec, op):
    """Hooves on every leg: hoof-coloured rounds with a flat back-loop sole and a slight flare (no toe bulb,
    no toe stitches); `cloven` splits them at the front; `feathers` = Clydesdale hair round the fetlock."""
    c_hoof = colour_name(spec, op.get("colour", "charcoal"))
    legs = _legs(spec)
    if not legs:
        raise ValueError("this toy has no legs for hooves")
    cloven = op.get("cloven")
    cloven = _cloven_default(spec) if cloven is None else bool(cloven)
    size = float(op.get("size", 1.0))
    mm = _mm(spec)
    for pid in legs:
        p = _part(spec, pid)
        done = (any(z.get("id") == "hoof" for z in p.get("colours", []))
                and any(str(x).startswith("blo") for x in p["rounds"][1:5]))
        if done:            # already a hoof (the animal op made it; a breed preset adds feathers or a colour)
            h = max(z["rounds"][1] for z in p["colours"] if z.get("id") == "hoof")
        else:
            old = counts(p["rounds"])
            new, sole, h = hoof_counts(old, size)
            p["rounds"] = _steps(new, blo={sole})
            custom.remap_rounds(spec, pid, lambda r, a=len(old), b=len(new): max(1.0, r * b / a))
        zones = [z for z in p.get("colours", []) if z.get("id") not in ("hoof",) and not z.get("pad")]
        zones.append({"rounds": [1, h], "colour": c_hoof, "id": "hoof"})
        p["colours"] = zones
        # a hoof has no toes or paw pads
        spec["face"] = [f for f in spec.get("face", []) if not (
            f.get("on") == pid and (str(f.get("id", "")).startswith(("toe", "pad", "claw", "paw"))))]
        spec["face"] = [f for f in spec["face"] if f.get("id") != f"cloven_{pid}"]
        if cloven:
            dark = _is_dark(spec, c_hoof)
            line = colour_name(spec, "#1d1a19" if dark else "#5b4a3f")
            spec["face"].append({"type": "stitch", "on": pid, "points": [[0.6, 0], [h + 0.3, 0]], "colour": line,
                                 "thickness_mm": round(0.32 * mm, 2), "id": f"cloven_{pid}"})
        if op.get("feathers"):
            # long hair over the hoof: the rounds above it worked with a strand of fur yarn, combed down to the foot
            rows = [h + 1, h + max(2, len(counts(p["rounds"])) // 5)]
            p["colours"] = [z for z in p["colours"] if z.get("id") != "feather"] + [
                {"rounds": rows, "colour": colour_name(spec, op["feathers"]), "id": "feather"}]
            _pile(spec, pid, 2.4 * mm * size, rounds=rows, comb="tip", lift=0.4, droop=0.5, density=1.5)


# ------------------------------------------------------------------------------------------------ standing body
# Proportions of a standing four-legged toy, per animal: body length and leg length as multiples of the body's
# diameter, leg width as a share of the body's stitches, neck length (x body diameter) and its angle above the
# horizontal, body girth factor, and how the feet are made (hoof / paw).
STANCES = {
    "horse":     dict(body=1.75, legs=1.05, leg_w=0.30, neck=1.0, neck_deg=56, girth=1.0, feet="hoof", neck_w=0.6),
    "pony":      dict(body=1.55, legs=0.72, leg_w=0.33, neck=0.8, neck_deg=54, girth=1.05, feet="hoof", neck_w=0.62),
    "donkey":    dict(body=1.6, legs=0.8, leg_w=0.31, neck=0.6, neck_deg=48, girth=1.0, feet="hoof"),
    "zebra":     dict(body=1.7, legs=0.95, leg_w=0.30, neck=0.75, neck_deg=55, girth=1.0, feet="hoof"),
    "cow":       dict(body=1.55, legs=0.6, leg_w=0.34, neck=0.4, neck_deg=30, girth=1.0, feet="hoof", neck_w=0.62),
    "bull":      dict(body=1.6, legs=0.6, leg_w=0.36, neck=0.32, neck_deg=25, girth=1.2, feet="hoof"),
    "sheep":     dict(body=1.4, legs=0.55, leg_w=0.27, neck=0.3, neck_deg=40, girth=1.05, feet="hoof"),
    "goat":      dict(body=1.45, legs=0.78, leg_w=0.26, neck=0.45, neck_deg=55, girth=0.95, feet="hoof"),
    "pig":       dict(body=1.5, legs=0.4, leg_w=0.30, neck=0.0, neck_deg=20, girth=1.1, feet="hoof"),
    "deer":      dict(body=1.5, legs=1.15, leg_w=0.24, neck=0.75, neck_deg=62, girth=0.9, feet="hoof"),
    "giraffe":   dict(body=1.35, legs=1.45, leg_w=0.24, neck=2.0, neck_deg=72, girth=0.95, feet="hoof"),
    "llama":     dict(body=1.4, legs=1.1, leg_w=0.27, neck=1.35, neck_deg=82, girth=0.95, feet="hoof"),
    "camel":     dict(body=1.55, legs=1.25, leg_w=0.26, neck=1.0, neck_deg=38, girth=1.0, feet="paw"),
    "dog":       dict(body=1.5, legs=0.7, leg_w=0.30, neck=0.35, neck_deg=55, girth=1.0, feet="paw"),
    "dachshund": dict(body=2.5, legs=0.3, leg_w=0.31, neck=0.35, neck_deg=48, girth=0.95, feet="paw"),
    "corgi":     dict(body=2.0, legs=0.3, leg_w=0.32, neck=0.3, neck_deg=50, girth=1.0, feet="paw"),
    "basset":    dict(body=2.1, legs=0.3, leg_w=0.34, neck=0.3, neck_deg=40, girth=1.05, feet="paw"),
    "greyhound": dict(body=1.55, legs=1.2, leg_w=0.23, neck=0.65, neck_deg=55, girth=0.85, feet="paw"),
    "cat":       dict(body=1.55, legs=0.72, leg_w=0.27, neck=0.3, neck_deg=50, girth=0.9, feet="paw"),
    "fox":       dict(body=1.6, legs=0.7, leg_w=0.26, neck=0.35, neck_deg=50, girth=0.9, feet="paw"),
    "lion":      dict(body=1.6, legs=0.78, leg_w=0.32, neck=0.3, neck_deg=45, girth=1.05, feet="paw"),
    "elephant":  dict(body=1.4, legs=0.55, leg_w=0.38, neck=0.0, neck_deg=20, girth=1.15, feet="paw"),
}
NECK_SHOWS = 1.0                # rounds of a neck that must show between the head and the body for it to be worked at all
LEG_WORDS = {"very_short": 0.45, "short": 0.7, "medium": 1.0, "long": 1.3, "very_long": 1.6}
BODY_WORDS = {"short": 0.8, "medium": 1.0, "long": 1.3, "very_long": 1.6}
BUILD_GIRTH = {"slender": 0.85, "athletic": 0.95, "square": 1.0, "compact": 1.05, "cobby": 1.1, "heavy": 1.15,
               "barrel": 1.2, "lanky": 0.85}
LIMB_ROLES = ("front_leg", "hind_leg", "haunch")


def _factor(v, words, default=1.0):
    if v is None:
        return default
    if isinstance(v, str):
        if v not in words:
            raise ValueError(f"one of {', '.join(words)} or a factor (got {v!r})")
        return words[v]
    return max(0.25, min(3.0, float(v)))


def _six(x, lo=12):
    return max(lo, int(round(x / 6.0)) * 6)


def _even(x, lo=8):
    return max(lo, int(round(x / 2.0)) * 2)


def _tube(width, length_rounds, start=6, closed_tip=True):
    """Counts of a closed-tip tube: magic ring, +6 a round to `width`, then even rounds to `length_rounds`."""
    c = [start]
    while c[-1] < width:
        c.append(min(width, c[-1] + 6, 2 * c[-1]))
    while len(c) < length_rounds:
        c.append(width)
    return c


def _paw(width, length_rounds):
    """A leg with a paw: a toe bulb a few stitches wider than the leg, then the leg (a short leg gets a small
    bulb, so the paw does not read as a wheel)."""
    bulb = width + max(2, int(round(width * (0.25 if length_rounds >= 9 else 0.15))))
    c = [6]
    while c[-1] < bulb:
        c.append(min(bulb, c[-1] + 6, 2 * c[-1]))
    c += [bulb] * (2 if length_rounds >= 9 else 1) + [width]
    while len(c) < length_rounds:
        c.append(width)
    return c


SPOT_IDS = ("spot", "patch", "mark", "blotch", "dapple")


def _carry_spots(spec, body, spots, old_N, inc, even):
    """Coat spots of the sitting body (Holstein, Appaloosa, Dalmatian) moved onto the standing body's flanks and
    back, a little bigger for the longer body."""
    if not spots:
        return
    lo, hi = inc + 1, inc + 1 + even
    for f in spots:
        a = float(f["at"].get("az", 0))
        a = ((a + 180) % 360) - 180
        r = float(f["at"].get("round", 1))
        frac = min(1.0, max(0.0, r / max(1, old_N)))
        side = 1 if a >= 0 else -1
        if abs(a) < 15 or abs(a) > 165:                  # spots on the front or the back: alternate the sides
            side = 1 if (len(f.get("id", "")) + int(r)) % 2 else -1
        # around the sitting body (front .. back) becomes along the standing one (chest .. rump);
        # up the sitting body (belly .. shoulders) becomes up the flank (low flank .. back)
        f["on"] = body
        f["at"] = {"round": round(lo + (hi - lo) * (1 - abs(a) / 180), 2), "az": round(side * (125 - 90 * frac), 1)}
        for key in ("width_mm", "height_mm"):
            if key in f:
                f[key] = round(float(f[key]) * 1.6, 2)
        spec["face"].append(f)


# styles whose toys read well standing (checked on dachshunds, horses, cows and lions): the others are sitting
# styles by design (jumbo, family, pocket, jellycat ...) or one piece (mini, mochi, loaf) and keep their limbs
STANCE_STYLES = ("realistic", "longleg", "chibi", "classic")
_STYLE_ALIASES = {"floppy": "jellycat"}


def _style_of(spec):
    st = (spec.get("starter") or {}).get("style")
    if st:
        return st
    head = str(spec.get("name", "")).split("_")[0]
    head = _STYLE_ALIASES.get(head, head)
    try:
        from .starter import matrix
        return head if head in matrix() else None
    except Exception:  # noqa: BLE001 - no style table: allow
        return None


def op_stance(spec, op):
    """Stand the toy on four legs: a horizontal body (worked from the rump to the chest) of the animal's length and
    girth, four legs of its leg length under it, a neck carrying the head, the tail on the rump. The head and
    everything on it stay as they are; sitting limbs (arms, feet, haunches) and the old body's accessories go,
    coat spots move onto the new body (other markings: apply them after the stance)."""
    from . import coats
    kind = op.get("kind", "dog")
    if kind not in STANCES:
        raise ValueError(f"stance kind: {', '.join(STANCES)} (got {kind!r})")
    style = _style_of(spec)
    if style and style not in STANCE_STYLES and not op.get("any_style"):
        raise ValueError(f"stance suits the {', '.join(STANCE_STYLES)} styles; a {style} toy keeps its sitting "
                         f"limbs (any_style:true stands it anyway)")
    P = dict(STANCES[kind])
    head = face_host(spec)
    body = body_of(spec)
    if not body or head == body or custom.role_of(head) != "head":
        raise ValueError("a standing body needs a separate head and body")
    yarn = spec.get("yarn", {})
    smm, rmm = float(yarn.get("stitch_mm", 4.0)), float(yarn.get("round_mm", 3.6))
    H, B0 = _max(spec, head), _max(spec, body)
    if "rounds" in _part(spec, body):
        # (a short pear is wide at its bottom only: a body counts by its bulk, eleven rounds of 42 as 42 stitches)
        c = counts(_part(spec, body)["rounds"])
        B0 = min(B0, 1.56 * sum(n * n for n in c[c.index(B0):]) ** (1 / 3))
    girth = P["girth"] * BUILD_GIRTH.get(op.get("build"), 1.0) * float(op.get("girth", 1.0))
    B = _six(min(max(B0, 0.7 * H), 1.05 * H) * girth, 24)
    D = B * smm / 3.14159                                    # body diameter, mm
    body_len = P["body"] * _factor(op.get("body"), BODY_WORDS)
    leg_len = P["legs"] * _factor(op.get("legs"), LEG_WORDS)
    neck_len = P["neck"] * _factor(op.get("neck"), LEG_WORDS)
    rs = roles(spec)
    bp = _part(spec, body)
    colour = bp.get("colour", "main")
    old_legs = [pid for r in ("front_leg", "hind_leg") for pid in rs.get(r, []) if pid in {p["id"] for p in spec["parts"]}]
    leg_colour = next((_part(spec, pid).get("colour") for pid in old_legs if _part(spec, pid).get("colour")), colour)
    hoof = next((z.get("colour") for pid in old_legs for z in _part(spec, pid).get("colours", []) if z.get("id") == "hoof"),
                None)
    feathers = next((z.get("colour") for pid in old_legs for z in _part(spec, pid).get("colours", [])
                     if z.get("id") == "feather"), None)
    old_mane = next((f for f in spec.get("face", []) if f.get("id") == "mane"), None)
    lion_mane = next((z["colour"] for z in _part(spec, head).get("colours", []) if z.get("id") == "mane"), None)
    mane_kind = "upright" if old_mane and not old_mane.get("droop") else "horse"
    no_forelock = old_mane is not None and not any(f.get("id") == "forelock" for f in spec.get("face", []))
    old_tail = next((f for f in spec.get("face", []) if f.get("id") == "tail_strands"), None)

    # the patches of the coat, strewn anew below: {colour: how many were sewn on}, and of those worked into the body
    sewn = Counter(_part(spec, e["part"])["colour"] for e in spec.get("assembly", []) if e["part"].startswith("coat_patch"))
    worked = Counter(z["colour"] for z in bp.get("colours", []) if z.get("id") == "spots")
    coats.drop_patches(spec)
    # 1. drop the sitting limbs, the old body's accessories and markings; keep the head and the tail pieces
    keep_on_body = {head} | set(rs.get("tail", []))
    # a toy that already stands carries its head on a neck: removing that neck must not take the head with it
    for e in spec.get("assembly", []):
        if e["part"] == head and e.get("on"):
            e["on"] = body
    names = _names(spec)
    for e in list(spec.get("assembly", [])):
        if names.get(e.get("on"), e.get("on")) == body and e["part"] not in keep_on_body:
            if e["part"] in {p["id"] for p in spec["parts"]}:
                _remove_part(spec, e["part"])
    for pid in [p["id"] for p in spec["parts"] if custom.role_of(p["id"]) in LIMB_ROLES]:
        _remove_part(spec, pid)
    old_N = n_rounds(spec, body)
    spots = [dict(f) for f in spec.get("face", []) if names.get(f.get("on"), f.get("on")) == body
             and f.get("type") == "satin" and isinstance(f.get("at"), dict) and str(f.get("id", "")).startswith(SPOT_IDS)]
    spec["face"] = [f for f in spec.get("face", []) if names.get(f.get("on"), f.get("on")) != body]

    # 2. the body, worked from the rump (round 1) to the chest
    bp = _part(spec, body)                  # (removing parts rebuilt the spec: fetch it again)
    coat = bp.get("fluff") if not (bp.get("fluff") or {}).get("rounds") else None        # a fleece, a long-haired coat
    # domed ends: the last third of the increases (and the first third of the decreases) every other round
    B1 = _six(0.62 * B, 12)
    rounds = ["mr 6", f"inc 6 to {B1}", f"inc 6 to {B} every 2"]
    inc = len(counts(rounds)) - 1                             # rounds after the ring up to the full girth
    even = max(2, int(round((body_len * D - 1.25 * inc * rmm) / rmm)))
    rounds += [f"even {even}", f"dec 6 to {B1} every 2", "dec 6 to 6"]
    bp.clear()
    bp.update({"id": body, "rounds": rounds, "colour": colour, "stuff": "firm", "name_ru": "туловище",
               "name_en": "body", **({"fluff": coat} if coat else {})})
    N = len(counts(rounds))
    root = next(e for e in spec["assembly"] if e["part"] == body)
    for k in list(root):
        if k not in ("part", "name"):
            root.pop(k)
    root["axis"] = [0, 0, 1]
    r_hind = inc + 1 + max(1.0, 0.12 * even)
    r_front = inc + 1 + even - max(1.0, 0.12 * even)

    # 3. four legs under the body
    Lw = _even(B * P["leg_w"] * min(1.15, max(0.85, 1.0 / girth ** 0.5)), 8)
    L_rounds = max(4 if P["feet"] == "hoof" else 7, int(round(leg_len * D / rmm)))
    if P["feet"] == "hoof":
        c = _tube(Lw, L_rounds)
    else:
        c = _paw(Lw, L_rounds)
    leg_steps = _steps(c)
    az = 148 if girth >= 1.05 else 152
    for pid, r, name_ru, name_en in (("front_leg", r_front, "передняя нога", "front leg"),
                                     ("hind_leg", r_hind, "задняя нога", "hind leg")):
        part = {"id": pid, "rounds": list(leg_steps), "colour": leg_colour, "end": "open", "stuff": "firm",
                "name_ru": name_ru, "name_en": name_en}
        _add_part(spec, part, {"part": pid, "on": body, "at": {"round": round(r * 2) / 2, "az": az},
                               "dir": [0.1, -1, 0.0], "mirror": True})
    if P["feet"] == "hoof" and op.get("hooves", True) is not False:
        op_hooves(spec, {"colour": op.get("hooves") if isinstance(op.get("hooves"), str) else (hoof or "charcoal"),
                         **({"feathers": feathers} if feathers else {}),
                         **({"cloven": op["cloven"]} if "cloven" in op else {})})

    # 4. the neck and the head on it
    he = next(e for e in spec["assembly"] if e["part"] == head)
    for k in list(he):
        if k not in ("part", "name"):
            he.pop(k)
    a = 3.14159 * P["neck_deg"] / 180
    import math
    chest = {"round": round(N - 0.45 * inc - 1, 1), "az": 0}
    up = [0, round(math.sin(a), 3), round(math.cos(a), 3)]
    look = [0, 1, round(0.35 if kind not in ("giraffe", "llama") else 0.15, 2)]
    sink = 0.27 * H * smm / 3.14159                          # how far a big head comes down over what it is sewn to
    n_rounds_neck = max(3, int(round(neck_len * D / rmm))) if neck_len > 0.05 else 0
    if n_rounds_neck * rmm >= sink + NECK_SHOWS * rmm:
        Nw = _six(P.get("neck_w", 0.55 if kind not in ("giraffe", "llama", "deer") else 0.45) * B, 12)
        neck = {"id": "neck", "rounds": _steps(_tube(Nw, n_rounds_neck)), "colour": colour, "end": "open",
                "stuff": "firm", "name_ru": "шея", "name_en": "neck", **({"fluff": copy.deepcopy(coat)} if coat else {})}
        _add_part(spec, neck, {"part": "neck", "on": body, "at": chest, "dir": up})
        he.update({"on": "neck", "at": {"round": "start"}, "attach": "end", "dir": look, "sink": round(sink, 1),
                   "sink_dir": "axis"})
    elif n_rounds_neck:
        # (a baby's big head would hide all of so short a neck: it is sewn right on the chest, where the neck would hold it)
        lift = n_rounds_neck * rmm * float(np.dot(up, look) / np.linalg.norm(look))
        he.update({"on": body, "at": chest, "attach": "end", "dir": look, "sink": round(sink - lift, 1), "sink_dir": "axis"})
    else:
        he.update({"on": body, "at": {"round": "end"}, "attach": "end", "dir": [0, 0.75, 0.66],
                   "sink": round(0.3 * H * smm / 3.14159, 1), "sink_dir": "axis"})

    _order_assembly(spec)
    _carry_spots(spec, body, spots, old_N, inc, even)

    # 5. the tail on the rump
    for t in roles(spec).get("tail", []):
        for e in _entries(spec, t):
            for k in list(e):
                if k not in ("part", "name"):
                    e.pop(k)
            hang = P["feet"] == "hoof" and kind not in ("deer", "goat")      # cattle and horses: the tail hangs
            e.update({"on": body, "at": {"round": round((0.45 if hang else 0.7) * inc + 1, 1), "az": 0},
                      "dir": [0, -0.9, -0.45] if hang else [0, 0.45, -1]})
    if old_tail:
        op_tail_fringe(spec, {"colour": old_tail["colours"][0]})
    if lion_mane:
        op_mane(spec, {"colour": lion_mane, "kind": "lion"})
    elif old_mane:
        op_mane(spec, {"colour": old_mane["colours"][0], "kind": mane_kind,
                       **({"forelock": False} if no_forelock else {})})
    _order_assembly(spec)
    for c, n in sewn.items():
        coats.spots(spec, {"colour": c, "count": n, "method": "sewn"})
    for c, n in worked.items():
        coats.spots(spec, {"colour": c, "count": n, "on": "body"})
    spec.setdefault("starter", {})["stance"] = kind


# ------------------------------------------------------------------------------------------------ tail shapes
# New tail kinds (the existing ones - curled, straight, up, stub, long, and the cat kinds - stay in custom.op_tail):
#   bushy      fox / Maine Coon / husky brush: a wide tapered stuffed tail, its tip rising; `tip` colour; fluffy
#   tuft       cow / lion / donkey: a thin unstuffed tail ending in a brushed tassel (`tuft` colour)
#   whip       greyhound / whippet / Siamese / rat: long, thin and tapering to a fine tip, hanging and lifting at the end
#   corkscrew  pug / pig: a short tube rolled into a tight spiral on the rump
#   docked     boxer / Dobermann / corgi: a short stub standing up
#   spitz      Shiba / Akita / Pomeranian / Samoyed: a thick tail curled over the back, brushed
#   thick      dinosaur / dragon / crocodile: a stuffed cone, as wide as the rump has room for, out beside it, its tip up
# Any kind takes `fluffy` (true or 0..1): brushed strands along the tail (a plume); `tip` = the tip's colour.
TAIL_KINDS = ("bushy", "tuft", "whip", "corkscrew", "docked", "spitz", "squirrel", "thick")


ONE_PIECE_TAIL = 0.7       # a toy in one piece is mostly head: its tail is made for a body this much narrower


def _tail_scale(spec):
    """(body stitches, mm per stitch, mm per round) a tail is made for: those of the piece it is sewn on."""
    yarn = spec.get("yarn", {})
    host = body_of(spec) or face_host(spec)
    B = _max(spec, host) * (1.0 if roles(spec).get("head") else ONE_PIECE_TAIL)
    return B, float(yarn.get("stitch_mm", 4.0)), float(yarn.get("round_mm", 3.6))


def _standing(spec) -> bool:
    return bool((spec.get("starter") or {}).get("stance"))


def _tail_fur(spec, pid, amount, tips=None):
    """A tail brushed out all over (a plume, a fox's brush), its hair combed to the tip in the colours of its
    stitches, ending in the colour `tips`. `amount` 0..1: 0 none, 1 long and thick."""
    a = max(0.0, min(1.0, float(amount)))
    p = _part(spec, pid)
    p.pop("fluff", None)
    if a < 0.05:
        return
    w = max(counts(p["rounds"])) * float(spec.get("yarn", {}).get("stitch_mm", 4.0)) / 3.14159      # its width, mm
    _pile(spec, pid, max(4.0, 0.36 * w * (0.5 + 0.6 * a)), lift=0.45, droop=0.15, density=round(0.5 + 0.7 * a, 2),
          comb="tip", **({"tips": tips} if tips else {}))


def _upright_seat(spec, entry):
    """For a tail sewn on an upright sitting body: (body id, first round at full width, rounds, side sign);
    None on a standing or lying toy."""
    if _standing(spec) or not entry or isinstance(entry.get("at", {}).get("round"), str):
        return None
    body = _names(spec).get(entry.get("on"), entry.get("on"))
    root = next((e for e in spec.get("assembly", []) if e["part"] == body and "on" not in e), None)
    bp = next((p for p in spec["parts"] if p["id"] == body), None)
    if root is None or not bp or not bp.get("rounds") or abs((root.get("axis") or [0, 1, 0])[1]) < 0.7:
        return None
    c = counts(bp["rounds"])
    az = float(entry.get("at", {}).get("az", 0) or 0)
    base = c.index(max(c)) + 1
    if (root.get("axis") or [0, 1, 0])[1] < 0 and c[-1] >= 0.6 * max(c):     # (a puppet stands on its last round, not on its head)
        base = len(c) - 1
    return body, base, len(c), -1 if ((az + 180) % 360) - 180 < 0 else 1


def _seat_above_floor(spec, body, r, last, az, high):
    """The first round from `r` up the body, `last` at most, that is `high` mm over the toy's foot: a low body (a piece of
    sushi) is at its widest right by the floor, and a thick tail sewn on there would lift the toy."""
    inst = next(i for i in custom._toy(spec).inst.values() if i.p.id == body)
    foot = float(inst.samples()[0][:, 1].min())
    up = 1 if inst.point(r + 1, az)[0][1] > inst.point(r, az)[0][1] else -1        # (a body worked from the crown down)
    r = int(r)
    way = range(r, (max(r, int(last)) if up > 0 else min(r, 2)) + up, up)
    return next((q for q in way if inst.point(q, az)[0][1] - foot >= high), way[-1])


def _sits_in(spec):
    """The cup, the pot or the basket the animal's body stands in (the piece this toy is built on): its part id. None for a toy
    that sits on the table."""
    entry = next(iter(_entries(spec, body_of(spec))), {}) if body_of(spec) else {}
    tub = _names(spec).get(entry.get("on"), entry.get("on"))
    if not tub or entry.get("at", {}).get("round") != "start" or "rounds" not in _part(spec, tub):
        return None
    return tub


def _over_the_rim(spec, pid, tub):
    """The tail `pid` of an animal that sits in `tub`: the body is inside, so the tail is sewn on the outside right under the
    rim, behind the animal and away from the handle, and stands up beside its head with the tip turned out."""
    handles = [e.get("at", {}).get("az", 0) for e in spec["assembly"]
               if e.get("on") == tub and "handle" in e["part"] and isinstance(e.get("at", {}).get("az", 0), (int, float))]
    side = 1 if any(((az + 180) % 360) - 180 < 0 for az in handles) else -1
    p, entry, n = _part(spec, pid), _entries(spec, pid)[0], n_rounds(spec, pid)
    for key in ("bend_toward", "seam", "seam_line", "pinch", "front", "avoid", "roll"):
        entry.pop(key, None)
    entry.update(on=tub, at={"round": n_rounds(spec, tub) - 2.0, "az": side * 145}, dir=[side * 0.5, 1, -0.3])
    p["bend"] = {"deg": 60, "at": round(0.4 * n, 1), "over": round(0.6 * n, 1), "toward": [side, 0, -0.3]}


def _tail_piece_for_hair(spec):
    """A horse-hair tail is only strands on the rump: give a standing toy a real tail piece in their place (a
    donkey's or zebra's tassel tail). Returns the new piece id, or None when there is nothing to replace."""
    body = body_of(spec)
    hair = [f for f in spec.get("face", []) if f.get("id") == "tail_strands"]
    if not body or not hair or not _standing(spec):
        return None
    c = counts(_part(spec, body)["rounds"])
    inc = c.index(max(c))
    spec["face"] = [f for f in spec.get("face", []) if f.get("id") != "tail_strands"]
    _add_part(spec, {"id": "tail", "rounds": ["mr 6", "even 6"], "colour": _part(spec, body).get("colour", "main"),
                     "end": "open", "name_ru": "хвост", "name_en": "tail"},
              {"part": "tail", "on": body, "at": {"round": round(0.45 * inc + 1, 1), "az": 0},
               "dir": [0, -0.9, -0.45]})
    return "tail"


def _add_tail_piece(spec):
    """A style made without a tail (pocket, jellycat, spooky ...) when the animal is its tail (a fox, a squirrel):
    a plain piece low on the back of the body, which op_tail_shape then shapes. Returns the new piece id."""
    body = body_of(spec)
    if not body or "rounds" not in _part(spec, body):
        raise ValueError("this toy has no body to sew a tail on")
    if custom.flat_face(spec):
        raise ValueError("a flat face has no tail")
    n = len(counts(_part(spec, body)["rounds"]))
    root = next((e for e in _entries(spec, body) if "on" not in e), {})
    hangs = (root.get("axis") or [0, 1, 0])[1] < -0.7                    # (a puppet, a ghost: worked from the crown down)
    _add_part(spec, {"id": "tail", "rounds": ["mr 6", "even 6"], "colour": _part(spec, body).get("colour", "main"),
                     "end": "open", "name_ru": "хвост", "name_en": "tail"},
              {"part": "tail", "on": body, "at": {"round": round(0.7 * n if hangs else 0.3 * n + 1, 1), "az": 180},
               "dir": [0, 0.35, -1]})
    return "tail"


def _long_tail(spec, pid, k, full=False):
    """The long tail of a cat or a monkey in place of a stub or of none: out beside the body and up in a curl, on a
    lying body along its side. `full` = a plume's width."""
    B, smm, rmm = _tail_scale(spec)
    w = _even((0.34 if full else 0.2 if k > 1.0 else 0.25) * B, 8)
    n = max(9, int(round(1.05 * k * B * smm / 3.14159 / rmm)))
    p, entry = _part(spec, pid), _entries(spec, pid)[0]
    for key in ("bend", "colours", "flatten", "taper", "preset"):
        p.pop(key, None)
    for key in ("attach", "sink", "seam", "bend_toward"):
        entry.pop(key, None)
    p.update(rounds=_steps([6] + [w] * (n - 1)), end="open", stuff="light")
    if custom.lying(spec):
        p["bend"] = {"deg": 160, "at": round(0.55 * n, 1), "over": n - 4, "toward": [0, 0, 1]}
        entry.update(at={"round": 4.2, "az": 112}, dir=[0.9, -0.05, -0.55], seam="flat")
        return
    r = entry["at"].get("round")
    r = r if isinstance(r, (int, float)) else 0.3 * n_rounds(spec, body_of(spec)) + 1
    p["bend"] = {"deg": 95 if k <= 1.0 else 200, "at": round(0.55 * n, 1), "over": round(0.6 * n, 1), "toward": [0.35, 1, 0.2]}
    entry.update(at={"round": round(r, 1), "az": 158}, dir=[0.75, -0.1, -1])


def op_tail_shape(spec, op):
    kind = op.get("kind")
    pids = roles(spec).get("tail")
    if not pids and _tail_piece_for_hair(spec):
        pids = ["tail"]
    if not pids and op.get("add"):
        pids = [_add_tail_piece(spec)]
    if not pids:
        raise ValueError("this toy has no tail")
    B, smm, rmm = _tail_scale(spec)
    D = B * smm / 3.14159
    k = float(op.get("length", 1.0))
    stand = _standing(spec)
    for pid in pids:
        p = _part(spec, pid)
        colour = colour_name(spec, op["colour"]) if op.get("colour") else p.get("colour", "main")
        keep = {key: p[key] for key in ("id", "name_ru", "name_en") if key in p}
        # a tail the style wrapped round a lying body (sleepy: bent over its whole length) stays wrapped in its new shape
        old = p.get("bend") or {}
        wrap = dict(old) if "rounds" in p and old.get("over", 0) >= max(8, len(counts(p["rounds"])) - 5) else None
        p.clear()
        p.update(keep)
        p.update({"colour": colour, "end": "open"})
        entry = (_entries(spec, pid) or [None])[0]
        after = {}
        spec["face"] = [f for f in spec.get("face", []) if f.get("on") != pid]
        if kind == "bushy":
            wm = _even((0.6 if B <= 44 else 0.5) * B, 12)
            wb = _even(0.34 * B, 8)
            c = [6]
            while c[-1] < wm:
                c.append(min(wm, c[-1] + 4))
            c += [wm] * max(1, int(round(3 * k)))
            while c[-1] > wb:
                c.append(max(wb, c[-1] - 2))
            p.update({"rounds": _steps(c), "stuff": "medium"})
            n = len(c)
            p["bend"] = {"deg": 55, "at": round(0.55 * n, 1), "over": round(0.5 * n, 1), "toward": [0, 1, 0]}
            d = [0, 0.15, -1] if stand else [0, 0.35, -1]
            fluffy = op.get("fluffy", 0.8)
            seat = _upright_seat(spec, entry)
            if seat:
                # sitting: a long tapered brush sweeping out beside the haunch (German Shepherd, collie, fox)
                body, base, rows, sign = seat
                tiny = rows < 12                             # (a baby beside its mother)
                f = min(1.25, max(0.45 if tiny else 0.75, B / 46.0))
                k = k * min(1.15, max(0.55, rows / 24.0))    # as long as the body is tall (a chibi's is short)
                prof = [6, 10, 14, 18, 22, 25, 27, 28, 28, 28, 27, 26, 24, 22, 20, 18, 16]
                prof = prof[::2] if tiny else \
                    prof[:9] + [28] * max(0, int(round((k - 1) * 6))) + prof[9:] if k >= 1 else \
                    prof[:max(5, int(round(9 * k)))] + prof[9:]
                c = [6] + [max(6, _even(v * f, 6)) for v in prof[1:]]
                p.update({"rounds": _steps(c), "stuff": "medium"})
                n = len(c)
                p["bend"] = {"deg": 50, "at": round(8 / 17 * n, 1), "over": round(10 / 17 * n, 1),
                             "toward": [sign * 0.1, 1, 0]}
                wide = max(c) * smm / 3.14159
                entry["at"] = {"round": _seat_above_floor(spec, body, min(base + 3, rows - 2), rows - 2, sign * 155, 0.6 * wide),
                               "az": sign * 155}
                d = [sign * 1.5, -0.245, -1]
                fluffy = op.get("fluffy", 0.45)
        elif kind == "tuft":
            # worked from the tuft: a plump end with a strand of fur yarn in it, then the thin tail
            w = max(6, _even(0.125 * B, 6))
            brush = [6, 2 * w, 2 * w, 2 * w] if w <= 6 else [6, 12, 2 * w, 2 * w, 2 * w]
            n = max(len(brush) + 6, int(round(1.05 * D * k / rmm)))
            p.update({"rounds": _steps(brush + [w] * (n - len(brush))), "stuff": "light"})
            tc = colour_name(spec, op.get("tuft") or op.get("tip") or ("black" if _is_dark(spec, colour) else colour))
            p["colours"] = [{"rounds": [1, len(brush)], "colour": tc, "id": "tail_tuft"}]
            _pile(spec, pid, 0.26 * D, rounds=(1, len(brush)), lift=0.3, droop=0.8, density=2.0, comb="tip", locks=0.7)
            if stand:
                d = [0, -0.92, -0.38]
            else:
                # sitting: it lies on the floor and comes round the side, its tuft in sight from the front
                d = [0.6, -0.12, -1]
                p["bend"] = {"deg": 95, "at": round(0.69 * n, 1), "over": round(0.5 * n, 1), "toward": [0.6, 0.4, 1]}
            fluffy = 0
        elif kind == "thick":
            wb, n = max(10, _even(0.46 * B, 10)), max(7, int(round(1.05 * D * k / rmm)))
            p.update({"rounds": _steps([6] + [int(round(7 + (wb - 7) * (i / (n - 1.0)) ** 1.3)) for i in range(1, n)]),
                      "stuff": "medium"})
            p["bend"] = {"deg": 60, "at": round(0.4 * n, 1), "over": round(0.6 * n, 1), "toward": [0, 1, 0]}
            seat = _upright_seat(spec, entry)
            if seat:                                         # (sitting: out at the side, where the front shows it)
                body, base, rows, sign = seat
                sign = 1 if abs(entry["at"].get("az", 180)) > 175 else sign
                entry["at"] = {"round": _seat_above_floor(spec, body, base, rows - 2, sign * 140, 0.5 * wb * smm / 3.14159),
                               "az": sign * 140}
                d = [sign * 1.5, -0.1, -0.8]
            else:
                d = [0.55, 0.05, -1] if custom.lying(spec) else [0, -0.15, -1]
            fluffy = 0
        elif kind == "whip":
            wb = _even(0.22 * B, 8)
            L = max(10, int(round(1.25 * D * k / rmm)))
            c = [4]
            while c[-1] < wb:
                c += [c[-1] + 2, c[-1] + 2]
            c = c[:max(2, int(0.75 * L))]
            c = c + [wb] * max(1, L - len(c))
            p["rounds"] = [f"mr 4"] + _steps(c)[1:] if c[0] == 4 else _steps(c)
            p["stuff"] = "light"
            n = len(c)
            if stand:
                d = [0, -0.75, -0.66]
                p["bend"] = {"deg": 70, "at": round(0.35 * n, 1), "over": round(0.35 * n, 1), "toward": [0, 1, -0.3]}
            else:
                d = [0.35, -0.3, -1]
                p["bend"] = {"deg": 80, "at": round(0.55 * n, 1), "over": round(0.5 * n, 1), "toward": [1, 0, 0.4]}
                seat = _upright_seat(spec, entry)
                if seat and not roles(spec).get("head"):
                    # (a toy in one piece is round underneath: it comes out higher up, so that it lies on the floor and does
                    #  not stand the toy on its end)
                    body, _, rows, _ = seat
                    r = entry["at"].get("round")
                    fall = 0.5 * wb * smm / 3.14159 + 0.27 * 0.45 * n * rmm
                    entry["at"] = {"round": _seat_above_floor(spec, body, r if isinstance(r, (int, float)) else 2, rows - 2,
                                                              132, fall), "az": 132}
            fluffy = op.get("fluffy", 0)
        elif kind == "squirrel":
            # a plume that comes out beside the haunch, turns up clear of the head and stands as high as the toy
            wm, wb = _even(0.5 * B, 12), _even(0.26 * B, 8)
            wide = wm * smm / 3.14159
            head = _max(spec, face_host(spec)) * smm / 3.14159
            out = max(0.3 * D, 0.5 * (head - D)) + 0.5 * wide          # mm of tail before it stands
            c = [6]
            while c[-1] < wm:
                c.append(min(wm, c[-1] + 4))
            down = [m for m in range(wm - 2, wb - 1, -2) for _ in (0, 1)]
            n = max(len(c) + len(down) + 2, int(round((out + 0.8 * k * (D + 0.5 * head)) / rmm)))
            c += [wm] * (n - len(c) - len(down)) + down
            p.update({"rounds": _steps(c), "stuff": "medium"})
            seat = _upright_seat(spec, entry)
            sign = seat[3] if seat else 1
            if seat:
                r = _seat_above_floor(spec, seat[0], min(seat[1] + 3, seat[2] - 2), seat[2] - 2, sign * 140, 0.6 * wide)
                entry["at"] = {"round": r, "az": sign * 140}
            over = max(5.0, 0.95 * wide / rmm)
            p["bend"] = {"deg": 95, "at": round(n - max(0.75 * out / rmm, 0.5 * over + 0.5), 1), "over": round(over, 1),
                         "toward": [0, 1, 0]}
            d = [sign * 1.0, 0.08, -0.62]
            if not roles(spec).get("head"):
                # (no head to go round: it stands up along the back, in sight beside the face, and its tip curls away)
                tall = (1.15 if seat else 0.95) * k * D / ONE_PIECE_TAIL
                c = c[:c.index(wm)] + [wm] * max(3, int(round(tall / rmm)) - c.index(wm) - len(down)) + down
                p["rounds"], n = _steps(c), len(c)
                p["bend"] = {"deg": 95, "at": round(0.3 * n, 1), "over": round(0.55 * n, 1)}
                after["bend_toward"] = [sign * (0.8 if seat else 0.35), -0.1, -0.7]
                d = [sign * (0.62 if seat else 0.3), 1, -0.38]
                if entry is not None and not seat:
                    entry["at"] = {"round": 4.0, "az": 0}
            fluffy = op.get("fluffy", 0.9)
        elif kind == "corkscrew":
            w = _even(0.22 * B, 8)
            L = max(8, int(round(0.7 * D * k / rmm)))
            p.update({"rounds": _steps([6] + [w] * L), "stuff": "light"})
            n = L + 1
            p["bend"] = {"deg": 420, "at": round(0.85 * n, 1), "over": round(0.8 * n, 1), "toward": [0, 1, 0.3],
                         "coil": 2.5}
            d = [0, 0.55, -1]
            fluffy = op.get("fluffy", 0)
        elif kind == "docked":
            w = _even(0.24 * B, 8)
            p.update({"rounds": _steps([6, w, w, w]), "stuff": "light"})
            d = [0, 0.85, -0.5]
            fluffy = op.get("fluffy", 0)
        elif kind == "spitz":
            wm = _even(0.3 * B, 8) if op.get("slim") else _even(0.42 * B, 10)
            c = [6]
            while c[-1] < wm:
                c.append(min(wm, c[-1] + 4))
            L = max(len(c) + 4, int(round(1.05 * D * k / rmm)))
            c += [wm] * (L - len(c))
            p.update({"rounds": _steps(c), "stuff": "medium"})
            n = len(c)
            p["bend"] = {"deg": 240, "at": round(0.8 * n, 1), "over": round(0.75 * n, 1), "toward": [0, 1, 0.8]}
            d = [0, 1, -0.35] if not stand else [0, 1, -0.2]
            fluffy = op.get("fluffy", 0 if op.get("slim") else 0.9)
            seat = _upright_seat(spec, entry)
            if seat:
                # sitting: the curl rises beside the rump and rolls over to one side, clear of the back
                _, base, rows, sign = seat
                p["bend"] = {"deg": 235, "at": round(n * 0.47, 1), "over": round(n * 0.78, 1)}
                r = entry["at"].get("round")
                r = r if isinstance(r, (int, float)) else rows / 2
                entry["at"] = {"round": round(min(0.55 * rows, max(r, 0.43 * rows)) * 2) / 2, "az": sign * 149}
                width_r = wm * smm / rmm
                d = [sign * 0.66, -0.15 if n < 1.9 * width_r else 0, -1]
                after["bend_toward"] = [sign * 0.48, 1, 0.04]
            elif custom.lying(spec) and entry is not None and wrap is None:
                # lying: it stands on the rump and rolls over to one side (from the side of the rump it grew into the back)
                p["bend"] = {"deg": 235, "at": round(n * 0.47, 1), "over": round(n * 0.78, 1)}
                entry["at"] = {"round": round(0.2 * len(counts(_part(spec, body_of(spec) or face_host(spec))["rounds"]))), "az": 0}
                d = [0.5, 0.6, -0.7]
                after["bend_toward"] = [-1, 0.1, -0.2]
        else:
            raise ValueError(f"tail kind: {', '.join(TAIL_KINDS)} (got {kind!r})")
        if op.get("tip") and kind != "tuft":
            n = len(counts(p["rounds"]))
            p["colours"] = [{"rounds": [1, max(1, int(round(0.22 * n)))], "colour": colour_name(spec, op["tip"]),
                             "id": "tail_tip"}]
        if wrap is not None and p.get("rounds"):
            n = len(counts(p["rounds"]))
            if kind in ("bushy", "squirrel", "spitz"):       # (a thick tail lies further out, in a wider curve)
                wrap["deg"] = min(wrap["deg"], 115)
                entry["dir"] = [0.95, -0.05, -0.4]
            p["bend"] = dict(wrap, at=round(0.5 * n, 1), over=max(2.0, n - 4.0))
        elif entry is not None:
            for key in ("dir", "bend_toward", "seam", "seam_line", "pinch", "front", "avoid", "roll"):
                entry.pop(key, None)
            entry["dir"] = d
            entry.update(after)
        if entry is not None and _sits_in(spec):
            _over_the_rim(spec, pid, _sits_in(spec))
        if fluffy:
            _tail_fur(spec, pid, 0.8 if fluffy is True else float(fluffy),
                      tips=colour_name(spec, op["fur"]) if op.get("fur") else None)


_BASE_TAIL = None


TAIL_EXTRAS = ("fluffy", "fur", "tip")


def tail_extras(spec, op):
    """The parts of a tail op any tail shape takes, applied to the tail as it is: `fluffy` (true or 0..1; 0 or
    false removes the fur), `fur` (its colour), `tip` (the tip's colour). Used after the engine's own kinds and
    by the site after its placed tails (curled, long, ...)."""
    pids = [pid for pid in roles(spec).get("tail", []) if "rounds" in _part(spec, pid)]
    if op.get("tip"):
        for pid in pids:
            p = _part(spec, pid)
            n = len(counts(p["rounds"]))
            p["colours"] = [z for z in p.get("colours", []) if z.get("id") != "tail_tip"] + [
                {"rounds": [1, max(1, int(round(0.22 * n)))], "colour": colour_name(spec, op["tip"]),
                 "id": "tail_tip"}]
    if "fluffy" in op:
        f = op["fluffy"]
        for pid in pids:
            _tail_fur(spec, pid, 0.8 if f is True else float(f or 0),
                      tips=colour_name(spec, op["fur"]) if op.get("fur") else None)


def _tail_dispatch(spec, op):
    """custom.OPS["tail"]: the new kinds here, every other kind in the engine's op_tail; `fluffy` on any kind."""
    if op.get("kind") in TAIL_KINDS:
        return op_tail_shape(spec, op)
    tails = roles(spec).get("tail", [])
    if op.get("kind") == "curled" and tails and all("rounds" in _part(spec, pid) for pid in tails):
        # a pug's, a Maltese's: the spitz tail's curl beside the rump, slim and smooth (a pig's is a cord: custom.op_tail)
        return op_tail_shape(spec, dict(op, kind="spitz", slim=True))
    extra = {k: op[k] for k in TAIL_EXTRAS if k in op}
    base = {k: v for k, v in op.items() if k not in extra and k != "add"}
    if op.get("add"):
        pid = next(iter(roles(spec).get("tail", [])), None) or _add_tail_piece(spec)
        if op.get("kind") in ("long", "plume") and len(counts(_part(spec, pid).get("rounds", ["mr 6"]))) < 8:
            _long_tail(spec, pid, float(op.get("length", 1.0)), op["kind"] == "plume")      # (a stub does not stretch to one)
            if op.get("colour"):
                _part(spec, pid)["colour"] = colour_name(spec, op["colour"])
            if _sits_in(spec):
                _over_the_rim(spec, pid, _sits_in(spec))
            base = {}
    if set(base) - {"op"}:
        _BASE_TAIL(spec, base)
    tail_extras(spec, extra)


# ------------------------------------------------------------------------------------------------ trunk, tusks, spines
def op_trunk(spec, op):
    """An elephant's trunk in place of the muzzle, the nose and the mouth: a tube tapering from the face to a narrow tip
    whose end curls up (`curl` up | down | straight), two nostrils at the tip. `length` scales. On a toy in one piece it
    is shorter; one that would hide the eyes or stand on the floor curls less and is worked shorter."""
    from .facemap import Face
    host = face_host(spec)
    muz = next(iter(roles(spec).get("muzzle", [])), None)
    H, alone = _max(spec, host), custom.role_of(host) == "body"
    yarn = spec.get("yarn", {})
    smm, rmm = float(yarn.get("stitch_mm", 4.0)), float(yarn.get("round_mm", 3.6))
    colour = colour_name(spec, op["colour"]) if op.get("colour") else _part(spec, host).get("colour", "main")
    base = _even((0.24 if alone else 0.34) * H, 12 if alone else 14)
    entry = next(iter(_entries(spec, muz)), {}) if muz else {}
    if alone or not isinstance(entry.get("at", {}).get("round"), (int, float)):
        face = Face(spec)
        at = dict(zip(("round", "az"), face.places([(0.0, max(face.nose, face.lid + 0.25 * base * smm / np.pi))])[0]))
    else:
        at = {"round": round(float(entry["at"]["round"]), 1), "az": 0}
    if muz:
        _remove_part(spec, muz)
    spec["face"] = [f for f in spec.get("face", []) if str(f.get("id", "")) not in
                    ("trunk_nostril", "trunk_smile", "nose", "mouth", "smile", "line") and f.get("type") != "safety_nose"]
    part = _ru_name({"id": "trunk", "colour": colour, "end": "open", "stuff": "medium"}, "хобот", "trunk")
    entry = {"part": "trunk", "on": host, "at": at, "dir": [0, -0.55, 1]}
    _add_part(spec, part, entry)
    part = _part(spec, "trunk")
    curl, full = op.get("curl", "up"), (0.55 if alone else 0.95) * H * smm / np.pi * float(op.get("length", 1.0)) / rmm
    for share, deg in [(k, d) for k in (1.0, 0.82, 0.66) for d in ((75, 50, 25) if curl == "up" else (45,))]:
        L = max(6 if alone else 8, int(round(share * full)))
        part["rounds"] = _fix_steps(_trunk_counts(L, base))
        if curl != "straight":
            part["bend"] = {"deg": deg, "at": round(0.5 * L, 1), "over": round(0.45 * L, 1),
                            "toward": [0, 1, 0.4] if curl == "up" else [0, -1, -0.2]}
        if _trunk_free(spec, host, alone):
            break
    else:
        if alone:                                          # (thick yarn on a low cushion: the trunk and the eyes go up)
            from .farm import _clear_snout
            _clear_snout(spec, "trunk")
    spec["face"].append({"type": "satin", "on": "trunk", "at": {"round": 1.0, "az": 28}, "width_mm": 2.6,
                         "height_mm": 3.4, "shape": "oval", "colour": colour_name(spec, "#3a302c"), "mirror": True,
                         "id": "trunk_nostril"})


def _trunk_counts(L, base):
    """The counts of a trunk, L rounds from its tip to the face."""
    tip = 8 if base < 24 else 10
    c = [tip, tip, tip]
    while len(c) < L:
        c.append(int(max(c[-1], min(c[-1] + 3, round(tip + (base - tip) * (len(c) / (L - 1)) ** 1.6)))))
    c[-1] = max(c[-1], base)
    return c


def _trunk_free(spec, host, alone):
    """The outer half of the trunk below the eyes and, on a toy in one piece, above the floor: read from the placed toy."""
    from .coats import _at, eye_items
    toy = custom._toy(spec)
    head, trunk = (next(i for i in toy.inst.values() if i.p.id == pid) for pid in (host, "trunk"))
    eyes = [f for f in eye_items(spec) if f.get("on") in (host, head.name)]
    if not eyes:
        return True
    P, n = trunk.samples()[0], trunk.p.N
    tip = trunk.base(*np.meshgrid(np.linspace(0.1, 0.5 * n, 8), np.linspace(0, 2 * np.pi, 16), indexing="ij")).reshape(-1, 3)
    eye = min(float(head.point(*_at(f))[0][1]) for f in eyes)
    return tip[:, 1].max() < eye - 0.45 * custom._eye_d(spec) and (
        not alone or P[:, 1].min() > float(head.samples()[0][:, 1].min()) + 1.0)


def _fix_steps(c):
    """Counts starting at a magic ring of c[0] -> steps, the second round in front loops (a rim at the tip)."""
    out = _steps(c)
    if len(c) > 1 and c[1] == c[0]:
        # "mr 8", "even k" -> "mr 8", "flo 8", "even k-1"
        m = re.fullmatch(r"even (\d+)", out[1])
        k = int(m.group(1)) if m else 1
        out = [out[0], f"flo {c[0]}"] + ([f"even {k - 1}"] if k > 1 else []) + out[2:]
    assert counts(out) == list(c)
    return out


def op_tusks(spec, op):
    """Tusks (elephant, walrus, boar, mammoth): short white cones beside the trunk or snout, curving up."""
    host = face_host(spec)
    k = _size_k(spec, host) * float(op.get("size", 1.0))
    c = colour_name(spec, op.get("colour", "white"))
    anchor = next((pid for pid in ("trunk",) if pid in {p["id"] for p in spec["parts"]}), None) or \
        next(iter(roles(spec).get("muzzle", [])), None)
    for pid in [p["id"] for p in spec["parts"] if p["id"].startswith("tusk")]:
        _remove_part(spec, pid)
    L = max(4, int(round(7 * k)))
    part = _ru_name({"id": "tusk", "rounds": _horn_steps(_horn_counts(L, max(6, int(round(8 * k))), tip=4)),
                     "colour": c, "end": "open", "stuff": "firm"}, "бивни", "tusk")
    N = len(counts(part["rounds"]))
    part["bend"] = {"deg": 50, "at": round(0.6 * N, 1), "over": round(0.5 * N, 1), "toward": [0, 1, 0.2]}
    if anchor:
        nN = n_rounds(spec, anchor)
        entry = {"part": "tusk", "on": anchor, "at": {"round": round(nN - 1.5, 1), "az": 125},
                 "dir": [0.35, -0.6, 0.75], "mirror": True}
    else:
        r, _ = _place(spec, host, "chin")
        entry = {"part": "tusk", "on": host, "at": {"round": round(r, 1), "az": 30}, "dir": [0.3, -0.5, 0.8],
                 "mirror": True}
    _add_part(spec, part, entry)


def _spines_quills(spec, op):
    """Hedgehog / porcupine spines: a strand of fur yarn worked into the back of the head and the whole back, its hair
    rolled into little points with light tips; the face and the belly stay smooth. `length` scales, `colour`, `mix` =
    the colour of the points."""
    host, body = face_host(spec), body_of(spec)
    c = colour_name(spec, op.get("colour", "brown"))
    tips = colour_name(spec, op.get("mix") or "#e9d3ae")
    smm = float(spec.get("yarn", {}).get("stitch_mm", 4.0))
    length = float(op.get("length", 1.0)) * 0.125 * max(_max(spec, p) for p in {host, body or host}) * smm / 3.14159
    bare = {host: {"shape": _open_face(spec, 1.2, 2.5, 0.85)}}
    if body and body != host and not _standing(spec):
        r, az = _place(spec, body, "belly")
        N = n_rounds(spec, body)
        bare[body] = {"ellipse": {"center": [round(r, 1), az], "radii": [round(0.6 * N, 1), 62.0]}}
    for pid in dict.fromkeys(q for q in (host, body) if q):
        p = _part(spec, pid)
        skin = p.get("colour", "main")
        if c == skin:                                     # (the smooth stitches need a colour of their own)
            continue
        zones = [z for z in p.get("colours", []) if z.get("id") not in ("spines", "spines_off")]
        p["colours"] = [{"rounds": [1, n_rounds(spec, pid)], "colour": c, "id": "spines"}] + \
            ([{**bare[pid], "colour": skin, "id": "spines_off"}] if pid in bare else []) + zones
        _pile(spec, pid, length, only=[c], lift=0.95, droop=0.0, density=0.3, spiky=1.0, tips=tips)


# ------------------------------------------------------------------------------------------------ shared op names
# "horns" and "spines" are also reptile ops (reptiles.py: triceratops horns, dinosaur spikes and plates). Each
# public op sends a request to the module whose kinds it names; with no kind the toy's species decides.
QUILL_KINDS = ("quills", "hedgehog", "porcupine")
SCALY_WORDS = ("reptile", "lizard", "iguana", "chameleon", "gecko", "dragon", "dino", "triceratops", "stegosaur",
               "ankylosaur", "crocodile", "alligator", "croc", "turtle", "tortoise", "snake", "moloch", "ящер",
               "дракон", "динозавр")


def _reptile_op(name):
    try:
        from . import reptiles
    except ImportError:
        return None, ()
    kinds = {"horns": "HORN_KINDS", "spines": "SPINE_KINDS"}[name]
    return reptiles.OPS.get(name), tuple(getattr(reptiles, kinds, ()))


def _says(spec, words) -> bool:
    text = _words(spec).casefold()
    return any(w in text for w in words)


def op_horns(spec, op):
    """horns: the mammal kinds here (HORN_KINDS), the reptile kinds in reptiles.py."""
    other, kinds = _reptile_op("horns")
    kind = op.get("kind")
    if kind is not None and kind not in HORN_KINDS and not (other and kind in kinds):
        every = HORN_KINDS + tuple(k for k in (kinds if other else ()) if k not in HORN_KINDS)
        raise ValueError(f"horns kind: {', '.join(every)} (got {kind!r})")
    if other and (kind in kinds and kind not in HORN_KINDS or kind is None and _says(spec, SCALY_WORDS)):
        return other(spec, op)
    return _horns_mammal(spec, op)


def op_spines(spec, op):
    """spines: hedgehog / porcupine quills here (kind quills, or no kind on a toy that is not a reptile), reptile
    spikes, plates and sails in reptiles.py."""
    other, kinds = _reptile_op("spines")
    kind = op.get("kind")
    if kind is not None and kind not in QUILL_KINDS and not (other and kind in kinds):
        every = QUILL_KINDS + tuple(k for k in (kinds if other else ()) if k not in QUILL_KINDS)
        raise ValueError(f"spines kind: {', '.join(every)} (got {kind!r})")
    if kind in QUILL_KINDS or not other or kind is None and not _says(spec, SCALY_WORDS):
        return _spines_quills(spec, {k: v for k, v in op.items() if k != "kind"})
    return other(spec, op)


# ------------------------------------------------------------------------------------------------ registration
REFERENCE = """
Body-part ops (amikit/anatomy.py):
  {"op": "stance", "kind": horse|pony|donkey|zebra|cow|bull|sheep|goat|pig|deer|giraffe|llama|camel|dog|dachshund|
        corgi|basset|greyhound|cat|fox|lion|elephant, "legs": short|long|f, "body": long|short|f, "neck": f,
        "build": slender|athletic|compact|cobby|heavy|barrel, "cloven": true}
        stand the toy on four legs under a horizontal body with a neck (horses, cattle, deer, a long dachshund).
        Realistic, longleg, chibi and classic toys only; other styles keep their sitting limbs.
        Use it first, before colours and markings; hooves, mane, tail and coat spots are carried over.
  {"op": "hooves", "colour": C, "cloven": true, "feathers": C}   hard hoof with a sole rim; cloven = split
        (cattle, sheep, goats, pigs, deer); feathers = long hair over the hoof (Clydesdale, Shire).
  {"op": "mane", "kind": horse|upright|lion|curls, "colour": C, "forelock": false}   upright = short standing mane
        (Fjord, zebra, Przewalski); lion = long thick fur all round the open face; curls = crocheted curls laid to one
        side, "colours": [C, C, C] = in turn in these (a unicorn's; {"op": "tail_fringe", "kind": "curls", ..} = its tail).
  {"op": "horns", "kind": goat|cow|longhorn|ram|nubs|spiral|buffalo|unicorn|antlers|reindeer|moose|ossicones,
        "colour": C, "size": f}   ram = coiled by the ears; spiral = long twisted (Jacob, Racka, markhor).
  {"op": "tail", "kind": bushy|squirrel|tuft|whip|corkscrew|docked|spitz|thick, "tip": C, "tuft": C, "fluffy": true, "add": true}
        bushy = fox / Maine Coon brush; squirrel = a tall brush standing up behind the back; tuft = cow / lion tassel;
        whip = greyhound; corkscrew = pug / pig; docked = short stub; spitz = thick curl over the back (Shiba,
        Pomeranian). fluffy and tip work on any kind; add = sew one on a style made without a tail.
  {"op": "trunk", "curl": up|down|straight, "length": f}   an elephant trunk in place of the muzzle.
  {"op": "tusks", "colour": C}
  {"op": "spines", "kind": "quills", "colour": C, "mix": C, "length": f}   hedgehog / porcupine quills over the crown
        and the back, `mix` = their pale tips (reptile spikes and plates are other spines kinds).
"""

OPS = {"hooves": op_hooves, "mane": op_mane, "horns": op_horns, "tail_fringe": op_tail_fringe,
       "stance": op_stance, "trunk": op_trunk, "tusks": op_tusks, "spines": op_spines}


def register():
    """Make the ops known to custom.apply_op and edit.apply (called on import; append-only on the shared tables)."""
    from . import edit
    global _BASE_TAIL
    custom.OPS.update(OPS)
    if custom.OPS.get("tail") is not _tail_dispatch:
        _BASE_TAIL = custom.OPS.get("tail")
        custom.OPS["tail"] = _tail_dispatch
    if "Body-part ops (amikit/anatomy.py)" not in (custom.__doc__ or ""):
        custom.__doc__ = (custom.__doc__ or "") + REFERENCE       # the ops reference the text editor reads
    missing = tuple(k for k in OPS if k not in edit.CUSTOM_OPS)
    if missing:
        edit.CUSTOM_OPS = tuple(edit.CUSTOM_OPS) + missing


register()
