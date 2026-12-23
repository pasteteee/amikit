"""Coat colours: the colour changes, patches and embroidered features that make a breed's coat, worked out on any
style's toy (a separate head and body, a one-piece mochi / mini / weighted body, a finger-puppet tube).

Everything here rewrites the spec in the engine's own terms (colour zones in rounds and degrees, `white_mm` felt
under an eye, thread colours), so the written pattern says exactly where each colour starts.

Called from custom.py:
  eye_contrast(spec)        after a coat colour or an eye colour changes: a dark bead on a dark coat gets a white
                            felt rim (`white_mm`), stitched (closed) eyes and smiles on a dark coat a light thread
  muzzle_patch(spec, op)    `colour muzzle` / `marking muzzle` on a toy with no separate muzzle piece
  front_patch(spec, k, op)  `marking chest|belly` on a one-piece toy whose face is on the body: below the face
  MARKINGS                  marking kinds handled here: bib, cap, cheek_patch
"""
from __future__ import annotations

import numpy as np

from . import custom
from .rounds import counts

MARKINGS = ("bib", "cap", "cheek_patch", "fox_face", "merle", "brindle", "tortie", "roan", "leopard", "cheetah", "wrinkles")
DARK_L = 40.0           # a coat darker than this (CIE L*) hides a dark bead / dark thread
LIGHT_THREAD = "#d8d2c8"    # stitched features on a dark coat: a pale grey-cream thread


# ------------------------------------------------------------------------------------------- helpers
def _hex(spec, name):
    hexes = dict(spec.get("colours", {}), black="#151313", white="#f6f3ec")
    if name in hexes:
        return hexes[name]
    if str(name).startswith("#"):
        return str(name)
    return custom.PALETTE.get(name, ("#808080",))[0]


def lightness(spec, name) -> float:
    try:
        return float(custom._lab(_hex(spec, name))[0])
    except (ValueError, TypeError):
        return 50.0


def _host_id(spec, on):
    """The part id an `on` names (an assembly name or a part id)."""
    ids = {p["id"] for p in spec.get("parts", [])}
    if on in ids:
        return on
    for e in spec.get("assembly", []):
        if e.get("name") == on or e.get("name_r") == on:
            return e["part"]
    return on


def eye_items(spec):
    """Every eye on the toy, whatever it is made of: safety eyes / beads (`at`), embroidered satin eyes and stitched
    (closed, sleepy) eyes - the stitch lines a weighted or sleeping toy has instead of beads."""
    out = []
    for f in spec.get("face", []):
        t = f.get("type")
        if t in ("safety_eye", "eye") or (t == "satin" and f.get("role") == "eye"):
            if "at" in f:
                out.append(f)
        elif t == "stitch" and str(f.get("id", "")).startswith(("eye", "closed_eye", "lid")) and f.get("points"):
            out.append(f)
    return out


def _at(f):
    """(round, |az|) of an eye item: its `at`, or the middle of a stitched eye's line."""
    if "at" in f:
        return float(f["at"]["round"]), abs(float(f["at"].get("az", 0.0)))
    P = np.array(f["points"], float)
    return float(P[:, 0].mean()), float(np.abs(P[:, 1]).mean())


def face_frame(spec):
    """(face piece, eye round, eye az, down, nose round, low round): `down` = +1 when the rounds count down the face
    (a head worked crown first), -1 when they count up it (a body worked from the base); `low` = the lowest round of
    the face's embroidery (the mouth's bottom) on that piece. ValueError without eyes."""
    eyes = eye_items(spec)
    if not eyes:
        raise ValueError("this toy has no eyes to place the marking by")
    host = _host_id(spec, eyes[0]["on"])
    er = float(np.mean([_at(f)[0] for f in eyes if _host_id(spec, f["on"]) == host]))
    eaz = float(np.mean([_at(f)[1] for f in eyes if _host_id(spec, f["on"]) == host]))
    nose = next((f for f in spec.get("face", []) if _host_id(spec, f.get("on")) == host and "at" in f
                 and (f.get("id") == "nose" or f.get("type") == "safety_nose" or f.get("role") == "nose")), None)
    rows = []
    for f in spec.get("face", []):
        if _host_id(spec, f.get("on")) != host or f in eyes or f.get("type") in ("blush", "fringe", "strap"):
            continue
        if "at" in f:
            rows.append(float(f["at"]["round"]))
        for r, _ in f.get("points", []):
            rows.append(float(r))
    N = len(counts(custom._part(spec, host)["rounds"]))
    if nose is not None:
        nr = float(nose["at"]["round"])
        down = 1 if nr >= er else -1
    else:
        try:
            down = 1 if custom.surface_place(spec, host, "bottom")["round"] > er else -1
        except Exception:     # noqa: BLE001 - not placed: crown-first heads are the common case
            down = 1 if er < N / 2 else -1
        nr = er + 1.5 * down
    # pieces sewn on the face below the eyes (a muzzle on a one-piece body): their lower edge, in the host's rounds
    rh = float(spec.get("yarn", {}).get("round_mm", 3.6))
    for e in spec.get("assembly", []):
        if _host_id(spec, e.get("on")) != host or "at" not in e or custom.role_of(e["part"]) != "muzzle":
            continue
        try:
            W, _ = custom._size_of(spec, e["part"])
        except Exception:     # noqa: BLE001 - not placed: the seam's round is a fair lower bound
            W = 0.0
        rows.append(float(e["at"]["round"]) + down * (0.5 * W / rh))
        if nose is None:
            nr = float(e["at"]["round"])        # the nose is on the muzzle: the muzzle's middle stands for it
    below = [r for r in rows if (r - er) * down > 0]
    low = (max(below) if down > 0 else min(below)) if below else nr + 1.5 * down
    return host, er, eaz, down, nr, low


def _zone_colour_at(spec, pid, rnd, az):
    """The colour a piece's chart gives the stitch at (round, az), from its plain round / az / shape zones (patches
    placed in millimetres are left out: they need the built toy)."""
    p = custom._part(spec, pid)
    col = p.get("colour")
    for z in p.get("colours", []):
        if "colour" not in z or "patch" in z or "runs" in z or z.get("inner"):
            continue
        r0, r1 = z.get("rounds", [1, 10 ** 6])
        if not r0 <= rnd <= r1:
            continue
        if "az" in z:
            a0, a1 = z["az"]
            if not ((a0 <= az <= a1) or (a0 <= az + 360 <= a1) or (a0 <= az - 360 <= a1)):
                continue
        if "shape" in z:
            from .toy import _in_polygon
            if not bool(np.asarray(_in_polygon(rnd, np.array([az]), z["shape"])).any()):
                continue
        col = z["colour"]
    return col


def _blend(spec, a, b, t):
    """A colour t of the way from a to b (a palette / spec name or #rrggbb), named in the spec."""
    ha, hb = _hex(spec, a), _hex(spec, b)
    ca = np.array([int(ha[i:i + 2], 16) for i in (1, 3, 5)], float)
    cb = np.array([int(hb[i:i + 2], 16) for i in (1, 3, 5)], float)
    m = np.clip(ca + (cb - ca) * t, 0, 255).astype(int)
    return custom.colour_name(spec, "#%02x%02x%02x" % tuple(m))


# ------------------------------------------------------------------------------------------- eyes
def _auto_rim(f, d):
    """The felt circle under a dark bead on a dark coat: a ring of white wide enough to read on a small eye too."""
    ed = float(f.get("size_mm", d) if np.isscalar(f.get("size_mm", d)) else f["size_mm"][0])
    return round(ed + max(2.6, 0.28 * ed), 1)


def eye_contrast(spec):
    """Keep the eyes readable on a dark coat, as a maker would: a white felt circle under a dark safety eye
    (`white_mm`) when the coat round it is dark and the bead is dark too, and stitched features (closed eyes, the
    smile, the line under the nose) in a pale thread instead of a dark one. An eye whose iris is light again (an
    eyes op after the coat) loses the rim this added."""
    try:
        eyes = eye_items(spec)
    except ValueError:
        return
    d = custom._eye_d(spec)
    for f in eyes:
        host = _host_id(spec, f["on"])
        if host not in {p["id"] for p in spec.get("parts", [])}:
            continue
        r, a = _at(f)
        coat = _zone_colour_at(spec, host, r, a)
        if coat is None:
            continue
        if f.get("type") == "safety_eye":
            low = custom._low_contrast(spec, coat, [f])
            if low and not f.get("white_mm"):
                f["white_mm"] = _auto_rim(f, d)
            elif not low and f.get("white_mm") == _auto_rim(f, d) and lightness(spec, coat) < DARK_L:
                f.pop("white_mm")          # the rim this added: the iris reads on its own now
        elif f.get("type") == "stitch":
            if lightness(spec, coat) < DARK_L and lightness(spec, f.get("colour", "black")) < DARK_L + 10:
                f["colour"] = custom.colour_name(spec, LIGHT_THREAD)
    # the rest of the stitched face on a dark face piece (smile, nose line) - not on a light muzzle
    for f in spec.get("face", []):
        if f.get("type") != "stitch" or f in eyes or not f.get("points"):
            continue
        host = _host_id(spec, f.get("on"))
        if host not in {p["id"] for p in spec.get("parts", [])}:
            continue
        r, a = float(f["points"][0][0]), abs(float(f["points"][0][1]))
        coat = _zone_colour_at(spec, host, r, a)
        if coat and lightness(spec, coat) < DARK_L - 10 and lightness(spec, f.get("colour", "black")) < DARK_L:
            f["colour"] = custom.colour_name(spec, LIGHT_THREAD)


# ------------------------------------------------------------------------------------------- face patches
def muzzle_patch(spec, op):
    """The muzzle colour on a toy with no muzzle piece (an embroidered nose on the head, a one-piece body): a soft
    shield of colour round the nose and mouth, drawn in rounds, from a little above the nose to under the mouth and
    a little wider than the nose's span between the eyes (`amount` 0..1, default 0.55)."""
    host, er, eaz, down, nr, low = face_frame(spec)
    p = custom._part(spec, host)
    if any("runs" in z for z in p.get("colours", [])):
        raise ValueError("muzzle colour needs an editable face chart")
    a = float(op.get("amount", 0.55))
    zones = [z for z in p.get("colours", []) if z.get("id") != "muzzle"]
    if a > 0:
        N = len(counts(p["rounds"]))
        top = nr - down * max(0.8, 0.35 * abs(nr - er))      # just above the nose, under the eyes
        bot = low + down * (0.9 + 0.8 * a)
        width = max(14.0, eaz * (0.7 + 0.6 * a))
        edge = []
        for t, k in ((0.0, 0.42), (0.18, 0.86), (0.5, 1.0), (0.82, 0.88), (1.0, 0.45)):
            r = top + (bot - top) * t
            edge.append([round(min(N + 0.4, max(0.6, r)), 2), round(width * k, 1)])
        zones.append({"id": "muzzle", "colour": custom.colour_name(spec, op["colour"]),
                      "shape": edge + [[r, -az] for r, az in reversed(edge)]})
    p["colours"] = zones
    eye_contrast(spec)


def front_patch(spec, kind, op):
    """A chest / belly / bib marking on a toy whose face is on its body (mochi, mini, weighted, food, puppet): the
    patch starts under the mouth and runs down the front, never over the face. ValueError when the face is not on
    the body (the caller's own chest / belly then applies)."""
    host, er, eaz, down, nr, low = face_frame(spec)
    body = (custom.roles(spec).get("body") or [None])[0]
    if host != body:
        raise ValueError("the face is not on the body")
    p = custom._part(spec, body)
    if any("runs" in z for z in p.get("colours", [])):
        raise ValueError("the body already has a fixed chart")
    N = len(counts(p["rounds"]))
    a = float(op.get("amount", 0.5))
    start = low + down * 1.2
    end_lim = (N - 0.6) if down > 0 else 0.6
    room = abs(end_lim - start)
    if room < 1.5:
        raise ValueError("no room under the face for a chest patch")
    reach = room * ({"chest": 0.45, "bib": 0.35, "belly": 0.75}.get(kind, 0.5) + 0.4 * a)
    reach = min(reach, room)
    end = start + down * reach
    w = max(18.0, eaz * (0.9 + 0.9 * a)) * (1.15 if kind == "belly" else 1.0)
    prof = ((0.0, 0.55), (0.25, 0.95), (0.6, 1.0), (1.0, 0.7)) if kind != "bib" else \
        ((0.0, 0.8), (0.4, 1.0), (0.8, 0.6), (1.0, 0.25))
    edge = [[round(start + (end - start) * t, 2), round(w * k, 1)] for t, k in prof]
    zid = f"{kind}"
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") != zid] + [
        {"id": zid, "colour": custom.colour_name(spec, op["colour"]),
         "shape": edge + [[r, -az] for r, az in reversed(edge)]}]
    return zid


def _bib(spec, op):
    """A bird's or a dog's bib: a patch of colour under the beak / chin down the upper chest. On a one-piece toy it
    runs down the front from under the face; on a separate head it takes the chin below the mouth and the top of
    the body's front."""
    try:
        return front_patch(spec, "bib", op)
    except ValueError as ex:
        if "not on the body" not in str(ex):
            raise
    host, er, eaz, down, nr, low = face_frame(spec)
    hp = custom._part(spec, host)
    N = len(counts(hp["rounds"]))
    a = float(op.get("amount", 0.5))
    cname = custom.colour_name(spec, op["colour"])
    start = low + down * 0.8
    end = (N - 0.4) if down > 0 else 0.6
    w = max(20.0, eaz * (0.8 + 0.8 * a))
    edge = [[round(start + (end - start) * t, 2), round(w * k, 1)] for t, k in ((0, 0.5), (0.5, 0.9), (1, 1.0))]
    hp["colours"] = [z for z in hp.get("colours", []) if z.get("id") != "bib"] + [
        {"id": "bib", "colour": cname, "shape": edge + [[r, -az] for r, az in reversed(edge)]}]
    body = (custom.roles(spec).get("body") or [None])[0]
    if body:
        custom.op_marking(spec, {"kind": "chest", "colour": op["colour"], "amount": 0.25 + 0.4 * a})


def _cap(spec, op):
    """A cap: the crown of the head in another colour down to just above the eyes (chickadee, blackcap, the dark
    crown of a husky or a Siamese kitten). `amount` 0..1 = how far down toward the eyes (default 0.7); `back: false`
    stops it at the ears instead of running down the back of the head."""
    host, er, eaz, down, nr, low = face_frame(spec)
    p = custom._part(spec, host)
    if any("runs" in z for z in p.get("colours", [])):
        raise ValueError("cap needs an editable head chart")
    N = len(counts(p["rounds"]))
    a = float(op.get("amount", 0.7))
    top = custom.surface_place(spec, host, "top")["round"]
    # the front edge stops above the eyes, the back edge drops lower on the nape (a cap, not a beanie)
    front = top + (er - top) * min(0.85, 0.35 + 0.5 * a) - down * 0.6
    back = top + (er - top) * min(1.25, 0.6 + 0.6 * a) if op.get("back", True) else front
    lim = lambda r: round(min(N + 0.4, max(0.6, r)), 2)   # noqa: E731
    shape = [[lim(top - down * 1.0), -180], [lim(top - down * 1.0), 180],
             [lim(back), 180], [lim(back * 0.5 + front * 0.5), 110], [lim(front), 60], [lim(front + down * 0.4), 0],
             [lim(front), -60], [lim(back * 0.5 + front * 0.5), -110], [lim(back), -180]]
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") != "cap"] + [
        {"id": "cap", "colour": custom.colour_name(spec, op["colour"]), "shape": shape}]
    eye_contrast(spec)


def _cheek_patch(spec, op):
    """A coloured cheek patch behind and under each eye (a cockatiel's orange cheek, a bird's ear covert, a
    panda-like smudge): embroidered on small toys, a colour change on big ones. `side` L | R | both, `amount` size."""
    d = custom._eye_d(spec)
    a = float(op.get("amount", 0.5))
    side = str(op.get("side", "both"))
    sides = ["L", "R"] if side == "both" else [side.upper()[:1]]
    w, h = d * (0.9 + 0.7 * a), d * (0.8 + 0.6 * a)
    made = []
    for s in sides:
        made.append(custom._spot(spec, {"near": f"eye_{s}", "place": "outer", "colour": op["colour"],
                                        "size_mm": [round(w, 1), round(h, 1)],
                                        "offset_mm": [round(-0.15 * d, 1), round(-0.55 * d, 1)], "wobble": 0.1,
                                        "method": op.get("method", "auto")}))
    return made


def fox_mask(er, eaz, down, N):
    """A fox's white cheeks on a head as a (round, az) polygon: an arch over each eye, a dip to the nose bridge
    between them, out over the cheeks and down to the chin. `down` = +1 on a head worked crown first."""
    k = N / 24.0
    lim = lambda r: round(min(N + 0.4, max(0.6, r)), 2)   # noqa: E731
    half = [(er + down * 0.3, 0), (er - down * 0.7 * k, eaz * 0.5), (er - down * 2.0 * k, eaz),
            (er - down * 2.0 * k, eaz + 11), (er + down * 0.4, eaz + 32), (er + down * 1.8 * k, eaz + 54),
            (er + down * 9.0 * k, eaz + 60)]
    return [[lim(r), a] for r, a in half] + [[lim(r), -a] for r, a in reversed(half[1:])]


def _fox_face(spec, op):
    """White cheeks and a dark nose on a separate head: what turns a cat's head into a fox's."""
    host, er, eaz, down, nr, low = face_frame(spec)
    if host == (custom.roles(spec).get("body") or [None])[0]:
        raise ValueError("fox_face needs a separate head")
    p = custom._part(spec, host)
    if any("runs" in z for z in p.get("colours", [])):
        raise ValueError("fox_face needs an editable head chart")
    N = len(counts(p["rounds"]))
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") not in ("muzzle", "fox_face")] + [
        {"id": "fox_face", "colour": custom.colour_name(spec, op["colour"]), "shape": fox_mask(er, eaz, down, N)}]
    dark = custom.colour_name(spec, op.get("dark", "charcoal"))
    for f in spec.get("face", []):
        if f.get("on") == host and f.get("type") == "satin" and abs(float((f.get("at") or {}).get("az", 99))) < 0.5:
            f.update(shape="oval", colour=dark)
    for f in eye_items(spec):                     # coloured eyes (realistic): a fox's warm amber, softer pupils
        if f.get("iris"):
            spec["colours"]["amber"] = "#a8692c"
            f.update(iris="amber", pupil=0.7)
    for q in spec["parts"]:                       # a sewn muzzle is white with a dark nose too
        if custom.role_of(q["id"]) == "muzzle":
            q["colour"] = custom.colour_name(spec, op["colour"])
            for f in spec.get("face", []):
                if f.get("on") == q["id"] and f.get("type") == "satin":
                    f["colour"] = dark
    # whiskers are a cat's: a fox reads by its cheeks
    spec["face"] = [f for f in spec["face"] if not (
        f.get("on") == host and f.get("type") == "stitch" and len(f.get("points") or []) == 2
        and min(abs(q[1]) for q in f["points"]) > eaz)]


def marking(spec, kind, op):
    """Marking kinds handled in this module."""
    if kind == "bib":
        return _bib(spec, op)
    if kind == "cap":
        return _cap(spec, op)
    if kind == "cheek_patch":
        return _cheek_patch(spec, op)
    if kind == "fox_face":
        return _fox_face(spec, op)
    if kind in PATTERNS:
        return pattern(spec, kind, op)
    if kind == "wrinkles":
        return _wrinkles(spec, op)
    raise ValueError(f"unknown marking {kind!r}")


def _wrinkles(spec, op):
    """Forehead wrinkles (Sphynx, Shar Pei, Pug, Bulldog): `count` (default 3) short curved lines of back stitch
    above the eyes, in a shade a little darker than the skin (or `colour`), the top one the shortest."""
    host, er, eaz, down, _nr, _low = face_frame(spec)
    n = int(op.get("count", 3))
    if not 1 <= n <= 5:
        raise ValueError("wrinkles count is 1..5")
    spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith("wrinkle")]
    skin = _zone_colour_at(spec, host, er - down * 3.0, 0.0)
    c = custom.colour_name(spec, op["colour"]) if op.get("colour") else _blend(spec, skin, "#3a2a24", 0.32)
    N = len(counts(custom._part(spec, host)["rounds"]))
    w = max(12.0, abs(eaz) * 0.85)
    for i in range(n):
        r0 = er - down * (2.4 + 1.25 * i)
        if not 1.0 <= r0 <= N - 1.0:
            break
        half = w * (1.0 - 0.16 * i)
        pts = []
        for k, z in enumerate(np.linspace(-half, half, 5)):
            lift = 0.45 * (1.0 - (z / half) ** 2)           # each line arches up a little in the middle
            pts.append([round(r0 - down * lift, 2), round(float(z), 1)])
        spec["face"].append({"type": "stitch", "on": host, "points": pts, "colour": c, "id": f"wrinkle_{i + 1}",
                             "thickness_mm": round(0.5 * float(spec.get("yarn", {}).get("thickness_mm", 1.9)), 2)})


# ------------------------------------------------------------------------------------------- coat patterns
# New marking kinds (2026-12-19): the patterns a breed's coat is known by, as a maker would work them on a toy.
#   merle    torn dark blotches of every size on a lighter coat (blue / red merle: Aussie, Border Collie, Dachshund
#            dapple, Catahoula): a few big patches, more middle ones, flecks; one eye often in a patch
#   brindle  broken, wavy dark streaks across the back and flanks (tiger stripes on a fawn / brown coat: Boxer,
#            Greyhound, Staffie, Frenchie, Cane Corso, Akita)
#   tortie   a mottled mix of the coat (black) with a second colour (red / cream) in patches of every size, often a
#            split down the face (tortoiseshell cats; with white it is calico - use a white coat and `colours`)
#   roan     fine flecks of colour on a white coat, denser toward the head and legs (German Shorthaired Pointer,
#            Bluetick / English Coonhound, Australian Cattle Dog, roan Cocker Spaniel); `ticks` for cats
#   leopard  rosettes: broken rings of 2 to 4 dark arcs round a warm centre, small solid spots on the head and legs
#            (Bengal, Ocicat, leopard, jaguar, snow leopard with a pale coat)
#   cheetah  round solid spots all over, smaller on the head and legs (cheetah, Egyptian Mau, Dalmatian with black)
# Common keys: colour (the pattern's colour), amount 0..1 (how much coat it covers, default per kind), seed,
# on (pieces / targets, default head, body, tail, ears, legs as they exist).
PATTERNS = ("merle", "brindle", "tortie", "roan", "leopard", "cheetah")
_PATTERN_ON = ("head", "body", "tail", "ears", "legs")


def _pattern_pieces(spec, on):
    """[(part id, role)] of the pieces a pattern goes on, only those that exist and are crocheted in rounds."""
    on = on or _PATTERN_ON
    on = [on] if isinstance(on, str) else list(on)
    seen, out = set(), []
    for t in on:
        try:
            pids = custom._parts(spec, t)
        except ValueError:
            continue
        for pid in pids:
            p = custom._part(spec, pid)
            if pid in seen or "rounds" not in p:
                continue
            if any("runs" in z for z in p.get("colours", [])):
                continue
            seen.add(pid)
            out.append((pid, custom.role_of(pid)))
    if not out:
        raise ValueError("this toy has no crocheted coat pieces for the pattern")
    return out


class _Piece:
    """A piece's rounds in millimetres: how many degrees a millimetre is at each round, the round height."""

    def __init__(self, spec, pid):
        p = custom._part(spec, pid)
        self.id, self.p = pid, p
        self.c = counts(p["rounds"])
        self.N = len(self.c)
        y = spec.get("yarn", {})
        self.sw = float(y.get("stitch_mm", 4.0))
        self.rh = float(y.get("round_mm", 3.6))
        self.face = None
        try:
            host, er, eaz, down, nr, low = face_frame(spec)
            if host == pid:
                self.face = (er, eaz, down, nr, low)
        except ValueError:
            pass

    def deg_per_mm(self, r):
        n = self.c[int(np.clip(round(r) - 1, 0, self.N - 1))]
        return 360.0 / max(6.0, n * self.sw)

    def area_mm2(self):
        return float(sum(self.c)) * self.sw * self.rh

    def in_face(self, r, az, margin=1.0):
        """Inside the face (eyes, nose, mouth) with `margin` (rounds) round it."""
        if self.face is None:
            return False
        er, eaz, down, nr, low = self.face
        lo, hi = sorted((er - down * (1.6 + margin), low + down * (0.6 + margin)))
        a = abs((az + 180) % 360 - 180)
        return lo <= r <= hi and a <= eaz + 16 + 12 * margin

    def clamp_r(self, r):
        return float(np.clip(r, 0.6, self.N + 0.4))


def _blob(pc, rc, ac, w_mm, h_mm, rng, rag=0.25, n=16, rot=0.0):
    """An organic closed polygon [[round, az], ...] centred at (rc, ac), w_mm across the rounds' direction and h_mm
    up the piece; `rag` = how torn the edge is (0 smooth .. 0.5 ragged)."""
    ph = rng.uniform(0, 2 * np.pi, 4)
    amp = rng.uniform(0.4, 1.0, 4) * rag
    k = pc.deg_per_mm(rc)
    pts = []
    for i in range(n):
        t = 2 * np.pi * i / n
        s = 1 + amp[0] * np.sin(2 * t + ph[0]) + amp[1] * np.sin(3 * t + ph[1]) \
            + 0.6 * amp[2] * np.sin(5 * t + ph[2]) + 0.35 * amp[3] * np.sin(7 * t + ph[3])
        s = max(0.35, s)
        x, y = 0.5 * w_mm * s * np.cos(t), 0.5 * h_mm * s * np.sin(t)
        x, y = x * np.cos(rot) - y * np.sin(rot), x * np.sin(rot) + y * np.cos(rot)
        pts.append([round(pc.clamp_r(rc + y / pc.rh), 2), round(ac + x * k, 1)])
    return pts


def _free(placed, pid, r, az, rr, ra):
    for q, r0, a0, rr0, ra0 in placed:
        if q != pid:
            continue
        da = abs((az - a0 + 180) % 360 - 180)
        if ((r - r0) / (rr + rr0)) ** 2 + (da / (ra + ra0)) ** 2 < 1.0:
            return False
    return True


def _zones_add(spec, pid, zid, zones):
    p = custom._part(spec, pid)
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") != zid] + zones


def _merle(spec, op, rng):
    """Torn blotches: per piece a share of its area (amount, default 0.38) in patches of falling size."""
    c = custom.colour_name(spec, op["colour"])
    mid = custom.colour_name(spec, op["mottle"]) if op.get("mottle") else None
    a = float(op.get("amount", 0.38))
    eye_patch = op.get("eye_patch", True)
    for pid, role in _pattern_pieces(spec, op.get("on")):
        pc = _Piece(spec, pid)
        zones, placed = [], []
        target = a * pc.area_mm2() * (0.8 if role in ("front_leg", "hind_leg", "haunch") else 1.0)
        size0 = np.sqrt(pc.area_mm2()) * (0.42 if role in ("head", "body") else 0.55)
        got, tries = 0.0, 0
        while got < target and tries < 160:
            tries += 1
            frac = rng.uniform(0, 1)
            # size spread: a few big torn patches, many middle ones, small flecks
            s = size0 * (1.0 if frac < 0.18 else 0.6 if frac < 0.55 else 0.32) * rng.uniform(0.75, 1.25)
            w, h = s * rng.uniform(0.8, 1.35), s * rng.uniform(0.6, 1.0)
            rc = rng.uniform(1.2, pc.N - 0.2)
            ac = rng.uniform(-180, 180)
            rr, ra = 0.5 * h / pc.rh, 0.5 * w * pc.deg_per_mm(rc)
            if pc.in_face(rc, ac, margin=0.4) or not _free(placed, pid, rc, ac, rr * 0.75, ra * 0.75):
                continue
            placed.append((pid, rc, ac, rr, ra))
            col = mid if (mid and rng.uniform() < 0.35) else c
            zones.append({"id": "merle", "colour": col, "shape": _blob(pc, rc, ac, w, h, rng, rag=0.42, n=18,
                                                                       rot=rng.uniform(-0.6, 0.6))})
            got += 0.75 * w * h
        if pc.face is not None and eye_patch:
            # a merle's face: often one eye in a dark patch (the other side shows the coat)
            er, eaz, down, nr, low = pc.face
            side = 1 if rng.uniform() < 0.5 else -1
            w, h = 2.4 * custom._eye_d(spec), 2.2 * custom._eye_d(spec)
            zones.append({"id": "merle", "colour": c,
                          "shape": _blob(pc, er - down * 0.3, side * eaz * 1.08, w, h, rng, rag=0.3, n=16)})
        if zones:
            _zones_add(spec, pid, "merle", zones)


def _brindle(spec, op, rng):
    """Broken wavy streaks across the rounds: each a thin band (about one round tall) running round part of the
    piece, its height wandering; the front of the chest and the face stay clearer."""
    a = float(op.get("amount", 0.5))
    shade = op.get("shade")
    for pid, role in _pattern_pieces(spec, op.get("on")):
        if role in ("ear", "muzzle"):
            continue
        pc = _Piece(spec, pid)
        c = custom.colour_name(spec, op["colour"]) if not shade else _blend(spec, pc.p.get("colour"), op["colour"],
                                                                              float(shade))
        zones = []
        step = max(1.5, 2.6 - 1.4 * a) * (1.6 if role == "head" else 1.0)   # rounds between streaks
        r = rng.uniform(1.0, step)
        while r < pc.N - 0.3:
            n_seg = int(rng.integers(3, 6))
            for _ in range(n_seg):
                length = rng.uniform(26, 70) * (1.4 if role == "tail" else 1.0)
                a0 = rng.uniform(-180, 180)
                if role in ("body",) and abs(((a0 + length / 2) + 180) % 360 - 180) < 40 and rng.uniform() < 0.7:
                    a0 += 180                              # most streaks on the back and flanks, not the chest
                rr = r + rng.normal(0, 0.35)
                th = rng.uniform(0.28, 0.5) * (1 + 0.3 * a)    # half-thickness in rounds: one round, often less
                n = 9
                top, bot = [], []
                ph, wav = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.5)
                for i in range(n):
                    t = i / (n - 1)
                    az = a0 + length * t
                    taper = np.sin(np.pi * (0.08 + 0.84 * t)) ** 0.6
                    mid_r = rr + wav * np.sin(2.2 * np.pi * t + ph)
                    if pc.in_face(mid_r, az, margin=0.3):
                        taper *= 0.0
                    top.append([round(pc.clamp_r(mid_r - th * taper), 2), round(az, 1)])
                    bot.append([round(pc.clamp_r(mid_r + th * taper), 2), round(az, 1)])
                if max(p[0] for p in bot) - min(p[0] for p in top) < 0.3:
                    continue
                zones.append({"id": "brindle", "colour": c, "shape": top + bot[::-1]})
            r += step * rng.uniform(0.8, 1.2)
        if zones:
            _zones_add(spec, pid, "brindle", zones)


def _tortie(spec, op, rng):
    """Mottled patches of the second colour(s) over the coat, every size down to a few stitches; on the face a
    soft split (one cheek red, the other dark) - `colours` [red, cream] or `colour`."""
    cols = [custom.colour_name(spec, x) for x in (op.get("colours") or [op["colour"]])]
    a = float(op.get("amount", 0.45))
    for pid, role in _pattern_pieces(spec, op.get("on")):
        pc = _Piece(spec, pid)
        zones, placed = [], []
        target = a * pc.area_mm2()
        size0 = np.sqrt(pc.area_mm2()) * 0.3
        got, tries = 0.0, 0
        while got < target and tries < 220:
            tries += 1
            frac = rng.uniform()
            s = size0 * (1.0 if frac < 0.25 else 0.55 if frac < 0.65 else 0.28) * rng.uniform(0.7, 1.3)
            w, h = s * rng.uniform(0.9, 1.6), s * rng.uniform(0.6, 1.0)
            rc, ac = rng.uniform(1.0, pc.N), rng.uniform(-180, 180)
            rr, ra = 0.5 * h / pc.rh, 0.5 * w * pc.deg_per_mm(rc)
            if pc.in_face(rc, ac, margin=0.0) or not _free(placed, pid, rc, ac, rr * 0.55, ra * 0.55):
                continue
            placed.append((pid, rc, ac, rr, ra))
            zones.append({"id": "tortie", "colour": cols[int(rng.integers(len(cols)))],
                          "shape": _blob(pc, rc, ac, w, h, rng, rag=0.35, n=14, rot=rng.uniform(-1, 1))})
            got += 0.7 * w * h
        # tortoiseshell is brindled as well as patched: single-stitch flecks of the red over the dark and back
        if op.get("flecks", True):
            fl = []
            for i, n in enumerate(pc.c, 1):
                if n < 8:
                    continue
                for az in rng.uniform(-180, 180, int(rng.binomial(n, 0.07))):
                    if not pc.in_face(i, az, margin=0.0):
                        fl.append([float(i), round(float(az), 1), 0.45, round(0.5 * 360.0 / n, 2)])
            if fl:
                zones.insert(0, {"id": "tortie", "colour": cols[-1], "spots": fl})
        if pc.face is not None and op.get("split", True):
            er, eaz, down, nr, low = pc.face
            side = 1 if rng.uniform() < 0.5 else -1
            lo, hi = er - down * 3.5, low + down * 1.0
            pts = [[pc.clamp_r(lo), side * 4], [pc.clamp_r(lo), side * (eaz + 40)],
                   [pc.clamp_r(hi), side * (eaz + 34)], [pc.clamp_r(hi), side * 3], [pc.clamp_r(nr), side * 1.5]]
            zones.append({"id": "tortie", "colour": cols[0], "shape": [[round(r, 2), round(z, 1)] for r, z in pts]})
        if zones:
            _zones_add(spec, pid, "tortie", zones)


def _roan(spec, op, rng):
    """Flecks of one stitch (some two) scattered over the coat: `amount` 0..1 = density (default 0.35); denser on
    the legs and head, as on a ticked hound; a `spots` zone of tiny ellipses, so each fleck is a stitch."""
    c = custom.colour_name(spec, op["colour"])
    a = float(op.get("amount", 0.35))
    for pid, role in _pattern_pieces(spec, op.get("on")):
        pc = _Piece(spec, pid)
        dens = a * (1.35 if role in ("front_leg", "hind_leg", "haunch", "head", "muzzle") else 1.0)
        spots = []
        prev = np.zeros(0)
        for i, n in enumerate(pc.c, 1):
            if n < 6:
                prev = np.zeros(0)
                continue
            st = 360.0 / n
            k = int(rng.binomial(n, min(0.42, 0.3 * dens)))
            cand = np.sort(rng.uniform(-180, 180, 3 * k + 2))
            row = []
            for az in cand:
                if len(row) >= k:
                    break
                # a fleck is one stitch: keep two stitches clear beside it and not right over last round's
                if row and abs(((az - row[-1]) + 180) % 360 - 180) < 2.2 * st:
                    continue
                if len(prev) and np.min(np.abs(((prev - az) + 180) % 360 - 180)) < 0.9 * (360.0 / max(6, n)):
                    continue
                if pc.in_face(i, az, margin=0.0):
                    continue
                row.append(float(az))
            prev = np.array(row)
            for az in row:
                wide = 1.0 if rng.uniform() < 0.8 else 1.7
                spots.append([float(i), round(az, 1), 0.45, round(0.5 * st * wide, 2)])
        if spots:
            _zones_add(spec, pid, "roan", [{"id": "roan", "colour": c, "spots": spots}])


def _spotted(spec, op, rng, rosette):
    """Rosettes (broken rings round a warm centre) or solid spots, embroidered: satin centres, backstitched arcs.
    Small solid spots on the legs as a colour change (single stitches stay crisp there)."""
    c = custom.colour_name(spec, op["colour"])
    d = custom._eye_d(spec)
    a = float(op.get("amount", 0.5))
    centre = op.get("centre")
    if rosette and not centre:
        base = custom._part(spec, (custom.roles(spec).get("body") or custom.roles(spec).get("head")
                                   or [spec["parts"][0]["id"]])[0]).get("colour")
        rgb = np.array([int(_hex(spec, base)[i:i + 2], 16) for i in (1, 3, 5)], float)
        warm = np.clip(rgb * 0.62 + np.array([18, 0, -12]), 0, 255).astype(int)
        centre = "#%02x%02x%02x" % tuple(warm)
    cc = custom.colour_name(spec, centre) if rosette else None
    face = spec.setdefault("face", [])
    face[:] = [f for f in face if not str(f.get("id", "")).startswith(("rosette", "cheetah"))]
    n_made = 0
    for pid, role in _pattern_pieces(spec, op.get("on")):
        pc = _Piece(spec, pid)
        legs = role in ("front_leg", "hind_leg", "haunch", "ear")
        if legs or pc.N < 5:
            # little solid dots in the coat's stitches
            spots = []
            for i, n in enumerate(pc.c, 1):
                if n < 6 or i < 2 or rng.uniform() > 0.55 + 0.3 * a:
                    continue
                for az in rng.uniform(-180, 180, int(rng.integers(1, 3))):
                    spots.append([float(i), round(float(az), 1), 0.5, round(0.55 * 360.0 / n * 1.4, 2)])
            if spots and role != "ear":
                _zones_add(spec, pid, "spotted", [{"id": "spotted", "colour": c, "spots": spots}])
            continue
        small = role == "head" or role == "tail"
        s0 = d * (0.62 if small else 0.95) * (1.15 if rosette else 0.8)
        density = (0.16 + 0.14 * a) * (0.85 if small else 1.0)
        n_want = int(density * pc.area_mm2() / (s0 * s0))
        placed, tries = [], 0
        while len(placed) < n_want and tries < 30 * max(1, n_want):
            tries += 1
            rc = rng.uniform(1.5 if role != "body" else 1.0, pc.N - 0.6)
            ac = rng.uniform(-180, 180)
            s = s0 * rng.uniform(0.75, 1.25)
            rr, ra = 0.55 * s / pc.rh, 0.55 * s * pc.deg_per_mm(rc)
            if pc.in_face(rc, ac, margin=0.6) or not _free(placed, pid, rc, ac, rr, ra):
                continue
            if role == "body" and abs(ac) < 30 and rng.uniform() < 0.5:
                continue                                  # the chest is paler / less spotted
            placed.append((pid, rc, ac, rr, ra))
            n_made += 1
            rot = float(rng.uniform(-35, 35))
            if not rosette or small and rng.uniform() < 0.6:
                face.append({"type": "satin", "on": pid, "at": {"round": round(rc, 2), "az": round(ac, 1)},
                             "width_mm": round(s * (0.62 if rosette else 0.8), 1),
                             "height_mm": round(s * (0.5 if rosette else 0.7), 1), "shape": "oval",
                             "thickness_mm": 1.4, "colour": c, "rotate": rot, "id": f"cheetah{n_made}"})
                continue
            # a rosette: a warm centre and 2-4 dark arcs round it, with gaps (an open, broken ring)
            face.append({"type": "satin", "on": pid, "at": {"round": round(rc, 2), "az": round(ac, 1)},
                         "width_mm": round(0.62 * s, 1), "height_mm": round(0.48 * s, 1), "shape": "oval",
                         "thickness_mm": 1.2, "colour": cc, "rotate": rot, "id": f"rosette{n_made}c"})
            k = pc.deg_per_mm(rc)
            n_arc = int(rng.integers(3, 5))
            gaps = np.sort((np.arange(n_arc) + rng.uniform(-0.25, 0.25, n_arc)) * 2 * np.pi / n_arc
                           + rng.uniform(0, 2 * np.pi))
            ring = 0.42 * s
            for j in range(n_arc):
                t0 = gaps[j] + rng.uniform(0.12, 0.24)
                t1 = (gaps[(j + 1) % n_arc] + (2 * np.pi if j == n_arc - 1 else 0)) - rng.uniform(0.12, 0.24)
                if t1 - t0 < 0.5:
                    continue
                pts = []
                for t in np.linspace(t0, t1, max(3, int((t1 - t0) / 0.45) + 1)):
                    x, y = ring * 1.12 * np.cos(t), ring * 0.9 * np.sin(t)
                    pts.append([round(pc.clamp_r(rc + y / pc.rh), 2), round(ac + x * k, 1)])
                face.append({"type": "stitch", "on": pid, "points": pts, "colour": c,
                             "thickness_mm": round(max(1.6, 0.26 * s), 1), "id": f"rosette{n_made}a{j}"})
    return n_made


def pattern(spec, kind, op):
    """Apply a coat pattern marking (PATTERNS)."""
    if not op.get("colour") and not op.get("colours"):
        raise ValueError(f"{kind} needs a colour")
    if "colour" not in op:
        op = dict(op, colour=op["colours"][0])
    rng = np.random.default_rng(int(op.get("seed", 7)))
    if kind == "merle":
        return _merle(spec, op, rng)
    if kind == "brindle":
        return _brindle(spec, op, rng)
    if kind == "tortie":
        return _tortie(spec, op, rng)
    if kind == "roan":
        return _roan(spec, op, rng)
    if kind in ("leopard", "cheetah"):
        return _spotted(spec, op, rng, rosette=kind == "leopard")
    raise ValueError(f"unknown coat pattern {kind!r}")


# fur: how the coat's pieces are finished ---------------------------------------------------------------------
# `{"op": "coat", "kind": "brushed" | "boucle" | "silky", "amount": 0..1, "length": 1.0, "parts": [...]}`
# sets the part key `fluff` (toy._fluff) on the coat's pieces: a slicker brush pulls the fibres of an acrylic or wool
# yarn out into a soft halo that hides the stitches (Pomeranian, Samoyed, Persian, Maine Coon, Angora), a boucle
# yarn's little loops (Poodle, Bichon), or a long brushed coat combed straight down (Maltese, Yorkie, Shih Tzu).
FURS = ("brushed", "boucle", "silky")
FUR = {
    "brushed": {"amount": 0.8},
    "boucle": {"amount": 0.8, "curl": 1.0},
    "silky": {"amount": 0.85, "droop": 1.0, "lift": 0.08, "long": 2.6, "comb": "down", "density": 1.6},
}
# how much of the coat each kind of piece gets: the muzzle and the paws are brushed lightly, short fur on the ears
FUR_ROLE = {"head": (1.0, 1.0), "body": (1.0, 1.0), "tail": (1.0, 1.15), "ear": (0.8, 0.6), "muzzle": (0.45, 0.45),
            "front_leg": (0.85, 0.8), "hind_leg": (0.85, 0.8), "haunch": (0.95, 0.9)}


def fur(spec, kind, op):
    """Brush (or boucle, or comb out long) the coat's pieces: `parts` (default: every coat piece - head, body,
    tail, ears, muzzle, legs; never the eyes, nose, inner ears or accessories), `amount` 0..1 (0 = plain stitches
    again), `length` (x the kind's own fibre length)."""
    if kind not in FUR:
        raise ValueError(f"fur kind must be one of {', '.join(FURS)}")
    base = dict(FUR[kind])
    amount = float(op.get("amount", base.pop("amount")))
    base.pop("amount", None)
    if not 0.0 <= amount <= 1.0:
        raise ValueError("coat amount is 0..1")
    k_len = float(op.get("length", 1.0))
    if not 0.2 <= k_len <= 3.0:
        raise ValueError("coat length is 0.2..3 (x the usual fibre length)")
    long_k = base.pop("long", 1.0) * k_len
    th = float(spec.get("yarn", {}).get("thickness_mm", 0.45 * float(spec.get("yarn", {}).get("stitch_mm", 4.0))))
    rs = custom.roles(spec)
    if op.get("parts"):
        ids = [pid for t in op["parts"] for pid in custom._parts(spec, t)]
        role = {pid: custom.role_of(pid) or "body" for pid in ids}
    else:
        role = {pid: r for r, pids in rs.items() if r in FUR_ROLE for pid in pids}
    if not role:
        raise ValueError("the toy has no coat pieces to brush")
    for pid, r in role.items():
        p = custom._part(spec, pid)
        if amount <= 0:
            p.pop("fluff", None)
            continue
        ka, kl = FUR_ROLE.get(r, (1.0, 1.0))
        fl = dict(base)
        fl["amount"] = round(min(1.0, amount * ka), 3)
        if long_k != 1.0 or kl != 1.0:
            a = fl["amount"]
            L = (1.3 + 0.7 * a) * th if fl.get("curl") else (2.2 + 3.4 * a) * th      # toy._fluff's own length
            fl["length_mm"] = round(L * long_k * kl, 2)
        p["fluff"] = fl
