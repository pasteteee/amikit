"""Coat colours: the colour changes, patches and embroidered features that make a breed's coat, worked out on any
style's toy (a separate head and body, a one-piece mochi / mini / weighted body, a finger-puppet tube).

Everything here rewrites the spec in the engine's own terms (colour zones in rounds and degrees, `white_mm` felt
under an eye, thread colours), so the written pattern says exactly where each colour starts.

Called from custom.py:
  eye_contrast(spec)        after a coat colour or an eye colour changes: a dark bead on a dark coat gets a white
                            felt rim (`white_mm`), then thread_contrast
  thread_contrast(spec)     after the other ops: closed eyes and smiles in a thread that shows on the coat under them
  muzzle_patch(spec, op)    `colour muzzle` / `marking muzzle` on a toy with no separate muzzle piece
  front_patch(spec, k, op)  `marking chest|belly` on a one-piece toy whose face is on the body: below the face
  MARKINGS                  marking kinds handled here: bib, cap, cheek_patch
"""
from __future__ import annotations

import copy
import re

import numpy as np

from . import custom
from .rounds import counts

MARKINGS = ("bib", "cap", "cheek_patch", "fox_face", "merle", "brindle", "tortie", "roan", "leopard", "cheetah", "wrinkles")
DARK_L = 40.0           # a coat darker than this (CIE L*) hides a dark bead / dark thread
LIGHT_THREAD = "#d8d2c8"    # stitched features on a dark coat: a pale grey-cream thread
DARK_THREAD = "#1f1613"     # and on any other coat, where their own colour is too near to it
LINE_L = 28.0           # a line of thread closer to the coat's lightness than this is lost on it
LID_SAG = 0.31          # how far the middle of a closed lid hangs, of its width
# a black bead on a black patch: the colour of its iris, a warm brown rim, and the pupil's share of it. Without one the eye
# is lost there, and a white one stares as if startled
EYE_ON_BLACK = ("#6b4530", 0.86)
PATCH_ROLL = -65.0      # how a panda's oval eye patch is turned: upright, its upper end a little nearer to the other one
PATCH_LID = 0.7         # how wide a closed lid is on it, of the patch


# ------------------------------------------------------------------------------------------- helpers
def _hex(spec, name):
    hexes = {**spec.get("colours", {}), **custom.OWN_SHADE}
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


def _apart(spec, a, b) -> float:
    """How far apart two colours look (CIE Lab): a pink line on a pale pink snout shows by its red alone."""
    try:
        return float(np.linalg.norm(np.subtract(custom._lab(_hex(spec, a)), custom._lab(_hex(spec, b)))))
    except (ValueError, TypeError):
        return 100.0


def _host_id(spec, on):
    """The part id an `on` names (an assembly name or a part id)."""
    ids = {p["id"] for p in spec.get("parts", [])}
    if on in ids:
        return on
    for e in spec.get("assembly", []):
        if e.get("name") == on or e.get("name_r") == on:
            return e["part"]
    return on


CLOSED_EYE = re.compile(r"eye(?!brow|lash)|closed_eye|sleep_eye|lid")      # (their ids)


def closed_eye(f):
    """An eye stitched as a line, a sleeping or a smiling one (a brow is none)."""
    return f.get("type") == "stitch" and bool(f.get("points")) and CLOSED_EYE.match(str(f.get("id", ""))) is not None


def eye_items(spec):
    """Every eye on the toy, whatever it is made of: safety eyes / beads (`at`), embroidered satin eyes and stitched
    (closed, sleepy) eyes - the stitch lines a weighted or sleeping toy has instead of beads."""
    out = []
    for f in spec.get("face", []):
        t = f.get("type")
        if t in ("safety_eye", "eye") or (t == "satin" and f.get("role") == "eye"):
            if "at" in f:
                out.append(f)
        elif closed_eye(f):
            out.append(f)
    return out


def _at(f):
    """(round, |az|) of an eye item: its `at`, or the middle of a stitched eye's line."""
    if "at" in f:
        return float(f["at"]["round"]), abs(float(f["at"].get("az", 0.0)))
    P = np.array(f["points"], float)
    return float(P[:, 0].mean()), float(np.abs(P[:, 1]).mean())


def eye_place(f):
    """Where an eye item is on its piece, {"round", "az"}, on its own side of the face."""
    if "at" in f:
        return f["at"]
    r, az = _at(f)
    return {"round": round(r, 2), "az": round(float(np.copysign(az, np.mean([q[1] for q in f["points"]]))), 2)}


def closed_lid(spec, on, at, width_mm, down=1):
    """The points of a closed eye round `at` on the piece `on`: a lash line `width_mm` wide that hangs in the middle, the calm
    lid of a sleeper. `down` = +1 where the rounds count down the face (a head worked crown first), else -1."""
    pc, r, az = _Piece(spec, on), float(at["round"]), float(at.get("az", 0.0))
    k = pc.deg_per_mm(r)
    return [[round(r + down * LID_SAG * width_mm / pc.rh * (0.55 - x * x), 2), round(az + 0.5 * width_mm * k * x, 2)]
            for x in (-1.0, -0.55, 0.0, 0.55, 1.0)]


def patch_lid(spec, pid, roll):
    """The points of a closed eye on the sewn-on eye patch `pid` that is turned by `roll`: such a lid too, level on the face."""
    from .piece import PieceDef
    from .toy import DEFAULT_YARN
    patch = PieceDef(pid, custom._part(spec, pid), {**DEFAULT_YARN, **spec.get("yarn", {})})
    r, az = (g.ravel() for g in np.meshgrid(np.arange(0.0, patch.N, 0.05), np.arange(0.0, 360.0, 3.0), indexing="ij"))
    up, out = patch.flat_points(r, np.radians(az))          # (as it lies unturned)
    a = np.radians(-roll)
    x, y = up * np.sin(a) + out * np.cos(a), up * np.cos(a) - out * np.sin(a)
    wide = PATCH_LID * float(np.ptp(x))
    near = [int(np.argmin((x - 0.5 * wide * q) ** 2 + (y + LID_SAG * wide * (0.55 - q * q)) ** 2))
            for q in (-1.0, -0.55, 0.0, 0.55, 1.0)]
    return [[round(float(r[k]), 2), float(az[k])] for k in near]


def lid_width(spec):
    """The width (mm) of the toy's closed eyes, None when its eyes are open."""
    f = next(iter(eye_items(spec)), None)
    if f is None or f.get("type") != "stitch":
        return None
    a = [q[1] for q in f["points"]]
    return (max(a) - min(a)) / _Piece(spec, _host_id(spec, f["on"])).deg_per_mm(_at(f)[0])


def _on_face(spec, f):
    """(face piece, round, |az|) of an eye: a bead on an eyeball looks out from where the eyeball is sewn on."""
    host, (r, az) = _host_id(spec, f["on"]), _at(f)
    e = next((e for e in spec.get("assembly", []) if e["part"] == host and "on" in e), None)
    if e is not None and "ball" in host.casefold() and isinstance((e.get("at") or {}).get("round"), (int, float)):
        return _host_id(spec, e["on"]), float(e["at"]["round"]), abs(float(e["at"].get("az", 0.0)))
    return host, r, az


def face_frame(spec):
    """(face piece, eye round, eye az, down, nose round, low round): `down` = +1 when the rounds count down the face
    (a head worked crown first), -1 when they count up it (a body worked from the base); `low` = the lowest round of
    the face's embroidery (the mouth's bottom) on that piece. ValueError without eyes."""
    eyes = eye_items(spec)
    if not eyes:
        raise ValueError("this toy has no eyes to place the marking by")
    seen = [_on_face(spec, f) for f in eyes]
    host = seen[0][0]
    er, eaz = (float(np.mean([s[k] for s in seen if s[0] == host])) for k in (1, 2))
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
    """The colour a piece's chart gives the stitch at (round, az), from its round / az / shape / ellipse / spots zones
    (patches placed in millimetres are left out: they need the built toy)."""
    from .toy import _in_polygon, spot_mask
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
        if "shape" in z and not bool(np.asarray(_in_polygon(rnd, np.array([az]), z["shape"])).any()):
            continue
        ovals = [[*z[k]["center"], *z[k]["radii"]] for k in ("ellipse", "within") if k in z]
        if not all(spot_mask([oval], rnd, [az])[0] for oval in ovals) or "spots" in z and not spot_mask(z["spots"], rnd, [az])[0]:
            continue
        col = z["colour"]
    return col


def _between(spec, a, b, t) -> str:
    """The #rrggbb t of the way from a to b (a palette / spec name or #rrggbb)."""
    ca, cb = (np.array([int(_hex(spec, c)[i:i + 2], 16) for i in (1, 3, 5)], float) for c in (a, b))
    return "#%02x%02x%02x" % tuple(np.clip(ca + (cb - ca) * t, 0, 255).astype(int))


def _blend(spec, a, b, t):
    """The colour t of the way from a to b, named in the spec."""
    return custom.colour_name(spec, _between(spec, a, b, t))


# ------------------------------------------------------------------------------------------- eyes
def _auto_rim(f, d):
    """The felt circle under a dark bead on a dark coat: a ring of white wide enough to read on a small eye too."""
    ed = float(f.get("size_mm", d) if np.isscalar(f.get("size_mm", d)) else f["size_mm"][0])
    return round(ed + max(2.0, 0.2 * ed), 1)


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
    spec["face"] = [f for f in spec["face"] if f.get("id") != "eye_ring"]
    for f in eyes:
        host = _host_id(spec, f["on"])
        if host not in {p["id"] for p in spec.get("parts", [])}:
            continue
        r, a = _at(f)
        found = [c for c in (_zone_colour_at(spec, host, r, s) for s in ((a, -a) if f.get("mirror") else (a,))) if c]
        if not found:
            continue
        coat = min(found, key=lambda c: lightness(spec, c))
        if f.get("type") == "safety_eye":
            low = custom._low_contrast(spec, coat, [f])
            if low and not f.get("white_mm"):
                f["white_mm"] = _auto_rim(f, d)
            elif not low and f.get("white_mm") == _auto_rim(f, d) and lightness(spec, coat) < DARK_L:
                f.pop("white_mm")          # the rim this added: the iris reads on its own now
        elif f.get("type") == "satin":     # (an embroidered eye: a ring of light thread under it)
            if custom._low_contrast(spec, coat, [f]):
                rim = max(2.6, 0.28 * float(f["width_mm"]))
                ring = {k: f[k] for k in ("type", "on", "at", "shape", "mirror", "rotate") if k in f}
                ring.update(width_mm=round(float(f["width_mm"]) + rim, 1), height_mm=round(float(f["height_mm"]) + rim, 1),
                            colour=custom.colour_name(spec, LIGHT_THREAD), thickness_mm=1.2, id="eye_ring")
                spec["face"].insert(next(i for i, q in enumerate(spec["face"]) if q is f), copy.deepcopy(ring))
                f["lift_mm"] = 0.7
            elif f.get("lift_mm") == 0.7:
                f.pop("lift_mm")
    thread_contrast(spec)


def thread_contrast(spec):
    """Stitched features in a thread that shows on the coat under them: a closed eye and a mouth in a pale thread on a dark
    coat, in a nearly black one on a grey or a brown coat (a brown smile on a grey cat was a frown: its upturned ends were
    lost); a brow in a pale one on a dark face piece (not on a light muzzle)."""
    ids = {p["id"] for p in spec.get("parts", [])}
    eyes = {id(f) for f in eye_items(spec) if f.get("type") == "stitch"}
    for f in spec.get("face", []):
        host = _host_id(spec, f.get("on"))
        if f.get("type") != "stitch" or not f.get("points") or host not in ids:
            continue
        line = lightness(spec, f.get("colour", "black"))
        if id(f) in eyes:
            # (each closed eye lies on its own side of a half-dark face)
            r, a = _at(f)[0], float(np.mean([q[1] for q in f["points"]]))
            found = [lightness(spec, c) for c in (_zone_colour_at(spec, host, r, s) for s in ((a, -a) if f.get("mirror") else (a,)))
                     if c]
            if not found or abs(min(found) - line) >= LINE_L:
                continue
            thread = DARK_THREAD if min(found) - lightness(spec, DARK_THREAD) >= LINE_L else LIGHT_THREAD
            if abs(min(found) - lightness(spec, thread)) > abs(min(found) - line):
                f["colour"] = custom.colour_name(spec, thread)
            continue
        coat = _zone_colour_at(spec, host, float(f["points"][0][0]), abs(float(f["points"][0][1])))
        if not coat:
            continue
        shows = lightness(spec, coat) - lightness(spec, DARK_THREAD) >= LINE_L       # (a dark thread does)
        if lightness(spec, coat) < DARK_L - 10 and line < DARK_L:
            f["colour"] = custom.colour_name(spec, LIGHT_THREAD)
        elif shows and _hex(spec, f.get("colour", "black")) == LIGHT_THREAD:         # (it was on a dark coat before)
            f["colour"] = custom.colour_name(spec, DARK_THREAD)
        elif str(f.get("id", "")).startswith(custom.MOUTH_IDS) and _apart(spec, coat, f.get("colour", "black")) < LINE_L:
            f["colour"] = custom.colour_name(spec, DARK_THREAD if shows else LIGHT_THREAD)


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
    if a > 0 and host in custom.roles(spec).get("body", []):
        # a toy in one piece (its rounds may run up the face or round it): an oval round the nose and the mouth, drawn
        # on the sheet of the face
        from .facemap import Face
        p["colours"] = zones
        face = Face(spec)
        top, chin = max(0.3 * face.d, face.nose - 0.6 * face.d), face.mouth + (0.3 + 0.35 * a) * face.d
        w, tall = min(0.92, 0.55 + 0.45 * a), chin - top
        face.paint("muzzle", custom.colour_name(spec, op["colour"]),
                   [(x, (top + k * tall) / face.u) for x, k in
                    ((0.0, 0.0), (0.6 * w, 0.08), (w, 0.45), (0.8 * w, 0.88), (0.0, 1.0))])
        zones = zones + face.zones
    elif a > 0:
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
    if custom.lying(spec):
        # its rounds run round the face: the patch is drawn under the mouth on the sheet of the face
        from .facemap import Face
        face = Face(spec)
        top = (face.mouth + 0.3 * face.d) / face.u
        w, h = (0.75, 1.1) if kind == "belly" else (0.6, 0.6)
        w, h = w + 0.4 * a, h + 0.6 * a
        face.paint(kind, custom.colour_name(spec, op["colour"]),
                   [(0.0, top), (0.7 * w, top + 0.12), (w, top + 0.5 * h), (0.75 * w, top + h), (0.0, top + 1.1 * h)])
        face.done()
        return
    start = low + down * 1.2
    end_lim = (N - 0.6) if down > 0 else 0.6
    room = abs(end_lim - start)
    if room < 3.0:                               # (two rounds of colour are a stripe round the hem)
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


def half_face(spec, op):
    """Half the face of a toy whose face is on its body in another colour: one eye and the cheek under it."""
    from .facemap import Face
    face, colour = Face(spec), custom.colour_name(spec, op["colour"])
    side = -1.0 if str(op.get("side", "L")).upper()[:1] == "R" else 1.0
    out = max(2.1, face.side / face.u)
    P = [(0.0, -1.9), (0.8, -2.0), (1.6, -1.6), (out, -0.6), (out, 0.35), (1.6, 0.8), (0.9, 0.75), (0.35, 0.35), (0.0, 0.1)]
    face.zones.append({"id": "half_face", "colour": colour,
                       "shape": face.outline([(side * x * face.u, y * face.u) for x, y in P])})
    face.done()


def eye_patch(spec, op):
    """A patch round one eye (`side` L, R or both) that runs up to the ear on its side: a cow's, a terrier's. `amount` 0..1 =
    how much of the face it takes."""
    from .facemap import Face
    face, colour = Face(spec), custom.colour_name(spec, op["colour"])
    r = (0.55 + 0.5 * float(op.get("amount") or 0.5)) * face.u
    sides = {"L": (1.0,), "R": (-1.0,)}.get(str(op.get("side", "both")).upper()[:1], (1.0, -1.0))
    ears = face.ears()
    for s in sides:
        near = [(x, y, 0.95 * half) for x, y, half in ears if s * x > 0.5 * face.u]
        face.patch("eye_patch", colour, [(1.08 * s * face.u, -0.05 * face.u, r),
                                         *(near[:1] or [(1.35 * s * face.u, -0.9 * face.u, 0.6 * r)])])
    face.done()
    eye_contrast(spec)


def blaze(spec, op):
    """The stripe down a face: a long drop of crochet sewn on between the eyes, its narrow end on the forehead, its round
    end under the muzzle (which takes its colour unless `muzzle` is false). `amount` 0..1 = how wide it is, `length` = how
    far up it goes (1 = to the crown). `method` "yarn" works it in as a colour change: three or four stitches wide its
    edges climb the head in steps, which only a long coat hides."""
    from .facemap import Face
    from .motif import HT
    colour, a = custom.colour_name(spec, op["colour"]), float(op.get("amount") or 0.5)
    how = op.get("method", "sewn")
    if how not in ("sewn", "yarn"):
        raise ValueError(f"blaze method: sewn or yarn (got {how!r})")
    muzzle = custom.roles(spec).get("muzzle", [])
    drop_blaze(spec)
    face = Face(spec)
    u = face.u
    top = -1.75 * u * float(np.clip(float(op.get("length") or 1.0), 0.3, 1.2))
    if how == "yarn":
        w, low = 0.14 + 0.16 * a, (face.nose if muzzle else face.mouth + 0.15 * face.d) / u
        face.paint("blaze", colour, [(0, top / u), (0.7 * w, 0.88 * top / u), (w, 0.5 * top / u), (0.9 * w, -0.3), (1.5 * w, 0.25),
                                     (1.9 * w, 0.6 * low), (1.5 * w, low), (0, low + 0.05)])
        face.done()
    else:
        y = spec.get("yarn", {})
        sw, rh = float(y.get("stitch_mm", 4.0)), float(y.get("round_mm", 3.6))
        tall = min(("sc", "hdc", "dc", "tr"), key=lambda t: abs(2.0 * HT[t] * rh - (0.5 + 0.7 * a) * u))
        chain = max(4, int(round((_blaze_low(face, sw) - top - HT[tall] * rh) / sw + 0.5)))
        spec["parts"].append({"id": "blaze", "motif": {"kind": "petal", "chain": chain, "tall": tall}, "colour": colour,
                              "name_en": "blaze", "name_ru": "белая полоска на лбу" if colour == "white" else "полоска на лбу"})
        spec.setdefault("assembly", []).append({"part": "blaze", "on": face.host, "applique": True, "roll": 180})
        seat_blaze(spec, face)
        if isinstance(face.part.get("fluff"), dict):
            spec["parts"][-1]["fluff"] = copy.deepcopy(face.part["fluff"])
    for pid in muzzle if op.get("muzzle", True) else []:
        custom._part(spec, pid)["colour"] = colour


def _blaze_low(face, sw):
    """How far down the face (mm) a sewn blaze goes: just under the edge of a sewn muzzle (further in, its end came up over a
    flat one), never over an embroidered nose."""
    return min(face.nose, face.rim + 1.8 * sw) if custom.roles(face.spec).get("muzzle") else face.nose - 0.6 * face.d


def seat_blaze(spec, face=None):
    """The place of a sewn blaze, by its round end: also on a toy that gets another muzzle (a short one left it on the brow)."""
    from .facemap import Face
    from .motif import HT
    motif = next((p.get("motif") for p in spec["parts"] if p["id"] == "blaze"), None)
    if not motif:
        return
    y = spec.get("yarn", {})
    sw, rh = float(y.get("stitch_mm", 4.0)), float(y.get("round_mm", 3.6))
    face = face or Face(spec)
    r, az = face.places([(0.0, _blaze_low(face, sw) - 0.5 * ((motif["chain"] - 0.5) * sw + HT[motif["tall"]] * rh))])[0]
    next(e for e in spec["assembly"] if e["part"] == "blaze")["at"] = {"round": r, "az": az}


def drop_blaze(spec):
    """Take a blaze off again, sewn on or worked in."""
    spec["parts"] = [p for p in spec["parts"] if p["id"] != "blaze"]
    spec["assembly"] = [e for e in spec.get("assembly", []) if e["part"] != "blaze"]
    for p in spec["parts"]:
        if any(z.get("id") == "blaze" for z in p.get("colours", [])):
            p["colours"] = [z for z in p["colours"] if z.get("id") != "blaze"]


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
    """White cheeks and a dark nose: what turns a cat's head into a fox's."""
    host, er, eaz, down, nr, low = face_frame(spec)
    p = custom._part(spec, host)
    if any("runs" in z for z in p.get("colours", [])):
        raise ValueError("fox_face needs an editable head chart")
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") not in ("muzzle", "fox_face")]
    light = custom.colour_name(spec, op["colour"])
    if host == (custom.roles(spec).get("body") or [None])[0]:
        # a toy in one piece: its rounds may run up the face or round it, so the mask is drawn on the sheet of the face
        from .facemap import Face
        face = Face(spec)
        chin = max(1.7, face.mouth / face.u + 0.35)
        face.paint("fox_face", light, [(0, 0.24), (0.32, 0.0), (0.62, -0.42), (1.08, -0.7), (1.72, -0.58), (2.25, 0.0),
                                       (2.55, 0.8), (2.2, 0.85 * chin), (1.2, 1.08 * chin), (0, 1.14 * chin)])
        face.done()
    else:
        p["colours"].append({"id": "fox_face", "colour": light, "shape": fox_mask(er, eaz, down, len(counts(p["rounds"])))})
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
    # (on a dark coat a shade lighter: a darker line does not show there)
    shade = ("#3a2a24", 0.32) if lightness(spec, skin) > DARK_L else ("#d9c6b4", 0.42)
    c = custom.colour_name(spec, op["colour"]) if op.get("colour") else _blend(spec, skin, *shade)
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

    def in_face(self, r, az, margin=1.0, over=None):
        """Inside the face (eyes, nose, mouth) with `margin` (rounds) round it, `over` = the one above the eyes."""
        if self.face is None:
            return False
        er, eaz, down, nr, low = self.face
        lo, hi = sorted((er - down * (1.6 + (margin if over is None else over)), low + down * (0.6 + margin)))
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
    a = float(op.get("amount", 0.75))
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
            n_seg = 2 * int(rng.integers(2, 4))
            for k in range(n_seg):
                length = rng.uniform(26, 70) * (1.4 if role == "tail" else 1.0)
                a0 = (1 if k % 2 else -1) * rng.uniform(0, 180) - 0.5 * length      # (as many on its left as on its right)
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


def _in_sight(toy, inst, P, N, room):
    """Which points P of a piece (N: its normals there) can be seen: no other piece is sewn on within `room` mm of them
    or stands right in front of them."""
    free = np.ones(len(P), bool)
    for o in toy.inst.values():
        if o is inst:
            continue
        T, TH = np.meshgrid(np.linspace(0.0, float(o.p.M), 25), np.linspace(0, 2 * np.pi, 49), indexing="ij")
        G = o.base(T, TH)
        free &= np.min(np.linalg.norm(P[:, None] - G.reshape(1, -1, 3), axis=2), axis=1) > room
        # a ray from each point straight out of the fabric, against the piece's triangles
        a, b, c, d = (q.reshape(-1, 3) for q in (G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]))
        A, e1, e2 = np.vstack([a, a]), np.vstack([b - a, c - a]), np.vstack([c - a, d - a])
        q = np.cross(N[:, None], e2[None])
        det = np.einsum("ijk,jk->ij", q, e1)
        det = np.where(np.abs(det) < 1e-9, np.inf, det)
        s = P[:, None] - A[None]
        u = np.einsum("ijk,ijk->ij", s, q) / det
        w = np.cross(s, e1[None])
        v = np.einsum("ik,ijk->ij", N, w) / det
        far = np.einsum("ijk,jk->ij", w, e2) / det
        free &= ~((u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0.5) & np.isfinite(det)).any(axis=1)
    return free


def _spot_places(spec, pid, step, rng):
    """Where the spots of a coat go on a piece: staggered rows `step` mm apart, the same on both sides of its middle
    line, smaller towards the face; none in the face, on a paw's pad, on the side the toy sits on or under a piece
    sewn over it.
    [(round, az 0..180, size 0..1)], a pair once."""
    pc = _Piece(spec, pid)
    toy = custom._toy(spec)
    inst = next(i for i in toy.inst.values() if i.p.id == pid)
    # (whole rounds of another colour are a paw's pad or a sock, not the coat)
    plain = [z["rounds"] for z in pc.p.get("colours", []) if set(z) <= {"rounds", "colour", "id"}
             and z["colour"] != pc.p.get("colour")]
    out = []
    for i, r0 in enumerate(np.arange(1.0 + 0.3 * step / pc.rh, pc.N - 0.3 * step / pc.rh, 0.87 * step / pc.rh)):
        n = int(round(pc.c[int(np.clip(round(r0) - 1, 0, pc.N - 1))] * pc.sw / step))
        if n < 3:
            continue
        for j in range(n // 2 + 1):
            az = (j + 0.5 * (i % 2)) * 360.0 / n
            if az > 180.0 + 1e-6:
                continue
            r = r0 + 0.09 * step / pc.rh * rng.normal()
            if 0.35 * 360.0 / n < az < 180.0 - 0.35 * 360.0 / n:
                az += 0.09 * 360.0 / n * rng.normal()
            size = 0.65 if pc.in_face(r, az, 4.4) else 1.0
            if pc.in_face(r, az, 1.4) or any(a - 1.0 <= r <= b + 1.0 for a, b in plain):
                continue
            out.append((float(pc.clamp_r(r)), float(az), size))
    if not out:
        return []
    P, N = (np.array(x, float) for x in zip(*(inst.point(r, az) for r, az, _ in out)))
    there = _in_sight(toy, inst, P, N, 0.33 * step * np.array([size for *_, size in out])) & (N[:, 1] > -0.6)
    return [o for o, seen in zip(out, there) if seen]


def _spotted(spec, op, rng, rosette):
    """Solid spots, or rosettes (a dark spot with a warm heart that lies off its middle: an open ring, thick on one side),
    embroidered in even rows. Near the face even a rosette is a small solid spot; the stubby paws of a small toy stay
    plain."""
    c = custom.colour_name(spec, op["colour"])
    d = custom._eye_d(spec)
    a = float(op.get("amount", 0.5))
    centre = op.get("centre")
    if rosette and not centre:
        base = custom._part(spec, (custom.roles(spec).get("body") or custom.roles(spec).get("head")
                                   or [spec["parts"][0]["id"]])[0]).get("colour")
        rgb = np.array([int(_hex(spec, base)[i:i + 2], 16) for i in (1, 3, 5)], float)
        warm = np.clip(rgb * 0.8 + np.array([10, 0, -8]), 0, 255).astype(int)
        centre = "#%02x%02x%02x" % tuple(warm)
    cc = custom.colour_name(spec, centre) if rosette else None
    face = spec.setdefault("face", [])
    face[:] = [f for f in face if not str(f.get("id", "")).startswith(("rosette", "cheetah"))]
    made, marks = 0, []
    for pid, role in _pattern_pieces(spec, op.get("on")):
        pc = _Piece(spec, pid)
        if role == "ear" or pc.N < 9:
            continue
        s0 = min(d * (0.78 if rosette else 0.5), 0.3 * max(pc.c) * pc.sw / np.pi)
        for r, az, size in _spot_places(spec, pid, s0 * (1.8 if rosette else 2.5) / (0.8 + 0.4 * a), rng):
            made += 1
            w = s0 * size * rng.uniform(0.88, 1.1)
            h = w * rng.uniform(0.74, 0.92)
            middle = min(az, 180.0 - az) < 1e-3
            spot = {"type": "satin", "on": pid, "at": {"round": round(r, 2), "az": round(az, 1)}, "shape": "oval",
                    "thickness_mm": 1.2, "rotate": 0.0 if middle else round(float(rng.uniform(-35, 35)), 1),
                    **({} if middle else {"mirror": True})}
            marks.append(dict(spot, width_mm=round(w, 1), height_mm=round(h, 1), colour=c,
                              id=f"{'rosette' if rosette else 'cheetah'}{made}"))
            if rosette and size == 1.0 and s0 > 0.55 * d:          # (too small on a thin tail for a heart)
                turn = rng.uniform(0, 2 * np.pi)
                marks.append(dict(spot, width_mm=round(0.56 * w, 1), height_mm=round(0.54 * h, 1), colour=cc,
                                  offset_mm=[round(0.13 * w * np.cos(turn), 1), round(0.13 * h * np.sin(turn), 1)],
                                  lift_mm=0.6, id=f"rosette{made}c"))
    face.extend(marks)
    return made


DOTS_FRONT = 0.45       # how much closer than at its side the dots of a coat stand on the front of the toy
DOTS = 7                # from this many spots a coat is dotted all over (a Dalmatian); fewer are patches (a cow, a spaniel)
FRONT = np.array([0.6, 0.05, 0.8])      # the first patch goes where the toy is seen from


def _coat_spot(item):
    """Is this one of the spots of a coat? (The dots over the eyes are marks of their own.)"""
    name = str(item.get("id", ""))
    return name.startswith("spot") and not name.startswith(custom.BROW_DOT)


def _strewn(spec, pieces, size, n, colour, rng, brow=1.0, worked=False):
    """Up to n places for spots `size` mm wide, evenly strewn over the pieces: none in the face, under a piece sewn on, on
    the side the toy sits on or where the coat has their colour already; `brow` = how much more room over the eyes than
    beside them (a patch right over an eye is an angry eyebrow); `worked`: a colour change in the fabric, which runs on under
    an arm. [(part id, round, az)]"""
    toy = custom._toy(spec)
    pool, sheet = [], None
    floor = min(float(i.samples()[0][:, 1].min()) for i in toy.inst.values())
    if custom.lying(spec):                       # (the rounds of a loaf run round its face: the keep-out is the sheet of it)
        from .facemap import Face
        try:
            sheet = Face(spec)
        except ValueError:
            pass
    marks = [f for f in spec.get("face", []) if f.get("type") in ("felt", "satin") and isinstance(f.get("at"), dict)
             and isinstance(f["at"].get("round"), (int, float)) and not _coat_spot(f)]
    for pid in pieces:
        pc = _Piece(spec, pid)
        inst = next(i for i in toy.inst.values() if i.p.id == pid)
        # (one straight under the mouth of a toy in one piece is a second, open mouth)
        chin = 40.0 if pc.face is not None and custom.role_of(pid) == "body" and not custom.lying(spec) else 0.0
        plain = [z["rounds"] for z in pc.p.get("colours", []) if set(z) <= {"rounds", "colour", "id"}
                 and z["colour"] != pc.p.get("colour")]
        k = int(max(24, 60 * n * pc.area_mm2() / sum(_Piece(spec, q).area_mm2() for q in pieces)))
        share = np.array(pc.c, float) / sum(pc.c)
        rows = rng.choice(pc.N, k, p=share) + rng.uniform(0.5, 1.5, k)
        turns = rng.uniform(-180.0, 180.0, k)
        edge = 0.5 * size / pc.rh
        room = max(1.4, 0.8 * edge)
        at = [(float(r), float(a)) for r, a in zip(rows, turns)
              if edge < r < pc.N + 0.5 - edge and not pc.in_face(r, a, room, brow * room)
              and not (chin and abs(a) < chin and (r - pc.face[0]) * pc.face[2] > 0)
              and not any(lo - edge <= r <= hi + edge for lo, hi in plain)]
        if not at:
            continue
        P, N = (np.array(x, float) for x in zip(*(inst.point(r, a) for r, a in at)))
        room = 0.1 if worked else 0.42 if brow <= 1.0 else 0.58
        good = _in_sight(toy, inst, P, N, np.full(len(at), room * size)) & (N[:, 1] > -0.6)
        if brow > 1.0 and custom.role_of(pid) == "body" and not custom.lying(spec):
            # (one in the middle of the belly is a button)
            good &= (np.abs(P[:, 0] - inst.origin[0]) > 0.55 * size) | (N[:, 2] < 0.0)
        # (one that hooks under the edge the toy stands on lifts it off the floor)
        good &= worked | (P[:, 1] - 0.5 * size * np.sqrt(np.clip(1.0 - N[:, 1] ** 2, 0.0, 1.0)) > floor + 1.5)
        for f in marks:                          # (a toast's pat of butter, a felt heart)
            if _host_id(spec, f.get("on")) == pid:
                wide = float(np.max(f["size_mm"])) if "size_mm" in f else max(f.get("width_mm", 0.0), f.get("height_mm", 0.0))
                for s in (1.0, -1.0) if f.get("mirror") else (1.0,):
                    Q = inst.point(float(f["at"]["round"]), s * float(f["at"].get("az", 0.0)))[0]
                    good &= np.linalg.norm(P - Q, axis=1) > 0.5 * (size + wide)
        for f in spec.get("face", []) if brow <= 1.0 else ():        # (a dot on a stitched brow is a smudge)
            if f.get("type") == "stitch" and f.get("points") and _host_id(spec, f.get("on")) == pid:
                for r, a in f["points"]:
                    for s in (1.0, -1.0) if f.get("mirror") else (1.0,):
                        good &= np.linalg.norm(P - inst.point(float(r), s * float(a))[0], axis=1) > 0.5 * size + 1.5
        if sheet is not None and sheet.host == pid:
            keep = sheet.area(sheet.u + 0.6 * sheet.d, 0.6 * sheet.d + (brow - 1.0) * 0.4 * size, sheet.mouth + 0.2 * sheet.d)
            good &= np.min(np.linalg.norm(P[:, None] - keep[None], axis=2), axis=1) > 0.55 * size
        same = [inst.point(i + 1.0, float(inst.az_of_theta(2 * np.pi * (k + 0.5) / len(row))))[0]
                for i, row in enumerate(toy.chart(inst)) for k, c in enumerate(row) if c == colour]
        if same:
            good &= np.min(np.linalg.norm(P[:, None] - np.array(same)[None], axis=2), axis=1) > 0.55 * size
        pool += [(pid, *q, p, inst.mirror, up) for q, p, up, g in zip(at, P, N, good) if g]
    if not pool:
        return []
    P, facing = np.array([q[3] for q in pool]), np.array([q[5] for q in pool]) @ FRONT
    # (dots stand closer on the side a toy is looked at from: strewn evenly, two thirds of a Dalmatian's are out of sight)
    near = 1.0 + (DOTS_FRONT * facing if brow <= 1.0 else np.zeros(len(pool)))
    i, out, far = int(np.argmax(facing)), [], np.full(len(pool), np.inf)
    while len(out) < n:
        out.append(pool[i][:3])
        for p in (P[i], P[i] * [-1.0, 1.0, 1.0])[:2 if pool[i][4] else 1]:
            far = np.minimum(far, np.linalg.norm(P - p, axis=1))
        i = int(np.argmax(far * near * rng.uniform(0.8, 1.0, len(pool))))
        if far[i] < 1.35 * size:
            break
    return out


def drop_patches(spec, colour=None):
    """Take the patches sewn on by `spots` off the toy again (all of them, or those of one colour)."""
    gone = {p["id"] for p in spec["parts"] if p["id"].startswith("coat_patch") and colour in (None, p.get("colour"))}
    spec["parts"] = [p for p in spec["parts"] if p["id"] not in gone]
    spec["assembly"] = [e for e in spec.get("assembly", []) if e["part"] not in gone]


def worked_in(spec):
    """The patches `spots` sewed on, as a colour change in the fabric under them instead: long hair takes the colour of
    the stitches it grows from (a sewn patch would lie on it like a hair slide), and hides the steps at their edge."""
    named = {e.get("name", e["part"]): e["part"] for e in spec.get("assembly", [])}
    rng = np.random.default_rng(5)
    for e in [e for e in spec.get("assembly", []) if str(e["part"]).startswith("coat_patch")]:
        patch, pid = custom._part(spec, e["part"]), named.get(e["on"], e["on"])
        pc = _Piece(spec, pid)
        size = max(counts(patch["rounds"])) * pc.sw / np.pi
        long = 1.35 if "oval" in patch["id"] else 1.0
        blob = _blob(pc, float(e["at"]["round"]), float(e["at"]["az"]), 1.25 * size * long, 1.25 * size / long, rng, rag=0.12,
                     rot=np.radians(float(e.get("roll", 0.0))))
        pc.p.setdefault("colours", []).append({"id": "spots", "colour": patch["colour"], "shape": blob})
    drop_patches(spec)
    sewn = next((p for p in spec["parts"] if p["id"] == "blaze"), None)
    if sewn:
        blaze(spec, {"colour": sewn["colour"], "method": "yarn", "muzzle": False})


def _sew_patches(spec, colour, places, size, rng):
    """Small flat ovals and rounds of crochet, sewn on: the way a toy cow gets its spots. (Worked in as a colour change a
    patch a few stitches wide has steps for an edge.)"""
    y = spec.get("yarn", {})
    sw, rh = float(y.get("stitch_mm", 4.0)), float(y.get("round_mm", 3.6))
    k = int(np.clip(round(0.3 * size / rh), 2, 5))
    chain = int(np.clip(1 + round((size - 2 * k * rh) / sw), 3, 8))
    tag = 1 + sum(p["id"].startswith("coat_patch_oval") for p in spec["parts"])
    kinds = {"oval": ([f"ch {chain}", f"inc 6 to {2 * chain + 6 * (k - 1)}"], "large patch", "большое пятно"),
             "round": (["mr 6", f"inc 6 to {6 * k}"], "small patch", "маленькое пятно")}
    made = {}
    for i, (pid, r, az) in enumerate(places):
        kind = "round" if i % 5 in (1, 3) else "oval"
        part = f"coat_patch_{kind}{tag if tag > 1 else ''}"
        if part not in made:
            rounds, en, ru = kinds[kind]
            made[part] = {"id": part, "rounds": rounds, "colour": colour, "end": "open", "stuff": "none", "name_en": en,
                          "name_ru": ru}
            fluff = custom._part(spec, pid).get("fluff")
            if fluff:
                made[part]["fluff"] = copy.deepcopy(fluff)
            spec["parts"].append(made[part])
        spec["assembly"].append({"part": part, "name": f"{part}_{i + 1}", "on": pid, "applique": True,
                                 "at": {"round": round(r, 1), "az": round(az, 1)}, "roll": round(float(rng.uniform(-50, 50)))})


def spots(spec, op):
    """Spots of a coat, evenly strewn. `count` from DOTS up: round embroidered dots of a few sizes on the head, the body
    and the legs; fewer: large patches of the other yarn, on the head only where it is still plain, more and larger ones with
    `amount` 0..1. `size_mm` (or `size`: small | medium | large) = how wide one is; `method`: satin | felt | sewn (ovals of
    crochet) | yarn (a colour change)."""
    colour, d = custom.colour_name(spec, op["colour"]), custom._eye_d(spec)
    share = float(np.clip(op.get("amount", 0.4), 0.0, 1.0))
    n = int(op.get("count", round(2 + 5 * share)))
    dots = n >= DOTS
    rng = np.random.default_rng(int(op.get("seed", 3)))
    word = custom._size_word(op, d)
    size = float(np.max(op["size_mm"])) if "size_mm" in op else word[0] if word else None
    plain = {}
    for pid, role in _pattern_pieces(spec, op.get("on") or (("body", "head", "legs") if dots else ("body", "head"))):
        pc = _Piece(spec, pid)
        marked = role == "head" and not dots and "on" not in op and any(      # (those it takes the place of are no marks)
            "rounds" not in z or z.get("id") == "mask" for z in pc.p.get("colours", [])
            if (z.get("id"), z.get("colour")) != ("spots", colour))
        if pc.p.get("colour") != colour and not marked:
            plain[pid] = pc.N
    if not plain:
        raise ValueError("spots: no plain piece of the coat to put them on")
    # (a little paw stays plain, but a toy of few thick rounds has no longer piece than this)
    pieces = [pid for pid, rounds in plain.items() if rounds >= min(9.0, 0.6 * max(plain.values()))]
    broad = pieces if dots else [pid for pid in pieces if custom.role_of(pid) == "body"] or pieces
    wide = max(max(_Piece(spec, pid).c) * _Piece(spec, pid).sw / np.pi for pid in broad)
    how = op.get("method", "auto")
    if size is None and dots:
        size = min(d * float(np.clip(0.62 * np.sqrt(18.0 / n), 0.42, 0.75)), 0.16 * wide)
    elif size is None:
        size = (0.4 + 0.3 * share) * wide if how in ("auto", "yarn") else min(1.9 * d, 0.42 * wide)
    face = spec.setdefault("face", [])
    face[:] = [f for f in face if not (_coat_spot(f) and f.get("type") in ("satin", "felt") and f.get("colour") == colour)]
    first = sum(_coat_spot(f) for f in face)
    drop_patches(spec, colour)
    for p in spec["parts"]:
        if any(z.get("id") == "spots" for z in p.get("colours", [])):
            p["colours"] = [z for z in p["colours"] if z.get("id") != "spots" or z["colour"] != colour]
    if how == "auto":
        across = size / _Piece(spec, pieces[0]).sw                      # (stitches: three make a patch, two a step)
        how = "satin" if across <= (3.6 if dots else 2.6) else "sewn" if dots else "yarn"
    places = _strewn(spec, pieces, size, n, colour, rng, 1.0 if dots else 2.4, how == "yarn")
    if how == "sewn":
        return _sew_patches(spec, colour, places, size, rng)
    zones = {pid: [] for pid in pieces}
    for k, (pid, r, az) in enumerate(places):
        w = size * ((1.12, 0.8, 0.62, 0.95)[k % 4] if dots else rng.uniform(0.82, 1.15))
        h, turn = w * rng.uniform(0.76, 0.96), rng.uniform(-60, 60)
        if how == "yarn":
            zones[pid].append({"id": "spots", "colour": colour,
                               "shape": _blob(_Piece(spec, pid), r, az, w, h, rng, rag=0.14, rot=np.radians(turn))})
            continue
        item = {"type": how, "on": pid, "at": {"round": round(r, 1), "az": round(az, 1)}, "colour": colour,
                "rotate": round(float(turn), 1), "id": f"spot{first + k + 1}"}
        if custom._entries(spec, pid)[0].get("mirror"):
            item["mirror"] = True
        size_keys = ({"width_mm": round(w, 1), "height_mm": round(h, 1), "shape": "oval", "thickness_mm": 1.3}
                     if how == "satin" else {"size_mm": [round(w, 1), round(h, 1)]})
        face.append(dict(item, **size_keys))
    for pid, found in zones.items():
        if found:
            custom._part(spec, pid).setdefault("colours", []).extend(found)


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
    "silky": {"amount": 0.85, "droop": 1.0, "lift": 0.2, "long": 2.6, "comb": "down", "density": 1.6, "locks": 0.7},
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
        if kind == "silky":
            worked_in(spec)
        role.update({p["id"]: "body" for p in spec["parts"] if p["id"].startswith("coat_patch") or p["id"] == "blaze"})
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
