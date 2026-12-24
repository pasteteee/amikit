"""Fish: the pieces that make a toy a fish instead of a cat with a fish's colours.

Like birds.py, every op writes ordinary pieces (rounds, flatten, motifs, satin, stitches), sized from the toy's
own face piece, so one op works on a keychain, a chibi head and a mochi ball, and the written pattern still makes
exactly this model.

  {"op": "fish", "tail": T, "dorsal": D, "fins": P, "colour": C, "tip": C2, "belly": C3, "grooves": C4, "bands": C5,
   "mouth": M, "gills": true, "size": f}
        The toy becomes a fish: ears, paws, legs, the animal's tail, a muzzle / bill and back spikes go; a toy with a
        separate head and body keeps only the head, which becomes the round fish's whole body (it sits on its belly) and
        wears the toy's bow, or one in the colour of its clothes. In a cup the body stays, out of sight: it holds the head up.
        T = fan (a scalloped half circle: goldfish, guppy) | heart (two round lobes: a cute forked tail, clownfish,
            tang) | veil (a long flowing fan with feather tips: betta, veiltail) | double (two fans spread apart:
            fantail goldfish) | crescent (two stiff lobes, the longer one up: shark, tuna) | fluke (two lobes side by
            side, raised: whale, dolphin) | none. The end of the body narrows to the fin and swings a little to the toy's
            left, so that the fin is seen from the front; two fans are sewn to the back itself.
        D = sail (a small half-circle fin on the back) | shark (a plump triangle, its tip bent back) | long (a tall fan
            along the back: betta) | none.
        P = small (two leaf fins on the sides) | long (longer ones that hang down) | paddle (two plump flippers: whale,
            dolphin, seal) | none.
        `colour`: the fins' colour (default: the old tail's colour when it differs from the body, else the body
        colour); `tip`: the fins' edge row; `belly`: the underside, up to the mouth, in this colour (shark, whale),
        `grooves`: with fine lines along it in that one, or true = between the two (a blue whale's throat);
        `bands`: two rings across the body in this colour, behind the eyes and in front of the tail (a clownfish);
        `mouth`: o (a small round satin mouth, default) | smile (the toy's own mouth stays) | none; `gills`: three
        stitched slits behind each eye (sharks); `size`: fin size factor.
"""
from __future__ import annotations

import numpy as np

from .birds import (_at_of, _colour, _cone, _counts, _drop, _even, _flank_point, _grid, _host_info, _inst, _num, _part, _ru,
                    _top_round, _walk, face_host, side_point)

TAIL_KINDS = ("fan", "heart", "veil", "double", "crescent", "fluke", "none")
TAIL_ALIASES = {"round": "fan", "forked": "heart", "lunate": "crescent", "moon": "crescent", "shark": "crescent",
                "fantail": "double", "betta": "veil", "long": "veil", "whale": "fluke", "dolphin": "fluke"}
DORSAL_KINDS = ("sail", "shark", "long", "none")
FIN_KINDS = ("small", "long", "paddle", "none")
MOUTH_KINDS = ("o", "smile", "none")

# animal pieces a fish does not have (by role, then by id)
_ANIMAL_ROLES = ("ear", "inner_ear", "muzzle", "tail", "front_leg", "hind_leg", "haunch", "wing", "fin")
_ANIMAL_IDS = ("spike", "bump", "beak", "crest", "crest_s", "comb", "comb_s", "wattle", "tuft", "foot", "horn", "plate",
               "shell", "frill")


def _perp(guess, d):
    """`guess` made perpendicular to `d` (a motif's face must be across its direction)."""
    g, d = np.array(guess, float), np.array(d, float)
    d /= np.linalg.norm(d)
    g = g - (g @ d) * d
    return [round(float(x), 3) for x in g / np.linalg.norm(g)]


def _mm(spec):
    y = spec["yarn"]
    return float(y["stitch_mm"]), float(y["round_mm"])


def head_as_body(spec):
    """A toy with a separate head and body keeps only its head (with what is sewn on it), worked from the crown and
    now the toy's root piece: a round fish, a pufferfish. Its bow, or one in the colour of its clothes, goes to the temple. In a
    cup the body stays, out of sight: it holds the head up. Returns the host id."""
    from .anatomy import _sits_in
    host = face_host(spec)
    root = next((e["part"] for e in spec["assembly"] if "on" not in e), spec["parts"][0]["id"])
    if host == root or _sits_in(spec):
        return host
    keep = {host}
    changed = True
    while changed:                       # everything sewn (directly or not) to the head
        changed = False
        for e in spec.get("assembly", []):
            if e.get("on") in keep or any(e.get("on") == n for n in _names(spec, keep)):
                if e["part"] not in keep and e["part"] != root:
                    keep.add(e["part"])
                    changed = True
    hp = _part(spec, host)
    he = next((e for e in spec["assembly"] if e["part"] == host), {})
    # the head is worked from the crown when it is sewn by its open end pointing up
    up = he.get("attach") == "end" or float((he.get("dir") or [0, 1, 0])[1]) > 0
    bow = _bow_of(spec, keep)
    spec["parts"] = [hp] + [p for p in spec["parts"] if p["id"] in keep and p["id"] != host]
    spec["assembly"] = ([{"part": host, "axis": [0, -1, 0] if up else [0, 1, 0], "front": [0, 0, 1]}]
                        + [e for e in spec["assembly"] if e["part"] in keep and e["part"] != host])
    names = _names(spec, keep)
    spec["face"] = [f for f in spec.get("face", []) if f.get("on") in names]
    if bow:
        spec["parts"].append(bow)
        spec["assembly"].append({"part": bow["id"], "on": host})
    return host


def _bow_of(spec, keep):
    """The bow for a toy that keeps only its pieces `keep`: the one it wears on the body, or one in the colour of the first of its
    clothes. None for a toy that wears nothing there."""
    off = [p for p in spec["parts"] if p["id"] not in keep]
    if any(p.get("preset") == "bow" for p in spec["parts"] if p["id"] in keep):
        return None
    bow = next((dict(p) for p in off if p.get("preset") == "bow"), None)
    if bow is None:
        around = {e["part"] for e in spec["assembly"] if e.get("around") and "on" in e}
        worn = next((p for p in off if p["id"] in around), None)
        if worn is None:
            return None
        bow = {"id": "bow", "preset": "bow", "colour": worn.get("colour", "accent")}
    return {**bow, "where": "ear_L"}


def _names(spec, pids):
    out = set(pids)
    for e in spec.get("assembly", []):
        if e["part"] in pids:
            out.add(e.get("name", e["part"]))
            out.add(e.get("name", e["part"]) + "_L")
            out.add(e.get("name", e["part"]) + "_R")
    return out


def strip_animal(spec, host, keep_mouth=False):
    """Drop ears, paws, legs, tail, muzzle / bill, spikes; eyes that sat on a dropped piece (a frog's bumps) move
    onto the host. Returns the old tail's colour (or None)."""
    from .coats import closed_eye
    from .custom import role_of
    tail_col = None
    moved = []
    for p in list(spec["parts"]):
        pid = p["id"]
        if pid == host or _part(spec, pid) is None:
            continue
        if role_of(pid) in _ANIMAL_ROLES or pid in _ANIMAL_IDS or pid.startswith(("spike", "plate", "horn")):
            if role_of(pid) == "tail" and tail_col is None:
                tail_col = p.get("colour")
            names = _names(spec, {pid})
            moved += [f for f in spec.get("face", []) if f.get("on") in names and f.get("type") == "safety_eye"]
            _drop(spec, pid)
    for f in spec.get("face", []):
        if f.get("on") != host or (keep_mouth and f.get("id") == "mouth") or closed_eye(f):
            continue
        if f.get("type") in ("safety_nose", "stitch") or f.get("id") in ("nose", "mouth", "whisker"):
            f["_drop"] = True
    spec["face"] = [f for f in spec.get("face", []) if not f.get("_drop")]
    if moved:
        # eyes from a frog's bumps: on the host at about two thirds of its height, set apart like a fish's
        at = side_point(spec, host, 0.6, out=(np.sin(np.radians(38)), 0.0, np.cos(np.radians(38))))
        f = dict(moved[0], on=host, at={"round": at["round"], "az": round(abs(float(at["az"])), 1)})
        f["mirror"] = True
        spec["face"].insert(0, f)
    return tail_col


# ------------------------------------------------------------------------------------------------- fins
def _fin_colour(spec, colour, tail_col, hp):
    if colour:
        return _colour(spec, colour, None)
    if tail_col and tail_col != hp.get("colour"):
        return tail_col
    return hp.get("colour", "main")


def _tip_zone(p, spec, tip, col):
    if not tip:
        return
    m = p["motif"]
    if m["kind"] in ("half_circle",):
        r = int(m["rows"])
        p["colours"] = [{"rounds": [r, r + 1], "colour": _colour(spec, tip, col)}]
    elif m["kind"] == "heart":
        r = int(m.get("rounds", 0))
        p["colours"] = [{"rounds": [r + 1, r + 1], "colour": _colour(spec, tip, col)}]


def _stalk(spec, host, k, D, long=0.42):
    """The end of the body, a cone that narrows to the tail fin, sewn to the back by its wide end, `long` of the body's width.
    It swings to the toy's left, where the fin is seen from the front, and rises. Returns the way it points at its seam."""
    from .custom import lying
    s_mm, r_mm = _mm(spec)
    n = max(4, int(round(long * D * k / r_mm)))
    wide = max(10, int(round(0.42 * np.pi * D / s_mm)))
    p = {"id": "tail", "colour": _part(spec, host).get("colour", "main"), "end": "open", "stuff": "light",
         "rounds": ["mr 6"] + [str(int(round(7 + (wide - 7) * (i / (n - 1)) ** 1.4))) for i in range(1, n)],
         "bend": {"deg": 40, "at": round(0.45 * n, 1), "over": max(2, n // 2), "toward": [0, 1, 0]}}
    spec["parts"].append(_ru(p, "хвост", "tail"))
    aside = 0.35 if lying(spec) else 0.62
    out = np.array([aside, 0.1, -np.sqrt(1.0 - aside ** 2)])
    spec["assembly"].append({"part": "tail", "on": host, "at": side_point(spec, host, 0.42, out=(out[0], 0.0, out[2])),
                             "dir": [round(float(x), 2) for x in out]})
    return out


def _lobes(spec, kind, col, tip, k, D):
    """The two lobes of the tail fin at the end of the stalk: one over the other (a shark's), or side by side (a whale's)."""
    s_mm, r_mm = _mm(spec)
    wide = _even(0.42 * D * k / s_mm * (2.0 if kind == "crescent" else 1.5), 6)          # (stitches round it)
    long = max(3, int(round((0.5 if kind == "crescent" else 0.36) * D * k / r_mm)))
    lobes = ((("caudal", 1.0, [0.35, 0.9, -0.75], "хвостовой плавник", "tail fin"),
              ("caudal_lo", 0.65, [0.35, -0.55, -0.8], "нижняя лопасть хвоста", "lower tail lobe"))
             if kind == "crescent" else (("caudal", 1.0, [1, 0.45, -0.25], "лопасть хвоста", "tail fluke"),))
    for pid, share, d, ru, en in lobes:
        cone = _cone(4, wide)
        p = {"id": pid, "colour": col, "rounds": cone + [f"even {max(1, int(round(long * share)) - len(cone))}"], "end": "open",
             "stuff": "light" if kind == "crescent" else "none", "flatten": 0.85}
        if kind == "fluke":
            p["rounds"].append(str(max(4, wide - 4)))
        if tip:
            p["colours"] = [{"rounds": [1, 2], "colour": _colour(spec, tip, col)}]
        spec["parts"].append(_ru(p, ru, en))
        if kind == "crescent":
            spec["assembly"].append({"part": pid, "on": "tail", "at": {"round": 1.5, "az": 0}, "dir": d,
                                     "front": _perp([1, 0, 0.6], d), "seam": "flat"})
        else:
            spec["assembly"].append({"part": pid, "on": "tail", "at": {"round": 1.5, "az": 90}, "dir": d,
                                     "front": _perp([0, 0.3, 1], d), "seam": "flat", "mirror": True})


def tail_fin(spec, host, kind, col, tip, k, D):
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    if kind in ("crescent", "fluke"):
        _stalk(spec, host, k, D)
        _lobes(spec, kind, col, tip, k, D)
        return
    if kind == "double":
        # two fans spread apart, each sewn by its straight edge up the back, high enough to stay off the floor
        R = 0.28 * D * k
        back = side_point(spec, host, float(np.clip((R + 3.0) / max(D, 1.0), 0.42, 0.75)), out=(0, 0, -1))
        d = [0.75, 0.12, -1]
        e = {"part": "caudal", "on": host, "at": dict(back, az=170), "dir": d, "face": _perp([1, 0, 0.3], d), "mirror": True}
    else:
        out = _stalk(spec, host, k, D, 0.3)
        R = {"fan": 0.34, "veil": 0.42, "heart": 0.34}[kind] * D * k
        d = [round(float(out[0]), 2), 0.4, round(float(out[2]), 2)]
        e = {"part": "caudal", "on": "tail", "at": {"round": 1.5, "az": 0}, "dir": d, "face": _perp([-out[2], 0, out[0]], d)}
    if kind == "heart":
        # a heart sewn by its point: two round lobes (sc rounds round the heart make it bigger)
        rounds = int(np.clip(round((0.42 * D * k - 14.0) / (1.3 * r_mm)), 0, 8))
        p = {"id": "caudal", "colour": col, "motif": {"kind": "heart", "rounds": rounds}}
    else:
        edging = {"kind": "shell", "k": 5, "every": 4} if kind != "veil" else {"kind": "feather", "every": 4, "st": "tr"}
        p = {"id": "caudal", "colour": col, "motif": {"kind": "half_circle", "rows": max(3, int(round(R / r_mm))), "edging": edging}}
    _tip_zone(p, spec, tip, col)
    spec["parts"].append(_ru(p, "хвостовой плавник", "tail fin"))
    spec["assembly"].append({**e, "attach": "edge"})


def _ridge(spec, host):
    """The place on the back of a body that lies, half way along it."""
    inst = _inst(spec, host)
    T, TH, P = _grid(inst)
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    off = np.hypot(P[..., 0] - 0.5 * (lo[0] + hi[0]), P[..., 2] - 0.5 * (lo[2] + hi[2])) - 2.0 * P[..., 1]
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmin(off)), off.shape))


def dorsal_fin(spec, host, kind, col, tip, k, D, M):
    from .custom import flat_face, lying
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    thin = flat_face(spec)                                   # (a cushion: no room for a broad fin that leans back)
    wide = max(8, _even((0.6 if thin else 1.0) * D * k / s_mm, 8))              # (stitches round the foot of a shark's)
    R = D * (0.26 if kind == "sail" else 0.32) * k
    if lying(spec):
        at = _ridge(spec, host)
    else:
        # on the back of the crown, clear of a keychain's loop
        half = 0.21 * wide * s_mm if kind == "shark" else R
        loop = any(_part(spec, pid) for pid in ("loop", "key_ring"))
        back = max((0.02 if kind == "long" else 0.085) * M * r_mm, half + 6.0 if loop else 0.0)
        at = {"round": _walk(spec, host, _top_round(spec, host), back), "az": 180}
    if kind == "shark":
        # a plump one, flat at the sides, its tip bent back
        n = max(5, int(round(0.42 * D * k / r_mm)))
        steps = [str(int(round(4 + (wide - 4) * (i / (n - 1)) ** 0.8))) for i in range(1, n)]
        p = {"id": "dorsal", "colour": col, "rounds": ["mr 4"] + steps, "end": "open", "stuff": "light", "flatten": 0.55,
             "bend": {"deg": 38, "at": round(0.5 * n, 1), "over": max(2, n // 2), "toward": [0, 0, -1]}}
        if thin:
            del p["bend"]
        spec["parts"].append(_ru(p, "спинной плавник", "dorsal fin"))
        d = [0, 1, -0.12]
        spec["assembly"].append({"part": "dorsal", "on": host, "at": at, "dir": d, "front": _perp([1, 0, 0], d), "seam": "flat",
                                 "seam_line": [0, 0, 1]})
        return
    rows = max(2, int(round(R / r_mm)))
    p = {"id": "dorsal", "colour": col,
         "motif": {"kind": "half_circle", "rows": rows,
                   "edging": ({"kind": "shell", "k": 5, "every": 4} if kind == "sail"
                              else {"kind": "feather", "every": 4, "st": "tr"})}}
    _tip_zone(p, spec, tip, col)
    spec["parts"].append(_ru(p, "спинной плавник", "dorsal fin"))
    d = [0, 1, -0.35]
    spec["assembly"].append({"part": "dorsal", "on": host, "at": at, "attach": "edge", "dir": d,
                             "face": _perp([1, 0, 0], d)})


def side_fins(spec, host, kind, col, tip, k, D, eye_az):
    from .custom import lying
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    if kind == "paddle":
        wide = _even(0.24 * np.pi * D * min(1.0, k) / s_mm, 8)
        cone = _cone(5, wide)
        p = {"id": "pectoral", "colour": col, "end": "open", "stuff": "light", "flatten": 0.7,
             "rounds": cone + [f"even {max(1, int(round(0.36 * D * k / r_mm)) - len(cone) - 1)}", str(wide - 2)]}
    else:
        chain = max(4, int(round((0.3 if kind == "small" else 0.45) * D * k / s_mm)))
        p = {"id": "pectoral", "colour": col, "motif": {"kind": "leaf", "chain": chain, "tall": "dc"}}
    spec["parts"].append(_ru(p, "грудной плавник", "side fin"))
    if lying(spec):
        at = _flank_point(spec, host, 0.36)
    else:
        at = side_point(spec, host, 0.36, out=(1, 0, -0.25))
        at["az"] = round(max(eye_az + 40.0, min(118.0, abs(float(at["az"])))), 1)
    if kind == "paddle":
        d = [0.8, -0.35, -0.3]
        spec["assembly"].append({"part": "pectoral", "on": host, "at": at, "dir": d, "front": _perp([0.3, 1, 0.3], d),
                                 "seam": "flat", "mirror": True})
        return
    d = [0.9, -0.12, -0.3] if kind == "small" else [0.8, -0.4, -0.4]         # (their broad side to the front)
    spec["assembly"].append({"part": "pectoral", "on": host, "at": at, "attach": "edge", "dir": d,
                             "face": _perp([0.25, 0.15, 1], d), "mirror": True})


def _mouth(spec, host, at, eye_d):
    """A little round mouth at a place (round, az), in the middle under the eyes."""
    cols = spec.get("colours", {})
    c = "dark" if "dark" in cols else "black"
    spec["face"].append({"id": "mouth", "type": "satin", "on": host, "at": {"round": at[0], "az": at[1]},
                         "width_mm": round(max(3.0, 0.5 * eye_d), 1), "height_mm": round(max(2.5, 0.42 * eye_d), 1),
                         "colour": c})


def _gills(spec, host):
    """Three slits on each side, behind the eye and the blush."""
    from .facemap import Face
    face = Face(spec)
    c = "dark" if "dark" in spec.get("colours", {}) else "black"
    for i in range(3):
        x = 1.9 * face.u + 0.4 * face.d * i
        points = face.places([(x, -0.35 * face.d), (x, 0.45 * face.d)])
        spec["face"].append({"type": "stitch", "on": host, "colour": c, "thickness_mm": 1.0, "points": points, "mirror": True})


def _pale_belly(spec, host, colour, grooves=None):
    """The underside in another colour, up to the mouth, with fine lines along it in the colour `grooves`."""
    from .coats import _blend
    from .custom import lying
    from .facemap import Face
    p = _part(spec, host)
    colour = _colour(spec, colour, "white")
    zones = [z for z in p.get("colours", []) if z.get("id") not in ("belly", "grooves")]
    lines = []
    if lying(spec):
        # (no grooves there: lines along its columns of stitches come out as specks)
        az = float(side_point(spec, host, 0.0, out=(0, -1, 0))["az"])
        zones.append({"id": "belly", "az": [round(az - 80.0, 1), round(az + 80.0, 1)], "colour": colour})
    else:
        face = Face(spec)
        r = int(round(face.places([(0.0, 0.62 * face.u)])[0][0]))
        n = len(_counts(p))
        inst = _inst(spec, host)
        first = inst.point(min(r + 1, n), 0)[0][1] > inst.point(max(r - 1, 1), 0)[0][1]         # (worked from the bottom)
        zones.append({"id": "belly", "rounds": [1, r] if first else [r, n], "colour": colour})
        lines = [{"rounds": [q, q]} for q in (range(r - 2, 3, -3) if first else range(r + 2, n - 2, 3))]
    if grooves and lines:
        dye = _blend(spec, colour, p.get("colour", "main"), 0.3) if grooves is True else _colour(spec, grooves, None)
        zones += [{"id": "grooves", **line, "colour": dye} for line in lines]
    p["colours"] = zones


BANDS = ((-0.42, -0.72), (0.5, 0.16))      # from how far in front of its middle to how far, in halves of its length


def _bands(spec, host, colour):
    """Two rings across the body in this colour, behind the eyes and in front of the tail (a clownfish)."""
    from .custom import lying
    p = _part(spec, host)
    colour, coat = _colour(spec, colour, "white"), p.get("colour", "main")
    inst = _inst(spec, host)
    T, TH, P = _grid(inst)
    lo, hi = float(P[..., 2].min()), float(P[..., 2].max())
    zones = [z for z in p.get("colours", []) if z.get("id") != "band"]
    for ends in BANDS:
        front, back = (0.5 * (lo + hi) + share * 0.5 * (hi - lo) for share in ends)
        if lying(spec):                                      # (its rounds run across it)
            deep = np.array([inst.point(r, 90.0)[0][2] for r in range(1, inst.p.N + 1)])
            on = 1 + np.nonzero((deep < front) & (deep > back))[0]
            zones.append({"id": "band", "rounds": [int(on.min()), int(on.max())], "colour": colour})
            continue
        for z, dye in ((back, colour), (front, coat)):       # (all in front of the ring's far edge, and of its near one)
            edge = []
            for r in np.arange(1.0, inst.p.N + 0.5, 0.5):
                turns = np.arange(0.0, 181.0, 3.0)
                seen = [a for a in turns if inst.point(min(r, inst.p.N), a)[0][2] > z]
                if seen:
                    edge.append([float(r), float(max(seen))])
            if edge:
                zones.append({"id": "band", "shape": edge + [[r, -a] for r, a in reversed(edge)], "colour": dye})
    p["colours"] = zones


def op_fish(spec, op):
    known = {"tail", "dorsal", "fins", "colour", "tip", "belly", "bands", "grooves", "mouth", "gills", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"fish takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    tail = TAIL_ALIASES.get(op.get("tail", "fan"), op.get("tail", "fan"))
    dorsal = op.get("dorsal", "sail")
    fins = op.get("fins", "small")
    mouth = op.get("mouth", "o")
    for v, kinds, what in ((tail, TAIL_KINDS, "fish tail"), (dorsal, DORSAL_KINDS, "fish dorsal"),
                           (fins, FIN_KINDS, "fish fins"), (mouth, MOUTH_KINDS, "fish mouth")):
        if v not in kinds:
            raise ValueError(f"{what}: {', '.join(kinds)} (got {v!r})")
    k = _num(op.get("size"))
    from .birds import _beak_place
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    try:
        at_mouth = _beak_place(spec, host, eye_r, eye_d)      # where the old bill / nose was
    except ValueError:
        at_mouth = None
    host = head_as_body(spec)
    tail_col = strip_animal(spec, host, keep_mouth=mouth == "smile")
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    if at_mouth is None:
        at_mouth = _beak_place(spec, host, eye_r, eye_d)
    s_mm, _ = _mm(spec)
    D = M * s_mm / np.pi                     # the fish's diameter
    col = _fin_colour(spec, op.get("colour"), tail_col, hp)
    tip = op.get("tip")
    tail_fin(spec, host, tail, col, tip, k, D)
    dorsal_fin(spec, host, dorsal, col, tip, k, D, M)
    side_fins(spec, host, fins, col, tip, k, D, eye_az)
    if mouth == "o":
        spec["face"] = [f for f in spec["face"] if not (f.get("on") == host and f.get("id") == "mouth")]
        _mouth(spec, host, at_mouth, eye_d)
    if op.get("belly"):
        _pale_belly(spec, host, op["belly"], op.get("grooves"))
    if op.get("bands"):
        _bands(spec, host, op["bands"])
    if op.get("gills") and eye_r is not None:
        _gills(spec, host)
    return spec


OPS = {"fish": op_fish}
