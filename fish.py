"""Fish: the pieces that make a toy a fish instead of a cat with a fish's colours.

Like birds.py, every op writes ordinary pieces (rounds, flatten, motifs, satin, stitches), sized from the toy's
own face piece, so one op works on a keychain, a chibi head and a mochi ball, and the written pattern still makes
exactly this model.

  {"op": "fish", "tail": T, "dorsal": D, "fins": P, "colour": C, "tip": C2, "mouth": M, "gills": true,
   "size": f}
        The toy becomes a fish: ears, paws, legs, the animal's tail, a muzzle / bill and back spikes go; a toy with a
        separate head and body keeps only the head, which becomes the round fish's whole body (it sits on its belly).
        T = fan (a scalloped half circle: goldfish, guppy) | heart (two round lobes: a cute forked tail, clownfish,
            tang) | veil (a long flowing fan with feather tips: betta, veiltail) | double (two fans spread apart:
            fantail goldfish) | crescent (a stiff moon tail: shark, tuna) | none.
        D = sail (a small half-circle fin on the back) | shark (a pointed triangle) | long (a tall fan along the
            back: betta) | none.
        P = small (two leaf fins on the sides) | long (longer flowing side fins) | none.
        `colour`: the fins' colour (default: the old tail's colour when it differs from the body, else the body
        colour); `tip`: the fins' edge row; `mouth`: o (a small round satin mouth, default) | smile (the toy's
        own mouth stays) | none; `gills`: three stitched slits behind each eye (sharks); `size`: fin size factor.
"""
from __future__ import annotations

import numpy as np

from .birds import (_colour, _counts, _drop, _entries, _host_info, _num, _part, _ru, _top_round, _walk, face_host,
                    side_point)

TAIL_KINDS = ("fan", "heart", "veil", "double", "crescent", "none")
TAIL_ALIASES = {"round": "fan", "forked": "heart", "lunate": "crescent", "moon": "crescent", "shark": "crescent",
                "fantail": "double", "betta": "veil", "long": "veil"}
DORSAL_KINDS = ("sail", "shark", "long", "none")
FIN_KINDS = ("small", "long", "none")
MOUTH_KINDS = ("o", "smile", "none")

# animal pieces a fish does not have (by role, then by id)
_ANIMAL_ROLES = ("ear", "inner_ear", "muzzle", "tail", "front_leg", "hind_leg", "haunch", "wing", "fin")
_ANIMAL_IDS = ("spike", "bump", "beak", "crest", "crest_s", "comb", "wattle", "tuft", "foot", "horn", "plate",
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
    now the toy's root piece: a round fish, a pufferfish. Returns the host id."""
    host = face_host(spec)
    root = spec["parts"][0]["id"]
    if host == root:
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
    spec["parts"] = [hp] + [p for p in spec["parts"] if p["id"] in keep and p["id"] != host]
    spec["assembly"] = ([{"part": host, "axis": [0, -1, 0] if up else [0, 1, 0], "front": [0, 0, 1]}]
                        + [e for e in spec["assembly"] if e["part"] in keep and e["part"] != host])
    names = _names(spec, keep)
    spec["face"] = [f for f in spec.get("face", []) if f.get("on") in names]
    return host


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
        if f.get("on") != host or (keep_mouth and f.get("id") == "mouth"):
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


def tail_fin(spec, host, kind, col, tip, k, D):
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    # a fan is sewn by its straight edge (its diameter) up the back of the fish: sew it high enough that its lower
    # half stays off the floor
    R = D * {"fan": 0.32, "veil": 0.4, "double": 0.28, "heart": 0.3, "crescent": 0.3}[kind] * k
    reach = R * (1.45 if kind == "veil" else 1.5 if kind == "crescent" else 1.0)   # feather tips, the lobes
    up = float(np.clip((reach + 3.0) / max(D, 1.0), 0.42, 0.75))
    back = side_point(spec, host, up, out=(0, 0, -1))
    back["az"] = 180
    if kind in ("fan", "veil", "double"):
        rows = max(3, int(round(R / r_mm)))
        edging = ({"kind": "shell", "k": 5, "every": 4} if kind != "veil"
                  else {"kind": "feather", "every": 4, "st": "tr"})
        p = {"id": "caudal", "colour": col, "motif": {"kind": "half_circle", "rows": rows, "edging": edging}}
        _tip_zone(p, spec, tip, col)
        spec["parts"].append(_ru(p, "хвостовой плавник", "tail fin"))
        if kind == "double":
            d = [0.75, 0.12, -1]
            spec["assembly"].append({"part": "caudal", "on": host, "at": dict(back, az=170), "attach": "edge",
                                     "dir": d, "face": _perp([1, 0, 0.3], d), "mirror": True})
        else:
            d = [0, 0.18 if kind == "fan" else 0.2, -1]
            spec["assembly"].append({"part": "caudal", "on": host, "at": back, "attach": "edge", "dir": d,
                                     "face": _perp([1, 0, 0], d)})
        return
    if kind == "heart":
        # a heart sewn by its point: two round lobes (sc rounds round the heart make it bigger)
        rounds = int(np.clip(round((0.42 * D * k - 14.0) / (1.3 * r_mm)), 0, 8))
        p = {"id": "caudal", "colour": col, "motif": {"kind": "heart", "rounds": rounds}}
        _tip_zone(p, spec, tip, col)
        spec["parts"].append(_ru(p, "хвостовой плавник", "tail fin"))
        d = [0, 0.05, -1]
        spec["assembly"].append({"part": "caudal", "on": host, "at": back, "attach": "edge", "dir": d,
                                 "face": _perp([1, 0, 0], d)})
        return
    # crescent: a shark's / tuna's stiff tail: two flattened pointed lobes in a V, the upper one longer
    from .birds import _cone, _even
    W = _even(0.42 * D * k / s_mm * 2.0, 6)               # the lobe's width round (stitches)
    L = max(3, int(round(0.5 * D * k / r_mm)))
    for pid, frac, d in (("caudal", 1.0, [0, 0.8, -1]), ("caudal_lo", 0.65, [0, -0.45, -1])):
        n_even = max(1, int(round(L * frac)) - len(_cone(4, W)))
        p = {"id": pid, "colour": col, "rounds": _cone(4, W) + [f"even {n_even}"], "end": "open", "stuff": "light",
             "flatten": 0.85}
        if tip:
            p["colours"] = [{"rounds": [1, 2], "colour": _colour(spec, tip, col)}]
        spec["parts"].append(_ru(p, "хвостовой плавник" if pid == "caudal" else "нижняя лопасть хвоста",
                                 "tail fin" if pid == "caudal" else "lower tail lobe"))
        spec["assembly"].append({"part": pid, "on": host, "at": back, "dir": d, "front": [0, 1, 0],
                                 "seam": "flat"})


def dorsal_fin(spec, host, kind, col, tip, k, D, M):
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    g = r_mm
    top = _top_round(spec, host)
    # (behind a keychain's loop on the crown)
    back = 0.24 if _part(spec, "loop") or _part(spec, "key_ring") else (0.12 if kind != "long" else 0.02)
    r = _walk(spec, host, top, back * M * g)
    at = {"round": r, "az": 180}
    if kind == "shark":
        W = max(5, int(round(0.42 * D * k / s_mm)))
        p = {"id": "dorsal", "colour": col, "motif": {"kind": "triangle", "width": W, "ends": "one", "sew": "base"}}
        spec["parts"].append(_ru(p, "спинной плавник", "dorsal fin"))
        d = [0, 1, -0.25]
        spec["assembly"].append({"part": "dorsal", "on": host, "at": at, "attach": "edge", "dir": d,
                                 "face": _perp([1, 0, 0], d)})
        return
    R = D * (0.2 if kind == "sail" else 0.3) * k
    rows = max(2, int(round(R / r_mm)))
    p = {"id": "dorsal", "colour": col,
         "motif": {"kind": "half_circle", "rows": rows,
                   "edging": ({"kind": "point", "every": 4, "length": 3} if kind == "sail"
                              else {"kind": "feather", "every": 4, "st": "tr"})}}
    _tip_zone(p, spec, tip, col)
    spec["parts"].append(_ru(p, "спинной плавник", "dorsal fin"))
    d = [0, 1, -0.35]
    spec["assembly"].append({"part": "dorsal", "on": host, "at": at, "attach": "edge", "dir": d,
                             "face": _perp([1, 0, 0], d)})


def side_fins(spec, host, kind, col, tip, k, D, eye_az):
    if kind == "none":
        return
    s_mm, r_mm = _mm(spec)
    chain = max(4, int(round((0.3 if kind == "small" else 0.45) * D * k / s_mm)))
    p = {"id": "pectoral", "colour": col, "motif": {"kind": "leaf", "chain": chain, "tall": "dc"}}
    spec["parts"].append(_ru(p, "грудной плавник", "side fin"))
    at = side_point(spec, host, 0.36, out=(1, 0, -0.25))
    at["az"] = round(max(eye_az + 40.0, min(118.0, abs(float(at["az"])))), 1)
    d = [0.55, -0.35, -0.75] if kind == "small" else [0.45, -0.5, -0.75]
    spec["assembly"].append({"part": "pectoral", "on": host, "at": at, "attach": "edge", "dir": d,
                             "face": _perp([0.2, 1, 0], d), "mirror": True})


def _mouth(spec, host, kind, eye_r, eye_d, r_mouth):
    if kind != "o":
        return
    cols = spec.get("colours", {})
    c = "dark" if "dark" in cols else "black"
    spec["face"].append({"id": "mouth", "type": "satin", "on": host, "at": {"round": r_mouth, "az": 0},
                         "width_mm": round(max(3.0, 0.5 * eye_d), 1), "height_mm": round(max(2.5, 0.42 * eye_d), 1),
                         "colour": c})


def _gills(spec, host, eye_r, eye_az, M):
    g = float(spec["yarn"]["round_mm"])
    cols = spec.get("colours", {})
    c = "dark" if "dark" in cols else "black"
    for i in range(3):
        az = eye_az + 28 + 7 * i
        for sgn in (1, -1):
            spec["face"].append({"type": "stitch", "on": host, "colour": c, "thickness_mm": 1.0,
                                 "points": [[round(eye_r - 0.6, 2), sgn * az], [round(eye_r + 2.2, 2), sgn * az]]})


def op_fish(spec, op):
    known = {"tail", "dorsal", "fins", "colour", "tip", "mouth", "gills", "size"}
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
    from .birds import _beak_round
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    try:
        r_mouth = _beak_round(spec, host, eye_r, eye_d)       # where the old bill / nose was
    except ValueError:
        r_mouth = None
    host = head_as_body(spec)
    tail_col = strip_animal(spec, host, keep_mouth=mouth == "smile")
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    if r_mouth is None:
        r_mouth = _beak_round(spec, host, eye_r, eye_d)
    s_mm, _ = _mm(spec)
    D = M * s_mm / np.pi                     # the fish's diameter
    col = _fin_colour(spec, op.get("colour"), tail_col, hp)
    tip = op.get("tip")
    tail_fin(spec, host, tail, col, tip, k, D)
    dorsal_fin(spec, host, dorsal, col, tip, k, D, M)
    side_fins(spec, host, fins, col, tip, k, D, eye_az)
    if mouth == "o":
        spec["face"] = [f for f in spec["face"] if not (f.get("on") == host and f.get("id") == "mouth")]
        _mouth(spec, host, mouth, eye_r, eye_d, r_mouth)
    if op.get("gills") and eye_r is not None:
        _gills(spec, host, eye_r, eye_az, M)
    return spec


OPS = {"fish": op_fish}
