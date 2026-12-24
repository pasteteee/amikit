"""Reptiles and dinosaurs: shells, back spikes / plates / sails, frills, horns and long snouts.

Like birds.py and fish.py, every op writes ordinary pieces sized from the toy's own face piece and body, so one op
fits a keychain, a chibi and a mochi ball and the written pattern still makes exactly this model.

  {"op": "shell", "colour": C, "scute": C2, "rim": C3, "size": f, "flippers": false}
        A turtle's / tortoise's shell: a crocheted dome worn on the back (on a one-piece toy: on its top and back,
        the face peeking out in front), a centre plate and a ring of six plates in `scute`, the edge round in `rim`.
        Ears, a frog's eye bumps and back spikes go (eyes move onto the head). `flippers`: the paws become flat
        flippers (sea turtles).
  {"op": "spines", "kind": K, "colour": C, "count": n, "size": f}
        A row along the back (the head's crown, down the back, along the tail): spikes (small cones: dragon,
        iguana) | plates (two rows of flat kites: stegosaurus) | sail (one fan with points: spinosaurus,
        dimetrodon) | ridge (low bumps in two rows: crocodile, alligator) | none (removes the toy's own spikes).
  {"op": "frill", "colour": C, "size": f}                    a triceratops' neck frill (a scalloped fan)
  {"op": "horns", "kind": "three" | "brow" | "nose", "colour": C, "size": f}
        three = two long brow horns and a short nose horn (triceratops); brow = the two; nose = one (rhino-like).
  {"op": "snout", "kind": "croc" | "lizard", "colour": C, "teeth": true, "size": f}
        croc = a long, wide, flat snout with two nostril bumps (crocodile, alligator, gharial with size 1.4);
        lizard = a short rounded one (gecko, iguana, dragon). `teeth`: a white zigzag along each side.
"""
from __future__ import annotations

import numpy as np

from .birds import (_beak_round, _colour, _cone, _counts, _drop, _entries, _even, _host_info, _inst, _num, _part, _ru,
                    _top_round, _walk, body_id, face_host, side_point)
from .fish import _names, _perp


def _mm(spec):
    y = spec["yarn"]
    return float(y["stitch_mm"]), float(y["round_mm"])


def _strip(spec, host, roles_=("ear", "inner_ear"), ids=("bump", "spike", "horn", "plate", "frill", "sail")):
    """Drop ears and the toy's own spikes / bumps; eyes on a dropped piece (a frog's bumps) move onto the host."""
    from .custom import role_of
    moved = []
    for p in list(spec["parts"]):
        pid = p["id"]
        if pid == host or _part(spec, pid) is None:
            continue
        if role_of(pid) in roles_ or pid in ids or pid.startswith(tuple(i + "_" for i in ids)):
            names = _names(spec, {pid})
            moved += [f for f in spec.get("face", []) if f.get("on") in names and f.get("type") == "safety_eye"]
            _drop(spec, pid)
    if moved:
        at = side_point(spec, host, 0.58, out=(np.sin(np.radians(34)), 0.0, np.cos(np.radians(34))))
        f = dict(moved[0], on=host, at={"round": at["round"], "az": round(abs(float(at["az"])), 1)}, mirror=True)
        spec["face"].insert(0, f)


# ------------------------------------------------------------------------------------------------- shell
def op_shell(spec, op):
    known = {"colour", "scute", "rim", "size", "flippers"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"shell takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    host = face_host(spec)
    _strip(spec, host)
    body = body_id(spec)
    bp = _part(spec, body)
    Mb = max(_counts(bp))
    k = _num(op.get("size"))
    one_piece = body == host
    col = _colour(spec, op.get("colour"), "#6f8f3a")
    scute = _colour(spec, op.get("scute"), "#4f6b2a")
    rim = _colour(spec, op.get("rim"), "#d9c27a")
    if _part(spec, "shell"):
        _drop(spec, "shell")
    # a dome: magic ring, +6 a round to the width, then straight rounds; the last two rounds are the rim
    W = max(24, int(round(Mb * (0.78 if one_piece else 1.0) * k / 6.0)) * 6)
    rounds = ["mr 6", f"inc 6 to {W}", f"even {max(2, W // 12)}", "blo " + str(W), str(W)]
    n = len(_counts({"rounds": rounds}))
    inc_rounds = W // 6
    c0 = max(2, int(round(inc_rounds * 0.3)))              # the centre plate
    r0, r1 = c0 + 2, max(c0 + 3, n - 3)                    # the ring of plates, clear of the rim
    zones = [{"rounds": [1, c0], "colour": scute}]
    for a in range(0, 360, 60):
        zones.append({"rounds": [r0, r1], "az": [a - 20 - 180, a + 20 - 180], "colour": scute})
    zones.append({"rounds": [n - 1, n], "colour": rim})
    p = {"id": "shell", "rounds": rounds, "colour": col, "end": "open", "stuff": "light", "colours": zones}
    spec["parts"].append(_ru(p, "панцирь", "shell"))
    if one_piece:
        at = side_point(spec, body, 0.82, out=(0, 0.55, -1))
        d = [0, -0.55, 1]
    else:
        at = side_point(spec, body, 0.68, out=(0, 0, -1))
        d = [0, -0.1, 1]
    at["az"] = 180
    spec["assembly"].append({"part": "shell", "on": body, "at": at, "wear": True, "dir": d, "pad": 2})
    if op.get("flippers"):
        _flippers(spec)
    return spec


def _flippers(spec):
    """Paws -> flat flippers (sea turtle): the arms become long paddles, the legs short ones."""
    from .custom import roles
    for role, big in (("front_leg", True), ("hind_leg", False)):
        for pid in roles(spec).get(role, []):
            p = _part(spec, pid)
            if not p.get("rounds"):
                continue
            M = max(_counts(p))
            w = _even(M * (1.3 if big else 1.0), 6)
            L = max(3, int(round(len(_counts(p)) * (0.9 if big else 0.6))))
            p["rounds"] = ["mr 5", str(min(w, 10)), *([str(w)] if w > 10 else []), f"even {L}", str(w - 2)]
            p.pop("colours", None)
            p.pop("toes", None)
            p.update(stuff="light", flatten=0.85, end="open")
            for e in _entries(spec, pid):
                e["seam"] = "flat"


# ------------------------------------------------------------------------------------------------- back row
SPINE_KINDS = ("spikes", "plates", "sail", "ridge", "none")


def _back_line(spec, pid, n, lo, hi, out=(0, 0.25, -1)):
    """n stitches down the back of piece `pid`, from height `hi` to `lo` (0 = its bottom, 1 = its top)."""
    pts = []
    for u in np.linspace(hi, lo, n):
        at = side_point(spec, pid, float(u), out=out)
        pts.append({"round": at["round"], "az": 180})
    return pts


def op_spines(spec, op):
    known = {"kind", "colour", "count", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"spines takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    kind = op.get("kind", "spikes")
    if kind not in SPINE_KINDS:
        raise ValueError(f"spines kind: {', '.join(SPINE_KINDS)} (got {kind!r})")
    host = face_host(spec)
    old_col = next((p.get("colour") for p in spec["parts"] if p["id"].startswith(("spike", "plate"))), None)
    for p in list(spec["parts"]):
        if p["id"] in ("spike", "spike_m", "spike_s", "plate", "plate_s", "plate_t", "sail", "ridge"):
            _drop(spec, p["id"])
    if kind == "none":
        return spec
    body = body_id(spec)
    hp, bp = _part(spec, host), _part(spec, body)
    M, Mb = max(_counts(hp)), max(_counts(bp))
    k = _num(op.get("size"))
    s_mm, r_mm = _mm(spec)
    cols = spec.get("colours", {})
    if kind == "ridge":
        old_col = None                       # low bumps in the body colour (a crocodile's back)
    col = _colour(spec, op.get("colour"), old_col or ("spike" if "spike" in cols and kind != "ridge"
                                                      else hp.get("colour", "main")))
    one_piece = body == host
    tails = [p["id"] for p in spec["parts"] if p["id"] == "tail" and p.get("rounds")]
    if kind == "sail":
        D = Mb * s_mm / np.pi
        rows = max(3, int(round(0.32 * D * k / r_mm)))
        p = {"id": "sail", "colour": col,
             "motif": {"kind": "half_circle", "rows": rows, "edging": {"kind": "point", "every": 4, "length": 3}}}
        spec["parts"].append(_ru(p, "парус", "back sail"))
        at = side_point(spec, body, 0.72 if one_piece else 0.55, out=(0, 0.6, -1))
        at["az"] = 180
        d = [0, 1, -0.45]
        spec["assembly"].append({"part": "sail", "on": body, "at": at, "attach": "edge", "dir": d,
                                 "face": _perp([1, 0, 0], d)})
        return spec
    if kind == "plates":
        # flat kites: worked from the point, widest at two thirds, closed to the seam; two rows, alternating
        B = _even(max(8, 0.28 * max(M, Mb) * k), 4)
        big = {"id": "plate", "rounds": _cone(4, B) + ["even 1", str(B - 2), str(max(4, B - 4))], "colour": col,
               "end": "open", "stuff": "light", "flatten": 0.85}
        Bs = _even(B * 0.72, 4)
        small = dict(big, id="plate_s", rounds=_cone(4, Bs) + [str(max(4, Bs - 2))])
        spec["parts"].append(_ru(big, "пластина", "back plate"))
        spec["parts"].append(_ru(small, "малая пластина", "small back plate"))
        n = int(op.get("count") or (4 if one_piece else 5))
        line = _back_line(spec, body, n, 0.3, 0.92 if one_piece else 0.85)
        if not one_piece:
            line = [dict(a, on=host) for a in _back_line(spec, host, 2, 0.35, 0.6)] + line
        for i, at in enumerate(line):
            on = at.pop("on", body)
            pid = "plate" if 0 < i < len(line) - 1 else "plate_s"
            az = 180 + (10 if i % 2 else -10)
            spec["assembly"].append({"part": pid, "on": on, "name": f"plate{i}", "at": dict(at, az=az),
                                     "dir": [(-0.25 if i % 2 else 0.25), 1, -0.35], "front": [1, 0, 0],
                                     "seam": "flat"})
        for t in tails:
            _tail_plates(spec, t, small, s_mm)
        return spec
    # spikes / ridge: small cones in one row (spikes) or low bumps in two (ridge)
    if kind == "spikes":
        B = _even(max(6, 0.17 * max(M, Mb) * k), 2)
        p = {"id": "spike", "rounds": _cone(4, B, 2), "colour": col, "end": "open", "stuff": "firm", "squash": 0.6}
        rows_az = (180,)
    else:
        B = _even(max(6, 0.09 * Mb * k), 2)
        p = {"id": "ridge", "rounds": ["mr 6", str(B), "even 1"], "colour": col, "end": "open", "stuff": "light",
             "squash": 0.5}
        rows_az = (168, 192)
    spec["parts"].append(_ru(p, "шип" if kind == "spikes" else "бугорок", "spike" if kind == "spikes" else "ridge"))
    n = int(op.get("count") or (4 if one_piece else 4))
    line = _back_line(spec, body, n, 0.3, 0.9 if one_piece else 0.85)
    if not one_piece:
        top = _top_round(spec, host)
        line = [{"round": top, "az": 180, "on": host}] + [dict(a, on=host) for a in _back_line(spec, host, 2, 0.4,
                                                                                                 0.75)] + line
    i = 0
    for at in line:
        on = at.pop("on", body)
        for az in rows_az:
            spec["assembly"].append({"part": p["id"], "on": on, "name": f"{p['id']}{i}", "at": dict(at, az=az),
                                     "sink": 1.0})
            i += 1
    _tail_run(spec, tails, p["id"], 3)
    return spec


def _tail_run(spec, tails, pid, count):
    """`count` more along the top of the tail (a RUN entry only works for presets)."""
    for t in tails:
        if len(_counts(_part(spec, t))) < 5:
            continue
        for i, u in enumerate(np.linspace(0.85, 0.35, count)):
            at = side_point(spec, t, float(u), out=(0, 1, 0))
            spec["assembly"].append({"part": pid, "on": t, "name": f"{pid}_t{i}", "at": at, "sink": 1.0})


def _tail_plates(spec, tail, kite, s_mm):
    """Two kites along the top of the tail, edge to edge with it and never wider than a third of its length: one as wide as
    the stub of a tail was wrapped round its tip and held the toy off the table."""
    n = len(_counts(_part(spec, tail)))
    if n < 5:
        return
    inst = _inst(spec, tail)
    ring = np.linspace(-180, 180, 36, endpoint=False)

    def round_at(r):
        return np.array([inst.point(r, az)[0] for az in ring])
    line = np.array([round_at(r).mean(axis=0) for r in np.linspace(1.0, n, 24)])
    long_mm = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    B = _even(min(max(_counts(kite)), 0.6 * long_mm / s_mm), 2)
    if B < 6:
        return
    p = dict(kite, id="plate_t", rounds=_cone(4, B) + [str(max(4, B - 2))])
    spec["parts"].append(_ru(p, "пластина хвоста", "tail plate"))
    for i, u in enumerate((0.34, 0.72)):
        r = round(1.0 + u * (n - 1.0), 1)
        along = round_at(min(n, r + 1.0)).mean(axis=0) - round_at(max(1.0, r - 1.0)).mean(axis=0)
        az = float(ring[int(np.argmax(round_at(r) @ np.array([0.0, 1.0, -0.3])))])
        out = inst.point(r, az)[1]
        spec["assembly"].append({"part": "plate_t", "on": tail, "name": f"plate_t{i}", "at": {"round": r, "az": round(az, 1)},
                                 "sink": 1.0, "dir": [round(float(x), 3) for x in out], "front": _perp(np.cross(along, out), out),
                                 "seam": "flat"})


# ------------------------------------------------------------------------------------------------- head
def op_frill(spec, op):
    known = {"colour", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"frill takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    host, hp, M, _, _, _ = _host_info(spec)
    s_mm, r_mm = _mm(spec)
    k = _num(op.get("size"))
    cols = spec.get("colours", {})
    col = _colour(spec, op.get("colour"), "light" if "light" in cols else hp.get("colour", "main"))
    if _part(spec, "frill"):
        _drop(spec, "frill")
    D = M * s_mm / np.pi
    rows = max(3, int(round(0.36 * D * k / r_mm)))
    p = {"id": "frill", "colour": col,
         "motif": {"kind": "half_circle", "rows": rows, "edging": {"kind": "shell", "k": 5, "every": 4}}}
    spec["parts"].append(_ru(p, "воротник", "neck frill"))
    at = side_point(spec, host, 0.72, out=(0, 0.7, -1))
    at["az"] = 180
    d = [0, 1, -0.2]
    spec["assembly"].append({"part": "frill", "on": host, "at": at, "attach": "edge", "dir": d,
                             "face": _perp([0, 0.3, 1], d)})
    return spec


HORN_KINDS = ("three", "brow", "nose")


def op_horns(spec, op):
    known = {"kind", "colour", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"horns takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    kind = op.get("kind", "three")
    if kind not in HORN_KINDS:
        raise ValueError(f"horns kind: {', '.join(HORN_KINDS)} (got {kind!r})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), "#f2e2b8")
    for pid in ("horn", "horn_nose"):
        if _part(spec, pid):
            _drop(spec, pid)
    g = float(spec["yarn"]["round_mm"])
    if kind in ("three", "brow"):
        B = _even(max(6, 0.13 * M * k), 2)
        L = max(2, int(round(0.08 * M * k)))
        p = {"id": "horn", "rounds": _cone(4, B, 2) + [f"even {L}"], "colour": col, "end": "open", "stuff": "firm",
             "bend": {"deg": 25, "at": 2, "over": 3, "toward": [0, 1, 0]}}
        spec["parts"].append(_ru(p, "рог", "horn"))
        r = _walk(spec, host, eye_r, 0.75 * eye_d, down=False) if eye_r else _top_round(spec, host) + 2
        spec["assembly"].append({"part": "horn", "on": host, "at": {"round": r, "az": round(eye_az + 4, 1)},
                                 "dir": [0.25, 0.75, 1], "mirror": True})
    if kind in ("three", "nose"):
        B = _even(max(6, 0.1 * M * k), 2)
        p = {"id": "horn_nose", "rounds": _cone(4, B, 2), "colour": col, "end": "open", "stuff": "firm"}
        spec["parts"].append(_ru(p, "рог на носу", "nose horn"))
        snout = _part(spec, "snout") or _part(spec, "muzzle")
        if snout and _entries(spec, snout["id"]):
            n = len(_counts(snout))
            spec["assembly"].append({"part": "horn_nose", "on": snout["id"],
                                     "at": {"round": round(min(n, 2.5), 1), "az": 180 if False else 0},
                                     "dir": [0, 1, 0.3]})
        else:
            r = _beak_round(spec, host, eye_r, eye_d)
            spec["assembly"].append({"part": "horn_nose", "on": host, "at": {"round": r, "az": 0},
                                     "dir": [0, 0.8, 1]})
    return spec


# ------------------------------------------------------------------------------------------------- snout
SNOUT_KINDS = ("croc", "lizard")


def op_snout(spec, op):
    known = {"kind", "colour", "teeth", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"snout takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    kind = op.get("kind", "croc")
    if kind not in SNOUT_KINDS:
        raise ValueError(f"snout kind: {', '.join(SNOUT_KINDS)} (got {kind!r})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    k = _num(op.get("size"))
    r = _beak_round(spec, host, eye_r, eye_d)
    for pid in ("snout", "muzzle", "beak"):
        if _part(spec, pid):
            _drop(spec, pid)
    spec["face"] = [f for f in spec.get("face", []) if not (f.get("on") == host and (
        f.get("type") == "safety_nose" or f.get("id") in ("nose", "mouth", "line", "smile")))]
    col = _colour(spec, op.get("colour"), hp.get("colour", "main"))
    if kind == "croc":
        # worked from the tip on a chain: wide and flat, long straight sides
        W = _even(0.42 * M * k, 12)
        ch = max(4, W // 4)
        L = max(3, int(round(0.16 * M * k)))
        rounds = [f"ch {ch}", str(2 * ch + 4), str(W), f"even {L}"]
        p = {"id": "snout", "rounds": rounds, "colour": col, "end": "open", "stuff": "light", "flatten": 0.45}
        dr = [0, -0.12, 1]
        r = _walk(spec, host, r, 0.4 * eye_d, down=False) if eye_r else r
    else:
        W = _even(0.32 * M * k, 6)
        rounds = ["mr 6", "12", *([str(W)] if W > 12 else []), "even 2"]
        p = {"id": "snout", "rounds": rounds, "colour": col, "end": "open", "stuff": "light", "flatten": 0.25}
        dr = [0, -0.1, 1]
    spec["parts"].append(_ru(p, "морда", "snout"))
    spec["assembly"].append({"part": "snout", "on": host, "at": {"round": r, "az": 0}, "dir": dr})
    n = len(_counts(p))
    cols = spec.get("colours", {})
    dark = "dark" if "dark" in cols else "black"
    if kind == "croc":
        # two nostril bumps on the tip and a smile line along each side
        spec["face"].append({"type": "satin", "on": "snout", "at": {"round": 1.6, "az": 150}, "width_mm": 2.5,
                             "height_mm": 2.0, "colour": dark, "mirror": True})
    if op.get("teeth"):
        pts_l = [[round(1.5 + i * (n - 2.0) / 7, 2), 96 if i % 2 else 84] for i in range(8)]
        for sgn in (1, -1):
            spec["face"].append({"type": "stitch", "on": "snout", "colour": "white", "thickness_mm": 1.4,
                                 "points": [[a, sgn * b] for a, b in pts_l]})
    return spec


OPS = {"shell": op_shell, "spines": op_spines, "frill": op_frill, "horns": op_horns, "snout": op_snout}
