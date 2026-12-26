"""Reptiles and dinosaurs: shells, back spikes / plates / sails, frills, horns and long snouts.

Like birds.py and fish.py, every op writes ordinary pieces sized from the toy's own face piece and body, so one op
fits a keychain, a chibi and a mochi ball and the written pattern still makes exactly this model.

  {"op": "shell", "colour": C, "scute": C2, "rim": C3, "size": f, "flippers": false}
        A turtle's / tortoise's shell: a crocheted dome with a centre plate and a ring of six plates in `scute` and its edge in
        `rim`. A toy that sits has it as a cushion on its back, wider than the body, whose edge shows all round behind it; one
        that lies on its belly or is a single ball looks out of it: there it is a bowl worn over the top and the back.
        Ears, a frog's eye bumps and back spikes go (eyes move onto the head). `flippers`: the paws become flat
        flippers (sea turtles).
  {"op": "spines", "kind": K, "colour": C, "count": n, "size": f}
        A row along the back (the head's crown, down the back, along the tail): spikes (small cones: dragon,
        iguana) | plates (plump kites, to the left and to the right by turns: stegosaurus) | sail (one fan with points:
        spinosaurus, dimetrodon) | ridge (low bumps in two rows: crocodile, alligator) | none (removes the toy's own spikes).
        At most three stand on the head, `count` (4) on the body and three on the tail: as many as fit with room between them.
  {"op": "frill", "colour": C, "edge": C2, "size": f}
        A triceratops' neck frill: a fan sewn over the back of the crown from side to side, so that it stands round the head
        with its scallops (`edge`: their colour) outward.
  {"op": "horns", "kind": "three" | "brow" | "nose" | "dragon", "colour": C, "size": f}
        three = two long brow horns and a short nose horn (triceratops); brow = the two; nose = one (rhino-like);
        dragon = two short plump ones, wide apart on the crown.
  {"op": "snout", "kind": "croc" | "lizard" | "dragon" | "hippo" | "rhino", "colour": C, "teeth": true, "size": f}
        croc = a long, wide one with two nostrils that stand up on its tip (crocodile, alligator, gharial with size 1.4);
        lizard = a short one (gecko, iguana, T. rex); hippo = the widest, with big nostrils; rhino = a longer one; all four
        with a wide mouth along the lower edge of the front. dragon = a plump round one with nostrils and a smile.
        `teeth`: small white triangles that hang from the mouth.
"""
from __future__ import annotations

import numpy as np

from .birds import (_at_of, _colour, _cone, _counts, _drop, _entries, _even, _grid, _host_info, _inst, _num, _part, _ru,
                    body_id, face_host, side_point)
from .fish import _names, _perp


def _mm(spec):
    y = spec["yarn"]
    return float(y["stitch_mm"]), float(y["round_mm"])


def _strip(spec, host, roles_=("ear", "inner_ear"), ids=("bump", "spike", "horn", "plate", "frill", "sail")):
    """Drop ears and the toy's own spikes / bumps; eyes on a dropped piece (a frog's bumps) move onto the host. What is in the
    yarn of a costume is the costume's and stays: the eyes of a frog on its hood."""
    from .coats import closed_eye, closed_lid, lid_width
    from .custom import role_of
    from .facemap import Face
    moved, lid = [], lid_width(spec)
    for p in list(spec["parts"]):
        pid = p["id"]
        if pid == host or _part(spec, pid) is None or p.get("colour") in ("costume", "costume_light"):
            continue
        if role_of(pid) in roles_ or pid.removeprefix("eye") in ids or pid.startswith(tuple(i + "_" for i in ids)):
            names = _names(spec, {pid})
            moved += [f for f in spec.get("face", []) if f.get("on") in names and (f.get("type") == "safety_eye" or closed_eye(f))]
            _drop(spec, pid)
    if moved:
        at = side_point(spec, host, 0.58, out=(np.sin(np.radians(34)), 0.0, np.cos(np.radians(34))))
        at["az"] = round(abs(float(at["az"])), 1)
        f = dict(moved[0], on=host, mirror=True)
        if "at" in f:
            f["at"] = {"round": at["round"], "az": at["az"]}
        else:
            inst = _inst(spec, host)
            low, high = (inst.point(at["round"] + d, at["az"])[0][1] for d in (0.5, -0.5))
            f["points"] = closed_lid(spec, host, at, lid, down=1 if low < high else -1)
        spec["face"].insert(0, f)
        Face(spec).put_blush(1.6, 0.45)                     # (it was by the mouth, under the bumps)


# ------------------------------------------------------------------------------------------------- shell
def op_shell(spec, op):
    from .anatomy import _sits_in
    from .custom import flat_face, lying
    from .snack import served
    known = {"colour", "scute", "rim", "size", "flippers"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"shell takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    host = face_host(spec)
    _strip(spec, host)
    body = host if _sits_in(spec) else body_id(spec)        # (what is in the cup is not seen)
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), "#6f8f3a")
    scute = _colour(spec, op.get("scute"), "#4f6b2a")
    rim = _colour(spec, op.get("rim"), "#d9c27a")
    if _part(spec, "shell"):
        _drop(spec, "shell")
    P = _grid(_inst(spec, body))[2].reshape(-1, 3)
    (wide, tall, _), low = np.ptp(P, axis=0), float(P[:, 1].min())
    stitch, row = _mm(spec)
    round_ball = body == host and not flat_face(spec) and not _sits_in(spec) and not served(spec) and tall < 1.3 * wide
    e = {"part": "shell", "on": body}
    if lying(spec) and not flat_face(spec) or round_ball and not _part(spec, "loop"):
        # a bowl over the top and the back of a toy that lies on its belly or is one ball, which looks out of it
        W = max(24, 6 * int(round(1.05 * k * np.pi * wide / stitch / 6.0)))
        low_one = tall < 0.6 * wide                          # (curled up asleep: it lies flat on the back)
        deep = min(0.225 * np.pi * wide * k / row - W // 6, 0.35 * tall / row)
        dome, foot = [f"inc 6 to {W}", f"even {2 if low_one else max(2, int(round(deep)))}"], []
        over = 104.0 if low_one else 122.0 if lying(spec) else 138.0 if tall > 0.8 * wide else 128.0
        e.update(at=_over_the_top(spec, body, over, over)[0][0], wear=True, pad=2,
                 dir=[0, round(-np.sin(np.radians(over)), 2), round(-np.cos(np.radians(over)), 2)])
    else:
        # a cushion on the back, wider than the body (a low one's too): its edge shows all round behind it
        across = min(1.45 * wide, max(1.25 * tall, 1.15 * wide)) * k
        W = max(24, 6 * int(round(np.pi * across / stitch / 6.0)))
        # (its opening is smaller than the body, which would stand out through a flat shell)
        half = 6 * int(round(min(0.6 * W, 0.62 * np.pi * wide / stitch) / 6.0))
        dome, foot = [f"inc 6 to {W}"], [f"dec 6 to {max(12, half)}"]
        up = np.clip((0.5 * W * stitch / np.pi + 0.06 * across - max(low, 0.0)) / tall, 0.45, 0.85)
        e.update(at=side_point(spec, body, float(up), out=(0, 0, -1)), dir=[0, 0.1, -1])
        if not flat_face(spec):
            e["at"]["az"] = 180
        for q in spec["assembly"]:                           # (sewn on over its clothes)
            if q.get("around") and q.get("on") == body:
                q["under"] = [*(q.get("under") or ()), "shell"]
    rounds = ["mr 6", *dome, f"blo {W}", str(W), *foot]
    # the plates, in `scute`: one in the middle and a ring of six, clear of the edge
    n = len(_counts({"rounds": ["mr 6", *dome]}))
    c0 = max(2, int(round(W / 6.0 * 0.3)))
    zones = [{"rounds": [1, c0], "colour": scute}]
    zones += [{"rounds": [c0 + 2, max(c0 + 3, n - 1)], "az": [a - 20 - 180, a + 20 - 180], "colour": scute} for a in range(0, 360, 60)]
    zones.append({"rounds": [n + 1, len(_counts({"rounds": rounds}))], "colour": rim})
    p = {"id": "shell", "rounds": rounds, "colour": col, "end": "open", "stuff": "light", "colours": zones}
    spec["parts"].append(_ru(p, "панцирь", "shell"))
    spec["assembly"].append(e)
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


def _over_the_top(spec, pid, first, last):
    """The middle line of a piece over its top, from the front to the back: (place, point) every 2 degrees from `first` to
    `last`, seen from the toy's side (0 = the front, 90 = the top, 180 = the back). It is the line of the back of a body that
    lies on the table as well as of one that sits."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    way = (P - 0.5 * (lo + hi)) / np.maximum(0.5 * (hi - lo), 1e-6)
    turn = np.degrees(np.arctan2(way[..., 1], way[..., 2])) % 360.0
    line = []
    for a in np.arange(first, last + 1.0, 2.0):
        off = np.abs(way[..., 0]) + np.abs(turn - a) / 40.0
        k = np.unravel_index(int(np.argmin(off)), off.shape)
        at = _at_of(inst, T, TH, k)
        straight = 90.0 * round(at["az"] / 90.0)
        line.append(({"round": at["round"], "az": straight if abs(at["az"] - straight) < 5.0 else at["az"]}, P[k]))
    return line


def _spread(line, n, wide):
    """Up to n places of a line, evenly apart: each `wide` (mm) and a third of that clear of the next (at least two of them,
    if both have room on it)."""
    P = np.array([p for _, p in line])
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = min(n, max(int(way[-1] / (1.33 * wide)), 1 if way[-1] > wide else 0) + 1)
    return [dict(line[int(np.argmin(np.abs(way - w)))][0]) for w in np.linspace(0.0, way[-1], n)]


def _aside(inst, at, mm):
    """The place on a piece that many mm to the toy's left of a place of its middle line."""
    T, TH, P = _grid(inst)
    p = np.asarray(inst.point(at["round"], at["az"])[0], float) + [mm, 0.0, 0.0]
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmin(((P - p) ** 2).sum(-1))), P.shape[:2]))


def _down_the_back(spec, on_head, on_body, wide):
    """Places for a row from the crown down the back: `on_head` on the head, the first of them a little in front of the very
    top where it is seen, and `on_body` on the body, clear of the head by half of `wide` (mm); on a toy of one piece all of
    them are on it."""
    from .custom import lying
    host, body = face_host(spec), body_id(spec)
    taken = any(_part(spec, pid) for pid in ("loop", "key_ring", "horn"))              # (what stands on the crown already)
    first = 104.0 if taken else 66.0 if lying(spec) and body == host else 80.0
    if body == host:
        return [dict(at, on=host) for at in _spread(_over_the_top(spec, host, first, 164.0 if lying(spec) else 192.0),
                                                    on_head + on_body - 2, wide)]
    head = _inst(spec, host)
    line = _over_the_top(spec, body, 40.0 if lying(spec) else 90.0, 160.0 if lying(spec) else 196.0)
    bare = [(at, p) for at, p in line if head.signed_distance(np.atleast_2d(p))[0][0] > 0.6 * wide]
    row = [dict(at, on=host) for at in _spread(_over_the_top(spec, host, first, 150.0), on_head, wide)]
    return row + [dict(at, on=body) for at in (_spread(bare, on_body, wide) if bare else [])]


def op_spines(spec, op):
    from .custom import lying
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
        if lying(spec):
            at, d = _over_the_top(spec, body, 100.0, 100.0)[0][0], [0, 1, -0.1]
        else:
            at, d = side_point(spec, body, 0.72 if one_piece else 0.55, out=(0, 0.6, -1)), [0, 1, -0.45]
            at["az"] = 180
        spec["assembly"].append({"part": "sail", "on": body, "at": at, "attach": "edge", "dir": d,
                                 "face": _perp([1, 0, 0], d)})
        return spec
    if kind == "plates":
        # plump kites: worked from the point, widest at two thirds, closed to the seam; two rows, alternating
        B = _even(max(8, 0.25 * max(M, Mb) * k), 4)
        big = {"id": "plate", "rounds": _cone(4, B) + ["even 1", str(B - 2), str(max(4, B - 4))], "colour": col,
               "end": "open", "stuff": "light", "flatten": 0.45}
        Bs = _even(B * 0.72, 4)
        small = dict(big, id="plate_s", rounds=_cone(4, Bs) + [str(max(4, Bs - 2))])
        spec["parts"].append(_ru(big, "пластина", "back plate"))
        spec["parts"].append(_ru(small, "малая пластина", "small back plate"))
        wide = B * s_mm / np.pi
        line = _down_the_back(spec, 4, int(op.get("count") or 4), 0.8 * wide)
        insts = {pid: _inst(spec, pid) for pid in {at["on"] for at in line}}
        for i, at in enumerate(line):
            on = at.pop("on")
            left = 1 if i % 2 else -1
            at = _aside(insts[on], at, 0.25 * wide * left)
            up = np.asarray(insts[on].point(at["round"], at["az"])[1], float) + [0.0, 0.5, 0.0]
            up /= np.linalg.norm(up)
            # each is turned between the side and the front, to the left and to the right by turns: edge on it is a thin horn
            front = [left, 0.0, 0.0] + np.cross([1.0, 0.0, 0.0], up)
            spec["assembly"].append({"part": "plate" if 0 < i < len(line) - 1 else "plate_s", "on": on, "name": f"plate{i}",
                                     "at": at, "dir": [round(float(x), 3) for x in up],
                                     "front": [round(float(x), 3) for x in front]})
        for t in tails:
            _tail_plates(spec, t, small, s_mm)
        return spec
    # spikes / ridge: small cones in one row (spikes) or low bumps in two (ridge)
    if kind == "spikes":
        B = _even(max(6, 0.17 * max(M, Mb) * k), 2)
        steps = _cone(4, B, 2) + (["even 1"] if B < 8 else [])                     # (two rounds of thick yarn are a button)
        p = {"id": "spike", "rounds": steps, "colour": col, "end": "open", "stuff": "firm", "squash": 0.6}
        rows = (0,)
    else:
        B = _even(max(6, 0.09 * Mb * k), 2)
        p = {"id": "ridge", "rounds": ["mr 6", str(B), "even 1"], "colour": col, "end": "open", "stuff": "light",
             "squash": 0.5}
        rows = (-12, 12)
    spec["parts"].append(_ru(p, "шип" if kind == "spikes" else "бугорок", "spike" if kind == "spikes" else "ridge"))
    i = 0
    for at in _down_the_back(spec, 3, int(op.get("count") or 4), B * s_mm / np.pi):
        on = at.pop("on")
        for aside in rows:
            spec["assembly"].append({"part": p["id"], "on": on, "name": f"{p['id']}{i}", "at": dict(at, az=at["az"] + aside),
                                     "sink": 1.0})
            i += 1
    _tail_run(spec, tails, p["id"], 3, B * s_mm / np.pi)
    return spec


def _tail_run(spec, tails, pid, count, wide):
    """Up to `count` more along the top of the tail, each `wide` mm, if it is long enough to have a top: a pompom has none."""
    for t in tails:
        n = len(_counts(_part(spec, t)))
        if n < 7:
            continue
        inst, ring, line = _inst(spec, t), np.arange(-180.0, 180.0, 10.0), []
        for u in np.linspace(0.8, 0.35, 16):
            r = round(float(1.0 + u * (n - 1.0)), 1)
            top = [inst.point(r, a)[0] for a in ring]
            k = int(np.argmax([p[1] for p in top]))
            line.append(({"round": r, "az": float(ring[k])}, top[k]))
        for i, at in enumerate(_spread(line, count, wide)):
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
    """A fan sewn over the back of the crown from side to side: from the front its scalloped edge stands round the head."""
    from .custom import _toy
    known = {"colour", "size", "edge"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"frill takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump", "frill"))
    host, hp, M, _, _, _ = _host_info(spec)
    s_mm, r_mm = _mm(spec)
    k = _num(op.get("size"))
    cols = spec.get("colours", {})
    col = _colour(spec, op.get("colour"), "light" if "light" in cols else hp.get("colour", "main"))
    at, D = _back_of_the_crown(spec, host), M * s_mm / np.pi
    inst = _toy(spec).inst[host]
    rows = max(3, int(round(0.26 * D * k / r_mm)))
    grow = 2
    reach = 0.42 * np.pi * D
    bend, down = _way_over(inst, at, (15.0, 75.0))
    if down < 2.5 * bend:                                             # (a slice of toast: along its top, not round the corners)
        at, reach = _over_the_top(spec, host, 90.0, 90.0)[0][0], min(reach, 2 * bend)
    N = np.asarray(inst.point(at["round"], at["az"])[1], float)
    width = max(8, int(round(reach / s_mm)))
    width += -(width + grow * (rows - 1)) % 4                         # (whole scallops)
    p = {"id": "frill", "colour": col, "motif": {"kind": "fan", "width": width, "rows": rows, "grow": grow,
                                                 "edging": {"kind": "shell", "k": 5, "every": 4}}}
    if op.get("edge"):
        p["motif"]["edging"]["colour"] = _colour(spec, op["edge"], "white")
    spec["parts"].append(_ru(p, "воротник", "neck frill"))
    d = N / np.linalg.norm(N)
    spec["assembly"].append({"part": "frill", "on": host, "at": at, "attach": "edge", "along": "over",
                             "dir": [round(float(v), 3) for v in d], "face": _perp([0, 0.3, 1], d)})
    return spec


def _way_over(inst, at, turns):
    """How far (mm) the line over a piece from side to side goes from a place on it, the shorter way of the two, before it has
    turned by each of these angles (degrees). Of a ball it is as many times further as the angle is larger."""
    from .toy import _over_line
    P, n = (np.asarray(v, float) for v in inst.point(at["round"], at["az"])[:2])
    B, N = _over_line(inst, P, n / np.linalg.norm(n), np.array([1.0, 0.0, 0.0]))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
    ker = np.ones(9) / 9.0                                            # (the stitches turn it too)
    N = np.stack([np.convolve(np.pad(N[:, c], 4, mode="edge"), ker, mode="valid") for c in range(3)], 1)
    turned = np.degrees(np.arccos(np.clip(N @ N[180] / (np.linalg.norm(N, axis=1) * np.linalg.norm(N[180])), -1.0, 1.0)))
    ways = [(s[180:] - s[180], turned[180:]), (s[180] - s[180::-1], turned[180::-1])]
    return [min(float(way[np.argmax(t >= a)]) if (t >= a).any() else float(way[-1]) for way, t in ways) for a in turns]


def _back_of_the_crown(spec, host):
    """The place in the middle just behind the top of the head; on a body that lies or a flat face, just behind the face."""
    from .custom import flat_face, lying
    if lying(spec) or flat_face(spec):
        from .creatures import _on_top
        from .facemap import Face
        face = Face(spec)
        r, az = face.places([(0.0, _on_top(face, 0.0, 0.97))])[0]
        return {"round": r, "az": az}
    return dict(side_point(spec, host, 0.9, out=(0, 0.3, -1)), az=180)


HORN_KINDS = ("three", "brow", "nose", "dragon")


def _dragon_horns(spec, colour, k):
    """Two short plump horns, wide apart on the crown. On a toy that lies or is all face the crown is over its eyes, not where the
    head of a sitting one has it: there they stood at its sides, in front of the wings."""
    from .anatomy import _horns_mammal
    from .creatures import _on_top
    from .custom import flat_face, lying
    from .facemap import Face
    _horns_mammal(spec, {"kind": "cow", "colour": colour, "size": 0.85 * k})
    if lying(spec) or flat_face(spec):
        face = Face(spec)
        x = 0.85 * face.u
        r, az = face.places([(x, _on_top(face, x, 0.8))])[0]
        _entries(spec, "horn")[0].update(at={"round": r, "az": az}, dir=[0.6, 1, 0.1])
    return spec


def op_horns(spec, op):
    known = {"kind", "colour", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"horns takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    kind = op.get("kind", "three")
    if kind not in HORN_KINDS:
        raise ValueError(f"horns kind: {', '.join(HORN_KINDS)} (got {kind!r})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), "#f3c65a" if kind == "dragon" else "#f2e2b8")
    if kind == "dragon":
        return _dragon_horns(spec, col, k)
    host, hp, M, _, _, _ = _host_info(spec)
    for pid in ("horn", "horn_nose"):
        if _part(spec, pid):
            _drop(spec, pid)
    from .custom import BROW_DOT
    from .facemap import Face
    s_mm, _ = _mm(spec)
    if kind in ("three", "brow"):
        # over the eyes, in the place of the brows
        spec["face"] = [f for f in spec.get("face", []) if not (
            f.get("on") == host and "brow" in str(f.get("id", "")) and not str(f["id"]).startswith(BROW_DOT))]
        B = _even(max(6, 0.12 * M * k), 2)
        L = max(1, int(round(0.05 * M * k)))
        p = {"id": "horn", "rounds": _cone(4, B, 2) + [f"even {L}"] if M >= 36 else ["mr 5", f"even {L + 1}"], "colour": col,
             "end": "open", "stuff": "firm", "bend": {"deg": 25, "at": 2, "over": 3, "toward": [0, 0, 1]}}
        spec["parts"].append(_ru(p, "рог", "horn"))
        face = Face(spec)
        r, az = face.places([(0.95 * face.u, -(0.55 * face.d + 0.5 * B * s_mm / np.pi + 1.0))])[0]
        spec["assembly"].append({"part": "horn", "on": host, "at": {"round": r, "az": az}, "dir": [0.2, 1, 0.65], "mirror": True})
    if kind in ("three", "nose"):
        B = _even(max(6, (0.1 if kind == "three" else 0.15) * M * k), 2)
        p = {"id": "horn_nose", "rounds": _cone(4, B, 2) + ([] if kind == "three" else ["even 1"]), "colour": col, "end": "open",
             "stuff": "firm"}
        spec["parts"].append(_ru(p, "рог на носу", "nose horn"))
        snout = _part(spec, "snout") or _part(spec, "muzzle")
        if snout and _entries(spec, snout["id"]):
            c = _counts(snout)
            entry = {"on": snout["id"], "at": {"round": float(c.index(max(c)) + 1), "az": 0}, "dir": [0, 1, 0.35]}
        else:
            face = Face(spec)
            r, az = face.places([(0.0, min(0.35 * face.u, 0.5 * face.mouth))])[0]
            entry = {"on": host, "at": {"round": r, "az": az}, "dir": [0, 0.7, 1]}
        spec["assembly"].append({"part": "horn_nose", **entry})
    return spec


# ------------------------------------------------------------------------------------------------- snout
SNOUT_KINDS = ("croc", "lizard", "dragon", "hippo", "rhino")


def op_snout(spec, op):
    from .coats import _blend
    from .farm import _long_snout
    known = {"kind", "colour", "teeth", "size"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"snout takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    kind = op.get("kind", "croc")
    if kind not in SNOUT_KINDS:
        raise ValueError(f"snout kind: {', '.join(SNOUT_KINDS)} (got {kind!r})")
    _strip(spec, face_host(spec), roles_=(), ids=("bump",))
    if _part(spec, "beak"):
        _drop(spec, "beak")
    # (the buck tooth of an ugly-cute face goes with the mouth it stuck out of)
    spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith("tooth")]
    coat = _part(spec, face_host(spec)).get("colour", "main")
    colour = _colour(spec, op["colour"], coat) if op.get("colour") else _blend(spec, coat, "white", 0.22) if kind == "dragon" else coat
    muz = _long_snout(spec, kind, _num(op.get("size")))[0]
    for pid in (muz, "nostril"):
        if _part(spec, pid):
            _part(spec, pid)["colour"] = colour
    if op.get("teeth"):
        _teeth(spec, muz)
    return spec


def _teeth(spec, muz):
    """White teeth that hang from the mouth line of a snout, embroidered."""
    line = next((f for f in spec["face"] if f.get("on") == muz and f.get("id") == "smile"), None)
    if line is None:
        return
    s_mm, r_mm = _mm(spec)
    wide = max(2.0, 0.05 * max(_counts(_part(spec, muz))) * s_mm / 2)
    rows, turns = zip(*sorted(line["points"], key=lambda q: q[1]))
    for az in (166, 140):
        r = float(np.interp(az, turns, rows)) + 0.55 * 1.2 * wide / r_mm
        spec["face"].append({"type": "satin", "on": muz, "at": {"round": round(r, 2), "az": az}, "mirror": True,
                             "width_mm": round(wide, 1), "height_mm": round(1.2 * wide, 1), "shape": "triangle",
                             "colour": "white", "thickness_mm": 1.1, "id": "tooth"})


OPS = {"shell": op_shell, "spines": op_spines, "frill": op_frill, "horns": op_horns, "snout": op_snout}
