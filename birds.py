"""Birds: the pieces that make a toy a bird instead of a furry animal with a duck bill.

Every op writes ordinary pieces in the engine's own terms (rounds, flatten, bend, motifs, felt, colour zones), so
the written pattern still makes exactly this model. Pieces are sized from the toy they go on (the face piece's and
the body's widest rounds), so one op works on a 5 cm keychain, a chibi and a mochi ball.

Ops (custom.OPS; they go through edit.apply like the other customisation ops):

  {"op": "beak", "kind": K, "colour": C, "size": f, "tip": C2, "lower": C3}
        K = small (songbird: robin, wren, chickadee) | cone (stubby: sparrow, finch, bullfinch, hen) |
            pointed (penguin, crow, pigeon) | hooked (parrot, macaw, cockatoo, budgie, eagle) | owl (a small
            hook pointing down between the eyes) | duck (a flat bill: duck, goose, swan) | long (straight: kiwi,
            heron, stork) | toucan (a big curved bill) | puffin (short and tall, its outer half in the `tip` colour) |
            flamingo (bent down in the middle).
        Replaces the toy's muzzle / bill (or the embroidered nose and mouth of a flat face). `tip`: the tip's
        colour (toucan, puffin, flamingo), `lower`: the lower half's colour (macaw: a pale upper, dark lower beak).
  {"op": "bird", "wings": W, "tail": T, "feet": F, "colour": C, "tip": C2, "bar": C3, "size": f}
        A bird's body plan: the paw arms become wings, the ball tail becomes feathers, the paws become a bird's
        feet. Every key is optional; a key left out keeps what the toy has.
        W = folded (a teardrop wing along the side, its tip down and back: most birds) | long (a longer folded
            wing: swallow, macaw, gull) | flipper (penguin, puffin) | stub (chick, duckling) | spread (a fan
            with feather points held out) | none.
            `colour`: the wings' colour, `tip`: their lower part (flight feathers, a zigzag edge), `bar`: one
            band across (a mallard's speculum, a bullfinch's white bar), `size`: wing size factor.
        T = fan (an upright half circle: hen, pigeon) | feathers (a flat spatula pointing back: songbirds, owls)
            | long (a long narrow tail: parrot, macaw, magpie) | duck (a short upturned point) | penguin (a small
            flat point down at the back) | none (no tail). `tail_colour`, `tail_tip`.
        F = webbed (duck, goose, penguin, puffin: flat paddle feet) | toes (three toes forward: songbirds,
            chickens, parrots, owls). `feet_colour`.
  {"op": "crest", "kind": K, "colour": C, "size": f}
        K = cockatiel (three long feathers rising and curling back) | cockatoo (a fan of feathers) | tuft (one
            curled plume: quail, duckling) | punk (a pointed crest swept back: cardinal, blue jay) | none (a smooth crown:
            takes off a crest, a chick's tuft)
  {"op": "comb", "colour": C, "size": f, "lobes": 3..6}         a rooster's / hen's comb on the crown
  {"op": "wattle", "colour": C, "size": f}                      two red drops under the beak
  {"op": "tufts", "kind": K, "colour": C, "size": f, "tip": C2}
        K = ears (an owl's, on the crown; the default) | plumes (a crested penguin's golden brows, swept out to the sides)
  {"op": "eye_discs", "kind": K, "colour": C, "size": f}        felt under the eyes
        K = round (an owl's pale discs, a penguin's ring; the default) | cheeks (a macaw's or a puffin's bare white cheeks: larger,
            down towards the beak)
"""
from __future__ import annotations

import numpy as np

FUR_MARKS = ("whisker", "tabby_", "brow")       # drawn on the face of a cat or a bear


# ------------------------------------------------------------------------------------------------- helpers
def _counts(p):
    from .rounds import counts
    return counts(p["rounds"]) if p.get("rounds") else []


def _part(spec, pid):
    return next((p for p in spec["parts"] if p["id"] == pid), None)


def _entries(spec, pid):
    return [e for e in spec.get("assembly", []) if e["part"] == pid]


def _even(x, lo=4):
    return max(lo, int(round(x / 2.0)) * 2)


def _num(v, default=1.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def face_host(spec):
    """The piece that carries the eyes (the head, or the body of a one-piece toy); eyes on a frog's bump or an eye
    stalk count as on the piece the bump is sewn to."""
    from .custom import _eyes, role_of
    e = _eyes(spec)
    if e and e[0].get("on"):
        h = e[0]["on"]
        if role_of(h) not in ("head", "body") and h != spec["parts"][0]["id"]:
            seat = next((x for x in spec.get("assembly", []) if x["part"] == h and x.get("on")), None)
            if seat is not None and _part(spec, seat["on"]):
                return seat["on"]
        return h
    return "head" if _part(spec, "head") else "body"


def body_id(spec):
    return "body" if _part(spec, "body") else face_host(spec)


def _colour(spec, c, default):
    """The spec's colour name for C, else for DEFAULT (a spec colour name or "#hex": a raw hex is named too, so the
    written pattern and the reader agree on it)."""
    from .custom import colour_name
    c = c or default
    return colour_name(spec, c) if isinstance(c, str) and (c.startswith("#") or c not in spec.get("colours", {})) \
        else c


def _ru(p, ru, en):
    p["name_ru"], p["name_en"] = ru, en
    return p


def _inst(spec, pid):
    from .custom import _toy
    toy = _toy(spec)
    names = [n for n, i in toy.inst.items() if i.p.id == pid]
    if not names:
        raise ValueError(f"piece {pid!r} is not placed")
    return toy.inst[names[0]]


def _grid(inst, nt=48, nth=96):
    t = np.linspace(0.6, inst.p.M - 0.2, nt)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    T, TH = np.meshgrid(t, th, indexing="ij")
    return T, TH, inst.base(T, TH)


def _at_of(inst, T, TH, k):
    """The stitch at a place of the grid: no further along the piece than its last round (the end of a closed one is past it)."""
    az = float((inst.az_of_theta(TH[k]) + 180) % 360 - 180)
    if inst.mirror:
        az = -az
    return {"round": min(round(float(T[k]) + 0.5, 1), float(inst.p.N)), "az": round(az, 1)}


def side_point(spec, pid, up=0.6, out=(1.0, 0.0, 0.0)):
    """(round, az) on piece `pid` at `up` (0 = its lowest point, 1 = its highest) of its height: the stitch that
    looks most along `out` there (default: the toy's left side)."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    y = P[..., 1]
    lo, hi = float(y.min()), float(y.max())
    d = np.array(out, float)
    d /= np.linalg.norm(d)
    ctr = P.reshape(-1, 3).mean(0)
    s = (P - ctr) @ d - 3.0 * np.abs(y - (lo + up * (hi - lo)))
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmax(s)), s.shape))


def _flank_point(spec, pid, up=0.7, back=0.42):
    """(round, az) on the left side of a piece that lies on its belly: `up` of its height, `back` of its length from the
    front end."""
    inst = _inst(spec, pid)
    T, TH, P = _grid(inst)
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    off = np.hypot(P[..., 1] - (lo[1] + up * (hi[1] - lo[1])), P[..., 2] - (hi[2] - back * (hi[2] - lo[2])))
    off = np.where(P[..., 0] > 0.5 * (lo[0] + hi[0]), off, np.inf)
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmin(off)), off.shape))


def _meridian(spec, host):
    """The host's rounds along its face's centre line (az 0) and their world positions."""
    inst = _inst(spec, host)
    t = np.linspace(0.6, inst.p.M - 0.2, 160)
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    azs = np.array([(inst.az_of_theta(x) + 180) % 360 - 180 for x in th])
    th0 = float(th[int(np.argmin(np.abs(azs)))])
    return t + 0.5, inst.base(t, np.full_like(t, th0))


def _walk(spec, host, r, mm, down=True):
    """The round `mm` further down (or up) the host's centre line from round r, along the surface."""
    rr, P = _meridian(spec, host)
    i = int(np.argmin(np.abs(rr - r)))
    nxt = min(i + 1, len(rr) - 1)
    step = 1 if ((P[nxt, 1] < P[i, 1]) == down) else -1
    walked, j = 0.0, i
    while 0 <= j + step < len(rr) and walked < mm:
        walked += float(np.linalg.norm(P[j + step] - P[j]))
        j += step
    n = len(_counts(_part(spec, host)))
    return round(float(min(n - 0.5, max(1.0, rr[j]))), 2)


def _top_round(spec, host):
    """The host's round at the top of the head on the centre line (its crown)."""
    rr, P = _meridian(spec, host)
    n = len(_counts(_part(spec, host)))
    return float(min(n - 0.5, max(1.0, rr[int(np.argmax(P[:, 1]))])))


def _beside(spec, host, seat, mm):
    """The place `mm` to the toy's left of the `seat` (round, az) on top of the host."""
    inst = _inst(spec, host)
    T, TH, P = _grid(inst, 96, 192)
    x, y, z = inst.point(*seat)[0]
    off = np.hypot(P[..., 0] - x - mm, P[..., 2] - z) + np.where(P[..., 1] > y - 1.5 * mm, 0.0, np.inf)
    return _at_of(inst, T, TH, np.unravel_index(int(np.argmin(off)), off.shape))


def _drop(spec, pid):
    """Remove a piece, its entries, its face items and every piece sewn only to it."""
    names = {e.get("name", e["part"]) for e in _entries(spec, pid)} | {pid}
    kids = {e["part"] for e in spec.get("assembly", []) if e.get("on") in names and e["part"] != pid}
    spec["parts"] = [p for p in spec["parts"] if p["id"] != pid]
    spec["assembly"] = [e for e in spec.get("assembly", []) if e["part"] != pid]
    spec["face"] = [f for f in spec.get("face", []) if f.get("on") not in names]
    # colour zones anchored on the piece (a spot patch on the muzzle is copied onto every piece it may reach)
    for p in spec["parts"]:
        if p.get("colours"):
            keep = [z for z in p["colours"] if not (isinstance(z, dict) and (
                (isinstance(z.get("patch"), dict) and z["patch"].get("on") in names) or z.get("on") in names))]
            if len(keep) != len(p["colours"]):
                if keep:
                    p["colours"] = keep
                else:
                    p.pop("colours")
    for k in kids:
        if not any(e.get("on") not in names for e in _entries(spec, k)):
            _drop(spec, k)


def _no_fur_head(spec):
    """A bird has no ears, brows, whiskers or tabby stripes: what a style without birds, where a cat or a bear stands in, leaves
    on its head."""
    from .custom import roles
    rs = roles(spec)
    for pid in rs.get("inner_ear", []) + rs.get("ear", []):
        if _part(spec, pid):
            _drop(spec, pid)
    spec["face"] = [f for f in spec.get("face", []) if not str(f.get("id", "")).startswith(FUR_MARKS)]


def _host_info(spec):
    from .coats import _at, eye_items
    from .custom import _eyes, _eye_d
    host = face_host(spec)
    hp = _part(spec, host)
    if not hp or not hp.get("rounds"):
        raise ValueError(f"the face piece {host!r} is not worked in rounds")
    eyes = ([f for f in _eyes(spec) if "at" in f and f.get("on") == host]
            or [f for f in eye_items(spec) if f.get("on") == host])                  # (closed ones: a sleeper's)
    eye_r = float(np.mean([_at(f)[0] for f in eyes])) if eyes else None
    eye_az = float(np.mean([_at(f)[1] for f in eyes])) if eyes else 25.0
    return host, hp, max(_counts(hp)), eye_r, eye_az, _eye_d(spec)


# ------------------------------------------------------------------------------------------------- beak
BEAK_KINDS = ("small", "cone", "pointed", "hooked", "owl", "duck", "long", "toucan", "puffin", "flamingo")
BEAK_TIPS = {"toucan": 0.28, "flamingo": 0.4, "puffin": 0.5}           # the share of the beak's rounds in the `tip` colour, else 0.3
BEAK_ALIASES = {"songbird": "small", "tiny": "small", "finch": "cone", "sparrow": "cone", "stubby": "cone",
                "chicken": "cone", "hen": "cone", "crow": "pointed", "penguin": "pointed", "pigeon": "pointed",
                "parrot": "hooked", "hook": "hooked", "eagle": "hooked", "raptor": "hooked", "flat": "duck",
                "bill": "duck", "goose": "duck", "swan": "duck", "straight": "long", "heron": "long",
                "stork": "long", "kiwi": "long", "banana": "toucan", "bent": "flamingo"}


def _cone(start, B, step=2):
    steps, n = [f"mr {start}"], start
    while n + step <= B:
        n += step
        steps.append(str(n))
    if n < B:
        steps.append(str(B))
    return steps


def _beak_place(spec, host, eye_r, eye_d):
    """The round and az of the middle of a beak: the old muzzle's, the embroidered nose's, or below the eyes. Down the front of
    a head az is 0. On a lying body and on a flat face the rounds are rings about the middle of the face: 180 is under it."""
    seats = [e.get("at", {}) for e in spec.get("assembly", []) if e["part"] in ("beak", "muzzle") and e.get("on") == host]
    seats += [f["at"] for f in spec.get("face", []) if f.get("on") == host and "at" in f and (
        f.get("id") == "nose" or f.get("role") == "nose" or f.get("type") == "safety_nose")]
    for at in seats:
        if isinstance(at.get("round"), (int, float)):
            return float(at["round"]), 180 if abs(at.get("az", 0)) > 90 else 0
    if eye_r is None:
        raise ValueError("this toy has no eyes to place the beak by")
    from .custom import flat_face, lying
    if lying(spec) or flat_face(spec):
        from .facemap import Face
        return tuple(Face(spec).places([(0.0, 0.9 * eye_d)])[0])
    return _walk(spec, host, eye_r, 0.9 * eye_d), 0


def _in_rings(eye_az):
    """Is the face a lying body's end or a flat face? Its rounds are rings about its middle, an eye on either side of it."""
    return eye_az > 60


def _under_the_eyes(spec, host, seat, B, eyes):
    """Where a flat bill of B stitches around goes on whose own `seat` (round, az) that would be. On a toy of few big stitches it
    is wider than the room between the eyes (`eyes`: their round and az, their width in mm) and lay over them: there it goes on
    just below them."""
    eye_r, eye_az, eye_d = eyes
    mm = float(spec.get("yarn", {}).get("stitch_mm", 4.0))
    wide, high = 0.56 * B * mm, 0.174 * B * mm
    inst = _inst(spec, host)
    (x, y, _), own = inst.point(eye_r, eye_az)[0], inst.point(*seat)[0]
    below = y - 0.5 * (eye_d + high)
    if 0.5 * wide <= abs(x) - 0.5 * eye_d or own[1] <= below:
        return {"round": seat[0], "az": seat[1]}
    places = [(r, az, *inst.point(r, az)[:2]) for az in (0, 180) for r in np.linspace(1, inst.p.M, 80)]
    r, az, _, _ = min((q for q in places if q[3][2] > 0.3), key=lambda q: abs(q[2][1] - below))
    return {"round": round(float(r), 2), "az": az}


def _towards_the_eyes(spec, host, seat, share, eyes):
    """The place `share` of the way from the `seat` of a beak up to the line between the eyes."""
    eye_r, eye_az, _ = eyes
    if eye_r is None:
        return {"round": seat[0], "az": seat[1]}
    if not _in_rings(eye_az):
        return {"round": round(seat[0] + share * (eye_r - seat[0]), 2), "az": seat[1]}
    from .facemap import Face
    face, inst = Face(spec), _inst(spec, host)
    under = inst.point(*face.places([(0.0, 0.0)])[0])[0][1] - inst.point(*seat)[0][1]
    r, az = face.places([(0.0, (1.0 - share) * under)])[0]
    return {"round": r, "az": az}


def beak(spec, kind="small", colour=None, size=1.0, tip=None, lower=None):
    kind = BEAK_ALIASES.get(kind, kind)
    if kind not in BEAK_KINDS:
        raise ValueError(f"beak kind: {', '.join(BEAK_KINDS)} (got {kind!r})")
    host, hp, M, eye_r, eye_az, eye_d = _host_info(spec)
    k = _num(size)
    old = _part(spec, "beak") or _part(spec, "muzzle")
    if colour is None and old is not None and old.get("colour") != hp.get("colour"):
        colour = old.get("colour")       # (a bill recoloured with the coat by `colour all` is not a beak colour)
    if colour is None:
        colour = "nose" if "nose" in spec.get("colours", {}) else "#e9a23b"
    col = _colour(spec, colour, "nose")
    seat, eyes = _beak_place(spec, host, eye_r, eye_d), (eye_r, eye_az, eye_d)
    for pid in ("beak", "muzzle"):
        if _part(spec, pid):
            _drop(spec, pid)
    # an embroidered nose and mouth (a flat face: food, mochi) give way to the beak
    spec["face"] = [f for f in spec.get("face", []) if not (
        f.get("on") == host and str(f.get("id", "")).rstrip("0123456789").split("_")[0]
        in ("nose", "mouth", "line", "smile", "nostril", "lip"))]
    p = {"id": "beak", "colour": col, "end": "open", "stuff": "light"}
    e = {"part": "beak", "on": host, "at": {"round": seat[0], "az": seat[1]}, "dir": [0, -0.2, 1], "sink": 1}
    if kind == "small":
        p["rounds"] = _cone(4, _even(0.13 * M * k, 6))
    elif kind == "cone":
        B = max(8, int(round(0.18 * M * k / 4.0)) * 4)
        p["rounds"] = ["mr 4", "8", *([str(B)] if B > 8 else []), "even 1"]
        e["dir"] = [0, -0.25, 1]
    elif kind == "pointed":
        p["rounds"] = _cone(4, _even(0.17 * M * k, 8)) + ["even 1"]
        p["squash"] = 0.35
        e["dir"] = [0, -0.25, 1]
    elif kind == "hooked":
        # a thick upper mandible arching forward and down: a slow cone bent over its outer rounds
        B = _even(0.22 * M * k, 8)
        p["rounds"] = _cone(4, B) + [f"even {1 if B < 10 else 2}"]
        p["stuff"] = "firm"
        n = len(_counts(p))
        p["bend"] = {"deg": 120, "at": round(n * 0.62, 1), "over": min(4, n - 1), "toward": [0, -1, 0]}
        e["dir"] = [0, 0.35, 1]
        e["at"] = _towards_the_eyes(spec, host, seat, 0.3, eyes)
    elif kind == "owl":
        p["rounds"] = _cone(4, _even(0.12 * M * k, 6))
        n = len(_counts(p))
        p["bend"] = {"deg": 55, "at": max(1.5, round(n * 0.5, 1)), "over": 1, "toward": [0, -1, 0]}
        e["dir"] = [0, -0.3, 1]
        e["at"] = _towards_the_eyes(spec, host, seat, 0.45, eyes)
    elif kind == "duck":
        B = _even(0.27 * M * k, 12)
        ch = max(3, int(round(B / 4.0)))
        p["rounds"] = [f"ch {ch}", str(max(2 * ch + 2, B - 4)), str(B), "even 2"]
        p["flatten"] = 0.4
        p["squash"] = 0.5
        e["dir"] = [0, -0.12, 1]
        if eye_r is not None:
            e["at"] = _under_the_eyes(spec, host, seat, B, eyes)
    elif kind == "long":
        B = _even(0.12 * M * k, 6)
        p["rounds"] = ["mr 4", "5", str(B), f"even {max(3, int(round(0.08 * M * k)))}", str(B + 2)]
        p["bend"] = {"deg": 12, "at": 2, "over": 2, "toward": [0, -1, 0]}
        e["dir"] = [0, -0.15, 1]
    elif kind in ("toucan", "puffin"):
        p["rounds"] = _cone(4, _even(0.27 * M * k, 12)) + [f"even {3 if kind == 'toucan' else 2}"]
        p["stuff"] = "firm"
        p["flatten"] = 0.35
        n = len(_counts(p))
        # (it droops: pointing straight at you its black tip was a hole in an orange ring, an open mouth)
        p["bend"] = {"deg": 72, "at": round(n * 0.5, 1), "over": min(5, n - 1), "toward": [0, -1, 0]}
        e.update(dir=[0, 0.3, 1], front=[1, 0, 0])
    elif kind == "flamingo":
        p["rounds"] = _cone(4, _even(0.2 * M * k, 10)) + ["even 3"]
        n = len(_counts(p))
        p["bend"] = {"deg": 95, "at": round(n * 0.55, 1), "over": 2, "toward": [0, -1, 0]}
        e["dir"] = [0, 0.15, 1]
    n = len(_counts(p))
    zones = []
    if lower:
        # az 0 is the beak's top (a piece pointing forward); a sideways-pressed beak (front = side) turns it
        if e.get("front") == [1, 0, 0]:
            zones += [{"rounds": [1, n], "az": a, "colour": _colour(spec, lower, col)} for a in ([20, 160],
                                                                                                [-160, -20])]
        else:
            zones.append({"rounds": [1, n], "az": [110, 250], "colour": _colour(spec, lower, col)})
    if tip:
        zones.append({"rounds": [1, max(1, int(round(n * BEAK_TIPS.get(kind, 0.3))))], "colour": _colour(spec, tip, col)})
    if zones:
        p["colours"] = zones
    spec["parts"].append(_ru(p, "клюв", "beak"))
    spec["assembly"].append(e)
    return spec


# ------------------------------------------------------------------------------------------------- wings
WING_KINDS = ("folded", "long", "flipper", "stub", "spread", "none")
WING_ALIASES = {"paddle": "flipper", "flippers": "flipper", "small": "stub", "open": "spread",
                "flying": "spread", "short": "folded"}


def _wing_rounds(kind, W):
    """A wing worked from its tip (magic ring) to the shoulder (the opening, sewn on)."""
    if kind == "stub":
        w = _even(W * 0.7, 8)
        return ["mr 6", str(min(w, 10)), *([str(w)] if w > 10 else []), "even 2", str(w - 2)]
    if kind == "flipper":
        w = _even(W * 0.65, 8)
        return ["mr 5", "8", *([str(w)] if w > 8 else []), f"even {max(2, w // 3)}", str(w - 1), str(w - 2)]
    # folded: a round tip widening fast, then +2 to the widest; a short band; one decrease at the shoulder
    steps, n = ["mr 5", "10"], 10
    while n + 3 <= W - 2:
        n += 3
        steps.append(str(n))
    while n + 2 <= W:
        n += 2
        steps.append(str(n))
    even = max(1, W // 8) + (3 if kind == "long" else 0)
    return steps + [f"even {even}", str(W - 2)]


def _remove_arms(spec):
    """Drop the paw arms (and an older wing). Returns (their first entry or None, their colour)."""
    from .custom import roles
    seat, colour = None, None
    for a in list(roles(spec).get("front_leg", [])) + (["wing"] if _part(spec, "wing") else []):
        es = _entries(spec, a)
        if es and seat is None and isinstance(es[0].get("at", {}).get("round"), (int, float)):
            seat = dict(es[0])
        if colour is None:
            colour = _part(spec, a).get("colour")
        _drop(spec, a)
    return seat, colour


TUB_WING_AZ = 48               # how far round a cup from its front the wings of a bird in it hang over the rim


def _sits_in(spec):
    from .anatomy import _sits_in as tub
    return tub(spec)


def wings(spec, kind="folded", colour=None, tip=None, bar=None, size=1.0):
    from . import custom
    kind = WING_ALIASES.get(kind, kind)
    if kind not in WING_KINDS:
        raise ValueError(f"bird wings: {', '.join(WING_KINDS)} (got {kind!r})")
    _, old_col = _remove_arms(spec)
    if kind == "none":
        return spec
    body = body_id(spec)
    bp = _part(spec, body)
    one_piece = body == face_host(spec)
    belly = custom.lying(spec) and not custom.flat_face(spec)       # it lies on its belly
    Mb = max(_counts(bp)) if bp.get("rounds") else 36
    # the arms' colour when a preset gave them their own (a macaw's blue wings), else the body's
    own = old_col if old_col and old_col != bp.get("colour") else None
    col = _colour(spec, colour, own or bp.get("colour", "main"))
    if _sits_in(spec):
        Mb = 0.8 * max(_counts(_part(spec, face_host(spec))))
    W = _even(Mb * (0.32 if one_piece or belly else 0.48) * _num(size), 8)
    if kind == "spread":
        rows = max(3, int(round(W / 3.4)))
        p = {"id": "wing", "colour": col,
             "motif": {"kind": "half_circle", "rows": rows, "edging": {"kind": "feather", "every": 4, "st": "tr"}}}
        if tip:
            p["colours"] = [{"rounds": [rows, rows + 1], "colour": _colour(spec, tip, col)}]
        spec["parts"].append(_ru(p, "крылышко", "wing"))
        at = side_point(spec, body, 0.55 if one_piece else 0.72)
        at["az"] = 92.0
        spec["assembly"].append({"part": "wing", "on": body, "at": at, "attach": "edge",
                                 "dir": [1, 0.45, -0.5], "face": [0.3, 0.15, 0.735], "mirror": True})
        return spec
    p = {"id": "wing", "rounds": _wing_rounds(kind, W), "colour": col, "end": "open", "stuff": "none",
         "flatten": 0.9 if kind in ("folded", "long") else 0.75 if kind == "flipper" else 0.6}
    n = len(_counts(p))
    zones = []
    if tip:
        zones.append({"rounds": [1, max(2, int(round(n * 0.4)))], "colour": _colour(spec, tip, col),
                      "zigzag": {"teeth": max(3, W // 4), "amp": 0.8, "edge": "end"}})
    if bar:
        b = max(2, int(round(n * 0.62)))
        zones.append({"rounds": [b, b], "colour": _colour(spec, bar, col)})
    if zones:
        p["colours"] = zones
    spec["parts"].append(_ru(p, "крылышко", "wing"))
    tub = _sits_in(spec)
    if tub:                                        # (the body is inside a cup: they lean out over its rim, where paws would lie)
        n = [round(float(f(np.radians(TUB_WING_AZ))), 2) for f in (np.sin, np.cos)]
        spec["assembly"].append({"part": "wing", "on": tub, "at": {"round": len(_counts(_part(spec, tub))), "az": TUB_WING_AZ},
                                 "dir": [n[0], -0.9, n[1]], "front": [n[0], 0, n[1]], "mirror": True, "seam": "flat"})
        return spec
    # the shoulder: just under the head of a toy with a neck (where the paw arm sat lower, in front), half way up
    # a one-piece toy
    dirs = {"folded": [0.3, -1, -0.55], "long": [0.22, -0.8, -1], "flipper": [0.22, -1, 0.0],
            "stub": [0.9, -0.9, 0.15]}
    if belly:                                      # folded along the flank, toward the tail
        at = _flank_point(spec, body)
        dirs = {"folded": [0.5, -0.12, -1], "long": [0.5, -0.1, -1], "flipper": [0.5, -0.5, -1], "stub": [0.8, -0.3, -0.8]}
    else:
        at = side_point(spec, body, 0.56 if one_piece else 0.8)
        at["az"] = max(78.0, min(96.0, abs(float(at.get("az", 86)))))
        if custom.flat_face(spec):                 # (below the middle of the disc its rim turns away from them: they are held out)
            dirs["folded"] = dirs["long"] = [1, -0.3, -0.1]
    # (a chick's little wings are held out: their broad side looks forward, or they were two sticks from the front)
    e = {"part": "wing", "on": body, "at": at, "dir": dirs[kind], "front": [0.25, 0.2, 1] if kind == "stub" else [1, 0, 0],
         "mirror": True, "seam": "flat", "avoid": True, "contact": 0.55}
    if kind == "flipper" or (one_piece and kind in ("folded", "long")):
        # the free half curves in along the side of a round body (a penguin's flipper, a ball bird's wing)
        # instead of standing off it below the widest round
        p["bend"] = {"deg": 45 if kind == "flipper" else 25, "at": round(n * 0.55, 1), "over": 3,
                     "toward": [-1, -0.2, 0]}
    if kind == "flipper":
        e.pop("avoid"), e.pop("contact")
    spec["assembly"].append(e)
    return spec


# ------------------------------------------------------------------------------------------------- tail
TAIL_KINDS = ("fan", "feathers", "long", "duck", "penguin", "none")


def tail(spec, kind="feathers", colour=None, tip=None, size=1.0):
    if kind not in TAIL_KINDS:
        raise ValueError(f"bird tail: {', '.join(TAIL_KINDS)} (got {kind!r})")
    from .custom import roles
    old_col = None
    for t in roles(spec).get("tail", []):
        old_col = old_col or _part(spec, t).get("colour")
        _drop(spec, t)
    tub = _sits_in(spec)
    if kind == "none" or tub and kind != "fan":    # (in a cup only a tail that stands up is seen)
        return spec
    body = body_id(spec)
    bp = _part(spec, body)
    Mb = max(_counts(bp)) if bp.get("rounds") else 36
    k = _num(size) * (0.75 if body == face_host(spec) else 1.0)     # a one-piece toy (keychain, mochi): shorter
    col = _colour(spec, colour, old_col or bp.get("colour", "main"))
    back = side_point(spec, body, {"fan": 0.42, "long": 0.22, "duck": 0.45}.get(kind, 0.3), out=(0, 0, -1))
    back["az"] = 180
    e = {"part": "tail", "on": body, "at": back}
    if kind == "fan":
        rows = max(3, int(round(Mb * 0.12 * k)))
        p = {"id": "tail", "colour": col,
             "motif": {"kind": "half_circle", "rows": rows, "edging": {"kind": "feather", "every": 4, "st": "tr"}}}
        if tip:
            p["colours"] = [{"rounds": [rows, rows + 1], "colour": _colour(spec, tip, col)}]
        # stands up from the rump, its face to the side: the rooster's / hen's profile
        e.update(attach="edge", dir=[0, 1, -0.7], face=[1, 0, 0])
        if tub:
            e.update(on=tub, at={"round": len(_counts(_part(spec, tub))) - 1.0, "az": 180})
    else:
        if kind == "feathers":
            w = _even(Mb * 0.3 * k, 8)
            rounds = ["mr 6", "12", *([str(w)] if w > 12 else []), "even 2", str(w - 2), str(w - 4)]
            d, flat = [0, 0.05, -1], 0.9
        elif kind == "long":
            w = _even(Mb * 0.26 * k, 6)
            L = max(4, int(round(min(Mb * 0.2, len(_counts(bp)) * 0.4) * k)))      # a squat body: shorter
            rounds = ["mr 5", str(w), f"even {L}", str(w - 1), str(w - 2)]
            d, flat = [0, -0.35, -1], 0.85       # back and a little down: the tip just reaches the floor
        elif kind == "duck":
            rounds = _cone(4, _even(Mb * 0.26 * k, 8)) + ["even 1"]
            d, flat = [0, 0.9, -1], 0.45
        else:   # penguin
            rounds = _cone(4, _even(Mb * 0.24 * k, 8))
            d, flat = [0, -0.55, -1], 0.85
        p = {"id": "tail", "rounds": rounds, "colour": col, "end": "open",
             "stuff": "light" if kind == "duck" else "none", "flatten": flat}
        if tip:
            n = len(_counts(p))
            p["colours"] = [{"rounds": [1, max(1, int(round(n * 0.35)))], "colour": _colour(spec, tip, col),
                             "zigzag": {"teeth": 4, "amp": 0.7, "edge": "end"}}]
        e.update(dir=d, front=[0, 1, 0], seam="flat")
    spec["parts"].append(_ru(p, "хвостик", "tail"))
    spec["assembly"].append(e)
    return spec


# ------------------------------------------------------------------------------------------------- feet
FEET_KINDS = ("webbed", "toes")
FEET_APART, FEET_AZ = 0.015, 60        # half the gap between the two (a share of the body's girth); how far round it they go


def feet(spec, kind="toes", colour=None, size=1.0):
    if kind not in FEET_KINDS:
        raise ValueError(f"bird feet: {', '.join(FEET_KINDS)} (got {kind!r})")
    from .custom import flat_face, lying, roles
    if flat_face(spec):                            # (nothing but a face: it lies on its rim)
        return spec
    body = body_id(spec)
    bp = _part(spec, body)
    Mb = max(_counts(bp)) if bp.get("rounds") else 36
    k = _num(size)
    col = _colour(spec, colour, "nose" if "nose" in spec.get("colours", {}) else "#e9a23b")
    legs = [pid for pid in roles(spec).get("hind_leg", []) if _part(spec, pid).get("rounds")]
    long_legs = [pid for pid in legs if len(_counts(_part(spec, pid))) >= 12]
    if long_legs:
        # a long-legged doll keeps its legs: they become thin bird legs with toes at the end
        # (bare shins, the top third stays feathered in the body colour with a ragged edge)
        for pid in long_legs:
            lp = _part(spec, pid)
            n = len(_counts(lp))
            lp["colour"] = col
            lp["colours"] = [{"rounds": [int(n * 0.66), n], "colour": bp.get("colour", "main"),
                              "zigzag": {"teeth": 6, "amp": 1.2, "edge": "start"}}]
            lp["toes"] = {"count": 3, "colour": col, "kind": "bead"}
        return spec
    for pid in legs + (["foot"] if _part(spec, "foot") and "foot" not in legs else []):      # (or the feet it had)
        _drop(spec, pid)
    if body == face_host(spec):
        k *= 0.75                                  # a one-piece toy's feet peep out from under it
    # a flat three-toed foot (motif `lobed`: three tall-stitch toes from a ring; webbed: one sc round round them
    # fills the webs), sewn by its heel under the front of the body, toes forward
    big = Mb * float(spec["yarn"]["stitch_mm"]) * k >= 150
    motif = {"kind": "lobed", "lobes": 3, "tall": "tr" if big else "dc", "stitches": 3}
    if kind == "webbed":
        motif.update(stitches=4, rounds=1, tall="dc" if big else "hdc")
    p = {"id": "foot", "colour": col, "motif": motif}
    spec["parts"].append(_ru(p, "лапка", "foot"))
    at = side_point(spec, body, 0.06, out=(0.45, 0, 1))
    spec["assembly"].append({"part": "foot", "on": body, "at": at, "attach": "edge", "dir": [0.25, -0.25, 1],
                             "face": [0, 1, 0.25], "mirror": True})
    if not lying(spec):
        # (a step apart: sewn closer than they are wide the two were one foot in the middle)
        for az in range(int(max(20.0, min(36.0, abs(float(at["az"]))))), FEET_AZ + 1, 4):
            at["az"] = float(az)
            left = _inst(spec, "foot")
            if left.to_world(left.p.outline_local(mirror_y=left.mirror))[:, 0].min() > FEET_APART * Mb * float(spec["yarn"]["stitch_mm"]):
                break
    return spec


def op_bird(spec, op):
    """{"op": "bird", "wings": .., "tail": .., "feet": .., ...}: a bird's body plan (see the module doc)."""
    known = {"wings", "tail", "feet", "colour", "tip", "bar", "size", "tail_colour", "tail_tip", "feet_colour"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"bird takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    if not any(op.get(k) for k in ("wings", "tail", "feet")):
        raise ValueError("bird: say wings, tail or feet")
    _no_fur_head(spec)
    if op.get("wings"):
        wings(spec, op["wings"], op.get("colour"), op.get("tip"), op.get("bar"), op.get("size", 1.0))
    if op.get("tail"):
        tail(spec, op["tail"], op.get("tail_colour"), op.get("tail_tip"))
    if op.get("feet"):
        feet(spec, op["feet"], op.get("feet_colour"))
    return spec


# ------------------------------------------------------------------------------------------------- head
CREST_KINDS = ("cockatiel", "cockatoo", "tuft", "punk", "none")


def _bare_crown(spec):
    """Takes off the few threads of down on a chick's head: a comb or a crest stands there."""
    spec["face"] = [f for f in spec.get("face", []) if not (f.get("type") == "fringe" and f.get("id") == "tuft")]


def op_crest(spec, op):
    kind = op.get("kind", "cockatiel")
    if kind not in CREST_KINDS:
        raise ValueError(f"crest kind: {', '.join(CREST_KINDS)} (got {kind!r})")
    host, hp, M, _, _, _ = _host_info(spec)
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), hp.get("colour", "main"))
    for pid in ("crest", "crest_s", "tuft"):
        if _part(spec, pid):
            _drop(spec, pid)
    _bare_crown(spec)
    if kind == "none":
        return spec
    g = float(spec["yarn"]["round_mm"])
    r = _walk(spec, host, _top_round(spec, host), 0.04 * M * g)     # a little in front of the very top
    if kind == "punk":
        # a soft peak swept back. Its broad side looks to the side, but it is as thick as a thumb: a flat one was a stick from
        # the front, an antenna on the crown.
        B = _even(0.36 * M * k, 10)
        p = {"id": "crest", "rounds": [*_cone(4, B, 3), "even 1"], "colour": col, "end": "open", "stuff": "light",
             "flatten": 0.25}
        n = len(_counts(p))
        p["bend"] = {"deg": 55, "at": round(n * 0.5, 1), "over": max(3, n // 2), "toward": [0, -0.2, -1]}
        spec["parts"].append(_ru(p, "хохолок", "crest"))
        spec["assembly"].append({"part": "crest", "on": host, "at": {"round": r, "az": 0},
                                 "dir": [0, 1, 0.1], "front": [1, 0, 0], "sink": 1})
        return spec
    if kind == "tuft":
        L = max(2, int(round(0.05 * M * k)))
        p = {"id": "crest", "rounds": ["mr 5", "8", f"even {L}"], "colour": col, "end": "open", "stuff": "light",
             "bend": {"deg": 140, "at": L + 1, "over": L + 1, "toward": [0, 0, 1]}}
        spec["parts"].append(_ru(p, "хохолок", "crest"))
        spec["assembly"].append({"part": "crest", "on": host, "at": {"round": r, "az": 0}, "dir": [0, 1, -0.1]})
        return spec
    # feathers: flattened narrow tubes, the middle one longest
    L = max(4, int(round((0.16 if kind == "cockatiel" else 0.12) * M * k)))
    w = 6 if kind == "cockatiel" else 8
    p = {"id": "crest", "rounds": ["mr 4", str(w), f"even {L}", str(w - 1)], "colour": col, "end": "open",
         "stuff": "none", "flatten": 0.8,
         "bend": {"deg": 70 if kind == "cockatiel" else 40, "at": round(L * 0.6, 1), "over": max(2, L // 2),
                  "toward": [0, 0.2, -1]}}
    Ls = max(3, int(round(L * 0.7)))
    ps = dict(p, id="crest_s", rounds=["mr 4", str(w), f"even {Ls}", str(w - 1)],
              bend=dict(p["bend"], at=round(Ls * 0.6, 1), over=max(2, Ls // 2)))
    spec["parts"].append(_ru(p, "большое пёрышко хохолка", "long crest feather"))
    spec["parts"].append(_ru(ps, "короткое пёрышко хохолка", "short crest feather"))
    if kind == "cockatiel":
        # (their broad sides look forward, as a cockatoo's: edge on they were three sticks)
        spec["assembly"].append({"part": "crest", "on": host, "at": {"round": r, "az": 0}, "dir": [0, 1, 0.25],
                                 "front": [0, 0, 1], "seam": "flat"})
        spec["assembly"].append({"part": "crest_s", "on": host,
                                 "at": {"round": _walk(spec, host, r, 0.8 * g), "az": 24},
                                 "dir": [0.42, 1, 0.3], "front": [0, 0, 1], "seam": "flat", "mirror": True})
    else:
        spec["assembly"].append({"part": "crest", "on": host, "at": {"round": r, "az": 0}, "dir": [0, 1, 0.1],
                                 "front": [0, 0, 1], "seam": "flat"})
        spec["assembly"].append({"part": "crest_s", "on": host, "at": {"round": r, "az": 14},
                                 "dir": [0.45, 1, 0.05], "front": [0, 0, 1], "seam": "flat", "mirror": True})
        spec["assembly"].append({"part": "crest_s", "name": "crest_o", "on": host,
                                 "at": {"round": _walk(spec, host, r, 0.6 * g, down=False), "az": 26},
                                 "dir": [0.9, 0.8, -0.1], "front": [0, 0, 1], "seam": "flat", "mirror": True})
    return spec


def op_comb(spec, op):
    host, _, M, _, _, _ = _host_info(spec)
    k = _num(op.get("size"))
    lobes = int(op.get("lobes", 3))
    if not 3 <= lobes <= 6:
        raise ValueError("comb lobes: 3..6")
    col = _colour(spec, op.get("colour"), "#d8342c")
    for pid in ("comb", "comb_s"):
        if _part(spec, pid):
            _drop(spec, pid)
    _bare_crown(spec)
    # little drops side by side over the crown, the middle one the tallest: round from every side. (One flat motif was a clover on
    # a stem from the front and a thin line from the side.)
    B, g, st = _even(0.16 * M * k, 8), float(spec["yarn"]["round_mm"]), float(spec["yarn"]["stitch_mm"])
    p = {"id": "comb", "rounds": ["mr 5", str(B), "even 2", str(B - 2)], "colour": col, "end": "open", "stuff": "light"}
    small = {**p, "id": "comb_s", "rounds": ["mr 5", str(B - 1), "even 1", str(B - 2)]}
    spec["parts"] += [_ru(p, "гребешок", "comb"), _ru(small, "боковая долька гребешка", "side lobe of the comb")]
    top = _walk(spec, host, _top_round(spec, host), 0.5 * g)
    spec["assembly"].append({"part": "comb", "on": host, "at": {"round": top, "az": 0}, "dir": [0, 1, 0.1], "sink": 1})
    for name, step, lean in (("comb_s", 0.8, 0.6), ("comb_o", 1.6, 1.2))[:1 if lobes < 5 else 2]:
        at = _beside(spec, host, (top, 0), step * B * st / np.pi)
        spec["assembly"].append({"part": "comb_s", **({} if name == "comb_s" else {"name": name}), "on": host, "at": at,
                                 "dir": [lean, 1, 0.1], "sink": 1, "mirror": True})
    return spec


def op_wattle(spec, op):
    host, _, M, _, eye_az, _ = _host_info(spec)
    bk = [e for e in _entries(spec, "beak") + _entries(spec, "muzzle") if e.get("on") == host]
    if not bk:
        raise ValueError("wattle: add a beak first (the wattle hangs under it)")
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), "#d8342c")
    if _part(spec, "wattle"):
        _drop(spec, "wattle")
    B = _even(0.14 * M * k, 6)
    p = {"id": "wattle", "rounds": ["mr 5", str(B), "even 1", *([str(B - 2)] if B > 8 else []), "5"], "colour": col,
         "stuff": "firm"}
    spec["parts"].append(_ru(p, "бородка", "wattle"))
    p = spec["parts"][-1]
    g = float(spec["yarn"]["round_mm"])
    st = float(spec["yarn"]["stitch_mm"])
    beak_w = max(_counts(_part(spec, bk[0]["part"]))) * st / np.pi
    at, drop = bk[0]["at"], 0.5 * beak_w + 0.5 * g
    if _in_rings(eye_az):
        from .facemap import Face
        face, inst = Face(spec), _inst(spec, host)
        under = inst.point(*face.places([(0.0, 0.0)])[0])[0][1] - inst.point(float(at["round"]), at.get("az", 0))[0][1]
        r, az = face.places([(0.09 * M * st / np.pi, under + drop)])[0]
    else:
        r, az = _walk(spec, host, float(at["round"]), drop), 5
    spec["assembly"].append({"part": "wattle", "on": host, "at": {"round": r, "az": az}, "attach": "end",
                             "dir": [0.1, -0.75, 1], "sink": 2, "mirror": True})
    # (a beak near the table, thick yarn: smaller drops, so that the toy does not stand on them)
    for rounds in (["mr 5", str(B), str(B - 2), "6"], ["mr 5", "8", "6"], ["mr 4", "6", "5"], ["mr 5", "5"]):
        if _inst(spec, "wattle").samples()[0][:, 1].min() > _inst(spec, body_id(spec)).samples()[0][:, 1].min():
            break
        p["rounds"] = rounds
    return spec


TUFT_KINDS = ("ears", "plumes")


def op_tufts(spec, op):
    kind = op.get("kind", "ears")
    if kind not in TUFT_KINDS:
        raise ValueError(f"tufts kind: {', '.join(TUFT_KINDS)} (got {kind!r})")
    host, hp, M, _, eye_az, eye_d = _host_info(spec)
    k = _num(op.get("size"))
    col = _colour(spec, op.get("colour"), "yellow" if kind == "plumes" else hp.get("colour", "main"))
    if _part(spec, "tuft"):
        _drop(spec, "tuft")
    if kind == "plumes":
        # a long feather that starts over the eye and sweeps out to the side, its tip drooping
        from .facemap import Face
        face = Face(spec)
        spec["face"] = [f for f in spec["face"] if "brow" not in str(f.get("id", ""))]
        B, L = _even(0.13 * M * k, 6), max(2, int(round(0.085 * M * k)))
        p = {"id": "tuft", "rounds": [*_cone(4, B), f"even {L}", str(B - 1)], "colour": col, "end": "open", "stuff": "none",
             "flatten": 0.8, "bend": {"deg": 60, "at": round(L * 0.6 + 0.5, 1), "over": max(2, L // 2), "toward": [0.2, -1, 0]}}
        r, az = face.places([(1.05 * face.u, -0.9 * max(face.d, eye_d))])[0]
        e = {"at": {"round": r, "az": az}, "dir": [1, 0.6, 0.1]}
        ru, en = "пёрышки над глазками", "plume over the eye"
    else:
        # a feather tuft, not a cat's ear: narrow, slow to widen, standing up on the sides of the crown
        B = _even(0.2 * M * k, 8)
        p = {"id": "tuft", "rounds": ["mr 3", "4", *_cone(4, B)[1:], "even 1"], "colour": col, "end": "open",
             "stuff": "none", "flatten": 0.8}
        top = _top_round(spec, host)
        r, az = (top, 36) if _in_rings(eye_az) else (_walk(spec, host, top, 0.14 * M * float(spec["yarn"]["round_mm"])), 52)
        e = {"at": {"round": r, "az": az}, "dir": [0.55, 1, 0.05]}
        ru, en = "пёрышки-ушки", "ear tuft"
    if op.get("tip"):
        p["colours"] = [{"rounds": [1, max(2, len(_counts(p)) // 3)], "colour": _colour(spec, op["tip"], col)}]
    spec["parts"].append(_ru(p, ru, en))
    spec["assembly"].append({"part": "tuft", "on": host, **e, "front": [0, 0, 1], "mirror": True, "seam": "flat"})
    return spec


DISC_KINDS = ("round", "cheeks")


def op_eye_discs(spec, op):
    from .coats import eye_items, eye_place
    kind = op.get("kind", "round")
    if kind not in DISC_KINDS:
        raise ValueError(f"eye_discs kind: {', '.join(DISC_KINDS)} (got {kind!r})")
    host, _, _, _, _, eye_d = _host_info(spec)
    eyes = [f for f in eye_items(spec) if f.get("on") == host]
    if not eyes:
        raise ValueError("eye_discs: this toy has no eyes")
    col = _colour(spec, op.get("colour"), "white")
    d = eye_d * 1.75 * _num(op.get("size"))
    spec["face"] = [f for f in spec.get("face", []) if f.get("id") != "eye_disc"]
    for f in eyes:
        at, size = dict(eye_place(f)), [round(d, 1), round(d, 1)]
        if kind == "cheeks":
            from .facemap import Face
            face = Face(spec)
            r, az = face.places([(face.u - 0.12 * eye_d, 0.24 * eye_d)])[0]
            at, size = {"round": r, "az": az if at.get("az", 0) >= 0 else -az}, [round(1.02 * d, 1), round(1.12 * d, 1)]
        item = {"id": "eye_disc", "type": "felt", "on": host, "at": at, "size_mm": size, "colour": col}
        if f.get("mirror"):
            item["mirror"] = True
        if f.get("type") == "satin":
            f["lift_mm"] = 1.4                     # (an embroidered eye goes over the felt)
        spec["face"].insert(spec["face"].index(f), item)
    return spec


def op_beak(spec, op):
    known = {"kind", "colour", "size", "tip", "lower"}
    extra = set(op) - known
    if extra:
        raise ValueError(f"beak takes {', '.join(sorted(known))} (not {', '.join(sorted(extra))})")
    return beak(spec, op.get("kind", "small"), op.get("colour"), op.get("size", 1.0), op.get("tip"),
                op.get("lower"))


OPS = {"beak": op_beak, "bird": op_bird, "crest": op_crest, "comb": op_comb, "wattle": op_wattle,
       "tufts": op_tufts, "eye_discs": op_eye_discs}
