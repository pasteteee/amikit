"""The finished toy as it sits on the table (Toy.settled).

build() places exact pieces: every body is a true surface of revolution, the left half mirrors the right one and a round
base touches the floor in a single point. That is right for the counts and for every check, but it looks turned on a
lathe, like a robot standing to attention. A crocheted toy is a bag of fibrefill sewn by hand:

    limbs     a free arm hangs in a soft curve and a leg turns out a little, never both sides alike
    cloth     a brim waves, a tutu runs in frills, the empty tip of a pointed hat flops over
    stuffing  the filling is a little uneven, so outlines are not perfect and rounds are not dead level
    weight    the filling sinks: a pear belly over a narrow neck, and a base that lies flat on the floor
    pose      the head leans and looks a little to one side, the body leaning the other way

settle() moves the built meshes that way. It moves space, not pieces: neighbouring points always go to neighbouring
points, so what touched still touches (clothes, stitched faces, held things) and nothing new runs into anything. The
counts, the written pattern and everything measured on the toy stay those of build(); only pictures and GLBs settle.
The same toy (by its name) always settles the same way.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .toy import MAT, WORLD_X, WORLD_Y, WORLD_Z, _norm, _smooth01

HARD = {MAT[k] for k in ("plastic", "wood", "metal", "button")}
# stuffing: (wavelength, RMS shift) of the slow and the quick unevenness, in widths of the toy, and how many waves of each
LUMPS = ((1.10, 0.0100, 5), (0.50, 0.0038, 9))
LUMP_MIN_MM = 18.0              # no wave shorter than this: lumps of filling, not dents between two stitches
LEVEL_SHARE = 0.22              # nothing is lifted off the floor or pushed into it below this share of the height

# weight: the belly swells by this share low down and narrows under the neck
BELLY, NECK = 0.045, 0.030
SINK = 0.14                     # a round base sinks by this share of its radius (a flat one hardly at all)
SINK_MOST = 0.058               # ... never by more than this share of its height: a lying body is no pancake
BASE_SWELL = 0.05               # ... and swells as much just above the floor
BALL = 0.45                     # a toy that is one ball, without a head on it, does this much of all that: it is no bun
FLOOR_MM = 1.5                  # a piece this close to the floor stands on it
CLOTH = 0.45                    # an unstuffed piece lower than this share of its radius is flat (a basket is not)

# pose, degrees (low, high)
TILT, TURN, NOD, LEAN = (2.6, 4.2), (3.0, 5.5), (-1.0, 1.5), (0.7, 1.3)

# limbs: bend at the tip, degrees; how long (in widths) a limb must be to bend, and how clear of everything else (mm)
ARM_BEND, LEG_BEND, UNLIKE = 16.0, 8.0, (0.7, 1.3)
LIMB_WIDTHS = 1.25
LIMB_CLEAR_MM = 1.6

# a pointed hat with nothing in its tip, degrees: how far it flops over for every width it is tall above the head, with
# the weight of a pompom on it, at most
TIP_FLOP, TIP_POMPOM, TIP_MOST = 55.0, 25.0, 100.0

# a hat's brim and a tutu, in shares of their width at the edge. A brim hangs at the sides and behind, lifts over the face
# and runs in a few easy waves {waves round the brim: their height}; a tutu runs in frills this many widths long
BRIM_HANG, BRIM_LIFT = 0.24, 0.05
BRIM_WAVES = {2: 0.045, 3: 0.10, 4: 0.07}
FRILL_HANG, FRILL_WAVE, FRILL_WIDTHS = 0.05, 0.17, 2.0
FRILL_MIN_MM = 6.0
FRILL_WORDS = ("tutu", "skirt", "hem", "frill", "ruffle", "flounce", "collar")     # (a saucer stays as flat as it is)
EDGE_CLEAR_MM = 1.6
LIES_RIPPLE = 0.7


def settle(toy, parts):
    """The meshes of toy.build() as the toy sits on the table: new mesh dicts, `parts` are left as they were."""
    solid = [m for m in parts if _stuffed(m)]
    if not solid:
        return [dict(m) for m in parts]
    rng = np.random.default_rng(zlib.crc32(str(toy.spec.get("name", "")).encode()))
    meshes = {m["name"]: m for m in solid}
    kin = _Kin(toy)
    body, head = _body_and_head(kin, meshes)
    main = [m for m in (body, head) if m is not None] \
        or [max(solid, key=lambda m: float(np.prod(np.ptp(m["V"], axis=0))))]
    height = max(float(m["V"][:, 1].max()) for m in solid)
    width = max(float(np.ptp(m["V"][:, 0]) + np.ptp(m["V"][:, 2])) / 2 for m in main)

    limbs = _limbs(kin, parts, solid, rng) + _tips(toy, kin, parts) + _loose_edges(toy, kin, parts)
    space = [_stuffing(width, height, rng)]
    if body is not None:
        space.append(_belly(body, neck=head is not None))
    pose = _pose(body, head, height, rng) if body is not None and head is not None else None
    weight = _weight(parts, height, BALL if body is not None and head is None else 1.0)

    def move(P, name):
        for owner, bend in limbs:
            if kin.within(name, owner):
                P = bend(P)
        for f in space:
            P = f(P)
        if pose is not None:
            P = pose(P, kin.within(name, head["name"]))
        return weight(P)

    out = [_moved(m, lambda P, name=kin.owner(m["name"]): move(P, name)) for m in parts]
    # (it may stand on something hard: a rattle on its wooden ring)
    firm = [_piece(m) or m.get("mat") in HARD for m in out]
    low = min(float(m["V"][:, 1].min()) for m, f in zip(out, firm) if f)
    for m, f in zip(out, firm):
        m["V"][:, 1] = m["V"][:, 1] - low if f else np.maximum(m["V"][:, 1] - low, 0.0)
    return out


def _piece(m):
    """A crocheted piece (stuffed, a garment, a flat strip), not a thread, a cord or a hard bead."""
    return m.get("inst") is not None or bool(m.get("TURNED"))


def _stuffed(m):
    """A sewn-on piece with filling: it has a shape and weight of its own (not a garment, a patch or a thread)."""
    inst = m.get("inst")
    return inst is not None and inst.app is None and inst.p.stuff != "none"


class _Kin:
    """Which piece a mesh belongs to, and what that piece is sewn to."""

    def __init__(self, toy):
        self.on = {e["name"]: e.get("on") for e in toy.entries if e.get("name")}

    @staticmethod
    def owner(mesh_name):
        """eye@head, fringe@ear_L~fluff ... -> the piece they are on; a piece is its own."""
        return mesh_name.split("@")[-1].split("~")[0].split("#")[0]

    def within(self, name, piece):
        """name is `piece` or is sewn to it, directly or through other pieces."""
        for _ in range(len(self.on) + 1):
            if name == piece:
                return True
            name = self.on.get(name)
            if name is None:
                return False
        return False


def _body_and_head(kin, meshes):
    """The toy's own body and head (not a baby's or a prop's); None for what it does not have as a piece."""
    from .library import role_of_id

    def pick(role):
        ms = [m for n, m in meshes.items() if role_of_id(m["inst"].p.id) == role]
        return max(ms, key=lambda m: float(np.prod(np.ptp(m["V"], axis=0))), default=None)

    body, head = pick("body"), pick("head")
    if body is not None and head is not None \
            and not kin.within(head["name"], body["name"]) and not kin.within(body["name"], head["name"]):
        head = None                 # a head that is not on that body: nothing to lean on
    return body, head


# ---- the field, one step at a time ----------------------------------------------------------------------------

def _stuffing(width, height, rng):
    waves = []
    for length, shift, n in LUMPS:
        for _ in range(n):
            k = _norm(rng.normal(size=3)) * 2 * np.pi / (max(length * width, LUMP_MIN_MM) * rng.uniform(0.8, 1.25))
            a = _norm(rng.normal(size=3)) * shift * width * np.sqrt(2.0 / n)
            waves.append((k, a, rng.uniform(0, 2 * np.pi)))
    K, A, ph = np.array([w[0] for w in waves]), np.array([w[1] for w in waves]), np.array([w[2] for w in waves])

    def f(P):
        D = np.sin(P @ K.T + ph) @ A
        D[:, 1] *= _smooth01(P[:, 1] / (LEVEL_SHARE * height))      # what stands level on the floor stays level
        return P + D
    return f


def _belly(body, neck):
    lo, hi = body["V"].min(0), body["V"].max(0)
    c = (lo + hi) / 2
    belly, narrow = (BELLY, NECK) if neck else (BALL * BELLY, 0.0)

    def f(P):
        t = (P[:, 1] - lo[1]) / max(hi[1] - lo[1], 1.0)
        s = 1.0 + belly * np.exp(-((t - 0.22) / 0.33) ** 2) - narrow * np.exp(-((t - 0.95) / 0.28) ** 2)
        Q = P.copy()
        for i in (0, 2):
            Q[:, i] = c[i] + (P[:, i] - c[i]) * s
        return Q
    return f


def _pose(body, head, height, rng):
    H, B = head["V"], body["V"]
    hc, bc = (H.min(0) + H.max(0)) / 2, (B.min(0) + B.max(0)) / 2
    up = _norm(hc - bc)
    # the neck: midway between the head's near end and the body's far end
    neck = bc + up * (((H - bc) @ up).min() + ((B - bc) @ up).max()) / 2
    soft = 0.30 * float(np.ptp(H @ up))
    reach = float(np.percentile(np.linalg.norm(H - hc, axis=1), 98))
    side = 1.0 if rng.uniform() < 0.5 else -1.0
    # (the head turns to the side the toy is photographed from: its left)
    turn = np.radians([rng.uniform(*NOD), rng.uniform(*TURN), side * rng.uniform(*TILT)])
    angle = float(np.linalg.norm(turn))
    axis = turn / angle
    lean = np.tan(np.radians(rng.uniform(*LEAN))) * -side

    def f(P, of_head):
        q = P - neck
        w = _smooth01((q @ up) / soft + 0.35)
        if up[1] < 0.8:
            # a head in front of the body: the paws under it stay on the floor
            w = w * _smooth01((P[:, 1] / max(neck[1], 1.0) - 0.25) / 0.5)
        if not of_head:
            # what is only beside the head turns with it where it touches it (a paw on the cheek), not further out (a
            # broom, a swing's rope)
            w = w * (1.0 - _smooth01((np.linalg.norm(P - hc, axis=1) / reach - 1.05) / 0.7))
        a = (w * angle)[:, None]
        Q = neck + q * np.cos(a) + np.cross(axis, q) * np.sin(a) + axis * (q @ axis)[:, None] * (1.0 - np.cos(a))
        Q[:, 0] += lean * np.maximum(P[:, 1], 0.0) * _smooth01(P[:, 1] / (0.35 * height))
        return Q
    return f


def _weight(parts, height, share=1.0):
    feet = []
    for m in parts:
        if not _piece(m) or float(m["V"][:, 1].min()) > FLOOR_MM or getattr(m.get("inst"), "app", None) is not None:
            continue
        V = m["V"]
        y = V[:, 1] - V[:, 1].min()
        near = V[y < 0.35 * max(float(np.ptp(y)), 1.0)][:, [0, 2]]
        c = near.mean(0)
        radius = max(float(np.percentile(np.linalg.norm(near - c, axis=1), 95)), 1.0)
        rest = V[y < max(1.0, 0.02 * float(np.ptp(y)))][:, [0, 2]]
        flat = float(np.percentile(np.linalg.norm(rest - c, axis=1), 95)) / radius
        # (a saucer or a blanket has nothing to give way: it keeps its thickness)
        cloth = not _stuffed(m) and float(np.ptp(y)) < CLOTH * radius
        deep = min(SINK * radius * float(np.clip(1.25 - flat, 0.0, 1.0)), SINK_MOST * float(np.ptp(y)))
        feet.append((c, radius, 0.0 if cloth else share * deep))

    every = sum(r * r * d for _, r, d in feet) / max(sum(r * r for _, r, _ in feet), 1e-6)

    def f(P):
        if not feet:
            return P
        sink, total, swell = np.zeros(len(P)), np.zeros(len(P)), np.zeros((len(P), 2))
        for c, radius, depth in feet:
            q = P[:, [0, 2]] - c
            r = np.linalg.norm(q, axis=1) / radius
            w = 1.0 / (r * r + 0.1) ** 2
            sink += w * depth
            total += w
            swell += q * (share * BASE_SWELL * np.exp(-((P[:, 1] / radius - 0.45) / 0.45) ** 2)
                          * (1.0 - _smooth01((r - 1.0) / 0.7)))[:, None]
        sink /= total
        # (each foot settles by its own weight; higher up the toy comes down as one, or a hat over the paws is bent)
        sink += (every - sink) * _smooth01((P[:, 1] / height - 0.12) / 0.4)
        # the part that would sink under the floor is pressed flat on it
        e = np.maximum(0.42 * sink, 1e-3)
        t = (P[:, 1] - sink) / e
        Q = P.copy()
        Q[:, 1] = np.where(t > 30.0, P[:, 1] - sink, e * np.log1p(np.exp(np.minimum(t, 30.0))))
        Q[:, [0, 2]] += swell
        return Q
    return f


# ---- limbs ----------------------------------------------------------------------------------------------------

def _limbs(kin, parts, solid, rng):
    """[(piece, bend)] for every arm and leg that is free to bend: long enough, straight, holding on to nothing."""
    from .library import role_of_id
    meshes = {m["name"]: m for m in solid}
    out = []
    for m in solid:
        inst = m["inst"]
        role = role_of_id(inst.p.id)
        parent = meshes.get(kin.on.get(inst.name))
        unlike = rng.uniform(*UNLIKE)               # (drawn for every piece: one limb's fate never moves another's)
        if role not in ("arm", "leg") or parent is None or inst.p.bend:
            continue
        V = m["V"]
        ax = inst.R[:, 2]
        t = (V - V.mean(0)) @ ax
        lo, hi = float(t.min()), float(t.max())
        ends = V.mean(0) + np.outer([lo, hi], ax)
        far = int(np.argmax(np.linalg.norm(ends - parent["V"].mean(0), axis=1)))
        if far == 0:
            ax = -ax
        seam, length = ends[1 - far], hi - lo
        r = np.linalg.norm((V - seam) - ((V - seam) @ ax)[:, None] * ax, axis=1)
        if length < LIMB_WIDTHS * 2 * float(np.percentile(r, 60)):
            continue
        outer = V[(V - seam) @ ax > 0.45 * length][::3]
        reach = 0.5 * length
        lo, hi = outer.min(0) - reach, outer.max(0) + reach

        def about(meshes_):
            """The points of those meshes round the limb's free half (a far one stands in for none)."""
            near = [o["V"][((o["V"] > lo) & (o["V"] < hi)).all(axis=1)] for o in meshes_]
            return cKDTree(np.vstack([*near, np.full((1, 3), 1e6)]))

        others = [o for o in parts if o is not parent and not kin.within(kin.owner(o["name"]), inst.name)]
        rests = float(about([parent]).query(outer)[0].min()) < LIMB_CLEAR_MM
        towards = _limb_direction(role, ax, ends[far], float(V[:, 1].min()), rests)
        if towards is None:
            continue
        tree = about(others if rests else [*others, parent])
        if float(tree.query(outer)[0].min()) < LIMB_CLEAR_MM:
            continue                                # holding something
        deg = (ARM_BEND if role == "arm" else LEG_BEND) * unlike
        for k in (1.0, 0.6, 0.3):
            bend = _bend(seam, ax, length, towards, np.radians(deg * k))
            if float(tree.query(bend(outer))[0].min()) >= LIMB_CLEAR_MM:
                out.append((inst.name, bend))
                break
    return out


def _limb_direction(role, ax, tip, low, rests):
    """Where the free end of a limb pointing along `ax` goes by itself; None: posed on purpose, left alone.
    low: how high its lowest point is; rests: it lies against the piece it is sewn to."""
    side = np.sign(tip[0]) * WORLD_X
    if rests and (role != "arm" or ax[1] > -0.7):
        return None                                 # paws on the tummy, legs tucked in
    if role == "arm":
        if ax[1] > 0.35:
            return None                             # raised: waving, holding something up
        if rests:
            d = 0.6 * side + 0.5 * WORLD_Z          # hanging down the side: it stands off the body a little
        else:
            d = 0.5 * WORLD_Z - 0.25 * side * (1.0 if ax[1] < -0.7 else 0.0)
            if low > 4.0:
                d = d - WORLD_Y                     # (an arm that reaches the floor lies on it)
    else:
        d = side + 0.3 * WORLD_Z if ax[1] < -0.5 else side + 0.2 * WORLD_Y
    d = d - (d @ ax) * ax
    n = float(np.linalg.norm(d))
    return d / n if n > 0.15 else None


def _bend(seam, ax, length, towards, angle):
    """An even curve from the seam (where nothing moves) to the tip (turned by `angle`); past the tip it runs on."""
    def f(P):
        q = P - seam
        s = q @ ax / length
        u = np.clip(s, 0.0, 1.0)
        a = angle * u
        # the centre line of an even curve; before the seam and past the tip it is straight
        along = np.where(a > 1e-6, np.sin(a) / max(angle, 1e-9), u) + (s - u) * np.cos(a)
        across = np.where(a > 1e-6, (1.0 - np.cos(a)) / max(angle, 1e-9), 0.0) + (s - u) * np.sin(a)
        b = q @ towards
        rest = q - (s * length)[:, None] * ax - b[:, None] * towards
        return seam + (along * length - b * np.sin(a))[:, None] * ax \
            + (across * length + b * np.cos(a))[:, None] * towards + rest
    return f


def _tips(toy, kin, parts):
    """[(piece, bend)] for every pointed hat with nothing in its tip (Toy.soft_tip): it flops over to one side. (One that
    is bent on purpose, `bend`, is left as it is.)"""
    from .piece import PieceDef
    out = []
    for m in parts:
        inst = m.get("inst")
        p = getattr(inst, "p", None)
        tip = toy.soft_tip(inst) if isinstance(p, PieceDef) and not p.bend else None
        if tip is None:
            continue
        foot, ax, tall, width = tip
        foot = foot + toy.ground_shift * WORLD_Y
        mine = [o for o in parts if kin.within(kin.owner(o["name"]), inst.name)]
        heavy = any(o["name"].startswith("pompom") for o in mine)
        deg = min(TIP_FLOP * tall / width + TIP_POMPOM * heavy, TIP_MOST)
        end = m["V"][(m["V"] - foot) @ ax > 0.5 * tall]
        others = cKDTree(np.vstack([o["V"] for o in parts if not any(o is q for q in mine)] + [np.full((1, 3), 1e6)]))
        name = f"{toy.spec.get('name', '')}/{inst.name}"
        side = 1.0 if np.random.default_rng(zlib.crc32(name.encode())).uniform() < 0.5 else -1.0

        def flop(way, deg):
            # (most of it near the tip, where the hat is narrow)
            way = _norm(way - (way @ ax) * ax)
            low, high = (_bend(foot + k * tall * ax, ax, (1.0 - k) * tall, way, np.radians(q * deg))
                         for k, q in ((0.0, 0.45), (0.45, 0.55)))
            return lambda P: low(high(P))
        ways = [side * WORLD_X - 0.4 * WORLD_Z, -side * WORLD_X - 0.4 * WORLD_Z, -WORLD_Z]
        out.append((inst.name, max((flop(w, k * deg) for k in (1.0, 0.6) for w in ways),
                                   key=lambda f: min(float(others.query(f(end))[0].min()), 2 * LIMB_CLEAR_MM))))
    return out


def _loose_edges(toy, kin, parts):
    """[(piece, wave)] for every hat brim and every tutu: soft cloth with nothing in it, not a plate."""
    from .piece import PieceDef, brim_round
    around = {e["name"]: e.get("on") for e in toy.entries if e.get("around")}
    brims, frills = [], {}
    for m in parts:
        inst = m.get("inst")
        p = getattr(inst, "p", None)
        if not isinstance(p, PieceDef) or p.closed or p.western or inst.app is not None or inst.along is not None:
            continue
        k = brim_round(p.counts, [r.loop for r in p.rounds])
        if k is not None:
            brims.append((m, k))
        elif p.start == "ring" and p.stuff == "none" and inst.name in around \
                and any(w in f"{p.id} {p.d.get('name_en', '')}".lower() for w in FRILL_WORDS):
            out, down = (abs(float(f(p.M)) - float(f(0.0))) for f in (p.r_t, p.z_t))
            if out > max(FRILL_MIN_MM, 1.2 * down):
                frills.setdefault(around[inst.name], []).append((out, m))

    def wave(m, k, with_it, *shape):
        name = m["inst"].name
        others = [o["V"] for o in parts if not any(kin.within(kin.owner(o["name"]), n) for n in with_it)]
        # (build() sets the finished toy on the floor, the pieces keep the place they were put together in)
        origin = m["inst"].origin + toy.ground_shift * WORLD_Y
        return _wave(m["inst"], origin, float(k), m["V"], others, *shape,
                     np.random.default_rng(zlib.crc32(f"{toy.spec.get('name', '')}/{name}".encode())))

    out = [(m["inst"].name, wave(m, k, [m["inst"].name], BRIM_HANG, BRIM_LIFT, BRIM_WAVES)) for m, k in brims]
    for layers in frills.values():
        # the layers of a tutu lie in one another's folds: they move as one
        width, m = max(layers, key=lambda q: q[0])
        names = [q["inst"].name for _, q in layers]
        n = max(int(round(2 * np.pi * float(m["inst"].p.r_t(m["inst"].p.M)) / (FRILL_WIDTHS * width))), 3)
        f = wave(m, 0, names, FRILL_HANG, -FRILL_HANG,
                 {n - 1: 0.4 * FRILL_WAVE, n: 0.8 * FRILL_WAVE, n + 2: 0.35 * FRILL_WAVE})
        out += [(name, f) for name in names]
    return out


def _wave(inst, origin, k, own, others, hang, lift, waves, rng):
    """The loose edge of a piece (its rounds from k on) hangs and waves, the rest stays. What it rests on or passes
    under (ears, a raised paw) holds it there."""
    p, turn = inst.p, 2 * np.pi
    th = np.linspace(0.0, turn, 97)
    foot, edge = ((inst.base(np.full(th.shape, t), th) - inst.origin) @ inst.R for t in (k, float(p.M)))
    ang = np.arctan2(foot[:, 1], foot[:, 0]) % turn
    order = np.argsort(ang)
    r0, r1 = (np.hypot(q[:, 0], q[:, 1])[order] for q in (foot, edge))
    z0 = foot[order, 2]
    width = float(np.mean(np.hypot(r1 - r0, edge[order, 2] - z0)))

    def polar(P):
        """Local points, their direction round the hat and how far out on the brim they are (0 its foot, 1 its edge)."""
        q = (P - origin) @ inst.R
        a = np.arctan2(q[:, 1], q[:, 0]) % turn
        lo, hi, z = (np.interp(a, ang[order], v, period=turn) for v in (r0, r1, z0))
        u = np.clip((np.hypot(q[:, 0], q[:, 1]) - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.2)
        # (what stands high over it, a feather on the crown, does not go down with it)
        return q, a, u ** 1.7 * (1.0 - _smooth01((z - q[:, 2]) / width - 0.4))

    n = 192
    grid = np.arange(n) * turn / n
    front = _smooth01((np.cos(grid) + 0.2) / 1.2)
    ripple = width * sum(high * rng.uniform(0.7, 1.3) * np.cos(number * grid + rng.uniform(0.0, turn))
                         for number, high in waves.items())
    d = width * (hang * (1.0 - front) - lift * front) + ripple

    # how far down (up) it can go in each direction before it meets something
    down, up = np.full(n, 1e3), np.full(n, 1e3)
    q, _, w = polar(own)
    mine = q[w > 0.02]
    flat = cKDTree(mine[:, :2])
    for V in [*others, own[w > 0.02] * [1.0, 0.0, 1.0]]:            # (... and the floor under it)
        q, a, w = polar(V)
        near = (w > 0.02) & (np.abs(q[:, 2] - z0.mean()) < 1.5 * width)
        q, a, w = q[near], a[near], w[near]
        gap, i = flat.query(q[:, :2])
        q, a, w, i = (v[gap < 1.5] for v in (q, a, w, i))
        z = q[:, 2] - mine[i, 2]
        if (z > EDGE_CLEAR_MM).any() and (z < -EDGE_CLEAR_MM).any():
            continue                                # (an ear that comes out through the brim is still in it lower down)
        b = np.round(a / turn * n).astype(int) % n
        for room, side in ((down, z > 0), (up, z <= 0)):
            np.minimum.at(room, b[side], np.maximum(np.abs(z[side]) - EDGE_CLEAR_MM, 0.0) / w[side])
    reach = 10                                      # steps to either side over which it lifts off again
    soft = np.hanning(2 * reach + 1) / np.hanning(2 * reach + 1).sum()
    down, up = (np.min([np.roll(v, s) for s in range(-reach, reach + 1)], axis=0) for v in (down, up))
    # (one that lies on the head all round ripples up from it)
    lies = LIES_RIPPLE * _smooth01((np.mean(down < d) - 0.5) / 0.4)
    d = np.clip(np.minimum(d, down - lies * (ripple.max() - ripple)), -up, down)
    d = sum(f * np.roll(d, s) for f, s in zip(soft, range(-reach, reach + 1)))
    bend = CubicSpline(np.append(grid, turn), np.append(d, d[0]), bc_type="periodic")

    def f(P):
        _, a, w = polar(P)
        return P + (bend(a) * w)[:, None] * inst.R[:, 2]
    return f


# ---- meshes ---------------------------------------------------------------------------------------------------

def _moved(m, move):
    """A copy of mesh m with its points, normals and stitch relief carried by move(points)."""
    V = np.asarray(m["V"], float)
    W = move(V)
    out = dict(m)
    out.pop("_kd", None)
    if m.get("mat") in HARD:
        # hard things (safety eyes, buttons, a key ring) move whole
        c, d = V.mean(0), W.mean(0)
        u, _, vt = np.linalg.svd((V - c).T @ (W - d))
        R = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        out["V"] = (V - c) @ R.T + d
        for k in ("N", "NB", "ROFF"):
            # (the NB of a wooden thing is where the point was in its plank, and stays)
            if k in m and (k != "NB" or m["mat"] == MAT["plastic"]):
                out[k] = np.asarray(m[k], float) @ R.T
        return out
    out["V"] = W
    # how space turns and stretches at each point: columns = where the axes go
    h = 0.05
    J = np.stack([(move(V + h * a) - W) / h for a in (WORLD_X, WORLD_Y, WORLD_Z)], axis=2)
    if "ROFF" in m:
        out["ROFF"] = np.einsum("nij,nj->ni", J, m["ROFF"])
    # normals go with the cofactors (what is square to a surface stays square to it)
    co = np.stack([np.cross(J[:, :, 1], J[:, :, 2]), np.cross(J[:, :, 2], J[:, :, 0]),
                   np.cross(J[:, :, 0], J[:, :, 1])], axis=2)
    for k in ("N", "NB"):
        if k in m:
            out[k] = _norm(np.einsum("nij,nj->ni", co, m[k]))
    return out
