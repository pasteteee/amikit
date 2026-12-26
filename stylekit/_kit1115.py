"""Shared builder for styles 11-15 (costume, jumbo, jellycat, family, classic).

One parametric "sitting animal" (head + open body + 4 limbs) whose numbers each style sets: head and body counts, sink,
limb rounds and pose, eye size and height, gauge. Its ears, snout, face and tail are the ones every style shares
(stylegen/species.py), so a bear looks like the same bear in all of them. A style module turns its preset
(skill/styles.json) into a `Look` and calls `animal()`; the costume style adds a hood, the family style a second, smaller
animal as a second root.

Positions are in rounds counted from the crown (round 1 = magic ring at the top of the head), so every face item
follows the head when its counts change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..rounds import counts
from ..stylegen import species as S
from ..stylegen.base import Host, n_rounds, sewn_flat
from ..stylegen.styles0105 import head_steps

# --------------------------------------------------------------------------------------------- round generators


def blo_round(steps) -> int:
    """1-indexed round number of the BLO crease (or the first widest round if no BLO)."""
    for i, s in enumerate(steps):
        if str(s).strip().lower().startswith("blo "):
            return n_rounds(steps[:i]) + 1
    c = counts(steps)
    return c.index(max(c)) + 1


def m6(x: float, lo: int = 12) -> int:
    return max(lo, int(round(x / 6.0)) * 6)


def body_open(B: int, even: int, top: int, blo: bool = True, taper_even: int = 1) -> list[str]:
    """Sitting body from the bottom: flat BLO base, straight sides, a slow taper (-3 a round) to an open neck."""
    B = m6(B, 18)
    out = ["mr 6", f"inc 6 to {B}"]
    if blo:
        out.append(f"blo {B}")
    if even:
        out.append(f"even {even}")
    n = B
    while n - 3 >= top:
        n -= 3
        out.append(str(n))
        if taper_even:
            out.append(f"even {taper_even}")
    if n != top and top < n:
        out.append(str(top))
    return out


def body_pear(B: int, even: int, top: int, blo: bool = True) -> list[str]:
    """Upright soft pear (jellycat): straight sides, then -6 every other round to the neck."""
    B = m6(B, 18)
    out = ["mr 6", f"inc 6 to {B}"]
    if blo:
        out.append(f"blo {B}")
    out.append(f"even {even}")
    n = B
    while n - 6 >= top:
        n -= 6
        out += [str(n), "even 1"]
    if n != top and top < n:
        out.append(str(top))
    return out


# ------------------------------------------------------------------------------------------------- species data

# the shared colours of the species (stylegen) and what the soles and the finger tips are worked in
COLOURS = {sp: {**S.PALETTE[sp], "pad": S.PALETTE[sp]["light"]} for sp in ("bear", "dog", "pig")}
COLOURS["bunny"] = {**S.PALETTE["bunny"], "pad": S.PALETTE["bunny"]["inner"]}
COLOURS["cat"] = {**S.PALETTE["cat"], "main": "#aca6a4", "light": "#f6f2ec", "pad": S.PALETTE["cat"]["inner"]}
COLOURS["duck"] = {**S.PALETTE["duck"], "pad": S.PALETTE["duck"]["nose"]}
COLOURS["penguin"] = {**S.PALETTE["penguin"], "pad": S.PALETTE["penguin"]["nose"]}
COLOURS["elephant"] = {"main": "#a9abb0", "light": "#d3d5da", "inner": "#f4a9b6", "pad": "#a9abb0", "nose": "#2f3138",
                       "dark": "#3a3c44"}
ELEPHANT = S.Species("elephant", "elephant", "Elephant", COLOURS["elephant"], "none", nose="none", mouth="none", tail="none")


def species(sid: str, pal: dict | None = None) -> S.Species:
    """A species in the yarns of these styles, or of a palette."""
    base = ELEPHANT if sid == "elephant" else S.SPECIES[sid]
    if sid == "pig":
        base = replace(base, ear="fold")
    return replace(base, colours={**COLOURS[sid], **(pal or {})})


@dataclass
class Look:
    """The numbers a style sets. Defaults = the classic sitting animal (style 15)."""
    yarn: dict
    head: int = 60                 # head's widest count
    head_even: int | None = 7      # its straight rounds: a head a little wider than high (None = as many as make it a ball)
    body: int = 54                 # body's widest count
    body_even: int = 4
    body_top: int = 42             # open neck count
    pear: bool = False             # a slim upright body instead of a plump one
    sink: float = 10.0             # head pressed into the body (mm, along the head's axis)
    head_tilt: float = 0.06        # head dir z (a little forward: face looks a bit down at the child)
    arm: tuple = ("mr 6", "12", "15", "even 3", "12", "even 7", "10")
    arm_down: float = 2.5          # rounds below the neck
    arm_az: float = 80
    arm_dir: tuple = (0.38, -1.0, 0.26)
    leg: tuple = ("mr 6", "12", "18", "21", "even 2", "18", "15", "even 6")
    leg_up: float = 0.4            # rounds above the base, and a little down: the legs of a toy that sits lie on the table
    leg_az: float = 36
    leg_dir: tuple = (0.42, -0.15, 1.0)
    eye_mm: float = 12.5
    eye_at: float = 0.545          # eye round / head rounds, from the crown
    eye_az: float = 30
    eye_hl: bool = True
    muzzle: float = 1.1            # size of a bear's, a dog's or a pig's muzzle
    smile: str = "wide"            # ... and how it smiles on it
    snout: str = "main"            # the yarn of a pig's
    chin: bool = True              # the face goes on below a snout, and a pig smiles there
    blush: bool = True
    brows: bool = True
    whiskers: bool = True          # a cat's
    ear: str | None = None         # another kind of ear than the species' own (lop, hound, drops)
    ear_size: float = 1.0
    ear_slim: float = 1.0          # how wide a rabbit's long and a dog's hanging ears are, of their usual width
    ear_lining: bool = True        # light inside
    pads: bool = True              # contrasting soles and finger tips
    belly: bool = False
    tail: float = 1.0              # its size (0 = none)
    stuff_limbs: str = "medium"
    stuff_body: str = "firm"


class Spec:
    """A spec in the making: what a style and `stylegen.species` write pieces, seams and stitches into. A second animal
    in it (`twin`) gets a prefix on its ids and, worked in yarns of its own, on the names of its colours. `thread`: the
    colour of the stitches of the face, where "dark" is the yarn of the markings."""

    def __init__(self, base: dict, prefix: str = "", own_yarn: bool = False, thread: str = "dark"):
        self.s, self.prefix, self.own_yarn, self.thread = base, prefix, own_yarn, thread
        for key in ("parts", "assembly", "face"):
            base.setdefault(key, [])
        self.first = len(base["parts"]), len(base["face"])

    parts = property(lambda self: self.s["parts"])
    yarn = property(lambda self: self.s["yarn"])

    def twin(self, prefix: str, own_yarn: bool) -> "Spec":
        return Spec(self.s, prefix, own_yarn)

    def _id(self, pid: str) -> str:
        return pid if pid.startswith(self.prefix) else self.prefix + pid

    def colour(self, name: str, hexv: str) -> str:
        self.s["colours"].setdefault(self._id(name) if self.own_yarn else name, hexv)
        return name

    def part(self, id: str, **p) -> dict:
        self.s["parts"].append({"id": self._id(id), **p})
        return self.s["parts"][-1]

    def place(self, part: str, **e) -> dict:
        if "on" in e:
            e["on"] = self._id(e["on"])
        if "name" in e:
            e["name"] = self._id(e["name"])
        self.s["assembly"].append({"part": self._id(part), **e})
        return self.s["assembly"][-1]

    def face(self, **f) -> dict:
        f["on"] = self._id(f["on"])
        if f["type"] == "stitch" and f.get("colour") == "dark":
            f["colour"] = self.thread
        self.s["face"].append(f)
        return f

    add_face = face                # (its name in stylegen)

    def close(self) -> None:
        """The twin's yarns under their own names in the pieces and stitches written since it was begun."""
        if not self.own_yarn:
            return
        parts, face = self.s["parts"][self.first[0]:], self.s["face"][self.first[1]:]
        for item in parts + face + [z for p in parts for z in p.get("colours", [])]:
            for key in ("colour", "inner", "iris"):
                if isinstance(item.get(key), str) and self._id(item[key]) in self.s["colours"]:
                    item[key] = self._id(item[key])


# --------------------------------------------------------------------------------------------------- the animal


def _root(st: Spec, part: str, pos, yaw: float, axis=(0, 1, 0), front=None) -> None:
    """The piece a toy stands on, moved by `pos` and turned by `yaw` degrees."""
    a = math.radians(yaw)
    turn = lambda v: [round(v[2] * math.sin(a), 4), v[1], round(v[2] * math.cos(a), 4)]  # noqa: E731
    root = {"axis": turn(axis)}
    if pos is not None:
        root["pos"] = list(pos)
    if front is not None or yaw:
        root["front"] = turn(front or (0, 0, 1))
    st.place(part, **root)


def animal(sp: Spec, sid: str, L: Look, prefix: str = "", pos=None, pal: dict | None = None, yaw: float = 0.0,
           own_yarn: bool = False) -> dict:
    """Add one sitting animal to the spec. Returns the ids and numbers other code needs (head id, rounds...)."""
    st = sp.twin(prefix, own_yarn) if prefix else sp
    kind = species(sid, pal)
    if L.ear:
        kind = replace(kind, ear=L.ear)
    for name in ("main", "light", "pad", "dark"):
        st.colour(name, kind.colours[name])

    b_rounds = (body_pear if L.pear else body_open)(L.body, L.body_even, L.body_top)
    Nb, base = n_rounds(b_rounds), blo_round(b_rounds)
    body = st.part("body", rounds=b_rounds, colour="main", end="open", stuff=L.stuff_body)
    if L.belly:
        body["colours"] = [{"id": "belly", "ellipse": {"center": [Nb * 0.5, 0], "radii": [Nb * 0.42, 48]}, "colour": "light"}]
    _root(st, "body", pos, yaw)

    h_rounds = head_steps(L.head, L.head_even)
    host = Host(st._id("head"), h_rounds, crown_at_start=True)
    st.part("head", rounds=h_rounds, colour="main", end="closed", stuff="firm")
    st.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, L.head_tilt], sink=L.sink, sink_dir="axis")

    # the limbs come before the ears: hanging ones see the arms and lie around them
    st.part("arm", rounds=sewn_flat(L.arm), colour="main", end="open", stuff=L.stuff_limbs,
            colours=[{"rounds": [1, 2], "colour": "pad"}] if L.pads and sid != "bunny" else [])
    st.place("arm", on="body", at={"round": Nb - L.arm_down, "az": L.arm_az}, dir=list(L.arm_dir), mirror=True, seam="flat",
             avoid=True, contact=0.6)
    st.part("leg", rounds=sewn_flat(L.leg), colour="main", end="open", stuff=L.stuff_limbs,
            colours=[{"rounds": [1, max(2, counts(L.leg).index(max(counts(L.leg))) + 1)], "colour": "pad"}] if L.pads else [])
    st.place("leg", on="body", at={"round": base + L.leg_up, "az": L.leg_az}, dir=list(L.leg_dir), mirror=True, seam="flat",
             seam_line=[1, 0, 0])
    if L.tail:
        S.add_tail(st, kind, Host(st._id("body"), b_rounds, crown_at_start=False), at_round=base + 1.5, size=L.tail)

    if sid == "elephant":
        _trunk(st, kind, host, L)
    else:
        # (a puppy's flaps are dark and plain, however long they are)
        dark = {"colour": "ear" if "ear" in kind.colours else "dark"} if sid == "dog" else {}
        S.add_ears(st, kind, host, size=L.ear_size, slim=L.ear_slim, inner=L.ear_lining and not dark, bare=0.2, **dark)
    face = S.add_face(st, kind, host, eye_from_top=L.eye_at * host.n, eye_az=L.eye_az, eye_mm=L.eye_mm, highlight=L.eye_hl,
                      blush=L.blush, brows=L.brows, muzzle=L.muzzle, smile=L.smile, snout=L.snout, chin=L.chin)
    if kind.ear == "pointed" and L.whiskers:
        _whiskers(st, host, face)
    st.close()
    return {"head": host.id, "body": st._id("body"), "Nh": host.n, "Nb": Nb, "blo_r": base, "M": host.m,
            "eye_r": face["round"], "eye_az": face["az"], "main": "main"}


def _whiskers(st: Spec, host: Host, eye: dict) -> None:
    """Two thin stitches on each cheek, across the blush."""
    r, az = eye["round"], eye["az"] + 20
    for i, (a, b) in enumerate(((1.0, 0.5), (2.3, 2.6))):
        st.face(type="stitch", on=host.id, points=[[round(r + a, 2), az], [round(r + b, 2), az + 18]], colour="dark",
                thickness_mm=round(0.012 * host.m * st.yarn["stitch_mm"] / math.pi, 2), mirror=True, id=f"whisker{i}")


def _trunk(st: Spec, sp: S.Species, host: Host, L: Look) -> None:
    """An elephant's trunk, swung to one side and up at its end, half a smile beside it, and big ears that stand out from
    the head with their light inside in front."""
    st.part("trunk", rounds=["mr 6", "9", "even 3", "10", "even 2", "12", "even 2", "14", "even 2", "16", "even 1", "18"],
            colour="main", end="open", stuff="medium", bend={"deg": 95, "at": 6, "over": 8, "toward": [-0.8, 0.8, 0.2]})
    r = host.down(L.eye_at * host.n, 2.6)
    st.place("trunk", on=host.id, at={"round": r, "az": 0}, dir=[-0.5, -0.6, 1], sink=1)
    r = host.down(r, 1.6)
    st.face(type="stitch", on=host.id, points=[[r, 22], [host.down(r, 0.7), 30], [host.down(r, 0.1), 39]], colour="dark",
            thickness_mm=1.0, id="mouth")
    st.colour("inner", sp.colours["inner"])
    m = m6(0.63 * host.m * L.ear_size, 18)
    st.part("ear", rounds=["mr 6", f"inc 6 to {m}", "even 1", str(m * 7 // 8), str(m * 3 // 4)], colour="main", end="open",
            stuff="none", dish=0.28, colours=[{"inner": True, "colour": "inner"}])
    st.place("ear", on=host.id, at={"round": round(0.42 * host.n, 1), "az": 100}, dir=[1.0, 0.05, -0.2], face=[0.35, 0.02, 1.0],
             attach="edge", mirror=True, sink=round(0.45 * m / 6 * st.yarn["round_mm"], 1))


# ---------------------------------------------------------------------------------------------------- the birds


def _wings(st: Spec, on: str, at: dict, c: int, rows: int, roll: float) -> None:
    """Flippers that lie on the sides: padded chain-oval appliques (a sewn-on cone sticks out like a fin)."""
    st.part("wing", rounds=[f"ch {c}", *(str(2 * c + 6 * k) for k in range(1, rows + 1))], colour="main", end="open")
    st.place("wing", on=on, at=at, applique=True, pad=4, mirror=True, roll=roll)


def bean(sp: Spec, sid: str, L: Look, B: int = 42, prefix: str = "", pos=None, pal: dict | None = None, yaw: float = 0.0,
         own_yarn: bool = False) -> dict:
    """One-piece bird (penguin): a ball that is white in front, with a point of white between its high eyes, a small beak and
    a smile, wings on its sides and flat feet."""
    st = sp.twin(prefix, own_yarn) if prefix else sp
    kind = species(sid, pal)
    for name in ("main", "light", "pad"):
        st.colour(name, kind.colours[name])
    # worked from the bottom: round 1 = the base, the crown is the last round
    B = m6(B, 24)
    small = B <= 30
    rounds = head_steps(B, max(1, round(B / 5) - 3) + (1 if small else 2))
    host = Host(st._id("body"), rounds, crown_at_start=False)
    ball = st.part("body", rounds=rounds, colour="main", end="closed", stuff="firm")
    _root(st, "body", pos, yaw)
    face = S.add_face(st, replace(kind, marks=[]), host, eye_from_top=L.eye_at * host.n, eye_az=L.eye_az, eye_mm=L.eye_mm,
                      highlight=L.eye_hl, blush=False, chin=not small)
    er, ea = face["round"], face["az"]
    down = lambda k: round(max(3.0, host.down(er, k * host.n)), 2)  # noqa: E731
    half = [[down(-0.11), 0.42 * ea], [down(-0.02), 0.8 * ea], [down(0.02), ea + 8], [down(0.1), ea + 20], [down(0.24), ea + 27],
            [down(0.9), ea + 27]]
    ball["colours"] = [{"shape": [[r, round(az, 1)] for r, az in half] + [[r, round(-az, 1)] for r, az in half[::-1]],
                        "colour": "light"}]
    if L.blush:                    # (on the white, under the outer edge of the eyes)
        st.colour("blush", "#f2978c")
        st.face(type="blush", on=host.id, at={"round": down(0.13), "az": round(ea + 11, 1)}, size_mm=round(1.25 * L.eye_mm, 1),
                colour="blush", mirror=True, strength=0.5)
    beak = next(p for p in st.parts if p["id"] == st._id("muzzle"))
    beak.update(rounds=["mr 4", "6", "8"] if small else ["mr 5", "8", "10", "even 1"], squash=0.35)
    # (a baby's wings are smaller and sit higher: long ones lifted it off its feet)
    _wings(st, "body", {"round": round(host.n * (0.56 if small else 0.5), 1), "az": 86}, max(4, B // 9), 1 if small else 2, -75)
    st.part("foot", rounds=["ch 3", "10" if small else "12", "even 1"], colour="pad", end="open", stuff="light", flatten=0.8)
    st.place("foot", on="body", at={"round": 4.0 if small else round(max(3.5, B / 6 - 2.8), 1), "az": 31}, dir=[0.20, -0.2, 1],
             mirror=True)
    st.close()
    return {"body": host.id, "head": host.id, "Nh": host.n, "Nb": host.n, "M": B, "eye_r": er, "main": "main"}


def duck(sp: Spec, L: Look, B: int = 48, H: int = 36, prefix: str = "", pos=None, pal: dict | None = None,
         yaw: float = 0.0, bonnet: str | None = None, own_yarn: bool = False) -> dict:
    """A sitting duck: a round body worked from the chest to a raised tail, a round head on its upper front, a wide flat
    bill, wings on the sides, flat orange feet and a bow on the crown."""
    st = sp.twin(prefix, own_yarn) if prefix else sp
    kind = species("duck", pal)
    for name in ("main", "pad"):
        st.colour(name, kind.colours[name])
    B, H = m6(B, 24), m6(H, 24)
    # from the chest: a ball that narrows to the tail
    if B <= 24:
        body = ["mr 6", "12", "18", "24", "even 3", "20", "16", "12", "9", "6"]
    else:
        body = ["mr 6", f"inc 6 to {B - 12}", f"inc 6 to {B} every 2", f"even {max(2, B // 9)}", f"dec 6 to {B - 12} every 2",
                "dec 6 to 24", "20", "16", "12", "9", "6"]
    Nb = n_rounds(body)
    st.part("body", rounds=body, colour="main", end="closed", stuff="firm")
    _root(st, "body", pos, yaw, axis=(0, 0.45, -1), front=(0, 1, 0.45))
    head = head_steps(H)
    host = Host(st._id("head"), head, crown_at_start=True)
    st.part("head", rounds=head, colour="main", end="closed", stuff="firm")
    st.place("head", on="body", at={"round": round(Nb * 0.3), "az": 0}, attach="end", dir=[0, 1, 0.12], sink=round(H * 0.17, 1),
             sink_dir="axis")
    S.add_face(st, kind, host, eye_from_top=0.48 * host.n, eye_az=L.eye_az, eye_mm=L.eye_mm, highlight=L.eye_hl, blush=L.blush,
               chin=False)
    # a broad flat bill that sticks out
    bill, w = next(p for p in st.parts if p["id"] == st._id("muzzle")), 18 if B > 30 else 12
    bill.pop("squash")
    bill.update(rounds=["ch 4", str(w), "even 2", str(w - 2), "even 1"], flatten=0.62)
    c = max(4, B // 10)
    st.part("wing", rounds=[f"ch {c}", str(2 * c + 6), str(2 * c + 12)], colour="main", end="open")
    st.place("wing", on="body", at={"round": round(Nb * 0.52), "az": 84}, applique=True, pad=4, along="parent", mirror=True)
    st.part("foot", rounds=["ch 3", "10" if B <= 30 else "12", "even 1"], colour="pad", end="open", stuff="light", flatten=0.85)
    st.place("foot", on="body", at={"round": round(Nb * 0.34), "az": 156}, dir=[0.22, -0.02, 1], mirror=True)
    if bonnet:
        st.colour("bonnet", bonnet)
        st.part("bow", preset="bow", where="head", colour="bonnet")
        st.place("bow", on="head")
    st.close()
    return {"body": st._id("body"), "head": host.id, "Nh": host.n, "Nb": Nb, "M": H, "main": "main"}
