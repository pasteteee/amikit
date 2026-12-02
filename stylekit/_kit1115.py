"""Shared builder for styles 11-15 (costume, jumbo, jellycat, family, classic).

One parametric "sitting animal" (head + open body + 4 limbs + species ears / muzzle / nose / tail) whose numbers
each style sets: head and body counts, sink, limb rounds and pose, eye size / height / spacing, ear kind, gauge.
A style module turns its preset (skill/styles.json) into a `Look` and calls `animal()`; the costume style adds a
worn hood, the family style a second, smaller animal as a second root.

Positions are in rounds counted from the crown (round 1 = magic ring at the top of the head), so every face item
follows the head when its counts change.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..rounds import counts

# --------------------------------------------------------------------------------------------- round generators


def n_rounds(steps) -> int:
    return len(counts(steps))


def m6(x: float, lo: int = 12) -> int:
    return max(lo, int(round(x / 6.0)) * 6)


def ball(M: int, even: int | None = None) -> list[str]:
    """Designer round head: last increases and first decreases every other round (never a box)."""
    M = m6(M, 24)
    e = max(1, round(M / 10)) if even is None else even
    a = M - 12
    return ["mr 6", f"inc 6 to {a}", f"inc 6 to {M} every 2", f"even {e}", f"dec 6 to {a} every 2", "dec 6 to 6"]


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
    return out


def limb(foot: int, leg: int, length: int, start: int = 6) -> list[str]:
    """Paw-shaped limb: widest at the start (hand / foot), a decrease, then the straight part to the seam."""
    out = [f"mr {start}"]
    n = start
    while n < foot:
        n = min(foot, n + 6)
        out.append(str(n))
    out.append("even 2")
    while n - 3 >= leg:
        n -= 3
        out.append(str(n))
    if n != leg:
        out.append(str(leg))
    out.append(f"even {length}")
    return out


def muzzle(W: int) -> list[str]:
    """Open muzzle ending at W stitches: a chain oval for wide muzzles, a magic ring for small ones."""
    W = max(10, int(W))
    if W >= 18:
        c = max(3, (W - 12) // 2)
        r1 = 2 * c
        out = [f"ch {c}"]
        n = r1
        while n + 6 <= W:
            n += 6
            out.append(str(n))
        if n != W:
            out.append(str(W))
        out.append("even 2")
        return out
    out = ["mr 6", "12" if W >= 12 else str(W)]
    if W > 12:
        out.append(str(W))
    out.append("even 1")
    return out


# ------------------------------------------------------------------------------------------------- species data

SPECIES = {
    # main, light (muzzle / belly / inner ear), accent (paw pads), nose
    "bear":  {"main": "#8b5a36", "light": "#e2c59b", "pad": "#e2c59b", "nose": "#2b1a14", "inner": "#e2c59b"},
    "bunny": {"main": "#ece3d4", "light": "#fbf6ee", "pad": "#f4c9cf", "nose": "#f09aa8", "inner": "#f4c0c8"},
    "cat":   {"main": "#a7a4a3", "light": "#f3eee8", "pad": "#f4c9cf", "nose": "#f09aa8", "inner": "#f4c0c8"},
    "dog":   {"main": "#d8b78f", "light": "#f6eee2", "pad": "#f6eee2", "nose": "#2b1a14", "inner": "#9a6b45",
              "ear": "#9a6b45"},
    "pig":   {"main": "#f5bcc6", "light": "#f7a8b6", "pad": "#f7a8b6", "nose": "#d9788b", "inner": "#f7a8b6"},
    "duck":  {"main": "#f7dc62", "light": "#fbe98f", "pad": "#f39a3c", "nose": "#f39a3c", "inner": "#f7dc62"},
    "frog":  {"main": "#8cc36a", "light": "#e6f1c8", "pad": "#e6f1c8", "nose": "#2b1a14", "inner": "#e6f1c8"},
    "shark": {"main": "#8b98a6", "light": "#f4f2ee", "pad": "#f4f2ee", "nose": "#2b1a14", "inner": "#f4f2ee"},
    "penguin": {"main": "#2f3e56", "light": "#f6f3ee", "pad": "#f39a3c", "nose": "#f39a3c", "inner": "#f6f3ee"},
    "elephant": {"main": "#a8aeb8", "light": "#c9ced6", "pad": "#c9ced6", "nose": "#2b1a14", "inner": "#f2c4cc"},
}


@dataclass
class Look:
    """The numbers a style sets. Defaults = the classic sitting animal (style 15)."""
    yarn: dict
    head: int = 60                 # head's widest count
    head_even: int | None = None
    body: int = 48                 # body's widest count
    body_even: int = 4
    body_top: int = 39             # open neck count
    body_kind: str = "open"        # open | pear
    body_blo: bool = True
    sink: float = 18.0             # head pressed into the body (mm, along the head's axis)
    head_tilt: float = 0.06        # head dir z (a little forward: face looks a bit down at the child)
    arm: list = field(default_factory=lambda: ["mr 6", "12", "15", "even 3", "12", "even 5", "10"])
    arm_round: float = -2.5        # body round (negative = from the neck)
    arm_az: float = 80
    arm_dir: tuple = (0.3, -1.0, 0.5)
    leg: list = field(default_factory=lambda: ["mr 6", "12", "18", "even 2", "15", "12", "even 7"])
    leg_mode: str = "forward"      # forward (sitting) | dangle (hanging from the bottom front) | none
    leg_round: float = 3.5
    leg_az: float = 34
    eye_mm: float = 9.0
    eye_frac: float = 0.44         # eye round / head rounds, from the crown
    eye_az: float = 26
    eye_hl: bool = True
    eye_sink: float = 0.45
    muzzle_rel: float = 0.4       # muzzle widest count / head count (0 = no muzzle)
    muzzle_frac: float = 0.6
    ear_kind: str | None = None    # override the species ear (lop for jellycat)
    ear_rel: float = 1.0           # ear size factor
    ear_len: int | None = None
    blush: bool = False
    pads: bool = True              # contrasting soles
    belly: bool = False
    tail: bool = True
    stuff_limbs: str = "medium"
    stuff_body: str = "firm"
    mouth: bool = True
    ear_stuff: str | None = None   # "light" = plump soft ears (chenille)
    ear_rounds: list | None = None  # explicit ear rounds (keeps the species' ear construction)


class Spec:
    """Accumulates parts, assembly entries and face items; ids get a prefix (a second animal: 'baby_')."""

    def __init__(self, base: dict):
        self.s = base
        self.s.setdefault("parts", [])
        self.s.setdefault("assembly", [])
        self.s.setdefault("face", [])

    def colour(self, name: str, hexv: str) -> str:
        self.s["colours"].setdefault(name, hexv)
        return name

    def part(self, **p) -> dict:
        self.s["parts"].append(p)
        return p

    def place(self, **e) -> dict:
        self.s["assembly"].append(e)
        return e

    def face(self, **f) -> dict:
        self.s["face"].append(f)
        return f


def _c(sp: Spec, species: str, key: str, prefix: str, pal: dict | None) -> str:
    """Colour name for a species colour key (palette overrides)."""
    d = dict(SPECIES[species])
    if pal:
        d.update(pal)
    name = f"{species}_{key}" if not pal else f"{prefix or 'p'}{species}_{key}"
    return sp.colour(name, d.get(key, d["main"]))


# --------------------------------------------------------------------------------------------------- the animal


def animal(sp: Spec, species: str, L: Look, prefix: str = "", pos=None, pal: dict | None = None,
           yaw: float = 0.0) -> dict:
    """Add one sitting animal to the spec. Returns the ids and numbers other code needs (head id, rounds...)."""
    P = prefix
    main = _c(sp, species, "main", P, pal)
    light = _c(sp, species, "light", P, pal)
    pad = _c(sp, species, "pad", P, pal)
    nose_c = _c(sp, species, "nose", P, pal)
    inner = _c(sp, species, "inner", P, pal)
    ear_c = _c(sp, species, "ear", P, pal) if "ear" in SPECIES[species] or (pal and "ear" in pal) else main
    dark = sp.colour("dark", "#2b1a14")

    # ---- body
    if L.body_kind == "pear":
        b_rounds = body_pear(L.body, L.body_even, L.body_top, L.body_blo)
    else:
        b_rounds = body_open(L.body, L.body_even, L.body_top, L.body_blo)
    Nb = n_rounds(b_rounds)
    body = sp.part(id=P + "body", rounds=b_rounds, colour=main, end="open", stuff=L.stuff_body)
    if L.belly:
        body["colours"] = [{"ellipse": {"center": [Nb * 0.5, 0], "radii": [Nb * 0.42, 48]}, "colour": light}]
    root = {"part": P + "body", "axis": [0, 1, 0]}
    if pos is not None:
        root["pos"] = list(pos)
    if yaw:
        import math
        root["front"] = [math.sin(math.radians(yaw)), 0, math.cos(math.radians(yaw))]
    sp.place(**root)

    # ---- head
    h_rounds = ball(L.head, L.head_even)
    Nh = n_rounds(h_rounds)
    sp.part(id=P + "head", rounds=h_rounds, colour=main, end="closed", stuff="firm")
    sp.place(part=P + "head", on=P + "body", at={"round": "end"}, attach="end",
             dir=[0, 1, L.head_tilt], sink=L.sink, sink_dir="axis")

    eye_r = round(L.eye_frac * Nh * 2) / 2
    neck = Nb - 0.55 * L.sink / float(L.yarn.get("round_mm", 3.6))   # body round just under the chin
    info = {"head": P + "head", "body": P + "body", "Nh": Nh, "Nb": Nb, "M": max(counts(h_rounds)), "neck": neck,
            "eye_r": eye_r, "main": main, "light": light}

    # ---- face: eyes
    sp.face(type="safety_eye", on=P + "head", at={"round": eye_r, "az": L.eye_az}, size_mm=L.eye_mm,
            mirror=True, highlight=L.eye_hl, sink=L.eye_sink)
    _species_face(sp, species, L, info, P, main, light, nose_c, inner, ear_c, dark)

    # ---- limbs
    arm_r = L.arm_round if L.arm_round > 0 else Nb + L.arm_round
    sp.part(id=P + "arm", rounds=list(L.arm), colour=main, end="open", stuff=L.stuff_limbs,
            colours=[{"rounds": [1, 2], "colour": pad}] if (L.pads and species not in ("bunny", "duck")) else [])
    sp.place(part=P + "arm", on=P + "body", at={"round": arm_r, "az": L.arm_az}, dir=list(L.arm_dir),
             mirror=True, seam="flat", avoid=True, contact=0.6)
    if L.leg_mode != "none":
        leg = sp.part(id=P + "leg", rounds=list(L.leg), colour=main, end="open", stuff=L.stuff_limbs)
        if L.pads:
            leg["colours"] = [{"rounds": [1, 2 if max(counts(L.leg)[:3]) <= 12 else 3], "colour": pad}]
        if L.leg_mode == "forward":
            sp.place(part=P + "leg", on=P + "body", at={"round": L.leg_round, "az": L.leg_az},
                     dir=[0.35, -0.08, 1], mirror=True, seam="flat", seam_line=[1, 0, 0])
        else:  # dangle: sewn at the front bottom edge, hanging down and a little forward
            sp.place(part=P + "leg", on=P + "body", at={"round": L.leg_round, "az": L.leg_az},
                     dir=[0.22, -0.3, 1], mirror=True, seam="flat", seam_line=[1, 0, 0])
    if L.tail:
        _tail(sp, species, info, P, main, light)
    return info


def _species_face(sp, species, L: Look, info, P, main, light, nose_c, inner, ear_c, dark):
    head, Nh, M, er = info["head"], info["Nh"], info["M"], info["eye_r"]
    kind = L.ear_kind
    # ---- ears
    if species == "bear" or (species in ("dog",) and kind == "round"):
        em = m6(0.32 * M * L.ear_rel, 12)
        ear = sp.part(id=P + "ear", preset="ear", kind="round", max=em, inner=light, colour=main)
        if L.ear_rounds:
            ear["rounds"] = list(L.ear_rounds)
        elif em < 18:    # the preset's smallest dish is 18 st: write a small dish explicitly (babies)
            ear["rounds"] = ["mr 6", str(em), "even 1", str(em - 1), str(em - 3)]
        sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.24 * 2) / 2, "az": 70}, mirror=True)
    elif species == "bunny":
        k = kind or "long"
        if k == "lop":
            ear = sp.part(id=P + "ear", preset="ear", kind="lop", max=int(0.36 * M * L.ear_rel),
                          length=L.ear_len or 26, inner=inner, colour=main)
            if L.ear_rounds:
                ear["rounds"] = list(L.ear_rounds)
            sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.2 * 2) / 2, "az": 52}, mirror=True)
        else:
            sp.part(id=P + "ear", preset="ear", kind="long", max=m6(0.3 * M * L.ear_rel, 12),
                    length=L.ear_len or 10, inner=inner, colour=main,
                    **({"stuff": L.ear_stuff} if L.ear_stuff else {}))
            sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.14 * 2) / 2, "az": 34},
                     dir=[0.3, 1, -0.08], mirror=True, seam="flat")
    elif species == "cat":
        sp.part(id=P + "ear", preset="ear", kind="pointed", max=int(0.3 * M * L.ear_rel), inner=inner, colour=main)
        sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.2 * 2) / 2, "az": 46},
                 dir=[0.5, 1, 0.1], mirror=True)
    elif species == "dog":
        k = kind or "floppy"
        if k == "fold":
            # a puppy ear sewn on the head's upper side and folded down over itself (a bent spoon, unstuffed)
            sp.part(id=P + "ear", preset="ear", kind="floppy", max=m6(0.3 * M * L.ear_rel, 12), length=4,
                    colour=ear_c, bend={"deg": 120, "at": 3, "over": 2, "toward": [0.15, -1, 0.15]})
            sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.2 * 2) / 2, "az": 66}, dir=[0.65, 1, 0.05],
                     mirror=True)
        elif k == "lop":
            ear = sp.part(id=P + "ear", preset="ear", kind="lop", max=int(0.36 * M * L.ear_rel),
                          length=L.ear_len or 22, colour=ear_c)
            if L.ear_rounds:
                ear["rounds"] = list(L.ear_rounds)
            # short ears are sewn lower on the side so they hang beside the cheeks, not across the crown
            at = {"round": round(Nh * (0.3 if L.ear_rounds else 0.2) * 2) / 2, "az": 76 if L.ear_rounds else 56}
            sp.place(part=P + "ear", on=head, at=at, mirror=True)
        else:
            sp.part(id=P + "ear", preset="ear", kind="floppy", max=m6(0.33 * M * L.ear_rel, 12),
                    length=L.ear_len or 3, hang=True, colour=ear_c)
            sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.26 * 2) / 2, "az": 68},
                     front=[0, -1, 0.45], mirror=True)
    elif species == "pig":
        sp.part(id=P + "ear", preset="ear", kind="pointed", max=int(0.26 * M * L.ear_rel), colour=main,
                bend={"deg": 55, "at": 4, "over": 2, "toward": [0, -0.3, 1]})
        sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.2 * 2) / 2, "az": 50},
                 dir=[0.6, 1, 0.15], mirror=True)
    elif species == "elephant":
        sp.part(id=P + "ear", preset="ear", kind="lop", max=int(0.5 * M * L.ear_rel),
                length=L.ear_len or 18, inner=inner, colour=main)
        sp.place(part=P + "ear", on=head, at={"round": round(Nh * 0.36 * 2) / 2, "az": 74}, mirror=True)
    elif species == "frog":
        bump = ["mr 6", "12", "18", "even 2", "15"]
        sp.part(id=P + "bump", rounds=bump, colour=main, end="open", stuff="firm")
        sp.place(part=P + "bump", on=head, at={"round": round(Nh * 0.2 * 2) / 2, "az": 30}, dir=[0.3, 1, 0.35],
                 mirror=True)

    # ---- muzzle / snout / bill
    mz = None
    if species == "pig":
        W = m6(0.3 * M, 12)
        sp.part(id=P + "snout", rounds=["mr 6", "12", str(W) if W > 12 else "12", f"blo {W}", "even 2"],
                colour=light, end="open", stuff="medium")
        sp.place(part=P + "snout", on=head, at={"round": er + 3, "az": 0}, dir=[0, -0.05, 1], sink=1)
        for s in (1, -1):
            sp.face(type="satin", on=P + "snout", at={"round": 1.6, "az": 90 * s}, width_mm=2.6, height_mm=4,
                    shape="oval", colour=nose_c, strands=7)
    elif species == "duck":
        sp.part(id=P + "bill", rounds=["ch 4", "14", "even 3", "12"], colour=nose_c, end="open", stuff="light",
                flatten=0.55)
        sp.place(part=P + "bill", on=head, at={"round": er + 2.5, "az": 0}, dir=[0, -0.05, 1], sink=1)
    elif species == "elephant":
        tr = ["mr 6", "9", "even 1", "12", "even 6", "15", "even 3"]
        sp.part(id=P + "trunk", rounds=tr, colour=main, end="open", stuff="medium",
                bend={"deg": 50, "at": 6, "over": 3, "toward": [0, 1, 0.4]})
        sp.place(part=P + "trunk", on=head, at={"round": er + 3, "az": 0}, dir=[0, -0.5, 1])
    elif L.muzzle_rel > 0 and species in ("bear", "dog", "bunny"):
        W = int(round(L.muzzle_rel * M * (0.8 if species == "bunny" else 1.0)))
        mrs = muzzle(W)
        sp.part(id=P + "muzzle", rounds=mrs, colour=light, end="open", stuff="light")
        mr = round(L.muzzle_frac * Nh * 2) / 2
        mr = max(mr, er + 2.0)
        sp.place(part=P + "muzzle", on=head, at={"round": mr, "az": 0}, dir=[0, -0.12, 1], sink=1)
        mz = P + "muzzle"
        nmz = n_rounds(mrs)
        nw = max(5.0, W * 0.32)
        if species == "dog":
            sp.face(type="safety_nose", on=mz, at={"round": 1.4, "az": 0}, size_mm=[nw * 1.15, nw * 0.8],
                    shape="oval")
        else:
            sp.face(type="satin", on=mz, at={"round": 1.2, "az": 0}, width_mm=nw, height_mm=nw * 0.68,
                    shape="oval" if species == "bear" else "triangle", colour=nose_c, strands=9)
        if L.mouth:
            # a short line from the nose and a small smile, kept off the muzzle's rim (a line on the rim reads as
            # a seam or a frown)
            rim = nmz - 1.2
            mid = min(2.3, rim - 0.5)
            sp.face(type="stitch", on=mz, points=[[1.5, 180], [mid, 180]], colour=dark, thickness_mm=1.2)
            sp.face(type="stitch", on=mz, points=[[min(mid + 0.5, rim), 152], [mid, 180], [min(mid + 0.5, rim), 208]],
                    colour=dark, thickness_mm=1.2)

    if mz is None and species in ("cat", "bunny", "frog", "shark"):
        nr = er + 1.5
        if species in ("cat", "bunny"):
            sp.face(type="satin", on=head, at={"round": nr, "az": 0}, width_mm=max(5, L.eye_mm * 0.7),
                    height_mm=max(3.5, L.eye_mm * 0.5), shape="triangle", colour=nose_c, strands=9)
            nr += 1.0
        if L.mouth:
            if species == "cat":
                sp.face(type="stitch", on=head, points=[[nr, -7], [nr + 0.6, -3.5], [nr, 0], [nr + 0.6, 3.5],
                                                         [nr, 7]], colour=dark, thickness_mm=1.2)
            else:
                sp.face(type="stitch", on=head, points=[[nr, -7], [nr + 0.5, -3.5], [nr + 0.7, 0],
                                                         [nr + 0.5, 3.5], [nr, 7]], colour=dark, thickness_mm=1.2)

    if L.blush:
        sp.face(type="blush", on=head, at={"round": er + 2, "az": L.eye_az + 16}, size_mm=L.eye_mm * 1.1,
                colour=sp.colour("blush", "#f39aa8"), mirror=True)
    if species == "cat":
        sp.face(type="stitch", on=head, points=[[er + 1.8, 34], [er + 1.4, 46]], colour=dark, thickness_mm=0.9,
                mirror=True)


def _tail(sp, species, info, P, main, light):
    body, Nb = info["body"], info["Nb"]
    if species in ("bear", "bunny", "pig", "duck"):
        if species == "pig":
            sp.part(id=P + "tail", cord={"length_mm": 40, "thickness_mm": 2.6, "curl_deg": 300, "link_mm": 3},
                    colour=main)
            sp.place(part=P + "tail", on=body, at={"round": 6, "az": 180}, dir=[0, 0.3, -1], toward=[0, 1, 0])
            return
        r = ["mr 6", "12", "even 2", "6"] if species != "bunny" else ["mr 6", "12", "18", "even 2", "12", "6"]
        sp.part(id=P + "tail", rounds=r, colour=light if species == "bunny" else main, end="closed", stuff="firm")
        sp.place(part=P + "tail", on=body, at={"round": 6, "az": 180}, attach="end", dir=[0, 0.2, -1], sink=3)
    elif species in ("cat", "dog"):
        r = ["mr 6", "9", "even 8"] if species == "cat" else ["mr 6", "9", "even 3"]
        sp.part(id=P + "tail", rounds=r, colour=main, end="open", stuff="light",
                bend={"deg": 60, "at": 5, "over": 3, "toward": [0, 1, 0]} if species == "cat" else None)
        if species == "dog":
            sp.s["parts"][-1].pop("bend")
        sp.place(part=P + "tail", on=body, at={"round": 6, "az": 180}, dir=[0.3, 0.4, -1])


def bean(sp: Spec, species: str, L: Look, B: int = 42, even: int = 8, prefix: str = "", pos=None,
         pal: dict | None = None) -> dict:
    """One-piece bean animal (penguin, chick, duck): the face on the body, tiny wings / arms, flat feet."""
    P = prefix
    main = _c(sp, species, "main", P, pal)
    light = _c(sp, species, "light", P, pal)
    nose_c = _c(sp, species, "nose", P, pal)
    pad = _c(sp, species, "pad", P, pal)
    dark = sp.colour("dark", "#2b1a14")
    B = m6(B, 24)
    r = ["mr 6", f"inc 6 to {B - 12}", f"inc 6 to {B} every 2", f"blo {B}", f"even {even}",
         f"dec 6 to {B - 12} every 2", "dec 6 to 6"]
    N = n_rounds(r)
    # worked from the bottom: round 1 = the base, the crown is the last round
    er = round((1 - L.eye_frac * 0.62) * N * 2) / 2
    body = sp.part(id=P + "body", rounds=r, colour=main, end="closed", stuff="firm")
    if L.belly:
        body["colours"] = [{"ellipse": {"center": [N * 0.36, 0], "radii": [N * 0.34, 62]}, "colour": light}]
    root = {"part": P + "body", "axis": [0, 1, 0]}
    if pos is not None:
        root["pos"] = list(pos)
    sp.place(**root)
    sp.face(type="safety_eye", on=P + "body", at={"round": er, "az": L.eye_az}, size_mm=L.eye_mm, mirror=True,
            highlight=L.eye_hl, sink=L.eye_sink)
    if species == "duck":
        w = 14 if B >= 42 else 10
        sp.part(id=P + "beak", rounds=["ch 3", str(w), "even 2", str(w - 2)], colour=nose_c, end="open",
                stuff="light", flatten=0.55)
        sp.place(part=P + "beak", on=P + "body", at={"round": er - 1.8, "az": 0}, dir=[0, -0.1, 1], sink=1)
    elif species == "penguin":
        sp.part(id=P + "beak", rounds=["mr 4", "8", "10", "even 1"], colour=nose_c, end="open", stuff="light",
                squash=0.5)
        sp.place(part=P + "beak", on=P + "body", at={"round": er - 1.5, "az": 0}, dir=[0, -0.15, 1], sink=1)
    # flippers lie on the sides: padded chain-oval appliques (a sewn-on cone sticks out like a fin)
    c = max(4, B // 9)
    sp.part(id=P + "wing", rounds=[f"ch {c}", str(2 * c + 6), str(2 * c + 12)], colour=main, end="open")
    sp.place(part=P + "wing", on=P + "body", at={"round": round(N * 0.5 * 2) / 2, "az": 86}, applique=True, pad=4,
             mirror=True, roll=-75)
    sp.part(id=P + "foot", rounds=["ch 3", "12", "even 1"], colour=pad, end="open", stuff="none", flatten=0.8)
    sp.place(part=P + "foot", on=P + "body", at={"round": 2.5, "az": 22}, dir=[0.15, -0.2, 1], mirror=True)
    if L.blush:
        sp.face(type="blush", on=P + "body", at={"round": er - 2, "az": L.eye_az + 18}, size_mm=L.eye_mm,
                colour=sp.colour("blush", "#f39aa8"), mirror=True)
    return {"body": P + "body", "head": P + "body", "Nh": N, "Nb": N, "M": B, "eye_r": er, "main": main,
            "light": light, "neck": N * 0.6}


def duck(sp: Spec, L: Look, B: int = 48, H: int = 36, prefix: str = "", pos=None, pal: dict | None = None,
         yaw: float = 0.0, bonnet: str | None = None) -> dict:
    """A sitting duck: a teardrop body (round at the front, a raised tail point behind), a round head on its
    upper front, a wide flat bill, flat wings on the sides, flat orange feet."""
    import math
    P = prefix
    main = _c(sp, "duck", "main", P, pal)
    bill = _c(sp, "duck", "nose", P, pal)
    feet = _c(sp, "duck", "pad", P, pal)
    B, H = m6(B, 24), m6(H, 24)
    # body worked from the tail: a cone that opens into a round front, closed at the chest
    body = ["mr 6", "9", "12", "15", "18", f"inc 6 to {B - 12}", f"inc 6 to {B} every 2", f"even {max(2, B // 12)}",
            f"dec 6 to {B - 12} every 2", "dec 6 to 6"]
    Nb = n_rounds(body)
    sp.part(id=P + "body", rounds=body, colour=main, end="closed", stuff="firm", flatten=0.12)
    root = {"part": P + "body", "axis": [0, 0.42, 1], "front": [0, 1, -0.42]}
    if pos is not None:
        root["pos"] = list(pos)
    if yaw:
        y = math.radians(yaw)
        root["axis"] = [round(math.sin(y), 3), 0.42, round(math.cos(y), 3)]
    sp.place(**root)
    head = ball(H, max(1, H // 12))
    Nh = n_rounds(head)
    sp.part(id=P + "head", rounds=head, colour=main, end="closed", stuff="firm")
    sp.place(part=P + "head", on=P + "body", at={"round": round(Nb * 0.72), "az": 0}, attach="end",
             dir=[0, 1, 0.12], sink=H * 0.33, sink_dir="axis")
    er = round(Nh * 0.47 * 2) / 2
    sp.face(type="safety_eye", on=P + "head", at={"round": er, "az": 30}, size_mm=L.eye_mm, mirror=True,
            highlight=True, sink=L.eye_sink)
    w = m6(H * 0.42, 12)
    sp.part(id=P + "bill", rounds=["ch 4", str(w), "even 2", str(w - 2), "even 1"], colour=bill, end="open",
            stuff="light", flatten=0.62)
    sp.place(part=P + "bill", on=P + "head", at={"round": er + 2.5, "az": 0}, dir=[0, -0.12, 1], sink=1)
    # wings lie on the sides: padded chain-oval appliques, the long axis along the body
    c = max(4, B // 10)
    sp.part(id=P + "wing", rounds=[f"ch {c}", str(2 * c + 6), str(2 * c + 12)], colour=main, end="open")
    sp.place(part=P + "wing", on=P + "body", at={"round": round(Nb * 0.5), "az": 92}, applique=True, pad=4,
             along="parent", mirror=True)
    sp.part(id=P + "foot", rounds=["ch 3", "12", "even 1"], colour=feet, end="open", stuff="none", flatten=0.85)
    sp.place(part=P + "foot", on=P + "body", at={"round": round(Nb * 0.8), "az": 160}, dir=[0.25, -0.35, 1],
             mirror=True)
    if L.blush:
        sp.face(type="blush", on=P + "head", at={"round": er + 2, "az": 48}, size_mm=L.eye_mm, mirror=True,
                colour=sp.colour("blush", "#f39aa8"))
    if bonnet:
        col = sp.colour(P + "bonnet", bonnet)
        sp.part(id=P + "bow", flat={"width_st": 8, "rows": 4}, colour=col, pinch=0.85)
        sp.place(part=P + "bow", on=P + "head", at={"round": 3, "az": 40}, lift=1.5, roll=20)
    return {"body": P + "body", "head": P + "head", "Nh": Nh, "Nb": Nb, "M": H, "eye_r": er, "main": main}


def classic_look(yarn: dict, **kw) -> Look:
    return replace(Look(yarn=yarn), **kw)
