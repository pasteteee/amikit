"""Species: what turns a style's body plan into a cat, a bunny, a bear... Ears, muzzle / nose / mouth, colours,
tail and one iconic cue. Every feature is placed relative to a Host (the piece that carries the face), so the
same species works on a 5 cm keychain head, a 60-st chibi head or a mochi ball."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..presets import EAR_MAX_REL
from ..rounds import counts


@dataclass
class Species:
    id: str
    subject: str
    title: str
    colours: dict                    # main, light (muzzle/belly), inner (ear), nose, dark (accents) + extras
    ear: str                         # pointed | round | long | lop | floppy | pig | cow | frog | none
    ear_size: float = 1.0
    muzzle: str = "none"             # none | bear | pig | cow
    nose: str = "tri"                # tri (pink triangle) | oval (black oval) | none
    mouth: str = "w"                 # w | u | none
    tail: str = "none"               # tube | pom | ball | curl | fluffy | none
    marks: list = field(default_factory=list)   # belly | panda | cow_spots | fox_face | tabby | ear_tips
    eye_lift: float = 0.0            # eyes this share of the host's rounds higher (a big muzzle under them)


PALETTE = {
    "cat": dict(main="#f6f2ec", light="#ffffff", inner="#f8adb9", nose="#f28a9b", dark="#5a4a46"),
    "bunny": dict(main="#f4ebe0", light="#fffaf3", inner="#f9b9c1", nose="#f28a9b", dark="#5a4040"),
    "bear": dict(main="#b07a50", light="#f1dfc6", inner="#f1dfc6", nose="#3a2a24", dark="#3a2a24"),
    "dog": dict(main="#d9b489", light="#fbf3e8", inner="#8a5a3a", nose="#4a2e22", dark="#6b4228"),
    "pig": dict(main="#f6b8bf", light="#ee9ca8", inner="#ee9ca8", nose="#b5586a", dark="#5a3040"),
    "cow": dict(main="#fbfaf7", light="#ffc2cf", inner="#ffc2cf", nose="#d9708c", dark="#2f2c34",
                horn="#f2e2b8"),
    "frog": dict(main="#92c873", light="#f0f3cf", inner="#92c873", nose="#4a7a32", dark="#34492a"),
    "fox": dict(main="#f08a3c", light="#fff6ea", inner="#fff6ea", nose="#2f2420", dark="#3a2a24"),
    "panda": dict(main="#fbfaf7", light="#fbfaf7", inner="#2f2c34", nose="#2f2c34", dark="#2f2c34"),
    "duck": dict(main="#f7d660", light="#fff2b5", inner="#f7d660", nose="#f28c38", dark="#4a3828",
                 blush="#ee8aa2"),
    "penguin": dict(main="#435a78", light="#faf8f4", inner="#faf8f4", nose="#f2993c", dark="#2c3445"),
    "koala": dict(main="#aaa8ab", light="#f5f3ef", inner="#f5f3ef", nose="#2b2a2e", dark="#2f3138"),
    "mouse": dict(main="#bdb7be", light="#f7f4f6", inner="#f4a6b4", nose="#ee8698", dark="#4a424d"),
    "capybara": dict(main="#c49a6c", light="#8f6241", inner="#8f6241", nose="#2a1912", dark="#3e271b"),
    "dino": dict(main="#86cba6", light="#f5e6a6", inner="#f2b24a", nose="#487556", dark="#35513f",
                 spike="#f2b24a"),
    "sloth": dict(main="#a58c72", light="#f1e3cc", inner="#a58c72", nose="#3a2a24", dark="#6b4a35"),
    "hedgehog": dict(main="#8a6246", light="#f3dfc2", inner="#f3dfc2", nose="#3a2a24", dark="#4a3226",
                     spike="#e9d3ae"),
    "axolotl": dict(main="#fbd3da", light="#fff1f0", inner="#fbd3da", nose="#e87f9a", dark="#5a3040",
                    gill="#e87c9f"),
    "highland": dict(main="#c47a3f", light="#f2d3b3", inner="#f2d3b3", nose="#8a5038", dark="#a86230",
                     horn="#f2e2b8", hair="#d58f52"),
    "strawberrycow": dict(main="#f7a9bc", light="#fff6ee", inner="#fff6ee", nose="#c2456a", dark="#fff6ee",
                          horn="#fff6ee", leaf="#7dbb6a"),
}

SPECIES = {
    "cat": Species("cat", "cat", "Cat", PALETTE["cat"], "pointed", 1.05, "none", "tri", "w", "tube"),
    "bunny": Species("bunny", "bunny", "Bunny", PALETTE["bunny"], "long", 1.0, "none", "tri", "u", "pom"),
    "bear": Species("bear", "bear", "Bear", PALETTE["bear"], "round", 1.0, "bear", "oval", "u", "ball"),
    "dog": Species("dog", "dog", "Puppy", PALETTE["dog"], "floppy", 1.0, "bear", "oval", "u", "tube"),
    "pig": Species("pig", "pig", "Piglet", PALETTE["pig"], "pig", 1.0, "pig", "none", "u", "curl"),
    "cow": Species("cow", "cow", "Cow", PALETTE["cow"], "cow", 1.0, "cow", "none", "none", "tube", ["cow_spots"], 0.11),
    "frog": Species("frog", "frog", "Frog", PALETTE["frog"], "frog", 1.0, "none", "none", "u", "none", ["belly"]),
    "fox": Species("fox", "fox", "Fox", PALETTE["fox"], "pointed", 1.05, "none", "oval", "w", "fluffy",
                   ["fox_face", "ear_tips"]),
    "greycat": Species("greycat", "grey cat", "Grey Cat",
                       dict(main="#8f8b94", light="#f4f1ec", inner="#f8adb9", nose="#f28a9b", dark="#3a3640"),
                       "pointed", 1.25, "none", "tri", "w", "tube"),
    "blackcat": Species("blackcat", "black cat", "Black Cat",
                        dict(main="#34313a", light="#f4f1ec", inner="#f8adb9", nose="#f28a9b", dark="#f4f1ec"),
                        "pointed", 1.25, "none", "tri", "w", "tube"),
    "panda": Species("panda", "panda", "Panda", PALETTE["panda"], "round", 1.0, "bear", "oval", "u", "ball",
                     ["panda"]),
    "duck": Species("duck", "duck", "Duckling", PALETTE["duck"], "none", 1.0, "bill", "none", "none", "ball",
                    ["belly"]),
    "penguin": Species("penguin", "penguin", "Penguin", PALETTE["penguin"], "none", 1.0, "bill", "none", "none", "ball",
                       ["belly", "penguin_face"]),
    "koala": Species("koala", "koala", "Koala", PALETTE["koala"], "koala", 1.0, "none", "koala", "u", "ball",
                     ["belly"]),
    "mouse": Species("mouse", "mouse", "Mouse", PALETTE["mouse"], "round", 1.15, "none", "tri", "w", "tube",
                     ["belly"]),
    "capybara": Species("capybara", "capybara", "Capybara", PALETTE["capybara"], "round", 0.42, "cow", "none", "none",
                        "none", ["big_muzzle"], 0.08),
    "dino": Species("dino", "dino", "Dinosaur", PALETTE["dino"], "dino", 1.0, "none", "none", "u", "tube",
                    ["belly"]),
    "sloth": Species("sloth", "sloth", "Sloth", PALETTE["sloth"], "none", 1.0, "none", "koala", "u", "none",
                     ["belly", "sloth_face"]),
    "hedgehog": Species("hedgehog", "hedgehog", "Hedgehog", PALETTE["hedgehog"], "hedgehog", 0.6, "none", "oval", "u",
                        "none", ["belly", "hedgehog_face"]),
    "axolotl": Species("axolotl", "axolotl", "Axolotl", PALETTE["axolotl"], "axolotl", 1.0, "none", "none", "u",
                       "tube", ["belly"]),
    "highland": Species("highland", "highland cow", "Highland Cow", PALETTE["highland"], "cow", 1.0, "cow", "none",
                        "none", "tube", ["fringe", "big_muzzle"], 0.06),
    "strawberrycow": Species("strawberrycow", "strawberry cow", "Strawberry Cow", PALETTE["strawberrycow"], "cow", 1.0,
                             "cow", "none", "none", "tube", ["cow_spots", "leaf_cap"], 0.11),
}


def get(sid, colours=None) -> Species:
    s = SPECIES[sid]
    if colours:
        s = Species(**{**s.__dict__, "colours": {**s.colours, **colours}})
    return s


def _ear_max(kind, M, size):
    return max(6, int(round(EAR_MAX_REL.get(kind, 0.33) * M * size)))


# ------------------------------------------------------------------------------------------------ features
def ear_round(host, ear_max, lo, k=2.3):
    """Rounds below the crown for an ear of `ear_max` stitches: low enough that the round there is k x the ear's
    opening, so a pair of ears never meets over the crown (a big cone on a small head), but not past `lo`."""
    c = counts(host.steps)
    if not host.crown_at_start:
        c = c[::-1]
    for i, n in enumerate(c):
        if n >= k * ear_max:
            return max(lo, i + 1.0)
    return max(lo, 0.3 * len(c))


def dish_rounds(M, share):
    """The rounds of a round ear that ends up `share` of a head of M stitches wide (every round makes it 0.08 of a
    head of 60 wider): increases, a straight round and the rim drawn in; and how many rounds of it show from its middle to
    its edge."""
    m = max(12, 3 * int(round((1.25 * share * M - 12) / 3)))
    if M < 30 and 1.25 * share * M < 12:                      # (on a head the size of a walnut two rounds are an ear)
        return ["mr 6", "12"], 2.2
    return ["mr 6", f"inc 6 to {m - m % 6}"] + ([str(m)] if m % 6 else []) + ["even 1", str(m - max(2, m // 6))], m / 6 + 1.2


def round_tip(w):
    """The first rounds of an ear pressed flat, `w` stitches round, that ends in a half circle: a magic ring, then in every
    round as many as the circle is wide there (a disc of 6 a round has square shoulders when it lies flat)."""
    deep = w / 3.6                                # (the circle's radius in rounds)
    out = [6]
    while out[-1] < w:
        k = min(1.0, len(out) / deep)
        out.append(min(w, 2 * out[-1], max(out[-1] + 1, int(round(w * math.sqrt(1.0 - (1.0 - k) ** 2))))))
    return ["mr 6"] + [str(n) for n in out[1:]]


def _ear_disc(st, sp, reach):
    """The light middle of a round ear that is `reach` rounds from its middle to its edge, a good half of it: a disc of its
    own, sewn on."""
    st.colour("inner", sp.colours["inner"])
    k = int(round((0.5 if sp.ear == "koala" else 0.57) * reach))
    st.part("inner_ear", rounds=["mr 6", f"inc 6 to {6 * k}"] if k > 1 else ["mr 7"], colour="inner", end="open", stuff="none")
    st.place("inner_ear", on="ear", at={"round": "start"}, applique=True, mirror=True, lift=0.6)


def _lining(st, w, tip, n):
    """The light inside of a long flat ear, `w` stitches round and `n` rounds long with a tip of `tip`: an oval worked round
    a chain and sewn on, a rim of the ear all round it. (Worked into the ear in the second colour its edges were stairs.)"""
    sw, rh = st.yarn["stitch_mm"], st.yarn["round_mm"]
    rows = 2 if w >= 20 else 1
    top, low = 0.7 * tip + 1.0, 0.84 * n
    c = max(4, int(round(((low - top) - 2 * rows) * rh / sw)) + 2)
    st.part("inner_ear", rounds=[f"ch {c}"] + [str(2 * c + 2 + 6 * i) for i in range(rows)], colour="inner", end="open", stuff="none")
    st.place("inner_ear", on="ear", at={"round": round((top + low) / 2 + 0.5, 1), "az": 0}, applique=True, mirror=True, lift=0.6,
             roll=90)


def pig_ear(M, size=1.0):
    """The piece and the seam of a pig's ear on a head of M stitches: a broad soft triangle that leans out of the head's upper
    corner, hollow in front (a little one is pressed flat)."""
    w = max(12, int(round(0.38 * M * size)))
    piece = {"rounds": ["mr 6", *(str(n) for n in range(9, w - 1, 3)), str(w), "even 1"], "end": "open", "stuff": "light",
             **({"flatten": 0.45} if M < 48 else {"spoon": 0.45, "cup": 0.6})}
    return piece, {"dir": [0.7, 0.8, 0.1], "front": [0.3, 0.0, 1]}


# An axolotl's gills, three on each side, fanned out from the crown to the cheek: how far down the head each is sewn, and its way.
GILLS = ((0.205, (0.62, 0.85, -0.12)), (0.385, (0.95, 0.38, -0.15)), (0.565, (1, -0.18, -0.15)))


def gill(M, size=1.0):
    """The rounds of an axolotl's gill on a head of M stitches: a plump leaf with a round tip and a narrower foot."""
    wide = max(6, 2 * round(0.1 * M * size))
    long = max(6, round(0.15 * M * size) + 1)
    tip, near, foot = (max(5, 2 * round(0.5 * share * wide)) for share in (0.75, 0.8, 0.6))
    return [f"mr {min(6, tip)}", str(tip), str(wide), f"even {long - 5}", str(near), str(foot)]


def add_ears(st, sp: Species, host, size=1.0, spread=1.0, colour=None, inner=True):
    """Ears on the host's crown. `spread` scales the az (1 = species default)."""
    M, N = host.m, host.n
    c = colour or "main"
    st.colour("main", sp.colours["main"]); st.colour("inner", sp.colours["inner"])
    k = sp.ear
    sz = size * sp.ear_size
    inner_c = "inner" if inner else None
    if k == "none":
        return
    if k == "pointed":
        # a flat triangle that looks to the front, its light inside a rim short of both edges (on a little one a stitch)
        em, small = _ear_max("pointed", M, sz), M < 48
        if small:
            em = max(11, int(round(0.8 * em)))
        k = max(5, int(round((0.13 if small else 0.145) * M * sz)))
        steps = [int(round(4 + small + (em - 4 - small) * i / (k - 2))) for i in range(k - 1)]
        ep = st.part("ear", colour=c, end="open", stuff="light", flatten=0.45,
                     rounds=[f"mr {steps[0]}", *(str(n) for n in steps[1:]), "even 1"])
        if inner_c:
            inside = {"width": 0.6} if small else {"width": 0.45, "margin_st": 2, "from": 4}
            ep["colours"] = [{"inner": True, "colour": inner_c, **inside}]
        st.place("ear", on=host.id, at={"round": host.r(min(0.32 * N, ear_round(host, em, 0.12 * N + 0.6))), "az": 52 * spread},
                 dir=[0.54, 0.96, 0.10], front=[0.1, 0, 1], seat="curve", mirror=True, sink=(1.5 if small else 2.5))
        if "ear_tips" in sp.marks:
            st.colour("dark", sp.colours["dark"])
            ep.setdefault("colours", []).append({"id": "ear_tips", "rounds": [1, 2 if small else 3], "colour": "dark"})
    elif k == "pig":
        piece, seam = pig_ear(M, sz)
        st.part("ear", colour=c, **piece)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.27 * N)), "az": 62 * spread}, **seam, mirror=True)
    elif k == "fold":
        # a pig's big soft leaves with a rounded tip, hollow in front
        w = max(14, int(round(0.44 * M * sz)))
        big = w >= 20                                         # (little ones stand up, nearer to the crown)
        leaf = ["mr 6"] + [str(n) for n in range(12, w - 3, 6)] + [str(w - 2), str(w)] + (["even 2", str(w - 2)] if big else ["even 1"])
        st.part("ear", colour=c, rounds=leaf, end="open", stuff="light", spoon=0.5, cup=1.0)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, (0.27 if big else 0.22) * N)), "az": (64 if big else 50) * spread},
                 dir=[0.75, 0.8, 0.05] if big else [0.5, 1.0, -0.1], front=[0.2, -0.05, 1] if big else [0.25, 0.15, 1],
                 mirror=True, **({"seat": "curve"} if big else {}))
    elif k == "koala":
        # big round ears at the upper corners of the head, facing the front, with a white disc in each
        rounds, reach = dish_rounds(M, 0.54 * sz)
        st.part("ear", colour=c, preset="ear", kind="round", rounds=rounds)
        st.place("ear", on=host.id, at={"round": host.r(max(3.5, 0.27 * N)), "az": min(80.0, 72 * spread)},
                 dir=[0.86, 0.72, 0.0], face=[0.12, 0.06, 1.0], mirror=True)
        if inner:
            _ear_disc(st, sp, reach)
    elif k == "round":
        if sz < 0.5:                                  # tiny button ears (capybara)
            st.part("ear", rounds=["mr 6", "9", "even 1"] if M >= 48 else ["mr 5", "7", "even 1"], colour=c, end="open",
                    stuff="none", flatten=0.5)
            st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.22 * N)), "az": 62 * spread},
                     dir=[0.6, 0.95, 0.0], mirror=True)
            return
        rounds, reach = dish_rounds(M, 0.39 * sz)
        panda = "panda" in sp.marks
        if panda:
            st.colour("dark", sp.colours["dark"])
        st.part("ear", colour="dark" if panda else c, preset="ear", kind="round", rounds=rounds)
        st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.24 * N)), "az": 68 * spread},
                 dir=[0.68, 0.95, 0.0], mirror=True)
        if inner and not panda:
            _ear_disc(st, sp, reach)
    elif k == "long":
        # flat leaves: broadest a third below their round tip, then a stitch less every other round down to the head
        w = max(9, int(round(0.3 * M * max(1.0, sz))))
        lo = max(7, int(round(0.66 * w)))
        rounds = round_tip(w)
        tip = len(rounds)
        narrower = [x for n in range(w - 1, lo, -1) for x in (str(n), "even 1")] + [str(lo)]
        plain = int(round(0.33 * M * sz)) - tip - len(narrower)
        while plain < 2 and "even 1" in narrower:             # (a short one narrows faster)
            narrower.remove("even 1")
            plain += 1
        rounds += [f"even {max(1, plain)}"] + narrower
        st.part("ear", colour=c, rounds=rounds, end="open", stuff="none", flatten=0.8)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.13 * N + 0.8)), "az": (42 if M >= 48 else 66) * spread},
                 dir=[0.34, 1, -0.05], mirror=True, sink=1)
        if inner_c:
            _lining(st, w, tip, len(counts(rounds)))
    elif k in ("floppy", "lop"):
        # soft flaps out of the head's upper corners, then down beside the face, their broad side to the front (hanging flat
        # along the cheeks they were two edges, and straight out two wings): a puppy's are half as long as the head is wide
        # and dark, a lop's hang down to the shoulders and show their light inside
        lop = k == "lop"
        flap = c if lop else colour or ("ear" if "ear" in sp.colours else "dark")
        w = max(11, int(round(0.27 * M * sz)))
        if M < 48 and not lop:                                # (on a little head two thin straps)
            w = max(8, int(round(0.23 * M * sz)))
        lo = max(9, int(round(0.63 * w))) if w >= 11 else w - 1
        rounds = round_tip(w) if lop else ["mr 6"] + [str(n) for n in range(12, w, 6)] + [str(w)]
        n = max(len(rounds) + 5, int(round((1.9 * (5.5 + M / 8) if lop else 0.28 * M) * sz)))
        plain = n - len(rounds) - 2
        rounds += [f"even {plain - plain // 3}", str((w + lo) // 2), f"even {plain // 3}", str(lo)] if lop else [
            f"even {plain}", str((w + lo) // 2), str(lo)]
        if flap in sp.colours:
            st.colour(flap, sp.colours[flap])
        ep = st.part("ear", colour=flap, rounds=rounds, end="open", stuff="light", flatten=0.4,
                     bend={"deg": 60, "at": n - 5, "over": 4, "toward": [0, -1, 0]})
        if lop and inner_c:
            ep["colours"] = [{"inner": True, "colour": inner_c, "from": 3, "width": 0.45}]
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.175 * N)), "az": 74 * spread}, dir=[0.95, -0.3, 0.16],
                 front=[0.1, 0.1, 1], seat="curve", mirror=True, sink=round(0.5 * st.yarn["stitch_mm"], 1))
    elif k == "hound":
        # a big puppy's: long dark flaps from the top of the head straight down along its cheeks
        flap = colour or ("ear" if "ear" in sp.colours else "dark")
        if flap in sp.colours:
            st.colour(flap, sp.colours[flap])
        w = max(11, int(round(0.31 * M * sz)))
        plain = max(4, int(round(0.2 * M * sz)))
        rounds = round_tip(w) + [f"even {plain}", str(w - 1), "even 1", str(w - 2), str(w - 3)]
        st.part("ear", colour=flap, rounds=rounds, end="open", stuff="light", flatten=0.55,
                bend={"deg": 85, "at": len(round_tip(w)) + plain + 1, "over": 4, "toward": [0, -1, 0]})
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.18 * N)), "az": 80 * spread}, dir=[0.95, 0.1, 0.05], mirror=True)
    elif k == "cow":
        st.colour("horn", sp.colours["horn"]); st.colour("dark", sp.colours["dark"])
        big = "fringe" in sp.marks
        hl = max(1, int(round(N * (0.24 if big else 0.08))))
        if big:
            st.part("ear", colour="dark", preset="ear", kind="floppy", max=_ear_max("floppy", M, 0.8 * sz),
                    length=max(1, int(round(N * 0.08))), inner="inner")
            st.place("ear", on=host.id, at={"round": host.r(0.36 * N), "az": 76 * spread}, dir=[1, 0.12, 0.0],
                     front=[0, -0.2, 1], mirror=True)
        else:
            # leaves that stick out of the sides of the head under the horns (up on the crown they were a mouse's)
            w = max(8, int(round(0.105 * M * sz)) * 2)
            leaf = ["mr 4", *(str(n) for n in range(6, w + 1, 2)), f"even {max(1, int(round(M / 30)))}", str(w - 2)]
            st.part("ear", colour=c if "leaf_cap" in sp.marks else "dark", rounds=leaf, end="open", stuff="none", flatten=0.75,
                    colours=[{"inner": True, "colour": "inner"}])
            st.place("ear", on=host.id, at={"round": host.r(max(2.8, 0.33 * N)), "az": 84 * spread}, dir=[1, -0.05, 0.25],
                     front=[0, 0.3, 1], seam="flat", mirror=True)
        horn = dict(rounds=["mr 4", "6", f"even {hl}"], colour="horn", end="open", stuff="firm")
        if big:
            horn.update(rounds=["mr 4", "6", "even 1", "8", f"even {hl}"],
                        bend={"deg": 55, "at": 3, "over": 3, "toward": [0, 1, 0.1]})
        if "leaf_cap" not in sp.marks:       # the strawberry cow wears leaves where the horns would be
            st.part("horn", **horn)
            st.place("horn", on=host.id, at={"round": host.r(max(2.2, 0.12 * N)), "az": 40 * spread},
                     dir=[1, 0.35, 0] if big else [0.45, 1, 0], mirror=True)
    elif k == "frog":
        # eye bumps: half balls on the crown scaled proportionally to M so chibi eyes fit cleanly inside
        b = max(12, int(round(0.32 * M * sz / 6.0)) * 6)
        b_steps = ["mr 6", "12", "even 2", "9"] if b <= 12 else [
            "mr 6", f"inc 6 to {b}", "even 2", str(b - 3), str(b - 6)]
        tiny = M < 30                                         # (on a head of 24 stitches two of 12 grow into one)
        if tiny:
            b_steps = ["mr 6", "9", "even 2"]
        st.part("bump", rounds=b_steps, colour=c, end="open", stuff="firm")
        st.place("bump", on=host.id, at={"round": host.r(max(2.2, 0.18 * N)), "az": (56 if tiny else 34) * spread},
                 dir=[0.5 if tiny else 0.32, 1, 0.35], mirror=True)
    elif k == "dino":
        # cute dorsal crest spikes along the crown and back of head
        st.colour("spike", sp.colours.get("spike", "#f2b24a"))
        sp_steps = ["mr 4", "6", "8", "10"] if M < 42 else ["mr 4", "6", "8", "10", "12"]
        st.part("spike", rounds=sp_steps, colour="spike", end="open", stuff="firm", squash=0.6)
        for i, (rf, az) in enumerate([(0.07, 0), (0.17, 180), (0.36, 180)]):
            st.place("spike", on=host.id, name=f"spike{i}", at={"round": host.r(max(1.2, rf * N)), "az": az}, sink=1.2)
    elif k == "hedgehog":
        # small round ears at the edge of the face; the brown stitches round it and down the back are worked with a
        # strand of fur yarn, its hair rolled into little points with light tips
        rm = 9 if M < 42 else 12
        st.part("ear", rounds=["mr 6", str(rm), "even 1"], colour="light", end="open", stuff="none", flatten=0.5)
        st.colour("light", sp.colours["light"])
        st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.30 * N)), "az": 62 * spread},
                 dir=[0.7, 0.8, 0.25], mirror=True)
        st.colour("spike", sp.colours["spike"])
        for p in st.parts:
            if p["id"] in (host.id, "body"):
                p["fluff"] = {"amount": 1.0, "length_mm": round(0.04 * M * st.yarn["stitch_mm"], 1), "only": [c],
                              "lift": 0.95, "droop": 0.0, "density": 0.3, "spiky": 1.0, "tips": "spike"}
    elif k == "axolotl":
        st.colour("gill", sp.colours["gill"])
        st.part("gill", rounds=gill(M), colour="gill", end="open", stuff="light", flatten=0.35)
        for i, (down, d) in enumerate(GILLS):
            st.place("gill", on=host.id, name=f"gill{i}", at={"round": host.r(down * N), "az": 92 * spread}, dir=list(d),
                     mirror=True)
    else:
        raise ValueError(f"ear kind {k}")
    if "leaf_cap" in sp.marks:
        # a strawberry's green leaves on the crown, between the horns
        st.colour("leaf", sp.colours["leaf"])
        st.part("leaf", rounds=["mr 4", "6", "8", "even 1", "6"], colour="leaf", end="open", stuff="none", flatten=0.3)
        for i, (az, m) in enumerate(((0, False), (72, True), (144, True))):
            a = math.radians(az)
            st.place("leaf", on=host.id, name=f"leaf{i}", at={"round": host.r(1.4), "az": az},
                     dir=[round(math.sin(a), 2), 0.12, round(math.cos(a), 2)], face=[0, 1, 0],
                     **({"mirror": True} if m else {}))
    if "fringe" in sp.marks:
        # shaggy bangs falling from the crown to the eyes
        st.colour("hair", sp.colours["hair"])
        rows = [host.r(max(1.5, f * N)) for f in (0.10, 0.18)]
        for i, r in enumerate(rows):
            st.add_face(type="fringe", on=host.id, points=[[r, -34], [r, 0], [r, 34]], count=12 if M >= 42 else 8,
                        length_mm=round(max(9.0, 0.21 * N * st.yarn["round_mm"]), 1), colour="hair", droop=0.8,
                        seed=3 + i, id=f"bangs{i}")


# no brows: birds, frogs and an axolotl have none, a fox has its own, on the others something else is over the eyes
NO_BROWS = {"duck", "penguin", "frog", "axolotl", "fox", "panda", "sloth", "hedgehog", "highland"}
# the seeds of a strawberry: how far down the head (a share of its rounds), how far round it
SEEDS = ((0.23, 0), (0.25, 42), (0.24, 130), (0.27, 180), (0.40, 108), (0.40, 155), (0.55, 125), (0.55, 180), (0.70, 100), (0.70, 150))


# the muzzles of bears and dogs, for heads from this many stitches: their rounds, and on which of them the middle of the nose
# is, the line under it ends, the mouth is at its lowest and its corners are
MUZZLES = ((66, ["ch 4", "14", "20", "24", "even 1"], (1.85, 2.3, 2.95, 2.5)),
           (54, ["ch 3", "12", "18", "21", "even 1"], (1.9, 2.2, 2.85, 2.6)),
           (48, ["ch 3", "12", "18", "even 1"], (1.65, 2.0, 2.6, 2.25)),
           (30, ["mr 6", "12", "15", "even 1"], (1.4, 1.5, 2.15, 2.05)),
           (0, ["mr 6", "12", "even 1"], (1.15, 1.35, 1.85, 1.7)))


def nose_and_smile(st, at, share, mz_w, mz_h, smile="hooks"):
    """A bear's or a dog's nose, `share` of half its muzzle (`mz_w` mm) wide, on the upper half of the muzzle, and the smile that
    hangs from it on a short line. at: where they are (see MUZZLES), mz_h: half the height of the muzzle."""
    nose_at, line, low, corner = at
    wide = round(share * mz_w, 1)
    st.add_face(type="satin", on="muzzle", at={"round": nose_at, "az": 0}, width_mm=wide, height_mm=round(0.7 * mz_h, 1),
                shape="triangle", colour="nose", id="nose")
    if smile is None:
        return
    thread = round(max(0.8, 0.07 * wide + 0.35), 2)
    end = line if smile == "hooks" else low - 0.35
    st.add_face(type="stitch", on="muzzle", points=[[0.05, 180], [end, 180]], colour="dark", thickness_mm=thread, id="line")
    curve = [[low, 156], [corner, 124]] if smile == "hooks" else [[end, 162], [end + 0.05, 140], [end - 0.1, 121]]
    st.add_face(type="stitch", on="muzzle", points=[[end, 180], *curve], colour="dark", thickness_mm=thread, mirror=True,
                id="smile")


def add_face(st, sp: Species, host, eye_from_top, eye_az, eye_mm, *, highlight=True, nose_mm=None, blush=True, blush_mm=None,
             closed_eyes=False, mouth_k=1.0, brows=False, muzzle=1.0, smile="hooks"):
    """Eyes, muzzle or nose, mouth, blush, brows and face markings. eye_from_top: rounds below the crown; nose_mm: the width
    of a nose without a muzzle (an eighth of the head's by default), its mouth is `mouth_k` times what suits it; muzzle: the
    size of a bear's or a dog's, smile: how it smiles ("hooks": two, "wide": one flat curve). Returns where the eyes are
    (their round and az)."""

    e_r = host.r(eye_from_top - sp.eye_lift * host.n)
    gauge = st.yarn["round_mm"]
    st_mm = st.yarn["stitch_mm"]
    deg_per_mm = 360.0 / (host.m * st_mm)
    nose_mm = nose_mm or max(3.0, round(0.125 * host.m * st_mm / math.pi, 1))
    st.colour("nose", sp.colours["nose"]); st.colour("dark", sp.colours["dark"])
    st.colour("light", sp.colours["light"])

    line = "nose" if "leaf_cap" in sp.marks else "dark"      # (a strawberry cow's "dark" is the cream of its spots)

    # Pre-plan muzzle so eyes are always spaced clear of the muzzle on every head size
    mz_steps = None
    mz_h = 0.0
    if sp.muzzle in ("bear", "cow", "pig", "bill"):
        M = host.m
        if sp.muzzle == "pig":
            if M >= 48:
                mz_steps = ["mr 6", "12", "18", "blo 18", "even 1"]
            elif M >= 36:
                mz_steps = ["mr 6", "12", "blo 12", "even 1"]
            else:
                mz_steps = ["mr 5", "10", "blo 10", "even 1"]
        elif sp.muzzle == "cow":
            if "small_muzzle" in sp.marks:       # (on a slice of toast: the kawaii face keeps its eyes close together)
                mz_steps = ["ch 3", "8", "12", "even 1"] if "tiny_muzzle" in sp.marks else ["ch 4", "10", "14", "even 1"]
            elif "big_muzzle" in sp.marks and M >= 48:
                mz_steps = ["ch 5", "16", "22", "26", "even 2"]
            else:
                mz_steps = ["ch 4", "14", "20", "even 2"] if M >= 48 else ["ch 3", "12", "18", "even 1"]
        elif sp.muzzle == "bill":
            mz_steps = ["ch 3", "10", "14", "even 1"] if M >= 42 else ["mr 5", "10", "even 1"]
        else:
            i = next(i for i, (least, *_) in enumerate(MUZZLES) if M * muzzle >= least)
            # (a panda's is a size smaller: it leaves room for the patches of the eyes)
            _, mz_steps, mz_at = MUZZLES[min(i + ("panda" in sp.marks), len(MUZZLES) - 1)]
        mz_max = max(counts(mz_steps))
        mz_rad = mz_max * st_mm / (2 * math.pi)
        mz_w = mz_rad * (1.15 if mz_steps[0].startswith("ch") else 1.0)
        mz_h = mz_rad * (0.65 if sp.muzzle == "bill" else (0.82 if mz_steps[0].startswith("ch") else 1.0))
        min_az = (mz_w * (0.90 if sp.muzzle == "cow" else 1.02) + eye_mm * 0.58) * deg_per_mm
        eye_az = max(eye_az, min(32.0, min_az))

    # Panda eye patch added BEFORE closed-eye stitches when closed_eyes=True so stitch can sit cleanly on it
    panda_patch_placed = False
    if "panda" in sp.marks and closed_eyes:
        st.part("eye_patch", rounds=["mr 6", "inc 6 to 12"] if host.m < 48 else ["ch 5", "inc 6 to 22"],
                colour="dark", end="open", stuff="none")
        st.place("eye_patch", on=host.id, at={"round": e_r, "az": eye_az}, applique=True, mirror=True,
                 lift=0.8, roll=-30)
        panda_patch_placed = True

    if sp.ear == "frog":
        # eyes on the bumps
        bump = next((p for p in st.parts if p["id"] == "bump"), None)
        b_max = max(counts(bump["rounds"])) if bump else 12
        b_r = 3.3 if b_max >= 18 else 2.6 if b_max >= 12 else 2.2  # (they look to the front, not up)
        if closed_eyes:
            st.add_face(type="stitch", on="bump",
                        points=[[b_r + 0.45, -36], [b_r - 0.25, -14], [b_r - 0.25, 14], [b_r + 0.45, 36]],
                        colour="dark", thickness_mm=max(0.8, eye_mm * 0.13), mirror=True, id="eye")
        else:
            st.add_face(type="safety_eye", on="bump", at={"round": b_r, "az": 0}, size_mm=eye_mm, mirror=True,
                        highlight=highlight, sink=0.48, id="eye")
    elif closed_eyes:
        if panda_patch_placed:
            # Draw happy closed-eye arch cleanly on top of the dark panda eye patch in light yarn
            st.add_face(type="stitch", on="eye_patch",
                        points=[[1.7, -95], [1.1, -35], [1.1, 35], [1.7, 95]],
                        colour="light", thickness_mm=max(0.9, eye_mm * 0.15), mirror=True, id="eye")
        else:
            w = max(2.0, eye_mm * 0.5 / (host.m * st_mm / 360))   # deg half-width
            rr = e_r
            eye_col = "light" if sp.id == "blackcat" else "dark"
            st.add_face(type="stitch", on=host.id,
                        points=[[host.down(rr, 0.35), eye_az - w], [host.down(rr, -0.25), eye_az - w * 0.35],
                                [host.down(rr, -0.25), eye_az + w * 0.35], [host.down(rr, 0.35), eye_az + w]],
                        colour=eye_col, thickness_mm=max(0.8, eye_mm * 0.14), mirror=True, id="eye")
    else:
        eye_kw = dict(type="safety_eye", on=host.id, at={"round": e_r, "az": eye_az}, size_mm=eye_mm, mirror=True,
                      highlight=highlight, sink=0.52, sculpt_mm=round(min(3.0, max(1.4, eye_mm * 0.22)), 2), id="eye")
        if sp.id == "blackcat":
            # a white felt circle under each black bead: the eye's own, so it moves, grows and closes with it
            from ..coats import _auto_rim
            eye_kw["white_mm"] = _auto_rim(eye_kw, eye_mm)
        elif "panda" in sp.marks:
            # bright white sclera rim so black eyes read clearly against the dark panda eye patch
            st.colour("eye_white", "#fbfaf6")
            eye_kw["iris"] = "eye_white"
            eye_kw["pupil"] = 0.76
        eye = st.add_face(**eye_kw)
        if brows and sp.id not in NO_BROWS:
            from ..stylekit.charm import brow
            st.add_face(**brow(counts(host.steps), st.yarn, eye, line, 1 if host.crown_at_start else -1))

    # muzzle / nose / mouth
    if mz_steps is not None:
        drop_min = {"bear": 1.8, "pig": 1.8, "cow": 2.5, "bill": 1.3}[sp.muzzle]
        drop_k = 0.0 if "small_muzzle" in sp.marks else {"bear": 0.12, "pig": 0.12, "cow": 0.18, "bill": 0.09}[sp.muzzle]
        clear_drop = (mz_h * (1.05 if sp.muzzle == "cow" else 0.85) + eye_mm * (0.50 if sp.muzzle == "cow" else 0.30)) / gauge
        drop = max(drop_min, drop_k * host.n, clear_drop)
        eff_from_top = min(host.n - 2.2, (eye_from_top - sp.eye_lift * host.n) + drop)
        mz_r = host.r(eff_from_top)
        mz_col = "nose" if sp.muzzle == "bill" else "light"
        mz_kw = dict(rounds=mz_steps, colour=mz_col, end="open",
                     stuff="medium" if sp.muzzle == "cow" else "light")
        if sp.muzzle == "bill":
            mz_kw["squash"] = 0.55
        st.part("muzzle", **mz_kw)
        st.place("muzzle", on=host.id, at={"round": mz_r, "az": 0}, dir=[0, -0.15, 1], sink=1)
        mn = len(counts(mz_steps))
        # a smile right under a snout, where the face goes on below it; else a pig smiles on its snout
        under = host.n - eff_from_top - mz_h / gauge
        chin = sp.muzzle in ("pig", "cow") and under > 0.225 * host.n and not {"big_muzzle", "small_muzzle"} & set(sp.marks)
        if sp.muzzle == "pig" and under <= 0.225 * host.n and mn >= 5:
            st.add_face(type="stitch", on="muzzle", points=[[2.2, -128], [2.6, -154], [2.7, 180], [2.6, 154], [2.2, 128]],
                        colour="dark", thickness_mm=round(max(0.8, 0.09 * eye_mm), 2), id="mouth")
        elif chin:
            r = host.down(mz_r, mz_h / gauge + 1.0)
            w = 0.42 * mz_w * deg_per_mm
            st.add_face(type="stitch", on=host.id,
                        points=[[r, -w], [host.down(r, 0.65), -w * 0.5], [host.down(r, 0.85), 0], [host.down(r, 0.65), w * 0.5], [r, w]],
                        colour=line, thickness_mm=round(max(0.8, 0.09 * eye_mm), 2), id="mouth")
        if sp.muzzle == "bill":
            pass
        elif sp.muzzle == "pig":
            st.add_face(type="satin", on="muzzle", at={"round": 1.6, "az": 90}, width_mm=round(max(1.6, 0.32 * nose_mm), 1),
                        height_mm=round(max(2.2, 0.48 * nose_mm), 1), shape="oval", colour="nose", thickness_mm=1.1,
                        strands=7, mirror=True, id="nostril")
        elif sp.muzzle == "cow":
            small = "small_muzzle" in sp.marks
            st.add_face(type="satin", on="muzzle", at={"round": 1.5 if small else 2.0, "az": 60 if small else 70},
                        width_mm=round(max(1.6, 0.27 * nose_mm), 1), height_mm=round(max(2.2, 0.42 * nose_mm), 1),
                        shape="oval", colour="nose", thickness_mm=1.1, strands=7, mirror=True, id="nostril")
            if small or mn >= 5 and not chin:    # a wide muzzle has room for a smile under the nostrils
                k = 0.57 if small else 1.0
                st.add_face(type="stitch", on="muzzle", points=[[2.6 * k, 180], [2.9 * k, 160], [2.7 * k, 138]],
                            colour="nose", thickness_mm=0.9 if small else 1.1, mirror=True, id="smile")
        else:
            nose_and_smile(st, mz_at, 0.72 if mz_max >= 18 else 0.9, mz_w, mz_h, smile if sp.mouth != "none" else None)
    else:
        # Frogs carry eyes on crown bumps: keep mouth and blush higher near the bumps (no empty forehead gap)
        if sp.ear == "frog":
            n_r = host.r(min(eye_from_top, host.n * 0.44))
        else:
            n_r = host.down(e_r, max(0.9, 0.055 * host.n))
        wide, high, shape = {"tri": (1.0, 0.72, "triangle"), "none": (0.0, 0.0, None),
                             "oval": (0.95, 0.68, "triangle" if "fox_face" in sp.marks else "oval"),
                             # a koala's is long and stands between the eyes, a sloth's is a button
                             "koala": (1.45, 1.1, "oval") if "sloth_face" in sp.marks else (1.75, 2.4, "oval")}[sp.nose]
        if sp.nose == "koala":
            n_r = host.down(e_r, max(0.7, 0.04 * host.n))
            if "sloth_face" not in sp.marks:    # (less of it on a small head and on a toy that is all face)
                k = 0.72 if host.id == "body" else min(1.0, max(0.8, host.m * st_mm / math.pi / 75.0))
                wide, high = wide * k, high * k
        if shape:
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=round(wide * nose_mm, 1),
                        height_mm=round(high * nose_mm, 1), shape=shape, colour="nose", id="nose")
        # the mouth hangs from the tip of the nose, nearly twice as wide: half its width and how far it hangs, in noses
        frog = sp.ear == "frog"
        half, dip = ((0.9, 0.42) if sp.mouth == "w" else (1.3, 0.55) if frog else (0.85, 0.32) if shape
                     else (1.55, 0.55) if sp.ear == "axolotl" else (1.1, 0.42))
        m_r = host.down(n_r, 0.36 * mouth_k if frog else 0.47 * high * nose_mm / gauge if shape else 0.6 * mouth_k)
        w = half * nose_mm * mouth_k * deg_per_mm
        dip *= nose_mm * mouth_k / gauge
        curve = {"w": [[m_r, 0], [host.down(m_r, dip), w * 0.46], [host.down(m_r, 0.35 * dip), w]],
                 "u": [[m_r, -w], [host.down(m_r, dip * 0.8), -w * 0.5], [host.down(m_r, dip), 0],
                       [host.down(m_r, dip * 0.8), w * 0.5], [m_r, w]]}.get(sp.mouth)
        if curve:
            st.add_face(type="stitch", on=host.id, points=curve, colour="dark", id="mouth",
                        thickness_mm=round(max(0.8, 0.13 * nose_mm), 2), **({"mirror": True} if sp.mouth == "w" else {}))
    if blush:
        st.colour("blush", sp.colours.get("blush", "#f08a86"))
        if sp.ear == "frog":
            b_rnd = host.r(min(eye_from_top + 0.5, host.n * 0.47))
            b_az = max(32.0, eye_az + 14)
        else:
            b_rnd = host.down(e_r, 1.4)
            b_az = eye_az + 17
        st.add_face(type="blush", on=host.id, at={"round": b_rnd, "az": b_az},
                    size_mm=blush_mm or round(max(5.0, 1.45 * eye_mm), 1), colour="blush", mirror=True, strength=0.6)
    # markings
    if "leaf_cap" in sp.marks:
        # a strawberry's seeds: short stitches in staggered rows over the back and the sides, on the forehead only above the
        # brows (`coat` takes off those on a pale patch); none on a slice of bread, where they are not seen
        from ..coats import _apart
        from ..stylekit.charm import BROW
        forehead = eye_from_top - sp.eye_lift * host.n - (BROW[0] * eye_mm + 4.0) / gauge
        for i, (share, az) in enumerate(SEEDS if _apart({"colours": st.colours}, "main", "light") > 15 else ()):
            if az < 90 and share * host.n > forehead:
                continue
            r = host.r(share * host.n)
            st.add_face(type="stitch", on=host.id, points=[[r, az], [host.down(r, 0.85), az]], colour="light",
                        thickness_mm=1.8, id=f"seed{i}", **({"mirror": True} if az % 180 else {}))
    if "panda" in sp.marks and not panda_patch_placed:
        st.part("eye_patch", rounds=["mr 6", "inc 6 to 12"] if host.m < 48 else ["ch 5", "inc 6 to 22"],
                colour="dark", end="open", stuff="none")
        st.place("eye_patch", on=host.id, applique=True, anchor="eye", mirror=True,
                 lift=0.8, roll=-30)
    if "fox_face" in sp.marks:
        # sculpted fox cheeks + double-arch cream face mask rising gently above the eyes and dipping at the nose bridge
        host_part = next(p for p in st.parts if p["id"] == host.id)
        if host.m >= 36:
            host_part.setdefault("sculpt", []).append(
                {"at": {"round": host.down(e_r, 1.0), "az": 70}, "radii": [max(3.0, 0.22 * host.n), 46],
                 "mm": round(0.0163 * host.m * st_mm, 1), "mirror": True, "kind": "cheek"})
        dip = host.down(e_r, 0.2)
        arch = host.down(e_r, -max(1.8, 0.12 * host.n))
        cheek = host.down(e_r, 0.6)
        chin = host.down(e_r, max(4.0, 0.42 * host.n))
        ea = eye_az
        host_part.setdefault("colours", []).append(
            {"shape": [
                [dip, 0], [host.down(e_r, -0.8), ea * 0.5], [arch, ea], [arch, ea + 12],
                [cheek, ea + 34], [host.down(cheek, 1.4), ea + 58], [chin, ea + 64],
                [chin, -(ea + 64)], [host.down(cheek, 1.4), -(ea + 58)], [cheek, -(ea + 34)],
                [arch, -(ea + 12)], [arch, -ea], [host.down(e_r, -0.8), -ea * 0.5],
            ], "colour": "light"})
        # expressive arched eyebrows right above the cream cheek arches
        br_r = host.down(arch, -0.5)
        st.add_face(type="stitch", on=host.id,
                    points=[[host.down(br_r, 0.4 if host.m >= 48 else 0.05), max(8, ea - 7)], [br_r, ea],
                            [host.down(br_r, 0.4 if host.m >= 48 else 0.6), ea + 7]],     # small heads: never a frown
                    colour="dark", thickness_mm=max(1.1, eye_mm * 0.12), mirror=True, id="brow")
    if "sloth_face" in sp.marks or "hedgehog_face" in sp.marks:
        # a pale face disc; the sloth has a dark stripe slanting from each eye to the cheek
        host_part = next(p for p in st.parts if p["id"] == host.id)
        mid = host.down(e_r, 0.07 * host.n)
        hog = "hedgehog_face" in sp.marks
        host_part.setdefault("colours", []).append(
            {"ellipse": {"center": [mid, 0], "radii": [(0.34 if hog else 0.27) * host.n, eye_az + (34 if hog else 30)]},
             "colour": "light"})
        if not hog:
            h = max(1.3, 0.085 * host.n)
            stripe = [(-h, eye_az - 8), (-h, eye_az + 6), (h * 0.7, eye_az + 27), (h * 1.6, eye_az + 25),
                      (h, eye_az - 4)]
            for side in (1, -1):
                host_part["colours"].append(
                    {"shape": [[host.down(e_r, k), side * az] for k, az in stripe][::side], "colour": "dark"})
    if "penguin_face" in sp.marks:
        host_part = next(p for p in st.parts if p["id"] == host.id)
        # a white heart: an arch over each eye, a dip between them, one chin
        mid = host.down(e_r, max(1.0, 0.14 * host.n))
        up = max(2.6, 0.17 * host.n)
        for side in (1, -1):
            host_part.setdefault("colours", []).append(
                {"ellipse": {"center": [host.down(e_r, 0.2), side * eye_az * 0.88], "radii": [up, eye_az * 0.86]}, "colour": "light"})
        host_part["colours"].append(
            {"ellipse": {"center": [mid, 0], "radii": [max(2.6, 0.25 * host.n), 54]}, "colour": "light"})
    return {"round": e_r, "az": eye_az}


def add_tail(st, sp: Species, host, at_round, size=1.0, colour="main"):
    k = sp.tail
    st.colour("main", sp.colours["main"])
    if k == "none":
        return
    # Scale round counts inversely with yarn gauge (calibrated at DK stitch_mm=4.0)
    g = 4.0 / float(st.yarn.get("stitch_mm", 4.0))
    sz = size * g
    if k == "tube":
        # out beside the hip, where the front shows it, and up at its end; a cat carries it upright beside its back
        L = max(4, int(round(13 * sz)))
        cat = sp.ear == "pointed"
        if sp.muzzle == "bear":                       # (a puppy's is short)
            L = max(3, int(round(0.55 * L)))
        # (a kitten's little one is straight: bent it would lie against the back)
        bend = {} if cat and sz < 0.6 else {"bend": {"deg": 40 if cat else 65, "at": max(2, L // 2), "over": 4, "toward": [0.3, 1, 0]}}
        st.part("tail", rounds=["mr 6", "11" if sz >= 0.9 else "9" if sz >= 0.6 else "6", f"even {L}"], colour=colour, end="open",
                stuff="light", **bend)
        st.place("tail", on=host.id, at={"round": at_round, "az": 132}, dir=[0.95, 0.75, -0.45] if cat else [0.95, -0.05, -0.45])
    elif k in ("pom", "ball"):
        col = "light" if k == "pom" else colour
        st.colour("light", sp.colours["light"])
        steps = ["mr 6", "12", "even 1", "6"] if sz < 0.8 else ["mr 6", "12", "18", "even 1", "12", "6"]
        st.part("tail", rounds=steps, colour=col, stuff="firm")
        st.place("tail", on=host.id, at={"round": at_round, "az": 180}, attach="end", dir=[0, -0.2, -1], sink=3)
    elif k == "curl":
        st.part("tail", colour=colour, cord={"length_mm": 40 * size, "thickness_mm": 3.0 * min(1.2, size + 0.2),
                                            "curl_deg": 720, "slip_back": True})
        st.place("tail", on=host.id, at={"round": at_round, "az": 180}, dir=[0, 0.3, -1], toward=[1, 0.4, 0])
    elif k == "fluffy":
        st.colour("light", sp.colours["light"])
        L = max(3, int(round(8 * sz)))
        st.part("tail", rounds=["mr 6", "12", "18" if sz >= 0.8 else "15", f"even {L}", "15", "12"],
                colour=colour, end="open", stuff="medium",
                colours=[{"id": "tail_tip", "rounds": [1, 4 if L >= 4 else 3], "colour": "light",
                          "zigzag": {"teeth": 6, "amp": 0.9, "edge": "end"}}],
                bend={"deg": 65, "at": max(3, L // 2 + 2), "over": 3, "toward": [0.7, 0.8, 0.1]})
        st.place("tail", on=host.id, at={"round": at_round, "az": 150}, dir=[0.65, 0.05, -0.8])


def coat(spec, sp: Species):
    """The marks drawn on the face of the finished toy: a cow's patch round one eye, up to the ear. A strawberry's seeds that
    ended up on a pale patch are not seen: they go."""
    if "leaf_cap" in sp.marks:
        from ..coats import _apart, _zone_colour_at

        def shows(seed):
            return all(_apart(spec, _zone_colour_at(spec, seed["on"], r, a), seed["colour"]) > 15
                       for r, az in seed["points"] for a in (az, -az))

        spec["face"] = [f for f in spec["face"] if not str(f.get("id")).startswith("seed") or shows(f)]
    if "cow_spots" in sp.marks and "leaf_cap" not in sp.marks:
        from ..custom import apply_op
        apply_op(spec, {"op": "marking", "kind": "eye_patch", "colour": "dark", "side": "L"})
    return spec


def body_marks(st, sp: Species, body_part, n_body_rounds, one_piece=False):
    """Belly patch, cow spots, panda legs and the like on a body piece (a dict already in st.parts); one_piece: the face
    is on it too, and the patch round the eye is its spot on that side (coat)."""
    if "belly" in sp.marks or sp.id in ("fox",):
        st.colour("light", sp.colours["light"])
        mid = n_body_rounds * 0.45
        body_part.setdefault("colours", []).append(
            {"id": "belly", "ellipse": {"center": [mid, 0], "radii": [n_body_rounds * 0.33, 50]}, "colour": "light"})
    if "cow_spots" in sp.marks:
        st.colour("dark", sp.colours["dark"])
        n = n_body_rounds
        beside = [] if one_piece and "leaf_cap" not in sp.marks else [(0.5, 70, 0.18, 32)]
        for rf, az, rr, ra in [(0.35, -110, 0.2, 38), (0.65, 160, 0.16, 30)] + beside:
            body_part.setdefault("colours", []).append(
                {"ellipse": {"center": [n * rf, az], "radii": [max(1.5, n * rr), ra]}, "colour": "dark"})
