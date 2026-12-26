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
    "cat": dict(main="#f6f2ec", light="#ffffff", inner="#f8adb9", nose="#e6959e", dark="#43281f"),
    "bunny": dict(main="#f4ebe0", light="#fffaf3", inner="#f9b9c1", nose="#e6959e", dark="#45271f"),
    "bear": dict(main="#ae7b56", light="#f1e3cf", inner="#f1e3cf", nose="#47271b", dark="#43251b"),
    "dog": dict(main="#d5b494", light="#faf7f2", inner="#8a5a3a", nose="#42261b", dark="#6b4228"),
    "pig": dict(main="#f7bbc3", light="#ee9ca8", inner="#ee9ca8", nose="#94465a", rose="#cd6288", dark="#4a2b29"),
    "cow": dict(main="#fbfaf7", light="#ffc2cf", inner="#f8b6c4", nose="#d9708c", dark="#2f2c34",
                horn="#f2e2b8"),
    "frog": dict(main="#8db46f", light="#f2e9d3", inner="#8db46f", nose="#4a7a32", dark="#26331f"),
    "fox": dict(main="#f18631", light="#fbf8f4", inner="#fbf8f4", nose="#3f251d", dark="#3a251e"),
    "panda": dict(main="#fbfaf7", light="#fbfaf7", inner="#2f2c34", nose="#2f2c34", dark="#2f2c34"),
    "duck": dict(main="#fbcf5c", light="#f7e4c3", inner="#fbcf5c", nose="#f28c38", dark="#3d2c20",
                 blush="#ee8aa2"),
    "penguin": dict(main="#3f536d", light="#faf8f4", inner="#faf8f4", nose="#f2993c", dark="#262c3a"),
    "koala": dict(main="#a6a8ad", light="#f6f6f5", inner="#f6f6f5", nose="#1e1d20", dark="#2f3138"),
    "mouse": dict(main="#b7b9be", light="#f6f6f6", inner="#f4a6b4", nose="#e6929d", dark="#3a292b"),
    "capybara": dict(main="#caa080", light="#9b6d47", inner="#8f6241", nose="#2a1912", dark="#3e271b"),
    "dino": dict(main="#86c4a6", light="#f8e8b0", inner="#f2b24a", nose="#487556", dark="#25352b",
                 spike="#f2b24a"),
    "sloth": dict(main="#a58c72", light="#f1e3cc", inner="#a58c72", nose="#47271b", dark="#6b4a35"),
    "hedgehog": dict(main="#8a6246", light="#f3dfc2", inner="#f3dfc2", nose="#47271b", dark="#4a3226",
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
    "pig": Species("pig", "pig", "Piglet", PALETTE["pig"], "pig", 1.0, "pig", "none", "u", "curl", [], 0.06),
    "cow": Species("cow", "cow", "Cow", PALETTE["cow"], "cow", 1.0, "cow", "none", "none", "tube", ["cow_spots"], 0.11),
    "frog": Species("frog", "frog", "Frog", PALETTE["frog"], "frog", 1.0, "none", "none", "u", "none", ["belly"]),
    "fox": Species("fox", "fox", "Fox", PALETTE["fox"], "pointed", 1.05, "none", "oval", "w", "fluffy",
                   ["fox_face", "ear_tips"]),
    "greycat": Species("greycat", "grey cat", "Grey Cat",
                       dict(main="#8f8b94", light="#f4f1ec", inner="#f8adb9", nose="#e6959e", dark="#3a3640"),
                       "pointed", 1.05, "none", "tri", "w", "tube"),
    "blackcat": Species("blackcat", "black cat", "Black Cat",
                        dict(main="#34313a", light="#f4f1ec", inner="#f8adb9", nose="#e6959e", dark="#f4f1ec"),
                        "pointed", 1.05, "none", "tri", "w", "tube"),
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
    "capybara": Species("capybara", "capybara", "Capybara", PALETTE["capybara"], "round", 0.8, "cow", "none", "none",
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
    """The light middle of a round ear that is `reach` rounds from its middle to its edge, a good half of it ("ear_dots": a
    small one): a disc of its own, sewn on."""
    st.colour("inner", sp.colours["inner"])
    k = int(round((0.4 if "ear_dots" in sp.marks else 0.5 if sp.ear == "koala" else 0.57) * reach))
    st.part("inner_ear", rounds=["mr 6", f"inc 6 to {6 * k}"] if k > 1 else ["mr 7"], colour="inner", end="open", stuff="none")
    st.place("inner_ear", on="ear", at={"round": "start"}, applique=True, mirror=True, lift=0.6)


def pig_ear(M, size=1.0, rise=0):
    """The piece and the seam of a pig's ear on a head of M stitches: a broad little triangle with bulging sides and a small tip,
    not quite as high as it is wide (or `rise` rounds higher), pressed flat. It stands on the head's upper corner and leans out,
    its broad side to the front and a little to its own side. It is hardly sunk in: deeper it lay on the head like a flap, with no
    notch under it."""
    w = max(8, 2 * int(round(0.145 * M * size)))
    last = max(2, int(round(0.32 * w + 0.5)) + rise - 1)
    piece = {"rounds": ["mr 4", *(str(int(round(4 + (w - 4) * (i / last) ** 0.7))) for i in range(1, last + 1))], "end": "open",
             "stuff": "light", "flatten": 0.45}
    return piece, {"dir": [0.6, 1.0, 0.0], "front": [0.3, 0.0, 1], "seat": "curve", "sink": 1.0}


# A pig's snout, from the biggest head to the smallest: the least count of the head (times the size asked for), how many
# stitches its flat front has and in how many rounds.
SNOUTS = ((75, 24, 4), (68, 21, 3), (48, 18, 3), (36, 12, 2), (0, 10, 2))


def pig_snout(M):
    """The rounds of a pig's snout on a head of M stitches: a flat front, the round in back loops at its rim and a short side."""
    wide, n = next(size for least, *size in SNOUTS if M >= least)
    return [f"mr {wide // n}", *(str(wide // n * k) for k in range(2, n + 1)), f"blo {wide}", "even 1"]


def snout_front(steps):
    """The counts of the rounds of the flat front of a snout."""
    return counts(steps[:next(i for i, s in enumerate(steps) if s.startswith("blo"))])


def snout_smile(steps):
    """A smile on the front of a snout, under its nostrils: the [round, az] of its points."""
    n = len(snout_front(steps))
    return [[round(k * n, 2), az] for k, az in ((0.76, -135), (0.85, -157), (0.88, 180), (0.85, 157), (0.76, 135))]


def pig_nostrils(steps, st_mm):
    """The nostrils on a snout: two small ovals that stand upright, their strands upright, too, halfway from the middle to the
    rim, on a big snout nearer to the middle."""
    front = snout_front(steps)
    radius = front[-1] * st_mm / (2 * math.pi)
    return {"type": "satin", "at": {"round": 1.35 if front[-1] >= 21 else round(max(0.8, 0.62 * len(front)), 2), "az": 90}, "shape": "oval",
            "rotate": 90, "width_mm": round(max(2.4, 0.45 * radius), 1), "height_mm": round(max(0.9, 0.15 * radius), 1),
            "thickness_mm": round(max(0.9, 0.07 * radius), 2), "strands": 6, "mirror": True, "id": "nostril"}


# An axolotl's gills, three on each side, fanned out from the crown to the cheek: how far down the head each is sewn, and its way.
GILLS = ((0.205, (0.62, 0.85, -0.12)), (0.385, (0.95, 0.38, -0.15)), (0.565, (1, -0.18, -0.15)))


def gill(M, size=1.0):
    """The rounds of an axolotl's gill on a head of M stitches: a plump leaf with a round tip and a narrower foot."""
    wide = max(6, 2 * round(0.1 * M * size))
    long = max(6, round(0.15 * M * size) + 1)
    tip, near, foot = (max(5, 2 * round(0.5 * share * wide)) for share in (0.75, 0.8, 0.6))
    return [f"mr {min(6, tip)}", str(tip), str(wide), f"even {long - 5}", str(near), str(foot)]


def crest(n: int, step: float) -> list[tuple[float, float]]:
    """The places [(round from the top, azimuth) …] of a crest's spikes on a head of `n` rounds, `step` rounds from one to the
    next: two side by side on the crown, one before them (the second of the list) and the others in a row down the back of the
    head. They stand beside each other like a little crown from the front and from both corners; in one row from the forehead
    on they stood one behind the other, like a horn."""
    at = [(0.1 * step, 0.7 * step), (step, 0.0), (0.1 * step, -0.7 * step)]
    at += [(-step * k, 0.0) for k in range(1, int(0.45 * n / step) + 1)]
    return [(round(math.hypot(ahead, x), 2), round(math.degrees(math.atan2(x, ahead)), 1)) for ahead, x in at]


def add_ears(st, sp: Species, host, size=1.0, spread=1.0, colour=None, inner=True, lining=0.5, bare=0.0, slim=1.0, lean=0.2,
             low=0.0):
    """Ears on the host's crown. `spread` scales the az (1 = species default); `low`: how much further down than usual they are
    (a share of the host's rounds); `lining`: how much of the front of a rabbit's long ear is light (a share of its width),
    `bare`: how much of its length is not, above the head, and `lean`: how far the two lean apart (to the side, for one up);
    `slim`: how wide a rabbit's or a big puppy's ears are, of their usual width."""
    M, N = host.m, host.n
    ball = host.id == "body"                                  # (a toy that is one ball)

    def seat(share: float, least: float = 2.5) -> float:
        return host.r(max(least, (share + low) * N))

    c = colour or "main"
    st.colour("main", sp.colours["main"]); st.colour("inner", sp.colours["inner"])
    k = sp.ear
    sz = size * sp.ear_size
    inner_c = "inner" if inner else None
    if k == "none":
        return
    if k == "pointed":
        # a triangle with a round tip that stands up out of the head's upper corner and looks to the front, its light inside short
        # of the tip and of both edges (by two stitches, by one on a narrow one)
        small = M < 48
        w = max(9, int(round(0.32 * M * sz)))
        edge = 1 if w < 16 else 2
        n = max(4, int(round(0.14 * M * sz)))
        rounds = ["mr 5", *(str(int(round(5 + (w - 5) * i / (n - 2)))) for i in range(1, n - 1)), "even 1"]
        ep = st.part("ear", colour=c, end="open", stuff="light", flatten=0.45, rounds=rounds)
        if inner_c:
            ep["colours"] = [{"inner": True, "colour": inner_c, "from": 3 if small else 4, "margin_st": edge, "width": 0.5}]
        down = (0.34 if host.slow == 2 else 0.27) + low       # (as far down a dome the head's corner is its side)
        st.place("ear", on=host.id, at={"round": host.r(min(down * N, ear_round(host, w, 0.12 * N + 0.6, 2.3))), "az": 64 * spread},
                 dir=[0.66, 0.9, 0.1], front=[0.1, 0, 1], seat="curve", mirror=True, sink=(1.5 if small else 2.5))
        if "ear_tips" in sp.marks:
            st.colour("dark", sp.colours["dark"])
            tip = 2 if small else 3
            ep.setdefault("colours", []).append({"id": "ear_tips", "rounds": [1, tip], "colour": "dark"})
            if inner_c:                                       # (a row of the coat between the tip and the light inside, if the
                ep["colours"][0]["from"] = tip + (2 if n > 5 else 1)                               # ear isn't a tiny one)
    elif k == "pig":
        big = ball and M >= 48                      # (on a toy that is one ball they are further apart and lean out more)
        piece, seam = pig_ear(M, 1.1 * sz if ball else sz, rise=2 * big)
        if ball:
            seam["dir"] = [0.8, 1.0, 0.0]
        st.part("ear", colour=c, **piece)
        st.place("ear", on=host.id, at={"round": seat(0.25 if big else 0.2), "az": (80 if ball else 55) * spread},
                 **seam, mirror=True)
    elif k == "fold":
        # a pig's big soft leaves with a rounded tip, hollow in front
        w = max(14, int(round(0.39 * M * sz)))
        big = w >= 20                                         # (little ones stand up, nearer to the crown)
        leaf = ["mr 6"] + [str(n) for n in range(12, w - 3, 6)] + [str(w - 2), str(w), "even 2"] + ([str(w - 2)] if big else [])
        st.part("ear", colour=c, rounds=leaf, end="open", stuff="light", spoon=0.5, cup=1.0)
        st.place("ear", on=host.id, at={"round": seat(0.27 if big else 0.22), "az": (64 if big else 50) * spread},
                 dir=[0.75, 0.8, 0.05] if big else [0.5, 1.0, -0.1], front=[0.2, -0.05, 1] if big else [0.25, 0.15, 1],
                 mirror=True, **({"seat": "curve"} if big else {}))
    elif k == "koala":
        # big round ears at the upper corners of the head, facing the front, with a white disc in each
        rounds, reach = dish_rounds(M, 0.54 * sz)
        st.part("ear", colour=c, preset="ear", kind="round", rounds=rounds)
        st.place("ear", on=host.id, at={"round": seat(0.22 if ball else 0.27, 3.5), "az": min(80.0, 72 * spread)},
                 dir=[0.86, 0.72, 0.0], face=[0.12, 0.06, 1.0], mirror=True)
        if inner:
            _ear_disc(st, sp, reach)
    elif k == "round":
        rounds, reach = dish_rounds(M, 0.39 * sz)
        panda = "panda" in sp.marks
        if panda:
            st.colour("dark", sp.colours["dark"])
        st.part("ear", colour="dark" if panda else c, preset="ear", kind="round", rounds=rounds)
        st.place("ear", on=host.id, at={"round": seat(0.19 if ball and M < 48 else 0.24, 3.0), "az": 68 * spread},
                 dir=[0.68, 0.95, 0.0], mirror=True)
        if inner and not panda:
            _ear_disc(st, sp, reach)
    elif k == "long":
        # flat leaves: broadest a third below their round tip, then a stitch less every other round down to the head
        w = max(9, int(round(0.3 * M * slim * max(1.0, sz))))
        lo = max(7, int(round(0.66 * w)))
        rounds = round_tip(w)
        tip = len(rounds)
        narrower = [x for n in range(w - 1, lo, -1) for x in (str(n), "even 1")] + [str(lo)]
        plain = int(round(0.33 * M * sz)) - tip - len(narrower)
        while plain < 2 and "even 1" in narrower:             # (a short one narrows faster)
            narrower.remove("even 1")
            plain += 1
        rounds += [f"even {max(1, plain)}"] + narrower
        ep = st.part("ear", colour=c, rounds=rounds, end="open", stuff="none", flatten=0.8)
        st.place("ear", on=host.id, at={"round": seat(0.13 + 0.8 / N), "az": (45 if M >= 48 else 66) * spread},
                 dir=[lean, 1, -0.05], mirror=True, sink=1)
        if inner_c:
            n = len(counts(rounds))
            ep["colours"] = [{"inner": True, "colour": inner_c, "from": 3, "width": lining,
                              **({"rounds": [1, n - int(round(bare * n))]} if bare else {})}]
    elif k == "floppy":
        # a puppy's dark flaps: up out of the head's corners, over and down beside the face, as far as the eyes, round at the
        # end and narrower at the seam
        flap = colour or ("ear" if "ear" in sp.colours else "dark")
        if flap in sp.colours:
            st.colour(flap, sp.colours[flap])
        w = max(9, int(round(0.23 * M * sz)))
        tip = round_tip(w)
        n = max(len(tip) + 6, int(round(0.24 * M * sz)))
        st.part("ear", colour=flap, end="open", stuff="light", flatten=0.4,
                rounds=tip + [f"even {n - len(tip) - 4}", str(w - 1), "even 1", str(w - 2), str(w - 3)],
                bend={"deg": 70, "at": n - 4, "over": 3, "toward": [0, -1, 0]})
        st.place("ear", on=host.id, at={"round": seat(0.2), "az": 72 * spread}, dir=[0.95, 0.15, 0.2],
                 front=[0.1, 0.1, 1], seat="curve", mirror=True, sink=round(0.5 * st.yarn["stitch_mm"], 1))
    elif k == "lop":
        # long soft ears out of the head's upper corners and down beside the face to the shoulders, their broad side to the
        # front (hanging flat along the cheeks they were two edges) and light inside
        w = max(11, int(round(0.27 * M * sz * slim)))
        lo = max(9, int(round(0.63 * w)))
        rounds = round_tip(w)
        n = max(len(rounds) + 5, int(round(1.9 * (5.5 + M / 8) * sz)))
        plain = n - len(rounds) - 2
        ep = st.part("ear", colour=c, end="open", stuff="light", flatten=0.4,
                     rounds=rounds + [f"even {plain - plain // 3}", str((w + lo) // 2), f"even {plain // 3}", str(lo)],
                     bend={"deg": 60, "at": n - 5, "over": 4, "toward": [0, -1, 0]})
        if inner_c:
            ep["colours"] = [{"inner": True, "colour": inner_c, "from": 3, "width": 0.45}]
        st.place("ear", on=host.id, at={"round": seat(0.175), "az": 74 * spread}, dir=[0.95, -0.3, 0.16],
                 front=[0.1, 0.1, 1], seat="curve", mirror=True, sink=round(0.5 * st.yarn["stitch_mm"], 1))
    elif k in ("hound", "drops"):
        # a big puppy's: long dark flaps from the top of the head straight down along its cheeks; drops are short and broad and
        # hang down to the eyes
        drops = k == "drops"
        width, length = (0.24, 0.1) if drops else (0.31, 0.2)                                       # (of the head's stitches)
        flap = colour or ("ear" if "ear" in sp.colours else "dark")
        if flap in sp.colours:
            st.colour(flap, sp.colours[flap])
        least = (10, max(7, int(round(10 * min(1.0, slim))))) if drops else (11, 11)
        usual, w = (max(n, int(round(width * M * sz * k))) for n, k in zip(least, (1.0, slim)))
        plain = max(4, int(round(length * M * sz))) + len(round_tip(usual)) - len(round_tip(w))           # (a slim one is as long)
        # (a drop: broad at its round end, two thirds as wide where it is sewn on)
        lo = max(8, int(round(0.64 * w)))
        rounds = round_tip(w) + [f"even {plain - plain // 2}", str((w + lo) // 2), f"even {plain // 2}", str(lo), "even 1"]
        st.part("ear", colour=flap, rounds=rounds, end="open", stuff="light", flatten=0.5,
                bend={"deg": 80 if drops else 85, "at": len(round_tip(w)) + plain, "over": 4, "toward": [0, -1, 0]})
        st.place("ear", on=host.id, at={"round": seat(0.18 if ball else 0.25), "az": 80 * spread}, dir=[0.95, 0.1, 0.05], mirror=True)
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
            # leaves out of the head's upper corners beside the horns, up and out (on the crown they were a mouse's)
            w = max(12 if sz > 0.8 else 10, int(round(0.15 * M * sz)) * 2)
            leaf = round_tip(w) + [f"even {max(1, int(round(M / 24)))}", str(w - 2), str(w - 4)]
            st.part("ear", colour=c if "leaf_cap" in sp.marks else "dark", rounds=leaf, end="open", stuff="none", flatten=0.75,
                    colours=[{"inner": True, "colour": "inner", "from": 3, "width": 0.34, "rounds": [3, len(counts(leaf)) - 1]}])
            st.place("ear", on=host.id, at={"round": seat(0.3 if not ball else 0.26 if M >= 48 else 0.2, 2.8), "az": 78 * spread},
                     dir=[0.92, 0.42, 0.2], front=[0, 0.1, 1], seam="flat", mirror=True)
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
        # (set wide apart, on the corners of the head)
        st.place("bump", on=host.id, at={"round": host.r(max(2.2, 0.2 * N)), "az": (56 if tiny else 50) * spread},
                 dir=[0.5 if tiny else 0.42, 1, 0.35], mirror=True)
    elif k == "dino":
        # a crest: a row of small spikes from above the forehead over the crown and down the back of the head
        st.colour("spike", sp.colours.get("spike", "#f2b24a"))
        sp_steps = ["mr 4", "6", "8"] if M < 42 else ["mr 4", "6", "8", "10"]
        st.part("spike", rounds=sp_steps, colour="spike", end="open", stuff="firm")
        for i, (r, az) in enumerate(crest(N, 2.9 if M < 48 else 3.4)):
            st.place("spike", on=host.id, name=f"spike{i}", at={"round": host.r(r), "az": az}, sink=1.2)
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


# without a muzzle between them the eyes are closer together, by so much (a small nose and a smile were lost in a wide face); a
# koala's big nose keeps them apart, except on a toy that is all face, where it is smaller
PLAIN_FACE = 0.87
# no brows: birds, frogs and an axolotl have none, on a fox its mask arches over the eyes, on the others something else is there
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


def nose_and_smile(st, at, share, mz_w, mz_h, smile="hooks", colour="dark", high=0.7):
    """A bear's or a dog's nose, `share` of half its muzzle (`mz_w` mm) wide and `high` of half its height (`mz_h` mm), on the
    upper half of the muzzle, and the smile that hangs from it on a short line. at: where they are (see MUZZLES), colour: the
    smile's."""
    nose_at, line, low, corner = at
    wide = round(share * mz_w, 1)
    st.add_face(type="satin", on="muzzle", at={"round": nose_at, "az": 0}, width_mm=wide, height_mm=round(high * mz_h, 1),
                shape="triangle", colour="nose", id="nose")
    if smile is None:
        return
    thread = round(max(0.8, 0.07 * wide + 0.35), 2)
    end = line if smile == "hooks" else low - 0.35
    st.add_face(type="stitch", on="muzzle", points=[[0.05, 180], [end, 180]], colour=colour, thickness_mm=thread, id="line")
    curve = [[low, 156], [corner, 124]] if smile == "hooks" else [[end, 162], [end + 0.05, 140], [end - 0.1, 121]]
    st.add_face(type="stitch", on="muzzle", points=[[end, 180], *curve], colour=colour, thickness_mm=thread, mirror=True,
                id="smile")


# the edge of a light face from the eyes to under the chin, broadest at the cheeks: how far below the eyes (a share of the head's
# rounds) and how far to the side of them (degrees)
PALE_FACE = ((0.0, 15), (0.12, 20), (0.28, 18), (0.42, 10), (0.5, 0))


def _across(host, rnd, x):
    """The az on a round where the ball of `host` is `x` of its greatest half width to the side of the middle."""
    n = counts(host.steps)
    return round(math.degrees(math.asin(min(1.0, x * host.m / n[min(len(n), max(1, round(rnd))) - 1]))), 1)


def _eye_patch(st, host, rounds, **where):
    """The black patches of a panda, sewn on round its eyes: ovals that stand upright (lying on their sides, the outer ends low,
    they made it look sad), round ones on a little head. rounds: theirs, when not the usual ones."""
    from ..coats import PATCH_ROLL
    st.part("eye_patch", rounds=rounds or (["mr 6", "inc 6 to 12"] if host.m < 48 else ["ch 4", "inc 6 to 20"]), colour="dark",
            end="open", stuff="none")
    st.place("eye_patch", on=host.id, **where, applique=True, mirror=True, lift=0.8, roll=PATCH_ROLL)


def add_face(st, sp: Species, host, eye_from_top, eye_az, eye_mm, *, highlight=True, nose_mm=None, blush=True, blush_mm=None,
             closed_eyes=False, mouth_k=1.0, brows=False, muzzle=1.0, smile="hooks", snout="main", chin=True, mask="arches",
             patch=None):
    """Eyes, muzzle or nose, mouth, blush, brows and face markings. eye_from_top: rounds below the crown; nose_mm: the width
    of a nose without a muzzle (an eighth of the head's by default), its mouth is `mouth_k` times what suits it; muzzle: the
    size of a bear's, a dog's, a pig's, a small calf's or of a beak, smile: how it smiles ("hooks": two, "wide": one flat
    curve); snout: the yarn of a pig's; chin: the face goes on below a snout or a beak, and the smile is there; mask: where a
    fox's white begins ("arches": over each eye, "band": straight across at the eyes); patch: the rounds of a panda's patches.
    Returns where the eyes are (their round and az)."""

    e_r = host.r(eye_from_top - sp.eye_lift * host.n)
    gauge = st.yarn["round_mm"]
    st_mm = st.yarn["stitch_mm"]
    deg_per_mm = 360.0 / (host.m * st_mm)
    nose_mm = nose_mm or max(3.0, round(0.125 * host.m * st_mm / math.pi, 1))
    st.colour("nose", sp.colours["nose"]); st.colour("dark", sp.colours["dark"])
    st.colour("light", sp.colours["light"])

    # (a strawberry cow's "dark" is the cream of its spots, a dog's the brown of its ears)
    line = "nose" if "leaf_cap" in sp.marks or sp.id == "dog" else "dark"

    # Pre-plan muzzle so eyes are always spaced clear of the muzzle on every head size
    mz_steps = None
    mz_h = 0.0
    if sp.muzzle in ("bear", "cow", "pig", "bill"):
        M = host.m
        if sp.muzzle == "pig":
            mz_steps = ["mr 8", "blo 8"] if "small_muzzle" in sp.marks else pig_snout(M * muzzle)
        elif sp.muzzle == "cow":
            if "small_muzzle" in sp.marks:       # (on a slice of toast: the kawaii face keeps its eyes close together)
                mz_steps = ["ch 3", "8", "12", "even 1"] if "tiny_muzzle" in sp.marks else ["ch 4", "10", "14", "even 1"]
            elif "big_muzzle" in sp.marks and M >= 48:
                mz_steps = ["ch 5", "16", "22", *(["26"] if M >= 57 else []), "even 2"]
            else:
                mz_steps = (["ch 4", "14", "20", "even 2"] if M >= 48 else ["ch 3", "12", "18", "even 1"] if muzzle >= 1.0
                            else ["ch 3", "10", "14", "even 1"])
        elif sp.muzzle == "bill":
            wide = round((16 if M >= 48 else 13) * muzzle)
            mz_steps = ["mr 6", str(round(0.75 * wide)), str(wide), "even 1"]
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
    elif sp.mouth != "none" and (sp.nose != "koala" or host.id == "body"):
        eye_az = round(PLAIN_FACE * eye_az, 1)

    # Panda eye patch added BEFORE closed-eye stitches when closed_eyes=True so stitch can sit cleanly on it
    panda_patch_placed = False
    if "panda" in sp.marks and closed_eyes:
        _eye_patch(st, host, patch, at={"round": e_r, "az": eye_az})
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
            # (on top of the dark patches, in light yarn)
            from ..coats import PATCH_ROLL, patch_lid
            st.add_face(type="stitch", on="eye_patch",
                        points=patch_lid({"parts": st.parts, "yarn": st.yarn}, "eye_patch", PATCH_ROLL),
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
            from ..coats import EYE_ON_BLACK
            eye_kw["iris"], eye_kw["pupil"] = st.colour("brown", EYE_ON_BLACK[0]), EYE_ON_BLACK[1]
        eye = st.add_face(**eye_kw)
        if brows and sp.id not in NO_BROWS:
            from ..stylekit.charm import brow
            st.add_face(**brow(counts(host.steps), st.yarn, eye, line, 1 if host.crown_at_start else -1))

    # muzzle / nose / mouth
    if mz_steps is not None:
        small = "small_muzzle" in sp.marks
        tiny = small and sp.muzzle == "pig"
        drop_min = {"bear": 1.8, "pig": 1.8, "cow": 2.5, "bill": 1.3}[sp.muzzle]
        drop_k = 0.0 if small else {"bear": 0.12, "pig": 0.108, "cow": 0.18, "bill": 0.09}[sp.muzzle]
        clear_drop = (mz_h * {"cow": 1.0, "pig": 0.5}.get(sp.muzzle, 0.85) + eye_mm * (0.50 if sp.muzzle == "cow" else 0.30)) / gauge
        drop = 1.2 if tiny else max(drop_min, drop_k * host.n, clear_drop)
        eff_from_top = min(host.n - 2.2, (eye_from_top - sp.eye_lift * host.n) + drop)
        mz_r = host.r(eff_from_top)
        mz_col = ("nose" if sp.muzzle == "bill" else snout if sp.muzzle == "pig" and not small
                  else "main" if "plain_muzzle" in sp.marks else "light")
        mz_kw = dict(rounds=mz_steps, colour=mz_col, end="open",
                     stuff="medium" if sp.muzzle == "cow" else "light")
        if sp.muzzle == "bill":
            mz_kw["squash"] = 0.55
        st.part("muzzle", **mz_kw)
        st.place("muzzle", on=host.id, at={"round": mz_r, "az": 0}, dir=[0, -0.15, 1], sink=1)
        mn = len(counts(mz_steps))
        # a smile right under a snout, where the face goes on below it; else a pig smiles on its snout
        below = (chin and host.n - eff_from_top - mz_h / gauge > 0.225 * host.n
                 and (sp.muzzle == "pig" or sp.muzzle == "cow" and not small and "big_muzzle" not in sp.marks))
        if sp.muzzle == "pig" and not below:
            st.add_face(type="stitch", on="muzzle", points=snout_smile(mz_steps), colour=line,
                        thickness_mm=round(max(0.8, 0.09 * eye_mm), 2), id="mouth")
        elif below:
            r = host.down(mz_r, mz_h / gauge + (0.15 if tiny else 0.7 if sp.muzzle == "pig" else 1.0))
            # (a pig's nearly as wide as its snout, half as wide as a big one)
            w, dip = (0.95 * nose_mm, 0.55) if tiny else ((0.42 if sp.muzzle == "cow" else 0.78 if mz_max < 21 else 0.45) * mz_w, 0.85)
            w, low = w * deg_per_mm, host.down(r, 0.76 * dip)
            st.add_face(type="stitch", on=host.id, points=[[r, -w], [low, -w * 0.5], [host.down(r, dip), 0], [low, w * 0.5], [r, w]],
                        colour=line, thickness_mm=round(max(0.8, 0.09 * eye_mm), 2), id="mouth")
        if sp.muzzle == "bill":
            if chin:
                r = host.down(mz_r, mz_h / gauge + 0.5)
                st.add_face(type="stitch", on=host.id, points=[[r, -12], [host.down(r, 0.7), 0], [r, 12]], colour=line,
                            thickness_mm=round(max(0.75, 0.09 * eye_mm), 2), id="mouth")
        elif sp.muzzle == "pig":
            if mz_col == "main":
                st.colour("rose", sp.colours["rose"])
            st.add_face(on="muzzle", colour="rose" if mz_col == "main" else "nose", **pig_nostrils(mz_steps, st_mm))
        elif sp.muzzle == "cow":
            st.add_face(type="satin", on="muzzle", at={"round": 1.5 if small else 2.0, "az": 60 if small else 70},
                        width_mm=round(max(1.6, 0.27 * nose_mm), 1), height_mm=round(max(2.2, 0.42 * nose_mm), 1),
                        shape="oval", colour="nose", thickness_mm=1.1, strands=7, mirror=True, id="nostril")
            if small or mn >= 5 and not below:   # a wide muzzle has room for a smile under the nostrils
                k = 0.57 if small else 1.0
                st.add_face(type="stitch", on="muzzle", points=[[2.6 * k, 180], [2.9 * k, 160], [2.7 * k, 138]],
                            colour="nose", thickness_mm=0.9 if small else 1.1, mirror=True, id="smile")
        else:
            nose_and_smile(st, mz_at, 0.72 if mz_max >= 18 else 0.9, mz_w, mz_h, smile if sp.mouth != "none" else None, line,
                           high=0.55 if sp.id == "capybara" else 0.7)
    else:
        # Frogs carry eyes on crown bumps: keep mouth and blush higher near the bumps (no empty forehead gap)
        if sp.ear == "frog":
            n_r = host.r(min(eye_from_top, host.n * 0.44))
        else:
            n_r = host.down(e_r, max(0.9, 0.055 * host.n))
        wide, high, shape = {"tri": (1.05, 0.62, "triangle"), "none": (0.0, 0.0, None),
                             "oval": (0.95, 0.68, "triangle" if "fox_face" in sp.marks else "oval"),
                             # a koala's is long and stands between the eyes, a sloth's is a button
                             "koala": (1.45, 1.1, "oval") if "sloth_face" in sp.marks else (1.75, 2.4, "oval")}[sp.nose]
        if sp.nose == "koala":
            n_r = host.down(e_r, max(0.7, 0.04 * host.n))
            if "sloth_face" not in sp.marks:    # (less of it on a small head and on a toy that is all face)
                k = min(1.15, max(0.8, host.m * st_mm / math.pi / 66.0))
                wide, high = (0.57 * wide, 0.69 * high) if host.id == "body" else (wide * k, high * k)
        if sp.id == "mouse":
            wide, high = 0.8 * wide, 0.8 * high
        if shape:
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=round(wide * nose_mm, 1),
                        height_mm=round(high * nose_mm, 1), shape=shape, colour="nose", id="nose")
        # the mouth hangs from the tip of the nose, nearly twice as wide: half its width and how far it hangs, in noses
        frog = sp.ear == "frog"
        half, dip = ((0.9, 0.42) if sp.mouth == "w" else ((0.95, 0.4) if host.id == "body" else (1.3, 0.55)) if frog
                     else (0.85, 0.32) if shape else (1.55, 0.55) if sp.ear == "axolotl" else (0.78, 0.36))
        m_r = host.down(n_r, 0.36 * mouth_k if frog else 0.47 * high * nose_mm / gauge if shape else 0.6 * mouth_k)
        w = half * nose_mm * mouth_k * deg_per_mm
        dip *= nose_mm * mouth_k / gauge
        curve = {"w": [[m_r, 0], [host.down(m_r, 0.75 * dip), w * 0.22], [host.down(m_r, dip), w * 0.55], [host.down(m_r, 0.25 * dip), w]],
                 "u": [[m_r, -w], [host.down(m_r, dip * 0.8), -w * 0.5], [host.down(m_r, dip), 0],
                       [host.down(m_r, dip * 0.8), w * 0.5], [m_r, w]]}.get(sp.mouth)
        if curve:
            st.add_face(type="stitch", on=host.id, points=curve, colour=line, id="mouth",
                        thickness_mm=round(max(0.8, 0.13 * nose_mm), 2), **({"mirror": True} if sp.mouth == "w" else {}))
    if blush:
        st.colour("blush", sp.colours.get("blush", "#f2978c"))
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
        _eye_patch(st, host, patch, anchor="eye")
    if "fox_face" in sp.marks:
        # sculpted fox cheeks + a white mask: straight across at the eyes, or an arch over each of them and a peak of the coat down
        # to the nose between them; from the cheeks in to a point under the chin
        host_part = next(p for p in st.parts if p["id"] == host.id)
        if host.m >= 36:
            host_part.setdefault("sculpt", []).append(
                {"at": {"round": host.down(e_r, 1.0), "az": 70}, "radii": [max(3.0, 0.22 * host.n), 46],
                 "mm": round(0.0163 * host.m * st_mm, 1), "mirror": True, "kind": "cheek"})
        if mask == "band":
            half = [[r, _across(host, r, x)] for r, x in ((host.down(e_r, down), x) for down, x in (
                (-0.2 * eye_mm / gauge, 0.8), (0.1 * host.n, 0.68), (0.2 * host.n, 0.48), (0.3 * host.n, 0.26)))]
        else:
            ea, arch = eye_az, host.down(e_r, -max(1.8, 0.12 * host.n))
            half = [[host.down(e_r, 0.2), 0], [host.down(e_r, -0.8), 0.5 * ea], [arch, ea], [arch, ea + 12],
                    [host.down(e_r, 0.6), ea + 32], [host.down(e_r, 0.16 * host.n), ea + 21], [host.down(e_r, 0.31 * host.n), 0.58 * ea]]
        if host.n >= 12:                                      # (on a head as big as a fingertip the point is one stitch, a tooth)
            half.append([host.down(e_r, (0.4 if mask == "band" else 0.46) * host.n), 0])
        host_part.setdefault("colours", []).append(
            {"shape": half + [[r, -az] for r, az in reversed(half) if az], "colour": "light"})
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
    if "pale_face" in sp.marks:
        host_part = next(p for p in st.parts if p["id"] == host.id)
        top = -0.19 if brows else -0.14                                                  # (over the brows)
        half = [[host.down(e_r, share * host.n), eye_az + past] for share, past in ((top, 2), (0.8 * top, 11), *PALE_FACE)]
        host_part.setdefault("colours", []).append({"shape": half + [[r, -az] for r, az in reversed(half)], "colour": "light"})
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


def add_tail(st, sp: Species, host, at_round, size=1.0, colour="main", peek=False):
    """The animal's tail on a body. peek: of a long one only the end shows beside the toy (on a ball, out at its side, it was a
    third arm)."""
    k = sp.tail
    st.colour("main", sp.colours["main"])
    if k == "none":
        return
    # Scale round counts inversely with yarn gauge (calibrated at DK stitch_mm=4.0)
    g = 4.0 / float(st.yarn.get("stitch_mm", 4.0))
    sz = size * g
    ball = host.m * st.yarn["stitch_mm"] / (2 * math.pi * st.yarn["round_mm"])      # (the ball's radius, in rounds)
    if k == "tube":
        # out beside the hip, where the front shows it, and up at its end; a cat carries it upright beside its back
        L = max(4, int(round(13 * sz)))
        cat = sp.ear == "pointed"
        if sp.muzzle == "bear":                       # (a puppy's is short)
            L = max(3, int(round(0.55 * L)))
        if peek:
            L = max(3, round(0.75 * ball) - 2)
        # (a kitten's little one is straight: bent it would lie against the back)
        bend = {} if cat and sz < 0.6 else {"bend": {"deg": 40 if cat else 65, "at": max(2, L // 2), "over": 4, "toward": [0.3, 1, 0]}}
        rounds = ["mr 6", "11" if sz >= 0.9 else "9" if sz >= 0.6 else "6", f"even {L}"]
        if sp.ear == "dino":                          # (a lizard's is short, and thicker and thicker towards the body)
            rounds, bend = ["mr 5", "7", "10", "12"], {}
            if size >= 0.6:                           # (a stub on a toy that is all head)
                rounds = ["mr 5", "even 1", "7", "even 1", "9", "even 1", "11", "even 1", "13", "15"]
                bend = {"bend": {"deg": 40, "at": 3, "over": 4, "toward": [0.3, 1, 0]}}
        st.part("tail", rounds=rounds, colour=colour, end="open", stuff="light", **bend)
        st.place("tail", on=host.id, at={"round": at_round, "az": 150 if peek else 132},
                 dir=[0.95, 0.75, -0.45] if cat else [0.95, -0.05, -0.45])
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
        L = max(2, round(0.92 * ball) - 5) if peek else max(3, int(round(8 * sz)))
        st.part("tail", rounds=["mr 6", "12", "18" if sz >= 0.8 else "15", f"even {L}", "15", "12"],
                colour=colour, end="open", stuff="medium",
                colours=[{"id": "tail_tip", "rounds": [1, 4 if L >= 4 else 3], "colour": "light",
                          "zigzag": {"teeth": 6, "amp": 0.9, "edge": "end"}}],
                bend={"deg": 25 if peek else 50, "at": max(3, L // 2 + 2), "over": 3, "toward": [0.2, 1, 0]})
        # (out beside the hip and up: its white tip shows from the front)
        st.place("tail", on=host.id, at={"round": at_round, "az": 134 if peek else 118}, dir=[0.95, 0.0, -0.4])


def coat(spec, sp: Species):
    """The marks of the finished toy: a cow's patch on one side of its head, from behind the cheek round to the back (round an
    eye it made it stare). A strawberry's seeds that ended up on a pale patch are not seen: they go."""
    if "leaf_cap" in sp.marks:
        from ..coats import _apart, _zone_colour_at

        def shows(seed):
            return all(_apart(spec, _zone_colour_at(spec, seed["on"], r, a), seed["colour"]) > 15
                       for r, az in seed["points"] for a in (az, -az))

        spec["face"] = [f for f in spec["face"] if not str(f.get("id")).startswith("seed") or shows(f)]
    elif "cow_spots" in sp.marks:
        from ..coats import face_frame

        host, rnd, az, down, *_ = face_frame(spec)
        part = next(p for p in spec["parts"] if p["id"] == host)
        n = len(counts(part["rounds"]))
        part.setdefault("colours", []).append(
            {"ellipse": {"center": [rnd + 0.1 * n * down, az + 60], "radii": [0.23 * n, 40]}, "colour": "dark"})
    return spec


def body_marks(st, sp: Species, body_part, n_body_rounds, one_piece=False):
    """Belly patch, cow spots, panda legs and the like on a body piece (a dict already in st.parts); one_piece: the face
    is on it too, and the patch beside the face is its spot on that side (coat)."""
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
