"""Species: what turns a style's body plan into a cat, a bunny, a bear... Ears, muzzle / nose / mouth, colours,
tail and one iconic cue. Every feature is placed relative to a Host (the piece that carries the face), so the
same species works on a 5 cm keychain head, a 60-st chibi head or a mochi ball."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..presets import EAR_MAX_REL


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
    "cat": dict(main="#f6f2ec", light="#ffffff", inner="#ffb3c8", nose="#ff8fab", dark="#5a4a46"),
    "bunny": dict(main="#f4ebe0", light="#fffaf3", inner="#ffc2d1", nose="#ff8fab", dark="#5a4040"),
    "bear": dict(main="#b98458", light="#efd9bd", inner="#efd9bd", nose="#3a2a24", dark="#3a2a24"),
    "dog": dict(main="#c99a6a", light="#f6e8d6", inner="#8a5a3a", nose="#3a2a24", dark="#6b4228"),
    "pig": dict(main="#ffc4d2", light="#ff9db6", inner="#ff9db6", nose="#e7809f", dark="#5a3040"),
    "cow": dict(main="#fbfaf7", light="#ffc2cf", inner="#ffc2cf", nose="#d9708c", dark="#2f2c34",
                horn="#f2e2b8"),
    "frog": dict(main="#8fd06e", light="#e9f7c8", inner="#8fd06e", nose="#4a7a32", dark="#3c5a2a"),
    "fox": dict(main="#f08a3c", light="#fff6ea", inner="#fff6ea", nose="#2f2420", dark="#3a2a24"),
    "panda": dict(main="#fbfaf7", light="#fbfaf7", inner="#2f2c34", nose="#2f2c34", dark="#2f2c34"),
    "duck": dict(main="#f7d660", light="#fff2b5", inner="#f7d660", nose="#f28c38", dark="#4a3828"),
    "penguin": dict(main="#46536b", light="#faf8f4", inner="#faf8f4", nose="#f2993c", dark="#2c3445"),
    "koala": dict(main="#9da5b0", light="#f5f3ef", inner="#f5f3ef", nose="#3b3d44", dark="#2f3138"),
    "mouse": dict(main="#bdb7be", light="#f7f4f6", inner="#f7b2c6", nose="#f28aa8", dark="#4a424d"),
    "capybara": dict(main="#b58557", light="#8a5e3c", inner="#8a5e3c", nose="#3e271b", dark="#3e271b"),
    "dino": dict(main="#7ec492", light="#f5e9a8", inner="#f2b24a", nose="#487556", dark="#395944",
                 spike="#f2b24a"),
    "sloth": dict(main="#a58c72", light="#f1e3cc", inner="#a58c72", nose="#3a2a24", dark="#6b4a35"),
    "hedgehog": dict(main="#8a6246", light="#f3dfc2", inner="#f3dfc2", nose="#3a2a24", dark="#4a3226",
                     spike="#e9d3ae"),
    "axolotl": dict(main="#fbd3da", light="#fff1f0", inner="#fbd3da", nose="#e87f9a", dark="#5a3040",
                    gill="#ee8ba6"),
    "highland": dict(main="#c47a3f", light="#f2d3b3", inner="#f2d3b3", nose="#8a5038", dark="#a86230",
                     horn="#f2e2b8", hair="#d58f52"),
    "strawberrycow": dict(main="#f7a9bc", light="#fff6ee", inner="#fff6ee", nose="#d9607f", dark="#fff6ee",
                          horn="#fff6ee", leaf="#7dbb6a"),
}

SPECIES = {
    "cat": Species("cat", "cat", "Cat", PALETTE["cat"], "pointed", 1.05, "none", "tri", "w", "tube"),
    "bunny": Species("bunny", "bunny", "Bunny", PALETTE["bunny"], "long", 1.0, "none", "tri", "u", "pom"),
    "bear": Species("bear", "bear", "Bear", PALETTE["bear"], "round", 0.75, "bear", "oval", "u", "ball"),
    "dog": Species("dog", "dog", "Puppy", PALETTE["dog"], "floppy", 1.4, "bear", "oval", "u", "tube"),
    "pig": Species("pig", "pig", "Piglet", PALETTE["pig"], "pig", 1.0, "pig", "none", "u", "curl"),
    "cow": Species("cow", "cow", "Cow", PALETTE["cow"], "cow", 1.0, "cow", "none", "none", "tube", ["cow_spots"], 0.11),
    "frog": Species("frog", "frog", "Frog", PALETTE["frog"], "frog", 1.0, "none", "none", "u", "none", ["belly"]),
    "fox": Species("fox", "fox", "Fox", PALETTE["fox"], "pointed", 1.2, "none", "oval", "w", "fluffy",
                   ["fox_face", "ear_tips"]),
    "greycat": Species("greycat", "grey cat", "Grey Cat",
                       dict(main="#8f8b94", light="#f4f1ec", inner="#ffb3c8", nose="#ff8fab", dark="#3a3640"),
                       "pointed", 1.25, "none", "tri", "w", "tube"),
    "blackcat": Species("blackcat", "black cat", "Black Cat",
                        dict(main="#34313a", light="#f4f1ec", inner="#ffb3c8", nose="#ff8fab", dark="#f4f1ec"),
                        "pointed", 1.25, "none", "tri", "w", "tube"),
    "panda": Species("panda", "panda", "Panda", PALETTE["panda"], "round", 0.8, "bear", "oval", "u", "ball",
                     ["panda"]),
    "duck": Species("duck", "duck", "Duckling", PALETTE["duck"], "none", 1.0, "bill", "none", "none", "ball",
                    ["belly"]),
    "penguin": Species("penguin", "penguin", "Penguin", PALETTE["penguin"], "none", 1.0, "bill", "none", "none", "ball",
                       ["belly", "penguin_face"]),
    "koala": Species("koala", "koala", "Koala", PALETTE["koala"], "koala", 1.18, "none", "koala", "u", "ball",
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
    from ..rounds import counts
    c = counts(host.steps)
    if not host.crown_at_start:
        c = c[::-1]
    for i, n in enumerate(c):
        if n >= k * ear_max:
            return max(lo, i + 1.0)
    return max(lo, 0.3 * len(c))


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
        em = max(12, _ear_max("pointed", M, sz))         # (twelve stitches: the least that has a hollow for the inside)
        st.part("ear", colour=c, preset="ear", kind="pointed", max=em, inner=inner_c, stuff="light", spoon=0.38, cup=0.55)
        st.place("ear", on=host.id, at={"round": host.r(min(0.32 * N, ear_round(host, em, 0.12 * N + 0.6))), "az": 52 * spread},
                 dir=[0.54, 0.96, 0.10], seat="curve", mirror=True, sink=(1.5 if em <= 15 else 2.5))
        if "ear_tips" in sp.marks:
            st.colour("dark", sp.colours["dark"])
            st.parts[-1].setdefault("colours", []).append({"rounds": [1, 3 if em > 15 else 2], "colour": "dark"})
    elif k == "koala":
        # Koala ears: large, plush, wide side-framing round ears (NOT small Mickey ears on top of the crown)
        rm = max(18, int(round(0.38 * M * sz))) if M >= 42 else 18
        rm = int(round(rm / 6)) * 6
        steps = ["mr 6", f"inc 6 to {rm}", "even 1", str(rm - max(2, rm // 6))]
        st.part("ear", colour=c, preset="ear", kind="round", rounds=steps)
        st.place("ear", on=host.id, at={"round": host.r(max(3.5, 0.34 * N)), "az": min(88.0, 82 * spread)},
                 dir=[0.95, 0.32, 0.04], face=[0.22, 0.12, 1.0], mirror=True)
        if inner:
            st.colour("inner", sp.colours["inner"])
            # (long white hair hangs from the inside of the ear)
            st.part("inner_ear", rounds=["mr 6", "12", "18"] if rm >= 24 else ["mr 6", "12"], colour="inner", end="open",
                    stuff="none", fluff={"amount": 1.0, "length_mm": round(0.135 * rm * st.yarn["stitch_mm"], 1),
                                         "comb": "down", "lift": 0.55, "droop": 0.8, "density": 1.6,
                                         "only": ["inner"]})
            st.place("inner_ear", on="ear", at={"round": "start"}, applique=True, mirror=True, lift=0.6)
    elif k == "round":
        if sz < 0.5:                                  # tiny button ears (capybara)
            st.part("ear", rounds=["mr 6", "9", "even 1"] if M >= 48 else ["mr 5", "7", "even 1"], colour=c, end="open", stuff="none", flatten=0.5)
            st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.22 * N)), "az": 62 * spread},
                     dir=[0.6, 0.95, 0.0], mirror=True)
            return
        if M < 48:
            # small head (keychain): shallow dish cup with inner colour kept for non-panda bears
            ep = dict(colour=("dark" if "panda" in sp.marks else c), preset="ear", kind="round",
                      rounds=["mr 6", "12", "even 1", "9"])
            if "panda" in sp.marks:
                st.colour("dark", sp.colours["dark"])
            elif inner:
                st.colour("inner", sp.colours["inner"])
                ep["colours"] = [{"rounds": [1, 1], "colour": "inner"}]
            st.part("ear", **ep)
            st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.24 * N)), "az": 66 * spread},
                     dir=[0.65, 0.95, 0.05], mirror=True)
            return
        rm = max(12, int(round(0.28 * M * sz)))
        rm = rm if rm <= 12 else int(round(rm / 6)) * 6
        steps = ["mr 6", str(rm)] if rm <= 12 else ["mr 6", f"inc 6 to {rm}"]
        st.part("ear", colour=("dark" if "panda" in sp.marks else c), preset="ear", kind="round",
                rounds=steps + ["even 1", str(rm - max(1, rm // 6))])
        if "panda" in sp.marks:
            st.colour("dark", sp.colours["dark"])
        st.place("ear", on=host.id, at={"round": host.r(max(3.0, 0.24 * N)), "az": 68 * spread},
                 dir=[0.68, 0.95, 0.0], mirror=True)
        if "panda" not in sp.marks and inner:
            st.colour("inner", sp.colours["inner"])
            st.part("inner_ear", rounds=["mr 6"] if rm < 18 else ["mr 6", "12"], colour="inner", end="open",
                    stuff="none")
            st.place("inner_ear", on="ear", at={"round": "start"}, applique=True, mirror=True, lift=0.6)
    elif k == "long":
        L = max(3, int(round(M * 0.2 * sz)))
        if M < 48:
            # small head: a narrow flattened tube (the long preset starts at 12 st: paddles on a keychain)
            ep = dict(colour=c, rounds=["mr 6", "9", f"even {L}", "8", "7"], end="open", stuff="none",
                      flatten=0.6)
            if inner_c:
                ep["colours"] = [{"inner": True, "colour": inner_c, "from": 2, "width": 0.45}]
            st.part("ear", **ep)
        else:
            st.part("ear", colour=c, preset="ear", kind="long", max=_ear_max("long", M, sz), length=L,
                    inner=inner_c)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.13 * N + 0.5)), "az": (28 if M >= 48 else 62) * spread},
                 dir=[0.22 if M >= 48 else 0.5, 1, -0.05], mirror=True, sink=1)
    elif k == "lop":
        L = max(8, int(round(N * 0.9 * sz)))
        st.part("ear", colour=c, preset="ear", kind="lop", max=max(16, _ear_max("lop", M, sz)), length=L,
                inner="inner")
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.18 * N)), "az": 82 * spread},
                 dir=[0.75, 0.45, -0.1], front=[0, -1, 0.45], mirror=True)
    elif k == "floppy":
        st.colour("dark", sp.colours["dark"])
        # long enough to actually drape down past eye level alongside the cheeks (not short horizontal wings!)
        flen = max(4, int(round(N * 0.26 * sz)))
        st.part("ear", colour="dark", preset="ear", kind="floppy", max=max(12, min(18, _ear_max("floppy", M, sz))),
                length=flen, hang=True)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.24 * N)), "az": min(84.0, 78 * spread)},
                 dir=[0.95, 0.14, 0.06], front=[0, -1, 0.45], mirror=True, sink=2.0)
    elif k == "pig":
        # soft triangles that flop over their own seam towards the eyes
        st.part("ear", colour=c, preset="ear", kind="flop_triangle", max=max(10, _ear_max("flop_triangle", M, sz)), inner=inner_c)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.27 * N)), "az": 58 * spread}, dir=[0.6, 0.6, 0.4],
                 front=[0.2, 0.1, 1.0], mirror=True)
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
        st.part("bump", rounds=b_steps, colour=c, end="open", stuff="firm")
        st.place("bump", on=host.id, at={"round": host.r(max(2.2, 0.18 * N)), "az": 34 * spread},
                 dir=[0.32, 1, 0.35], mirror=True)
    elif k == "dino":
        # cute dorsal crest spikes along the crown and back of head
        st.colour("spike", sp.colours.get("spike", "#f2b24a"))
        sp_steps = ["mr 4", "6", "8"] if M < 42 else ["mr 4", "6", "8", "10"]
        st.part("spike", rounds=sp_steps, colour="spike", end="open", stuff="firm", squash=0.6)
        for i, (rf, az) in enumerate([(0.06, 0), (0.14, 180), (0.30, 180)]):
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
        # three feathery gills on each side of the head, fanned up, out and down
        st.colour("gill", sp.colours["gill"])
        st.part("gill", rounds=["mr 4", "6", "even 1", "8"] if M < 42 else ["mr 5", "8", "even 3", "10"],
                colour="gill", end="open", stuff="light", flatten=0.35)
        for i, (rf, d) in enumerate([(0.26, [0.75, 0.75, -0.1]), (0.42, [1, 0.25, -0.1]), (0.57, [1, -0.2, -0.1])]):
            st.place("gill", on=host.id, name=f"gill{i}", at={"round": host.r(rf * N), "az": 92 * spread}, dir=d,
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
        # seeds: short stitches scattered over the crown and the back, clear of the face
        st.colour("light", sp.colours["light"])
        for i, (rf, az, m) in enumerate(((0.24, 0, False), (0.34, 24, True), (0.30, 112, True), (0.44, 150, True),
                                         (0.56, 118, True), (0.62, 180, False))):
            r = host.r(rf * N)
            st.add_face(type="stitch", on=host.id, points=[[r, az], [host.down(r, 0.7), az]], colour="light",
                        thickness_mm=1.6, id=f"seed{i}", **({"mirror": True} if m else {}))
    if "fringe" in sp.marks:
        # shaggy bangs falling from the crown to the eyes
        st.colour("hair", sp.colours["hair"])
        rows = [host.r(max(1.5, f * N)) for f in (0.10, 0.18)]
        for i, r in enumerate(rows):
            st.add_face(type="fringe", on=host.id, points=[[r, -34], [r, 0], [r, 34]], count=12 if M >= 42 else 8,
                        length_mm=round(max(9.0, 0.21 * N * st.yarn["round_mm"]), 1), colour="hair", droop=0.8,
                        seed=3 + i, id=f"bangs{i}")


def add_face(st, sp: Species, host, eye_from_top, eye_az, eye_mm, *, highlight=True, nose_mm=None,
             blush=True, blush_mm=None, closed_eyes=False, mouth_k=1.0):
    """Eyes, muzzle or nose, mouth, blush and face markings. eye_from_top: rounds below the crown."""
    from ..rounds import counts

    e_r = host.r(eye_from_top - sp.eye_lift * host.n)
    gauge = st.yarn["round_mm"]
    st_mm = st.yarn["stitch_mm"]
    deg_per_mm = 360.0 / (host.m * st_mm)
    nose_mm = nose_mm or max(3.0, eye_mm * 0.55)
    st.colour("nose", sp.colours["nose"]); st.colour("dark", sp.colours["dark"])
    st.colour("light", sp.colours["light"])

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
                mz_steps = ["ch 4", "12", "16", "even 1"]
            elif "big_muzzle" in sp.marks and M >= 48:
                mz_steps = ["ch 5", "16", "22", "26", "even 2"]
            else:
                mz_steps = ["ch 4", "14", "20", "even 2"] if M >= 48 else ["ch 3", "12", "18", "even 1"]
        elif sp.muzzle == "bill":
            mz_steps = ["ch 3", "10", "14", "even 1"] if M >= 42 else ["mr 5", "10", "even 1"]
        else:
            mz_steps = ["ch 3", "12", "18", "even 1"] if M >= 48 else ["mr 6", "12", "even 1"]
        mz_max = max(counts(mz_steps))
        mz_rad = mz_max * st_mm / (2 * math.pi)
        mz_w = mz_rad * (1.15 if mz_steps[0].startswith("ch") else 1.0)
        mz_h = mz_rad * (0.65 if sp.muzzle == "bill" else (0.82 if mz_steps[0].startswith("ch") else 1.0))
        min_az = (mz_w * (0.90 if sp.muzzle == "cow" else 1.02) + eye_mm * 0.58) * deg_per_mm
        eye_az = max(eye_az, min(38.0, min_az))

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
        b_r = 2.6 if b_max >= 18 else 2.0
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
            # white felt backing ring behind black eyes so they pop cleanly on dark charcoal yarn
            st.colour("eye_white", "#fbfaf6")
            st.add_face(type="felt", on=host.id, at={"round": e_r, "az": eye_az},
                        size_mm=[eye_mm * 1.28, eye_mm * 1.28], colour="eye_white", mirror=True, id="eye_backing")
        elif "panda" in sp.marks:
            # bright white sclera rim so black eyes read clearly against the dark panda eye patch
            st.colour("eye_white", "#fbfaf6")
            eye_kw["iris"] = "eye_white"
            eye_kw["pupil"] = 0.76
        st.add_face(**eye_kw)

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
        if sp.muzzle == "bill":
            pass
        elif sp.muzzle == "pig":
            st.add_face(type="satin", on="muzzle", at={"round": 1.6, "az": 90}, width_mm=max(1.6, nose_mm * 0.4),
                        height_mm=max(2.2, nose_mm * 0.6), shape="oval", colour="nose", thickness_mm=1.1,
                        strands=7, mirror=True, id="nostril")
        elif sp.muzzle == "cow":
            small = "small_muzzle" in sp.marks
            st.add_face(type="satin", on="muzzle", at={"round": 1.5 if small else 2.0, "az": 60 if small else 70},
                        width_mm=max(1.6, nose_mm * 0.35), height_mm=max(2.2, nose_mm * 0.55), shape="oval", colour="nose",
                        thickness_mm=1.1, strands=7, mirror=True, id="nostril")
            if mn >= 5 or small:                 # a wide muzzle has room for a smile under the nostrils
                k = 0.57 if small else 1.0
                st.add_face(type="stitch", on="muzzle", points=[[2.6 * k, 180], [2.9 * k, 160], [2.7 * k, 138]],
                            colour="nose", thickness_mm=0.9 if small else 1.1, mirror=True, id="smile")
        else:
            st.add_face(type="satin", on="muzzle", at={"round": 1.0, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.72, shape="oval", colour="nose", thickness_mm=1.2, strands=9, id="nose")
            if sp.mouth != "none":
                a = min(1.6, mn - 0.6)
                st.add_face(type="stitch", on="muzzle", points=[[0.8, 180], [a, 180]], colour="dark",
                            thickness_mm=0.9, id="line")
                st.add_face(type="stitch", on="muzzle", points=[[a, 180], [a + 0.45, 162], [a + 0.25, 145]],
                            colour="dark", thickness_mm=0.9, mirror=True, id="smile")
    else:
        # Frogs carry eyes on crown bumps: keep mouth and blush higher near the bumps (no empty forehead gap)
        if sp.ear == "frog":
            n_r = host.r(min(eye_from_top, host.n * 0.38))
        else:
            n_r = host.down(e_r, max(0.9, 0.055 * host.n))
        if sp.nose == "tri":
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.72, shape="triangle", colour="nose", thickness_mm=1.1, strands=9, id="nose")
        elif sp.nose == "oval":
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.7, shape="oval", colour="nose", thickness_mm=1.2, strands=9, id="nose")
        elif sp.nose == "koala":
            st.add_face(type="satin", on=host.id, at={"round": host.down(e_r, max(0.7, 0.04 * host.n)), "az": 0},
                        width_mm=nose_mm * 1.15, height_mm=nose_mm * 1.65, shape="oval", colour="nose",
                        thickness_mm=1.5, strands=11, id="nose")
        m_r = host.down(n_r, (0.3 if sp.ear == "frog" else 0.55) * mouth_k)
        w = 2.4 * gauge * deg_per_mm * mouth_k                   # half width of the mouth in degrees
        dip = 0.5 * mouth_k
        m_mm = round(0.9 * max(1.0, mouth_k), 2)
        if sp.mouth == "w":
            st.add_face(type="stitch", on=host.id,
                        points=[[m_r, 0], [host.down(m_r, dip), w * 0.5], [host.down(m_r, 0.05), w]],
                        colour="dark", thickness_mm=m_mm, mirror=True, id="mouth")
        elif sp.mouth == "u":
            st.add_face(type="stitch", on=host.id,
                        points=[[m_r, -w * 0.8], [host.down(m_r, dip * 0.8), -w * 0.4], [host.down(m_r, dip), 0],
                                [host.down(m_r, dip * 0.8), w * 0.4], [m_r, w * 0.8]],
                        colour="dark", thickness_mm=m_mm, id="mouth")
    if blush:
        st.colour("blush", "#ff9eb5")
        if sp.ear == "frog":
            b_rnd = host.r(min(eye_from_top + 0.5, host.n * 0.42))
            b_az = max(32.0, eye_az + 14)
        else:
            b_rnd = host.down(e_r, 1.4)
            b_az = eye_az + 17
        st.add_face(type="blush", on=host.id, at={"round": b_rnd, "az": b_az},
                    size_mm=blush_mm or max(5, eye_mm * 0.9), colour="blush", mirror=True, strength=0.6)
    # markings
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
                 "mm": max(2.2, 0.065 * host.m), "mirror": True, "kind": "cheek"})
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
        mid = host.down(e_r, max(1.0, 0.14 * host.n))
        host_part.setdefault("colours", []).append(
            {"ellipse": {"center": [mid, 0], "radii": [max(2.6, 0.28 * host.n), 54]}, "colour": "light"})


def add_tail(st, sp: Species, host, at_round, size=1.0, colour="main"):
    k = sp.tail
    st.colour("main", sp.colours["main"])
    if k == "none":
        return
    # Scale round counts inversely with yarn gauge (calibrated at DK stitch_mm=4.0)
    g = 4.0 / float(st.yarn.get("stitch_mm", 4.0))
    sz = size * g
    if k == "tube":
        L = max(3, int(round(10 * sz)))
        st.part("tail", rounds=["mr 6", "9" if sz >= 0.7 else "6", f"even {L}"], colour=colour, end="open",
                stuff="light", bend={"deg": 70, "at": max(2, L // 2), "over": 3, "toward": [0.6, 1, 0]})
        st.place("tail", on=host.id, at={"round": at_round, "az": 165}, dir=[0.3, -0.1, -1])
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
                colours=[{"rounds": [1, 4 if L >= 4 else 3], "colour": "light",
                          "zigzag": {"teeth": 6, "amp": 0.9, "edge": "end"}}],
                bend={"deg": 65, "at": max(3, L // 2 + 2), "over": 3, "toward": [0.7, 0.8, 0.1]})
        st.place("tail", on=host.id, at={"round": at_round, "az": 150}, dir=[0.65, 0.05, -0.8])


def coat(spec, sp: Species):
    """The marks drawn on the face of the finished toy: a cow's patch round one eye, up to the ear."""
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
            {"ellipse": {"center": [mid, 0], "radii": [n_body_rounds * 0.33, 50]}, "colour": "light"})
    if "cow_spots" in sp.marks:
        st.colour("dark", sp.colours["dark"])
        n = n_body_rounds
        beside = [] if one_piece and "leaf_cap" not in sp.marks else [(0.5, 70, 0.18, 32)]
        for rf, az, rr, ra in [(0.35, -110, 0.2, 38), (0.65, 160, 0.16, 30)] + beside:
            body_part.setdefault("colours", []).append(
                {"ellipse": {"center": [n * rf, az], "radii": [max(1.5, n * rr), ra]}, "colour": "dark"})
