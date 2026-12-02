"""Species: what turns a style's body plan into a cat, a bunny, a bear... Ears, muzzle / nose / mouth, colours,
tail and one iconic cue. Every feature is placed relative to a Host (the piece that carries the face), so the
same species works on a 5 cm keychain head, a 60-st chibi head or a mochi ball."""
from __future__ import annotations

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
}

SPECIES = {
    "cat": Species("cat", "cat", "Cat", PALETTE["cat"], "pointed", 1.05, "none", "tri", "w", "tube"),
    "bunny": Species("bunny", "bunny", "Bunny", PALETTE["bunny"], "long", 1.0, "none", "tri", "u", "pom"),
    "bear": Species("bear", "bear", "Bear", PALETTE["bear"], "round", 0.75, "bear", "oval", "u", "ball"),
    "dog": Species("dog", "dog", "Puppy", PALETTE["dog"], "floppy", 1.4, "bear", "oval", "u", "tube"),
    "pig": Species("pig", "pig", "Piglet", PALETTE["pig"], "pig", 1.0, "pig", "none", "u", "curl"),
    "cow": Species("cow", "cow", "Cow", PALETTE["cow"], "cow", 1.0, "cow", "none", "none", "tube", ["cow_spots"], 0.08),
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
}


def small_cone(em, colour, inner):
    """A small pointed ear (keychains, mochi, food): a cone worked from mr 4 by +2 a round, left open and pressed
    flat (flatten 0.75), with the inside coloured. The spoon preset crumples on 4-5 rounds of thin yarn."""
    steps, n = ["mr 4"], 4
    while n + 2 <= em:
        n += 2
        steps.append(str(n))
    p = dict(colour=colour, rounds=steps, end="open", stuff="none", flatten=0.75)
    if inner:
        p["colours"] = [{"inner": True, "colour": inner, "from": 2, "width": 0.5}]
    return p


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
        em = _ear_max("pointed", M, sz)
        if em <= 15:
            st.part("ear", **small_cone(em, c, inner_c))
        else:
            st.part("ear", colour=c, preset="ear", kind="pointed", max=em, inner=inner_c)
        st.place("ear", on=host.id, at={"round": host.r(min(0.32 * N, ear_round(host, em, 0.12 * N + 0.6))), "az": 44 * spread},
                 dir=[0.5, 1, 0.12], mirror=True, sink=1)
        if "ear_tips" in sp.marks:
            st.colour("dark", sp.colours["dark"])
            st.parts[-1]["colours"] = [{"rounds": [1, 2], "colour": "dark"}]
    elif k == "round":
        if M < 48:
            # small head (keychain): a shallow open cup pressed flat; a dish of thin yarn reads as a Mickey ear
            st.part("ear", colour=("dark" if "panda" in sp.marks else c), rounds=["mr 6", "10", "even 1"],
                    end="open", stuff="none", flatten=0.55)
            if "panda" in sp.marks:
                st.colour("dark", sp.colours["dark"])
            st.place("ear", on=host.id, at={"round": host.r(max(3.5, 0.22 * N)), "az": 58 * spread},
                     dir=[0.55, 1, 0.05], mirror=True)
            return
        rm = max(12, int(round(0.27 * M * sz)))
        rm = rm if rm <= 12 else int(round(rm / 6)) * 6
        steps = ["mr 6", str(rm)] if rm <= 12 else ["mr 6", f"inc 6 to {rm}"]
        st.part("ear", colour=("dark" if "panda" in sp.marks else c), preset="ear", kind="round",
                rounds=steps + ["even 1", str(rm - max(1, rm // 6))])
        if "panda" in sp.marks:
            st.colour("dark", sp.colours["dark"])
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.2 * N)), "az": 60 * spread},
                 dir=[0.6, 1, 0], mirror=True)
        if "panda" not in sp.marks:
            st.colour("light", sp.colours["light"])
            st.part("inner_ear", rounds=["mr 6"] if rm < 18 else ["mr 6", "12"], colour="light", end="open",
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
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.13 * N + 0.5)), "az": 28 * spread},
                 dir=[0.22, 1, -0.05], mirror=True, sink=1)
    elif k == "lop":
        L = max(8, int(round(N * 0.9 * sz)))
        st.part("ear", colour=c, preset="ear", kind="lop", max=max(16, _ear_max("lop", M, sz)), length=L,
                inner="inner")
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.18 * N)), "az": 82 * spread},
                 dir=[0.75, 0.45, -0.1], front=[0, -1, 0.45], mirror=True)
    elif k == "floppy":
        st.colour("dark", sp.colours["dark"])
        st.part("ear", colour="dark", preset="ear", kind="floppy", max=_ear_max("floppy", M, sz),
                length=max(2, int(round(N * 0.12 * sz))), hang=True)
        st.place("ear", on=host.id, at={"round": host.r(max(2.5, 0.16 * N)), "az": 70 * spread},
                 front=[0, -1, 0.45], mirror=True)
    elif k == "pig":
        em = _ear_max("pointed", M, 0.75 * sz)
        if em <= 15:
            st.part("ear", **small_cone(em, c, inner_c))
        else:
            st.part("ear", colour=c, preset="ear", kind="pointed", max=em, inner=inner_c)
        st.place("ear", on=host.id, at={"round": host.r(min(0.32 * N, ear_round(host, em, 0.16 * N))), "az": 46 * spread},
                 dir=[0.55, 0.9, 0.45], mirror=True, sink=1)
    elif k == "cow":
        st.colour("horn", sp.colours["horn"]); st.colour("dark", sp.colours["dark"])
        st.part("ear", colour="dark", preset="ear", kind="floppy", max=_ear_max("floppy", M, 0.8 * sz),
                length=max(1, int(round(N * 0.08))), inner="inner")
        st.place("ear", on=host.id, at={"round": host.r(max(3, 0.3 * N)), "az": 82 * spread},
                 dir=[1, 0.15, 0.05], front=[0, 0.3, 1], mirror=True, sink=1)
        hl = max(1, int(round(N * 0.08)))
        st.part("horn", rounds=["mr 4", "6", f"even {hl}"], colour="horn", end="open", stuff="firm")
        st.place("horn", on=host.id, at={"round": host.r(max(2.2, 0.12 * N)), "az": 40 * spread},
                 dir=[0.45, 1, 0], mirror=True)
    elif k == "frog":
        # eye bumps: closed half balls on the crown carrying the eyes (the frog's ears)
        b = max(12, (M // 4) // 6 * 6)
        st.part("bump", rounds=["mr 6", f"inc 6 to {b}", "even 2", f"dec 6 to {max(6, b - 6)}"],
                colour=c, end="open", stuff="firm")
        st.place("bump", on=host.id, at={"round": host.r(max(2.5, 0.2 * N)), "az": 34 * spread},
                 dir=[0.35, 1, 0.35], mirror=True)
    else:
        raise ValueError(f"ear kind {k}")


def add_face(st, sp: Species, host, eye_from_top, eye_az, eye_mm, *, highlight=True, nose_mm=None,
             blush=True, blush_mm=None, closed_eyes=False, mouth_k=1.0):
    """Eyes, muzzle or nose, mouth, blush and face markings. eye_from_top: rounds below the crown."""
    e_r = host.r(eye_from_top - sp.eye_lift * host.n)
    gauge = st.yarn["round_mm"]
    nose_mm = nose_mm or max(3.0, eye_mm * 0.55)
    st.colour("nose", sp.colours["nose"]); st.colour("dark", sp.colours["dark"])
    st.colour("light", sp.colours["light"])
    if sp.ear == "frog":
        # eyes on the bumps
        if closed_eyes:
            pass
        st.add_face(type="safety_eye", on="bump", at={"round": 2.2, "az": 0}, size_mm=eye_mm, mirror=True,
                    highlight=highlight, id="eye")
    elif closed_eyes:
        w = max(2.0, eye_mm * 0.5 / (host.m * st.yarn["stitch_mm"] / 360))   # deg half-width
        rr = e_r
        st.add_face(type="stitch", on=host.id,
                    points=[[host.down(rr, 0.35), eye_az - w], [host.down(rr, -0.25), eye_az - w * 0.35],
                            [host.down(rr, -0.25), eye_az + w * 0.35], [host.down(rr, 0.35), eye_az + w]],
                    colour="dark", thickness_mm=max(0.8, eye_mm * 0.14), mirror=True, id="eye")
    else:
        st.add_face(type="safety_eye", on=host.id, at={"round": e_r, "az": eye_az}, size_mm=eye_mm, mirror=True,
                    highlight=highlight, id="eye")
    # muzzle / nose / mouth
    deg_per_mm = 360.0 / (host.m * st.yarn["stitch_mm"])
    if sp.muzzle in ("bear", "cow", "pig"):
        M = host.m
        if sp.muzzle == "pig":
            if M >= 48:
                steps = ["mr 6", "12", "18", "blo 18", "even 2"]
            elif M >= 36:
                steps = ["mr 6", "12", "blo 12", "even 1"]
            else:
                steps = ["mr 5", "10", "blo 10"]
            col = "light"
        else:
            ch = max(3, int(round(M / (15 if sp.muzzle == "bear" else 12))))
            n0 = 2 * ch
            inc = 2 if sp.muzzle == "bear" else 3
            if M < 40:
                inc -= 1
            steps = [f"ch {ch}"] + [str(n0 + 6 * (i + 1)) for i in range(inc)] + \
                ["even 1" if sp.muzzle == "bear" else "even 2"]
            col = "light"
        drop = {"bear": max(1.0, 0.07 * host.n), "pig": max(1.2, 0.09 * host.n), "cow": max(1.6, 0.15 * host.n)}
        mz_r = host.down(e_r, drop[sp.muzzle])
        st.part("muzzle", rounds=steps, colour=col, end="open", stuff="medium" if sp.muzzle == "cow" else "light")
        st.place("muzzle", on=host.id, at={"round": mz_r, "az": 0}, dir=[0, -0.12, 1], sink=1)
        mn = len(steps) if not steps[0].startswith("ch") else len(steps)
        if sp.muzzle == "pig":
            st.add_face(type="satin", on="muzzle", at={"round": 1.6, "az": 90}, width_mm=max(1.6, nose_mm * 0.4),
                        height_mm=max(2.2, nose_mm * 0.6), shape="oval", colour="nose", thickness_mm=1.2,
                        mirror=True, id="nostril")
        elif sp.muzzle == "cow":
            st.add_face(type="satin", on="muzzle", at={"round": 2.0, "az": 70}, width_mm=max(1.6, nose_mm * 0.35),
                        height_mm=max(2.2, nose_mm * 0.55), shape="oval", colour="nose", thickness_mm=1.2,
                        mirror=True, id="nostril")
        else:
            st.add_face(type="satin", on="muzzle", at={"round": 1.0, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.72, shape="oval", colour="nose", thickness_mm=1.3, id="nose")
            if sp.mouth != "none":
                a = min(1.6, mn - 0.6)
                st.add_face(type="stitch", on="muzzle", points=[[0.8, 180], [a, 180]], colour="dark",
                            thickness_mm=0.9, id="line")
                st.add_face(type="stitch", on="muzzle", points=[[a, 180], [a + 0.45, 162], [a + 0.25, 145]],
                            colour="dark", thickness_mm=0.9, mirror=True, id="smile")
    else:
        n_r = host.down(e_r, max(0.9, 0.055 * host.n))
        if sp.nose == "tri":
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.72, shape="triangle", colour="nose", thickness_mm=1.2, id="nose")
        elif sp.nose == "oval":
            st.add_face(type="satin", on=host.id, at={"round": n_r, "az": 0}, width_mm=nose_mm,
                        height_mm=nose_mm * 0.7, shape="oval", colour="nose", thickness_mm=1.3, id="nose")
        m_r = host.down(n_r, 0.55 * mouth_k)
        w = 2.4 * gauge * deg_per_mm * mouth_k                   # half width of the mouth in degrees
        dip = 0.5 * mouth_k
        if sp.mouth == "w":
            st.add_face(type="stitch", on=host.id,
                        points=[[m_r, 0], [host.down(m_r, dip), w * 0.5], [host.down(m_r, 0.05), w]],
                        colour="dark", thickness_mm=0.9, mirror=True, id="mouth")
        elif sp.mouth == "u":
            st.add_face(type="stitch", on=host.id,
                        points=[[m_r, -w * 0.8], [host.down(m_r, dip * 0.8), -w * 0.4], [host.down(m_r, dip), 0],
                                [host.down(m_r, dip * 0.8), w * 0.4], [m_r, w * 0.8]],
                        colour="dark", thickness_mm=0.9, id="mouth")
    if blush:
        st.colour("blush", "#ff9eb5")
        st.add_face(type="blush", on=host.id, at={"round": host.down(e_r, 1.4), "az": eye_az + 17},
                    size_mm=blush_mm or max(5, eye_mm * 0.9), colour="blush", mirror=True, strength=0.6)
    # markings
    if "panda" in sp.marks:
        st.part("eye_patch", rounds=["mr 6", "inc 6 to 12"] if host.m < 48 else ["ch 5", "inc 6 to 22"],
                colour="dark", end="open", stuff="none")
        st.place("eye_patch", on=host.id, applique=True, anchor="eye", mirror=True, lift=0.8, roll=-30)
    if "fox_face" in sp.marks:
        # white cheeks and chin: a triangle from beside the eyes down to the chin on the centre line
        host_part = next(p for p in st.parts if p["id"] == host.id)
        top = host.down(e_r, -0.4)
        host_part.setdefault("colours", []).append(
            {"shape": [[top, -eye_az - 32], [top, eye_az + 32], [host.down(e_r, max(3.0, 0.3 * host.n)), 0]],
             "colour": "light"})


def add_tail(st, sp: Species, host, at_round, size=1.0, colour="main"):
    k = sp.tail
    st.colour("main", sp.colours["main"])
    if k == "none":
        return
    s = st.yarn["stitch_mm"]
    if k == "tube":
        L = max(4, int(round(10 * size)))
        st.part("tail", rounds=["mr 6", "9" if size >= 0.7 else "6", f"even {L}"], colour=colour, end="open",
                stuff="light", bend={"deg": 70, "at": max(2, L // 2), "over": 3, "toward": [0.6, 1, 0]})
        st.place("tail", on=host.id, at={"round": at_round, "az": 165}, dir=[0.3, -0.1, -1])
    elif k in ("pom", "ball"):
        col = "light" if k == "pom" else colour
        st.colour("light", sp.colours["light"])
        steps = ["mr 6", "12", "even 1", "6"] if size < 0.8 else ["mr 6", "12", "18", "even 1", "12", "6"]
        st.part("tail", rounds=steps, colour=col, stuff="firm")
        st.place("tail", on=host.id, at={"round": at_round, "az": 180}, attach="end", dir=[0, -0.2, -1], sink=3)
    elif k == "curl":
        st.part("tail", colour=colour, cord={"length_mm": 40 * size, "thickness_mm": 3.0 * min(1, size + 0.2),
                                            "curl_deg": 720, "slip_back": True})
        st.place("tail", on=host.id, at={"round": at_round, "az": 180}, dir=[0, 0.3, -1], toward=[1, 0.4, 0])
    elif k == "fluffy":
        st.colour("light", sp.colours["light"])
        L = max(4, int(round(8 * size)))
        st.part("tail", rounds=["mr 6", "12", "18" if size >= 0.8 else "15", f"even {L}", "15", "12"],
                colour=colour, end="open", stuff="medium", colours=[{"rounds": [1, 3], "colour": "light"}],
                bend={"deg": 60, "at": max(3, L // 2 + 2), "over": 3, "toward": [0.8, 0.6, 0]})
        st.place("tail", on=host.id, at={"round": at_round, "az": 160}, dir=[0.5, 0, -1])


def body_marks(st, sp: Species, body_part, n_body_rounds, crown_at_start=False):
    """Belly patch, cow spots, panda legs and the like on a body piece (a dict already in st.parts)."""
    if "belly" in sp.marks or sp.id in ("fox",):
        st.colour("light", sp.colours["light"])
        mid = n_body_rounds * 0.45
        body_part.setdefault("colours", []).append(
            {"ellipse": {"center": [mid, 0], "radii": [n_body_rounds * 0.33, 50]}, "colour": "light"})
    if "cow_spots" in sp.marks:
        st.colour("dark", sp.colours["dark"])
        n = n_body_rounds
        for i, (rf, az, rr, ra) in enumerate([(0.5, 70, 0.18, 32), (0.35, -110, 0.2, 38), (0.65, 160, 0.16, 30)]):
            body_part.setdefault("colours", []).append(
                {"ellipse": {"center": [n * rf, az], "radii": [max(1.5, n * rr), ra]}, "colour": "dark"})
