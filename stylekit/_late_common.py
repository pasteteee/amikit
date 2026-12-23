"""Shared pieces of the style classes 16-21 (spooky, ugly, blind, weighted, puppet, reversible).

Species data and small builders for ears, snouts, faces and props, written once so each style module only states
what makes its style different (body plan, proportions, face). Not auto-imported (leading underscore); the style
modules import it.

Conventions (SPEC.md): X = the toy's left, Y = up, Z = front; a mirrored entry describes the toy's LEFT copy.
"""
from __future__ import annotations

import math

from ..rounds import counts

BASE_COLOURS = {"blush": "#f6a3b5", "mouth": "#2a1d22", "black": "#1a1a1a", "white": "#f6f3ee"}

COLOUR_RU = {
    "main": "основной", "accent": "второй цвет", "inner": "внутренняя часть уха", "blush": "розовый (щёчки)",
    "mouth": "тёмный (вышивка)", "snout": "мордочка", "beak": "клюв", "tooth": "белый (зубы)",
    "eyeball": "белый (глазное яблоко)", "lid": "веко", "pumpkin": "оранжевый (тыква)", "stem": "зелёный (хвостик)",
    "pumpkin_rib": "тёмно-оранжевый (рёбра тыквы)", "scarf": "шарфик", "spots": "пятна",
    "bow": "бантик", "belly": "животик", "mane": "грива", "spot": "пятна", "hem": "кайма", "side_b": "второй цвет",
    "horn": "рожки", "tongue": "язык", "wing": "крылья",
}

# species: main colour, accent (snout / belly), inner ear, ears (kind for presets.ear_rounds or a custom key),
# snout kind, nose kind, extras. Colours are pastel by default; styles may override.
SPECIES = {
    "bear":     dict(ru="мишка", main="#b98a63", accent="#ecd8bf", inner="#ecd8bf", ears="round", snout="oval",
                     nose="oval"),
    "cat":      dict(ru="котик", main="#f0b37a", accent="#fbe6cf", inner="#f6b6c1", ears="pointed", snout=None,
                     nose="triangle"),
    "bunny":    dict(ru="зайка", main="#f2ede6", accent="#fbe9ee", inner="#f6b6c1", ears="long", snout=None,
                     nose="triangle"),
    "pig":      dict(ru="поросёнок", main="#f5b8c4", accent="#f19aac", inner="#f19aac", ears="pointed",
                     snout="pig", nose=None),
    "frog":     dict(ru="лягушка", main="#8fc46a", accent="#e8f2c8", inner=None, ears="eyebumps", snout=None,
                     nose=None),
    "fox":      dict(ru="лисичка", main="#ec8a45", accent="#fbf1e4", inner="#fbf1e4", ears="pointed", snout=None,
                     nose="oval"),
    "mouse":    dict(ru="мышка", main="#b9b4b0", accent="#f6c3cc", inner="#f6c3cc", ears="disc", snout=None,
                     nose="oval"),
    "panda":    dict(ru="панда", main="#f6f3ee", accent="#2b2b2b", inner=None, ears="round_dark", snout=None,
                     nose="oval"),
    "dog":      dict(ru="щенок", main="#d9b48a", accent="#8a5a3c", inner=None, ears="floppy", snout="oval",
                     nose="oval"),
    "chick":    dict(ru="цыплёнок", main="#ffd95a", accent="#f39a3c", inner=None, ears=None, snout="beak",
                     nose=None),
    "lion":     dict(ru="львёнок", main="#f2c46b", accent="#c7772f", inner="#c7772f", ears="round", snout="oval",
                     nose="triangle", mane="#c7772f"),
    "elephant": dict(ru="слонёнок", main="#b7b9d6", accent="#f6c3cc", inner="#f6c3cc", ears="disc_big",
                     snout="trunk", nose=None),
    "sheep":    dict(ru="овечка", main="#f6f3ee", accent="#5b4a44", inner="#5b4a44", ears="floppy", snout=None,
                     nose=None),
    "cow":      dict(ru="коровка", main="#f6f3ee", accent="#f5b8c4", inner="#f5b8c4", ears="floppy", snout="cow",
                     nose=None, spots="#2b2b2b"),
    "monster":  dict(ru="монстрик", main="#a9a1d8", accent="#e9e4fb", inner=None, ears="horns", snout=None,
                     nose=None),
    "ghost":    dict(ru="привидение", main="#f6f3ee", accent="#f6f3ee", inner=None, ears=None, snout=None,
                     nose=None),
}


def species_ru(sp: str) -> str:
    return SPECIES.get(sp, {}).get("ru", sp)


def colours_ru(colours: dict) -> dict:
    """The Russian names of these colours; one that is not in the list is named by its shade in the pattern."""
    return {k: COLOUR_RU[k] for k in colours if k in COLOUR_RU and k not in ("black", "white")}


def maxc(rounds) -> int:
    return max(counts(rounds))


def nrounds(rounds) -> int:
    return len(counts(rounds))


def widest_round(rounds) -> float:
    """1-based middle of the band of widest rounds."""
    c = counts(rounds)
    m = max(c)
    idx = [i + 1 for i, n in enumerate(c) if n == m]
    return (idx[0] + idx[-1]) / 2


def part(spec, pid, rounds, colour="main", end="closed", stuff=None, name_en=None, name_ru=None, **kw):
    p = {"id": pid, "rounds": list(rounds), "colour": colour, "end": end}
    if stuff:
        p["stuff"] = stuff
    if name_en:
        p["name_en"] = name_en
    if name_ru:
        p["name_ru"] = name_ru
    p.update(kw)
    spec["parts"].append(p)
    return p


def entry(spec, part_id, **kw):
    e = {"part": part_id}
    e.update(kw)
    spec["assembly"].append(e)
    return e


def face(spec, **kw):
    spec["face"].append(kw)
    return kw


# ---- ears --------------------------------------------------------------------------------------------------

def add_ears(spec, sp, on, head_max, rnd, az=62, scale=1.0, lean=(0.7, 1.0, 0.05), colour="main", inner=True):
    """Ears of a species on piece `on` at round `rnd`, az +-`az` (a mirrored pair). Returns the part ids used.
    Uses the designers' ear presets (presets.py) where a species has a standard ear; custom small pieces for the
    rest (frog eye bumps, mouse discs, horns)."""
    info = SPECIES[sp]
    kind = info.get("ears")
    if not kind:
        return []
    inner_c = "inner" if (inner and info.get("inner")) else None
    if kind in ("round", "pointed", "long", "floppy"):
        rel = {"round": 0.36, "pointed": 0.31, "long": 0.33, "floppy": 0.38}[kind]
        M = max(10, rel * head_max * scale)
        p = {"id": "ear", "preset": "ear", "kind": kind, "max": round(M), "colour": colour,
             "name_en": "ear", "name_ru": "ушко"}
        if kind == "round" and M < 15:
            # small heads (minis): the preset's smallest dish (18 st) is too big; a 12-st dish
            p["rounds"] = ["mr 6", "9", "even 1"]
        if kind == "long":
            p["length"] = max(5, int(round(9 * scale)))
        if kind == "floppy":
            p["hang"] = True
        if inner_c and kind != "round":
            p["inner"] = inner_c
        spec["parts"].append(p)
        e = {"part": "ear", "on": on, "at": {"round": rnd, "az": az}, "mirror": True}
        if kind in ("pointed", "long"):
            e["dir"] = list(lean)
        if kind == "round" and inner_c:
            n = 6 if head_max < 40 else 12
            part(spec, "inner_ear", ["mr 6"] + ([] if n == 6 else ["12"]), colour=inner_c, end="open", stuff="none",
                 name_en="inner ear", name_ru="внутренняя часть ушка")
            spec["assembly"].append(e)
            entry(spec, "inner_ear", on="ear", at={"round": "start"}, applique=True, mirror=True)
            return ["ear", "inner_ear"]
        spec["assembly"].append(e)
        return ["ear"]
    if kind == "round_dark":
        M = max(12, int(round(0.36 * head_max * scale / 6)) * 6)
        rr = ["mr 6", f"inc 6 to {M}", "even 1", str(M * 3 // 4)] if M > 12 else ["mr 6", "9", "even 1"]
        part(spec, "ear", rr, colour="accent", end="open",
             stuff="none", dish=0.5, name_en="ear", name_ru="ушко")
        entry(spec, "ear", on=on, at={"round": rnd, "az": az}, mirror=True, attach="edge", face=[0.1, 0.25, 1.0],
              sink=round(0.55 * widest_round(rr) * spec["yarn"]["round_mm"], 1))
        return ["ear"]
    if kind in ("disc", "disc_big"):
        M = 18 if kind == "disc" else 24
        M = max(9, int(round(M * scale * head_max / 42 / 3)) * 3)
        rr = ["mr 6", f"inc 6 to {M}"] if M % 6 == 0 else ["mr 6", str(M)]
        part(spec, "ear", rr, colour=colour,
             end="open", stuff="none",
             name_en="ear", name_ru="ушко (кружок)",
             colours=[{"rounds": [1, max(1, M // 6 - 1)], "colour": inner_c}] if inner_c else [])
        sink_mm = round(0.45 * nrounds(rr) * spec["yarn"]["round_mm"], 1)
        entry(spec, "ear", on=on, at={"round": rnd, "az": az + (12 if kind == "disc_big" else 0)}, mirror=True,
              attach="edge", face=[0.15, 0.1, 1.0], dir=[1, 0.6 if kind == "disc" else 0.0, -0.1], sink=sink_mm)
        return ["ear"]
    if kind == "eyebumps":
        M = max(12, int(round(0.42 * head_max * scale / 6)) * 6)
        part(spec, "eyebump", ["mr 6", f"inc 6 to {M}", "even 2"], colour=colour, end="open", stuff="firm",
             name_en="eye bump", name_ru="бугорок для глаза")
        entry(spec, "eyebump", on=on, at={"round": rnd, "az": az * 0.55}, mirror=True, dir=[0.35, 1, 0.45])
        return ["eyebump"]
    if kind == "horns":
        part(spec, "horn", ["mr 4", "6", "8", "even 2"], colour="horn", end="open", stuff="light",
             name_en="horn", name_ru="рожка")
        spec["colours"].setdefault("horn", "#f6e3a8")
        entry(spec, "horn", on=on, at={"round": rnd, "az": az * 0.6}, mirror=True, dir=[0.5, 1, 0.1])
        return ["horn"]
    return []


# ---- snouts, noses, beaks -----------------------------------------------------------------------------------

def add_snout(spec, sp, on, rnd, scale=1.0, colour=None):
    """A species' snout piece (oval muzzle, pig snout, beak, trunk) at (rnd, az 0) of `on`. Returns where the nose
    goes: (piece, round) or None."""
    info = SPECIES[sp]
    kind = info.get("snout")
    col = colour or "accent"
    if kind == "oval":
        n = max(3, int(round(4 * scale)))
        part(spec, "muzzle", [f"ch {n}", f"inc 6 to {2 * n + 6}", "even 1"], colour=col, end="open",
             stuff="light", name_en="muzzle", name_ru="мордочка")
        entry(spec, "muzzle", on=on, at={"round": rnd, "az": 0}, dir=[0, -0.05, 1])
        return ("muzzle", 1.0)
    if kind == "pig":
        M = max(12, int(round(18 * scale / 6)) * 6)
        part(spec, "snout", ["mr 6", f"inc 6 to {M}", "blo " + str(M), "even 1"], colour="accent", end="open",
             stuff="light", name_en="snout", name_ru="пятачок")
        entry(spec, "snout", on=on, at={"round": rnd, "az": 0}, dir=[0, 0, 1])
        face(spec, type="satin", on="snout", at={"round": 1.7, "az": 85}, width_mm=1.8, height_mm=3.0,
             shape="oval", colour="mouth", thickness_mm=1.0, mirror=True, id="nostril")
        return None
    if kind == "cow":
        part(spec, "snout", ["ch 5", "inc 6 to 22", "even 2"], colour="accent", end="open", stuff="light",
             name_en="snout", name_ru="мордочка")
        entry(spec, "snout", on=on, at={"round": rnd, "az": 0}, dir=[0, -0.1, 1])
        face(spec, type="satin", on="snout", at={"round": 1.8, "az": 80}, width_mm=2.2, height_mm=3.0,
             shape="oval", colour="mouth", thickness_mm=1.1, mirror=True, id="nostril")
        return None
    if kind == "beak":
        spec["colours"].setdefault("beak", "#f39a3c")
        part(spec, "beak", ["mr 4", "6", "8"], colour="beak", end="open", stuff="light", name_en="beak",
             name_ru="клювик")
        entry(spec, "beak", on=on, at={"round": rnd, "az": 0}, dir=[0, -0.1, 1])
        return None
    if kind == "trunk":
        part(spec, "trunk", ["mr 6", "blo 6", "8", "even 3", "9", "even 3", "10", "even 2"], colour="main",
             end="open", stuff="light", name_en="trunk", name_ru="хобот",
             bend={"deg": 55, "at": 6, "over": 3, "toward": [0, 1, 0.4]})
        entry(spec, "trunk", on=on, at={"round": rnd, "az": 0}, dir=[0, -0.25, 1], attach="end")
        return None
    return ("head", rnd)


def add_nose(spec, sp, where, size=6.0):
    kind = SPECIES[sp].get("nose")
    if not kind or not where:
        return
    on, rnd = where
    if kind == "triangle":
        face(spec, type="satin", on=on, at={"round": rnd, "az": 0}, width_mm=size, height_mm=size * 0.7,
             shape="triangle", colour="inner" if "inner" in spec["colours"] else "mouth", thickness_mm=1.3, id="nose")
    else:
        face(spec, type="safety_nose", on=on, at={"round": rnd, "az": 0}, size_mm=[size * 1.1, size * 0.8],
             shape="oval", id="nose")


# ---- faces -------------------------------------------------------------------------------------------------

def eyes(spec, on, rnd, az, size, highlight=True, **kw):
    face(spec, type="safety_eye", on=on, at={"round": rnd, "az": az}, size_mm=size, mirror=True,
         highlight=highlight, id="eye", **kw)


def smile(spec, on, rnd, w=4.0, depth=0.8, thickness=1.0, colour="mouth", id="smile"):
    """A small U smile centred at az 0, `w` degrees each side, bottom `depth` rounds lower."""
    face(spec, type="stitch", on=on, points=[[rnd, -w], [rnd + depth * 0.8, -w * 0.45], [rnd + depth, 0],
                                             [rnd + depth * 0.8, w * 0.45], [rnd, w]],
         colour=colour, thickness_mm=thickness, id=id)


def frown(spec, on, rnd, w=4.0, depth=0.8, thickness=1.0, colour="mouth", id="frown"):
    face(spec, type="stitch", on=on, points=[[rnd + depth, -w], [rnd + depth * 0.2, -w * 0.45], [rnd, 0],
                                             [rnd + depth * 0.2, w * 0.45], [rnd + depth, w]],
         colour=colour, thickness_mm=thickness, id=id)


def blush(spec, on, rnd, az, size=9.0):
    face(spec, type="blush", on=on, at={"round": rnd, "az": az}, size_mm=size, colour="blush", mirror=True)


def brows(spec, on, rnd, az, w=8.0, angry=True, thickness=1.2, colour="mouth"):
    """Slanted brows over the eyes (angry: the inner ends lower)."""
    d = 0.9 if angry else -0.9
    face(spec, type="stitch", on=on, points=[[rnd + d, az - w / 2], [rnd - d * 0.2, az + w / 2]], colour=colour,
         thickness_mm=thickness, mirror=True, id="brow")


# ---- props -------------------------------------------------------------------------------------------------

def add_pumpkin(spec, on, rnd, az, size=1.0):
    """A small upright pumpkin held in front (orange squashed ball with vertical ribs, green stem on top)."""
    spec["colours"].setdefault("pumpkin", "#f08a2c")
    spec["colours"].setdefault("stem", "#5f8f3a")
    spec["colours"].setdefault("pumpkin_rib", "#c9651a")
    M = max(18, int(round(24 * size / 6)) * 6)
    p_rounds = ["mr 6", f"inc 6 to {M}", "even 3", "dec 6 to 6"]
    n_p = nrounds(p_rounds)
    part(spec, "pumpkin", p_rounds, colour="pumpkin", stuff="firm",
         name_en="pumpkin", name_ru="тыковка", squash=0.25)
    # Upright axis: attach="end" with dir=[0, 1, 0] puts round 1 (start) at the TOP pole and round M at bottom.
    # Negative sink shifts the upright ball outward along +nP so its back nests ~3.5 mm into the holder's belly.
    r_mm = M * float(spec["yarn"]["stitch_mm"]) / (2 * math.pi)
    entry(spec, "pumpkin", on=on, at={"round": rnd, "az": az}, dir=[0, 1, 0],
          sink=-round(r_mm - 3.0, 1), sink_dir=[0, 0, -1])
    part(spec, "stem", ["mr 4", "even 2"], colour="stem", end="open", stuff="none", name_en="stem",
         name_ru="хвостик тыквы")
    entry(spec, "stem", on="pumpkin", at={"round": "start"}, dir=[0, 1, 0.15])
    for i, a in enumerate((0, 60, 120, 180, 240, 300)):
        face(spec, type="stitch", on="pumpkin", points=[[1.5, a], [n_p / 2 + 0.5, a], [n_p - 0.5, a]],
             colour="pumpkin_rib", thickness_mm=0.9, id=f"rib{i}")


def add_bow(spec, on, rnd, az, colour="bow"):
    """A crocheted 3D bow: two symmetric stuffed lobes, pressed flat, pointing left and right from a little knot
    (the flat-strip bow reads as a plank, 2026-12-02 review)."""
    spec["colours"].setdefault("bow", "#2b2b2b")
    part(spec, "bow_lobe", ["mr 6", "9", "12", "9", "6"], colour=colour, stuff="light", flatten=0.55,
         name_en="bow lobe", name_ru="петля бантика")
    part(spec, "bow_knot", ["mr 6", "even 1", "6"], colour=colour, stuff="light", name_en="bow knot",
         name_ru="узелок бантика")
    a = math.radians(az)
    side = [math.cos(a), 0.0, -math.sin(a)]          # along the surface, across the bow
    out = [math.sin(a), 0.35, math.cos(a)]
    for k, s in (("bow_l", 1), ("bow_r", -1)):
        entry(spec, "bow_lobe", name=k, on=on, at={"round": rnd, "az": az + s * 4},
              dir=[round(side[0] * s + out[0] * 0.18, 3), round(out[1] * 0.18, 3),
                   round(side[2] * s + out[2] * 0.18, 3)], sink=2.0, front=out)
    entry(spec, "bow_knot", on=on, at={"round": rnd, "az": az}, sink=1.5)


def finish(spec):
    """Drop keys the engine does not read (the style id travels in the file name / caller)."""
    spec.pop("style", None)
    return spec
