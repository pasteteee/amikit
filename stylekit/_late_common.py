"""Shared pieces of the style classes 16-21 (spooky, ugly, blind, weighted, puppet, reversible).

Species colours, the shared ears and faces, and small builders for faces and props, written once so each style module only
states what makes its style different (body plan, proportions, face). Not auto-imported (leading underscore); the style
modules import it.

Conventions (SPEC.md): X = the toy's left, Y = up, Z = front; a mirrored entry describes the toy's LEFT copy.
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..rounds import counts
from ..stylegen import species as S
from ..stylegen.base import Host
from ._kit1115 import Spec

BASE_COLOURS = {"blush": "#f6a3b5", "mouth": "#2a1d22", "black": "#1a1a1a", "white": "#f6f3ee"}

COLOUR_RU = {
    "main": "основной", "accent": "второй цвет", "inner": "внутренняя часть уха", "blush": "розовый (щёчки)",
    "mouth": "тёмный (вышивка)", "snout": "мордочка", "beak": "клюв", "tooth": "белый (зубы)",
    "eyeball": "белый (глазное яблоко)", "lid": "веко", "pumpkin": "оранжевый (тыква)", "stem": "зелёный (хвостик)",
    "pumpkin_rib": "тёмно-оранжевый (рёбра тыквы)", "scarf": "шарфик", "spots": "пятна",
    "bow": "бантик", "belly": "животик", "mane": "грива", "spot": "пятна", "hem": "кайма", "side_b": "второй цвет",
    "horn": "рожки", "tongue": "язык", "wing": "крылья",
}

# species: its Russian name, the main colour, the accent (muzzle, belly, a dog's ears), the inner ear, a lion's mane, a cow's
# spots. Pastel by default; styles may override them.
SPECIES = {
    "bear":     dict(ru="мишка", main="#b98a63", accent="#ecd8bf", inner="#ecd8bf"),
    "cat":      dict(ru="котик", main="#f0b37a", accent="#fbe6cf", inner="#f6b6c1"),
    "bunny":    dict(ru="зайка", main="#f2ede6", accent="#fbe9ee", inner="#f6b6c1"),
    "pig":      dict(ru="поросёнок", main="#f5b8c4", accent="#f19aac", inner="#f19aac"),
    "frog":     dict(ru="лягушка", main="#8fc46a", accent="#e8f2c8", inner=None),
    "fox":      dict(ru="лисичка", main="#ec8a45", accent="#fbf1e4", inner="#fbf1e4"),
    "mouse":    dict(ru="мышка", main="#b9b4b0", accent="#f6c3cc", inner="#f6c3cc"),
    "panda":    dict(ru="панда", main="#f6f3ee", accent="#2b2b2b", inner=None),
    "dog":      dict(ru="щенок", main="#d9b48a", accent="#8a5a3c", inner=None),
    "chick":    dict(ru="цыплёнок", main="#ffd95a", accent="#f39a3c", inner=None),
    "lion":     dict(ru="львёнок", main="#f2c46b", accent="#c7772f", inner="#c7772f", mane="#c7772f"),
    "elephant": dict(ru="слонёнок", main="#b7b9d6", accent="#f6c3cc", inner="#f6c3cc"),
    "sheep":    dict(ru="овечка", main="#f6f3ee", accent="#5b4a44", inner="#5b4a44"),
    "cow":      dict(ru="коровка", main="#f6f3ee", accent="#f5b8c4", inner="#f5b8c4", spots="#2b2b2b"),
    "monster":  dict(ru="монстрик", main="#a9a1d8", accent="#e9e4fb", inner=None),
    "ghost":    dict(ru="привидение", main="#f6f3ee", accent="#f6f3ee", inner=None),
}


def species_ru(sp: str) -> str:
    return SPECIES.get(sp, {}).get("ru", sp)


def colours_ru(colours: dict) -> dict:
    """The Russian names of these colours; one that is not in the list is named by its shade in the pattern."""
    return {k: COLOUR_RU[k] for k in colours if k in COLOUR_RU and k not in ("black", "white")}


def nrounds(rounds) -> int:
    return len(counts(rounds))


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


# ---- the features all styles share -------------------------------------------------------------------------

def _shared(spec, sp, steps, on, crown, own):
    c, plain = spec["colours"], S.SPECIES["bear" if sp == "lion" else sp]
    yarns = {"main": c["main"]}
    if "accent" in c:                                  # (the names of the yarns in these styles)
        yarns.update(light={"panda": c["main"], "dog": "#f3e2c8"}.get(sp, c["accent"]), inner=c.get("inner", c["accent"]),
                     dark=c["accent"] if sp in ("dog", "panda") else plain.colours["dark"])
    kind = replace(plain, **{"marks": [m for m in plain.marks if m != "belly"], **(own or {})}, colours={**plain.colours, **yarns})
    return Spec(spec, thread="mouth" if "mouth" in c else "dark"), kind, Host(on, steps, crown_at_start=crown)


def shared_ears(spec, sp, steps, on="body", crown=False, own=None, at=None, **ears):
    """The ears every style shares (stylegen/species.py) on the piece that is the animal's head: `steps`, its rounds down to
    the neck, worked from the top down (`crown`) or from the bottom up. own: other traits (`Species`) it has here; at, ears:
    where they are sewn on when not where they always are, options of `add_ears`."""
    st, kind, host = _shared(spec, sp, steps, on, crown, own)
    S.add_ears(st, kind, host, **ears)
    if at:
        for e in (e for e in spec["assembly"] if e["part"] == "ear"):
            e.update(at)


def shared_face(spec, sp, steps, eyes, on="body", crown=False, own=None, **face):
    """... and their face. eyes: how far down the head they are (a share of its rounds), how far round it (degrees), how big."""
    st, kind, host = _shared(spec, sp, steps, on, crown, own)
    down, az, mm = eyes
    return S.add_face(st, kind, host, eye_from_top=down * host.n, eye_az=az, eye_mm=mm, **face)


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


def add_bow(spec, on, where="ear_R", colour="bow"):
    """A bow that finds its own place by the ear (see presets.py)."""
    spec["colours"].setdefault("bow", "#2b2b2b")
    spec["parts"].append({"id": "bow", "preset": "bow", "where": where, "colour": colour})
    entry(spec, "bow", on=on)


def finish(spec):
    """Drop keys the engine does not read (the style id travels in the file name / caller)."""
    spec.pop("style", None)
    return spec
