"""19 Weighted / stress toy: a squishy palm ball or a heavy lap animal with pellets in the bottom.

What makes the style (style-references/19-weighted):
- Bulky chenille (plush) yarn: big soft stitches, few rounds, a velvety look; one or two calm colours, often an
  ombre or a white belly on the bottom half.
- Palm toys: ONE ball, wider than tall (h/w ~0.8), with a FLAT heavy bottom (a back-loop round where the base turns
  up) - it sits like a mochi and squashes in the hand. Whale: the same ball + a small tail fin and a white belly.
- Lap toys (frog): a big squat body with long, thin, dangly legs that flop over the edge (the weight sits in the
  body and the feet).
- Faces are tiny and calm: small black eyes set LOW and wide apart (about the equator or lower), a tiny smile or
  none, sometimes blush. No big shiny eyes.
- Weight (poly pellets in a sewn pouch) is a materials note; the engine models the shape only.
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

PALETTES = {
    "yellow": {"main": "#f6d23c", "accent": "#fff4c2"},
    "pink": {"main": "#f4a7b6", "accent": "#fbe1e7"},
    "blue": {"main": "#8cc2ea", "accent": "#f6f3ee"},
    "lilac": {"main": "#b9a3e3", "accent": "#f6f3ee"},
    "sage": {"main": "#9fc27f", "accent": "#eaf3d6"},
    "lime": {"main": "#b8de62", "accent": "#f4f8e6"},
    "oat": {"main": "#d9c4a3", "accent": "#f6efe3"},
}

BULKY = {"weight": "Bulky chenille", "hook_mm": 6.0, "stitch_mm": 8.0, "round_mm": 7.0, "thickness_mm": 4.0}


def squish_ball(M=30, even=3):
    """Mochi ball with a flat bottom, worked from the bottom: a flat disc, a back-loop round (the fold), straight
    sides, a soft domed top."""
    return ["mr 6", f"inc 6 to {M}", f"blo {M}", f"even {even}", f"dec 6 to {M - 12} every 2", "dec 6 to 6"]


@register
class Weighted(Style):
    id = "weighted"
    number = 19
    species = ("ball", "whale", "frog", "bear", "chick")

    def build(self, species, palette=None, **opts):
        sp = self.check_species(species)
        default = {"ball": "yellow", "whale": "blue", "frog": "lime", "bear": "oat", "chick": "yellow"}[sp]
        pal = PALETTES[palette or default]
        colours = dict(C.BASE_COLOURS)
        colours.update(pal)
        titles = {"ball": ("Squishy worry ball", "Антистресс-шарик"), "whale": ("Weighted whale", "Китёнок-грузик"),
                  "frog": ("Weighted lap frog", "Лягушка-грузик"), "bear": ("Squishy bear", "Мишка-антистресс"),
                  "chick": ("Squishy chick", "Цыплёнок-антистресс")}
        spec = self.skeleton(f"weighted_{sp}", titles[sp][0], sp if sp != "ball" else "ball", colours)
        spec["title_ru"] = titles[sp][1]
        spec["yarn"] = dict(BULKY)
        if sp in ("ball", "chick", "bear", "whale"):
            body = squish_ball(30 if sp != "whale" else 36, 3 if sp != "whale" else 2)
            zones = []
            if sp == "whale":
                zones.append({"rounds": [1, 8], "colour": "accent"})
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тельце", colours=zones)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            er = n - 4.5 if sp != "whale" else n - 4.2      # low: about the equator
            C.eyes(spec, "body", er, 26 if sp != "whale" else 34, 8, highlight=False)
            if sp in ("ball", "bear"):
                C.smile(spec, "body", er - 0.9, w=6, depth=-0.4, thickness=1.6)
            if sp == "ball":
                C.blush(spec, "body", er - 0.7, 42, 10)
            if sp == "bear":
                # small closed half-balls: in bulky chenille any dish reads as big mouse ears
                C.part(spec, "ear", ["mr 6", "even 1", "6"], stuff="light", name_en="ear", name_ru="ушко")
                C.entry(spec, "ear", on="body", at={"round": n - 2.0, "az": 50}, mirror=True, sink=5,
                        dir=[0.6, 1, 0.1])
            if sp == "chick":
                spec["colours"]["beak"] = "#f39a3c"
                C.part(spec, "beak", ["mr 4", "6"], colour="beak", end="open", stuff="light", name_en="beak",
                       name_ru="клювик")
                C.entry(spec, "beak", on="body", at={"round": er - 0.6, "az": 0}, dir=[0, -0.1, 1])
                # a tuft of 3 curly yarn strands, not a stick
                C.face(spec, type="fringe", on="body", points=[[n - 0.6, 0], [n - 0.6, 90]], count=3,
                       length_mm=22, colours=["main"], droop=0.1, curl=1.4, spread=0.2, id="tuft")
            if sp == "whale":
                C.part(spec, "tail", ["mr 6", "12", "even 1", "9", "6"], end="open", stuff="light",
                       flatten=0.8, name_en="tail fin", name_ru="хвостик")
                C.entry(spec, "tail", on="body", at={"round": n - 4.0, "az": 180}, dir=[0, 0.9, -1],
                        seam="flat")
                C.part(spec, "fin", ["mr 6", "8", "even 1"], end="open", stuff="none", flatten=0.85,
                       name_en="fin", name_ru="плавник")
                C.entry(spec, "fin", on="body", at={"round": 7.5, "az": 70}, dir=[1, 0.1, 0.3], mirror=True,
                        seam="flat")
                C.smile(spec, "body", er - 0.3, w=5, depth=-0.4, thickness=1.6)
        elif sp == "frog":
            body = ["ch 4", "inc 6 to 38", "blo 38", "even 5", "dec 6 to 26 every 2", "dec 6 to 8"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", oval_axis="front",
                   colours=[{"ellipse": {"center": [5.5, 0], "radii": [3.5, 40]}, "colour": "accent"}])
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            C.part(spec, "eyebump", ["mr 6", "12", "even 1", "9"], end="open", stuff="firm",
                   name_en="eye bump", name_ru="бугорок для глаза")
            C.entry(spec, "eyebump", on="body", at={"round": n - 1.5, "az": 34}, dir=[0.4, 1, 0.35], mirror=True)
            C.face(spec, type="safety_eye", on="eyebump", at={"round": 2.2, "az": 0}, size_mm=8,
                   mirror=True, highlight=False, id="eye")
            C.smile(spec, "body", n - 3.4, w=7, depth=-0.35, thickness=1.6)
            C.blush(spec, "body", n - 3.2, 38, 10)
            # long thin dangly legs that flop forward over the edge (the frog sits on a lap / a sofa edge)
            C.part(spec, "leg", ["mr 6", "9", "even 1", "6", "even 9"], end="open", stuff="light",
                   name_en="leg", name_ru="длинная лапка",
                   bend={"deg": 80, "at": 6, "over": 2, "toward": [0, -1, 0]})
            C.entry(spec, "leg", on="body", at={"round": 3.5, "az": 30}, dir=[0.25, 0.0, 1], mirror=True)
            C.part(spec, "arm", ["mr 6", "8", "even 1", "6", "even 5"], end="open", stuff="light",
                   name_en="arm", name_ru="ручка")
            C.entry(spec, "arm", on="body", at={"round": n - 5.0, "az": 70}, dir=[0.4, -1, 0.4], mirror=True,
                    seam="flat")
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        spec["notes"] = ("Weighted: put 80-150 g poly pellets in a sewn fabric pouch (never loose) at the bottom "
                         "before stuffing; embroider the eyes for small children.")
        return C.finish(spec)
