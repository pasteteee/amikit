"""19 Weighted / stress toy: a squishy palm ball or a heavy comfort animal with pellets in the bottom.

What makes the style (style-references/19-weighted):
- Bulky chenille (plush) yarn: big soft stitches, few rounds, a velvety look; calm pastel/natural colours.
- Wide flat-bottomed body (a back-loop round where the base turns up) that sits solidly on its heavy bottom
  (body_minY ~0 mm) like a mochi cushion.
- Child-safe embroidered faces ONLY (satin ovals or calm closed sleepy curves, never hard plastic safety eyes),
  set cleanly at the front equator (~0.50 from top) looking forward.
- Weight (poly pellets in a sewn pouch) is a materials note; the engine models the shape only.
"""
from __future__ import annotations

from ..stylegen import species as S
from . import _late_common as C
from ._kit1115 import Spec
from .base import Style, register

PALETTES = {
    "yellow": {"main": "#f6d23c", "accent": "#fff4c2"},
    "pink": {"main": "#f4a7b6", "accent": "#fbe1e7"},
    "blue": {"main": "#8cc2ea", "accent": "#f6f3ee"},
    "lilac": {"main": "#b9a3e3", "accent": "#f6f3ee"},
    "sage": {"main": "#96b38b", "accent": "#cbbbd6"},
    "lime": {"main": "#b8de62", "accent": "#f4f8e6"},
    "oat": {"main": "#d9c4a3", "accent": "#f6efe3"},
}

BULKY = {"weight": "Bulky chenille", "hook_mm": 6.0, "stitch_mm": 8.0, "round_mm": 7.0, "thickness_mm": 4.0}


def squish_ball(M=30, even=4):
    """Mochi ball with a flat bottom, worked from the bottom: a flat disc, a back-loop round (the fold), straight
    sides, a soft domed top."""
    return ["mr 6", f"inc 6 to {M}", f"blo {M}", f"even {even}", f"dec 6 to {M - 12} every 2", "dec 6 to 6"]


def _satin_eyes(spec, on, rnd, az, size=8.0):
    """Child-safe embroidered satin oval eyes (no hard plastic pieces)."""
    C.face(spec, type="satin", role="eye", on=on, at={"round": rnd, "az": az}, width_mm=size, height_mm=size * 0.92,
           shape="oval", colour="black", thickness_mm=1.8, mirror=True, id="eye")


def _sleepy_eyes(spec, on, rnd, az, w=11.0, depth=0.45, thickness=2.0):
    """Calm closed U-curve embroidered eyes (works on bottom-up body where smaller round = lower)."""
    C.face(spec, type="stitch", on=on,
           points=[[rnd, az - w / 2], [rnd - depth * 0.75, az - w * 0.25], [rnd - depth, az],
                   [rnd - depth * 0.75, az + w * 0.25], [rnd, az + w / 2]],
           colour="mouth", thickness_mm=thickness, mirror=True, id="eye")


@register
class Weighted(Style):
    id = "weighted"
    number = 19
    species = ("ball", "whale", "frog", "bear", "chick", "cat")

    def build(self, species, palette=None, **opts):
        sp = self.check_species(species)
        default = {"ball": "yellow", "whale": "blue", "frog": "sage", "bear": "oat", "chick": "yellow",
                   "cat": "lilac"}[sp]
        pal = PALETTES.get(palette or default, PALETTES[default])
        colours = dict(C.BASE_COLOURS)
        colours.update(pal)
        titles = {"ball": ("Squishy worry ball", "Антистресс-шарик"), "whale": ("Weighted whale", "Китёнок-грузик"),
                  "frog": ("Weighted comfort frog", "Лягушка-грузик"), "bear": ("Squishy bear", "Мишка-антистресс"),
                  "chick": ("Squishy chick", "Цыплёнок-антистресс"), "cat": ("Squishy comfort cat", "Котик-антистресс")}
        spec = self.skeleton(f"weighted_{sp}", titles[sp][0], sp, colours)
        spec["title_ru"] = titles[sp][1]
        spec["yarn"] = dict(BULKY)
        if sp in ("ball", "chick", "bear", "whale", "cat"):
            body = squish_ball(30 if sp != "whale" else 36, 4 if sp != "whale" else 3)
            zones = []
            if sp == "whale":
                zones.append({"rounds": [1, 8], "colour": "accent"})
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тельце", colours=zones)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            # Front equator (~0.48-0.52 from top): rounds 1..(M//6) are the flat bottom disc at Y=0
            er = {"whale": 9.3, "bear": 9.9}.get(sp, 9.0)
            if sp == "cat":
                _sleepy_eyes(spec, "body", er + 0.2, 26, w=12, depth=0.45, thickness=2.0)
                C.face(spec, type="satin", on="body", at={"round": er - 0.6, "az": 0}, width_mm=6.5, height_mm=4.5,
                       shape="triangle", colour="blush", thickness_mm=1.4, id="nose")
                C.smile(spec, "body", er - 1.3, w=6.0, depth=-0.4, thickness=1.6)
                C.blush(spec, "body", er - 0.7, 42, 10)
                # Small cozy pointed cat ears on top
                C.part(spec, "ear", ["mr 4", "6", "9", "even 1"], end="open", stuff="light", spoon=0.35,
                       name_en="ear", name_ru="ушко")
                C.entry(spec, "ear", on="body", at={"round": n - 2.0, "az": 50}, dir=[0.55, 1.0, 0.1], mirror=True,
                        sink=4)
            else:
                _satin_eyes(spec, "body", er, {"whale": 32, "bear": 28}.get(sp, 25), size=9.5)
            if sp == "ball":
                C.smile(spec, "body", er - 0.8, w=6.5, depth=-0.45, thickness=1.7)
            if sp == "ball":
                C.blush(spec, "body", er - 0.6, 42, 11)
            if sp == "bear":
                # (small flat half-moons: in bulky chenille any dish reads as big mouse ears)
                C.part(spec, "ear", ["ch 3", "8", "even 1"], end="open", stuff="light", flatten=0.3, name_en="ear",
                       name_ru="ушко")
                C.entry(spec, "ear", on="body", at={"round": n - 2.4, "az": 52}, mirror=True, sink=2,
                        dir=[0.75, 1, 0.1])
                C.part(spec, "muzzle", ["mr 6", "9", "even 1"], colour="accent", end="open", stuff="light", name_en="muzzle",
                       name_ru="мордочка")
                C.entry(spec, "muzzle", on="body", at={"round": er - 2.0, "az": 0}, dir=[0, 0, 1], sink=1)
                st = Spec(spec, thread="mouth")
                st.colour("nose", "#3a2a24")
                S.nose_and_smile(st, (1.15, 1.35, 1.85, 1.7), 0.72, 15.0, 15.0)
                C.blush(spec, "body", er - 1.2, 46, 10)
            if sp == "chick":
                spec["colours"]["beak"] = "#f39a3c"
                C.part(spec, "beak", ["mr 4", "6"], colour="beak", end="open", stuff="light", name_en="beak",
                       name_ru="клювик")
                C.entry(spec, "beak", on="body", at={"round": er - 0.5, "az": 0}, dir=[0, -0.1, 1])
                # symmetric tuft of 3 curly yarn strands centered on top
                C.face(spec, type="fringe", on="body", points=[[n - 0.6, -45], [n - 0.6, 45]], count=3,
                       length_mm=20, colours=["main"], droop=0.1, curl=1.4, spread=0.2, id="tuft")
            if sp == "whale":
                # Low horizontal forked tail flukes behind the body (front=[0,1,0] flattens horizontally!)
                C.part(spec, "tail", ["mr 6", "9", "even 1", "6"], end="open", stuff="light",
                       flatten=0.8, name_en="tail fluke", name_ru="хвостик")
                C.entry(spec, "tail", on="body", at={"round": 8.6, "az": 156}, dir=[0.65, 0.12, -1.0],
                        front=[0, 1, 0], mirror=True, sink=2, seam="flat")
                # Horizontally flattened cute side flippers (front=[0,1,0])
                C.part(spec, "fin", ["mr 6", "8", "even 1"], end="open", stuff="none", flatten=0.85,
                       name_en="fin", name_ru="плавник")
                C.entry(spec, "fin", on="body", at={"round": 8.0, "az": 78}, dir=[1.0, -0.12, 0.15],
                        front=[0, 1, 0], mirror=True, seam="flat")
                C.smile(spec, "body", er - 0.3, w=6.0, depth=-0.45, thickness=1.7)
        elif sp == "frog":
            # Wide flat-bottomed cozy comfort frog sitting solidly on its heavy bottom (body_minY ~0)
            body = ["ch 4", "inc 6 to 38", "blo 38", "even 5", "dec 6 to 26 every 2", "dec 6 to 8"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", oval_axis="front",
                   colours=[{"id": "belly", "ellipse": {"center": [9.5, 0], "radii": [2.9, 36]}, "colour": "accent"}])
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            C.part(spec, "eyebump", ["mr 6", "12", "even 1", "9"], end="open", stuff="firm",
                   name_en="eye bump", name_ru="бугорок для глаза")
            # Default front = WORLD_Z (+Z) on an upward-pointing bump so az=0 faces STRAIGHT FORWARD!
            C.entry(spec, "eyebump", on="body", at={"round": n - 1.6, "az": 38}, dir=[0.35, 1, 0.35],
                    mirror=True, sink=3)
            # Calm closed sleepy embroidered U-curve cleanly on the FRONT face of each eyebump
            C.face(spec, type="stitch", on="eyebump",
                   points=[[2.1, -52], [2.5, -26], [2.65, 0], [2.5, 26], [2.1, 52]],
                   colour="mouth", thickness_mm=2.2, mirror=True, id="eye")
            C.smile(spec, "body", n - 4.0, w=8.0, depth=-0.45, thickness=1.9)
            # Cozy tucked frog thighs on the outer sides + front hands neatly inside, resting ON the floor!
            C.part(spec, "leg", ["mr 6", "10", "even 3", "8"], end="open", stuff="light",
                   name_en="leg", name_ru="лапка")
            C.entry(spec, "leg", on="body", at={"round": 8.4, "az": 82}, dir=[0.45, -0.05, 0.85],
                    mirror=True, sink=3)
            C.part(spec, "arm", ["mr 6", "8", "even 2", "6"], end="open", stuff="light",
                   name_en="arm", name_ru="ручка")
            C.entry(spec, "arm", on="body", at={"round": 9.8, "az": 48}, dir=[0.05, -0.35, 1.0],
                    mirror=True, seam="flat")
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        spec["notes"] = ("Weighted: put 80-150 g poly pellets in a sewn fabric pouch (never loose) at the bottom "
                         "before stuffing; embroidered eyes for child safety.")
        return C.finish(spec)
