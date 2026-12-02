"""18 Collectible mini series: 6-12 tiny characters of one theme on ONE shared base.

What makes the style (style-references/18-blind):
- The series reads as a series because every character is the same base: a tall slim capsule (head and body one
  piece, height ~2-2.3 x width, no neck), the same tiny eyes at the same height, the same stub arms and nub feet.
- Thin yarn (fingering), 5-8 cm tall.
- Per character only three things change: the main colour, the ears (or eye bumps / horns) and one colour zone
  (a white face for a fox, a belly, panda patches) or a small snout. Nothing else: no different body plans.
- Eyes small (4-5 mm), set wide, about a third down from the top; a small embroidered or safety nose.
Use `series()` to build the whole set with one call.
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

# the shared base (fingering): 30 st wide, 18 straight rounds, a rounded top
BASE = ["mr 6", "inc 6 to 24", "30", "even 18", "dec 6 to 24", "dec 6 to 6"]
EYE_ROUND_FROM_TOP = 7.0
EYE_AZ = 24
EYE_MM = 4.5

SERIES = ("bear", "pig", "frog", "fox", "bunny", "panda", "cat", "mouse")

ZONES = {
    # colour zones per species, (round from top, az) polygons; rounds counted from the BOTTOM in the spec
    "fox": [("accent", "face")], "panda": [("accent", "patches")], "bear": [("accent", "belly")],
    "frog": [("accent", "belly")], "cat": [("accent", "belly")], "mouse": [("accent", "none")],
}


@register
class Blind(Style):
    id = "blind"
    number = 18
    species = SERIES

    def build(self, species, palette=None, index=None, **opts):
        sp = self.check_species(species)
        info = C.SPECIES[sp]
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": info["main"], "accent": info["accent"]})
        if info.get("inner"):
            colours["inner"] = info["inner"]
        num = index or (SERIES.index(sp) + 1)
        spec = self.skeleton(f"blind_{sp}", f"Tiny {sp} {num}/{len(SERIES)}", sp, colours)
        spec["title_ru"] = f"Малыш-{C.species_ru(sp)} {num}/{len(SERIES)}"
        n = C.nrounds(BASE)
        er = n - EYE_ROUND_FROM_TOP
        zones = []
        if sp == "fox":
            zones.append({"shape": [[er + 1.5, -40], [er - 4.5, -14], [er - 4.5, 14], [er + 1.5, 40], [2, 40],
                                    [2, -40]], "colour": "accent"})
            zones = [{"ellipse": {"center": [er - 2.2, 0], "radii": [2.6, 44]}, "colour": "accent"},
                     {"ellipse": {"center": [7.5, 0], "radii": [5.0, 34]}, "colour": "accent"}]
        elif sp in ("bear", "frog", "cat"):
            zones.append({"ellipse": {"center": [7.5, 0], "radii": [5.0, 38]}, "colour": "accent"})
        elif sp == "panda":
            # tilted oval patches (drop-shaped, lower toward the cheeks), not squares
            for s in (1, -1):
                zones.append({"shape": [[er + 1.6, s * (EYE_AZ - 6)], [er + 1.4, s * (EYE_AZ + 9)],
                                        [er - 0.6, s * (EYE_AZ + 13)], [er - 2.2, s * (EYE_AZ + 8)],
                                        [er - 1.6, s * (EYE_AZ - 4)]], "colour": "accent"})
        C.part(spec, "body", BASE, stuff="firm", name_en="head and body", name_ru="голова-тельце",
               colours=zones)
        C.entry(spec, "body", axis=[0, 1, 0])
        # same arms and feet on every character
        armc = "accent" if sp == "panda" else "main"
        C.part(spec, "arm", ["mr 5", "even 4"], colour=armc, end="open", stuff="light", name_en="arm",
               name_ru="ручка")
        C.entry(spec, "arm", on="body", at={"round": er - 4.5, "az": 80}, dir=[0.35, -1, 0.15], mirror=True,
                seam="flat")
        C.part(spec, "foot", ["mr 6", "8", "even 1"], colour=armc, end="open", stuff="light", name_en="foot",
               name_ru="ножка")
        C.entry(spec, "foot", on="body", at={"round": 2.5, "az": 26}, dir=[0.05, -1, 0.35], mirror=True)
        # the one per-character change: ears / snout
        head_max = 30
        if sp == "bunny":
            C.add_ears(spec, sp, "body", head_max, n - 1.5, az=28, scale=1.0, lean=(0.25, 1, -0.05))
        elif sp == "frog":
            C.add_ears(spec, sp, "body", head_max, n - 1.5, az=45, scale=1.0)
        elif sp == "mouse":
            C.add_ears(spec, sp, "body", head_max, n - 2.0, az=52, scale=1.0)
        elif sp == "pig":
            C.add_ears(spec, sp, "body", head_max, n - 2.0, az=48, scale=1.0, lean=(0.6, 1, 0.25))
        elif sp in ("bear", "panda"):
            C.add_ears(spec, sp, "body", head_max, n - 2.0, az=52, scale=1.0)
        else:
            C.add_ears(spec, sp, "body", head_max, n - 1.8, az=46, scale=1.1, lean=(0.5, 1, 0.0))
        if sp == "frog":
            C.face(spec, type="safety_eye", on="eyebump", at={"round": 1.5, "az": 0}, size_mm=4.0, mirror=True,
                   highlight=True, id="eye")
        else:
            C.eyes(spec, "body", er, EYE_AZ, EYE_MM)
        if sp == "pig":
            spec["parts"].append({"id": "snout", "rounds": ["mr 5", "10", "blo 10"], "colour": "accent",
                                  "end": "open", "stuff": "light", "name_en": "snout", "name_ru": "пятачок"})
            C.entry(spec, "snout", on="body", at={"round": er - 1.6, "az": 0}, dir=[0, 0, 1])
        elif sp == "bear":
            spec["parts"].append({"id": "muzzle", "rounds": ["ch 3", "10", "even 1"],
                                  "colour": "accent", "end": "open", "stuff": "light",
                                  "name_en": "muzzle", "name_ru": "мордочка"})
            C.entry(spec, "muzzle", on="body", at={"round": er - 1.8, "az": 0}, dir=[0, -0.05, 1])
            C.face(spec, type="satin", on="muzzle", at={"round": 0.8, "az": 0}, width_mm=3.2, height_mm=2.2,
                   shape="oval", colour="mouth", thickness_mm=1.0, id="nose")
        elif sp in ("cat", "bunny", "fox", "mouse", "panda"):
            col = "mouth" if sp in ("fox", "panda") else ("inner" if "inner" in colours else "mouth")
            C.face(spec, type="satin", on="body", at={"round": er - 1.3, "az": 0}, width_mm=3.0, height_mm=2.2,
                   shape="triangle" if sp in ("cat", "bunny") else "oval", colour=col, thickness_mm=1.0,
                   id="nose")
        elif sp == "frog":
            C.face(spec, type="stitch", on="body", points=[[er - 2.0, -9], [er - 2.6, -4], [er - 2.7, 0],
                                                         [er - 2.6, 4], [er - 2.0, 9]],
                   colour="mouth", thickness_mm=0.8, id="smile")
        C.blush(spec, "body", er - 1.6, 38, 5)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)

    def series(self, members=SERIES):
        """The whole set: one spec per member, same base, numbered."""
        return [self.build(sp, index=i + 1) for i, sp in enumerate(members)]
