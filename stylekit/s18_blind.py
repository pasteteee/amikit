"""18 Collectible mini series: 6-12 tiny characters of one theme on ONE shared base.

What makes the style (style-references/18-blind):
- The series reads as a series because every character is the same base: a cute chunky round mini bean
  (42 st, flat `blo` base, W/H ~0.78-0.85, ~5.5-6 cm tall in fingering yarn), the same eyes at the same
  mid-height, the same tiny stub arms and grounded nub feet.
- Per character only three things change: the main colour, the ears (or eye bumps) and one colour zone
  (fox cheeks/belly, belly patch, panda eye patches) or a tiny snout.
- Eyes small (5-6 mm), set cleanly in the middle/lower half (~0.48-0.55 from top); a tiny nose and smile on all.
Use `series()` to build the whole set with one call.
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

# Shared chunky mini-bean base (fingering): 42 st wide, flat blo base, ~5.5-6 cm tall, W/H ~0.82
BASE = ["mr 6", "inc 6 to 36", "blo 36", "42", "even 11", "dec 6 to 36 every 2", "dec 6 to 6"]
EYE_ROUND_FROM_TOP = 10.5
EYE_AZ = 22
EYE_MM = 5.5

SERIES = ("bear", "pig", "frog", "fox", "bunny", "panda", "cat", "mouse")


@register
class Blind(Style):
    id = "blind"
    number = 18
    charm = None
    species = SERIES

    def build(self, species, palette=None, index=None, **opts):
        sp = self.check_species(species)
        info = C.SPECIES[sp]
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": info["main"], "accent": info["accent"]})
        if info.get("inner"):
            colours["inner"] = info["inner"]
        if isinstance(palette, dict):
            colours.update(palette)
        elif isinstance(palette, str) and palette.startswith("#"):
            colours["main"] = palette
        num = index or (SERIES.index(sp) + 1)
        spec = self.skeleton(f"blind_{sp}", f"Tiny {sp} {num}/{len(SERIES)}", sp, colours)
        spec["title_ru"] = f"Малыш-{C.species_ru(sp)} {num}/{len(SERIES)}"
        colours = spec["colours"]
        n = C.nrounds(BASE)
        er = n - EYE_ROUND_FROM_TOP
        zones = []
        if sp == "fox":
            zones = [{"ellipse": {"center": [er - 1.5, 0], "radii": [2.2, 42]}, "colour": "accent"},
                     {"ellipse": {"center": [10.0, 0], "radii": [3.2, 32]}, "colour": "accent"}]
        elif sp in ("bear", "frog", "cat"):
            zones.append({"ellipse": {"center": [10.0, 0], "radii": [3.2, 34]}, "colour": "accent"})
        elif sp == "panda":
            # tilted oval patches (drop-shaped, lower toward the cheeks), not squares
            for s in (1, -1):
                zones.append({"shape": [[er + 1.4, s * (EYE_AZ - 6)], [er + 1.2, s * (EYE_AZ + 8)],
                                        [er - 0.6, s * (EYE_AZ + 12)], [er - 2.0, s * (EYE_AZ + 7)],
                                        [er - 1.4, s * (EYE_AZ - 4)]], "colour": "accent"})
        C.part(spec, "body", BASE, stuff="firm", name_en="head and body", name_ru="голова-тельце",
               colours=zones)
        C.entry(spec, "body", axis=[0, 1, 0])
        # Same stub arms and grounded sitting nub feet on every character (zero overlap, flat base grounded)
        armc = "accent" if sp == "panda" else "main"
        C.part(spec, "arm", ["mr 5", "even 3"], colour=armc, end="open", stuff="light", name_en="arm",
               name_ru="ручка")
        C.entry(spec, "arm", on="body", at={"round": 11.5, "az": 82}, dir=[0.5, -0.65, 0.35], mirror=True,
                seam="flat")
        C.part(spec, "foot", ["mr 6", "8", "even 1"], colour=armc, end="open", stuff="light", name_en="foot",
               name_ru="ножка")
        C.entry(spec, "foot", on="body", at={"round": 7.6, "az": 38}, dir=[0.22, -0.02, 1.0], mirror=True, sink=1.0)
        # Per-character ears / eye bumps, widened cleanly for zero midline overlap
        head_max = 42
        if sp == "bunny":
            C.add_ears(spec, sp, "body", head_max, n - 2.0, az=48, scale=0.82, lean=(0.35, 1, -0.05))
        elif sp == "frog":
            # add_ears multiplies az by 0.55 for eyebumps -> 68 * 0.55 = 37.4 deg
            C.add_ears(spec, sp, "body", head_max, n - 1.8, az=68, scale=0.82)
        elif sp == "mouse":
            C.add_ears(spec, sp, "body", head_max, n - 2.4, az=60, scale=0.82)
        elif sp == "pig":
            C.add_ears(spec, sp, "body", head_max, n - 2.4, az=58, scale=0.82, lean=(0.65, 1, 0.2))
        elif sp in ("bear", "panda"):
            C.add_ears(spec, sp, "body", head_max, n - 2.4, az=60, scale=0.82)
        else:
            C.add_ears(spec, sp, "body", head_max, n - 2.4, az=58, scale=0.85, lean=(0.6, 1, 0.05))
        # Eyes
        if sp == "frog":
            C.face(spec, type="safety_eye", on="eyebump", at={"round": 1.6, "az": 0}, size_mm=4.5, mirror=True,
                   highlight=True, id="eye")
        else:
            C.eyes(spec, "body", er, EYE_AZ, EYE_MM)
        # Snout / nose + cute tiny smile on ALL species (note: bottom-up body -> smile curves down = smaller round!)
        if sp == "pig":
            spec["parts"].append({"id": "snout", "rounds": ["mr 5", "10", "blo 10"], "colour": "accent",
                                  "end": "open", "stuff": "light", "name_en": "snout", "name_ru": "пятачок"})
            C.entry(spec, "snout", on="body", at={"round": er - 1.0, "az": 0}, dir=[0, 0, 1])
            C.face(spec, type="satin", on="snout", at={"round": 1.5, "az": 85}, width_mm=1.3, height_mm=2.0,
                   shape="oval", colour="mouth", thickness_mm=0.8, mirror=True, id="nostril")
            C.smile(spec, "body", er - 2.7, w=5.0, depth=-0.45, thickness=0.8)
        elif sp == "bear":
            spec["parts"].append({"id": "muzzle", "rounds": ["ch 3", "10", "even 1"],
                                  "colour": "accent", "end": "open", "stuff": "light",
                                  "name_en": "muzzle", "name_ru": "мордочка"})
            C.entry(spec, "muzzle", on="body", at={"round": er - 1.1, "az": 0}, dir=[0, -0.05, 1])
            C.face(spec, type="satin", on="muzzle", at={"round": 0.9, "az": 0}, width_mm=3.2, height_mm=2.2,
                   shape="oval", colour="mouth", thickness_mm=0.9, id="nose")
            C.face(spec, type="stitch", on="muzzle", points=[[1.1, 180], [2.1, 180]], colour="mouth",
                   thickness_mm=0.8, id="mouth")
        elif sp in ("cat", "bunny", "fox", "mouse", "panda"):
            col = "mouth" if sp in ("fox", "panda") else ("inner" if "inner" in colours else "mouth")
            C.face(spec, type="satin", on="body", at={"round": er - 0.8, "az": 0}, width_mm=3.0, height_mm=2.1,
                   shape="triangle" if sp in ("cat", "bunny") else "oval", colour=col, thickness_mm=0.9,
                   id="nose")
            C.smile(spec, "body", er - 1.7, w=5.5, depth=-0.5, thickness=0.85)
        elif sp == "frog":
            C.face(spec, type="stitch", on="body", points=[[er + 1.0, -10], [er + 0.5, -5], [er + 0.3, 0],
                                                           [er + 0.5, 5], [er + 1.0, 10]],
                   colour="mouth", thickness_mm=0.9, id="smile")
        # Blush placed cleanly on the cheeks for all species (frog slightly higher near its smile)
        blush_r = (er + 0.2) if sp == "frog" else (er - 1.1)
        C.blush(spec, "body", blush_r, 35, 5.5)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)

    def series(self, members=SERIES):
        """The whole set: one spec per member, same base, numbered."""
        return [self.build(sp, index=i + 1) for i, sp in enumerate(members)]
