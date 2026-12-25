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
EYE_DOWN, EYE_AZ, EYE_MM = 0.42, 25, 6.0
EAR = {"bunny": 0.85, "frog": 0.85}                       # their size, a little smaller than on a head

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
        zones = []
        if sp in ("bear", "frog", "cat", "fox"):
            zones.append({"id": "belly", "ellipse": {"center": [10.0, 0], "radii": [3.2, 34]}, "colour": "accent"})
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
        # what makes each of them its animal: the ears and the face it has in every style, small and low on the bean
        own = {"marks": ["fox_face", "ear_tips"]} if sp == "fox" else {}
        C.shared_ears(spec, sp, BASE, own=own, size=EAR.get(sp, 0.9))
        C.shared_face(spec, sp, BASE, (0.36 if sp == "frog" else EYE_DOWN, EYE_AZ, EYE_MM), own=own, blush_mm=6.0, muzzle=0.8)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)

    def series(self, members=SERIES):
        """The whole set: one spec per member, same base, numbered."""
        return [self.build(sp, index=i + 1) for i, sp in enumerate(members)]
