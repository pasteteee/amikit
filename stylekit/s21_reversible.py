"""21 Reversible mood: a toy that turns inside out to show the other colour and the other mood.

What makes the style (style-references/21-reversible, almost all octopuses):
- A low dome head, WIDER than tall (h/w ~0.75), sitting directly on a flat ring of 8 short, fat tentacles that
  splay out on the table with their tips curling up. No neck, no arms, no ears.
- Two strongly contrasting colours: one per side / mood. The other side's colour shows at the tentacle tips and
  the underside rim (that is the inside-out half peeking through).
- The face is low on the dome (eyes at ~60-70 % of the dome's height from the top), small black eyes set wide,
  a tiny embroidered smile (happy side) or a frown with slanted brows (grumpy side).
- Engine gap: a piece cannot be turned inside out, so the two states are two builds of one spec
  (mood="happy" shows colour A, mood="grumpy" shows colour B with A at the tips).
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

PALETTES = {
    "pink_blue": ("#f4a3b8", "#8fb8ea"),
    "lilac_yellow": ("#b9a3e3", "#f3d88a"),
    "lime_navy": ("#c6d64a", "#2f5aa8"),
    "red_rose": ("#d8333f", "#f4a3a8"),
    "teal_pink": ("#3fb6c1", "#f06aa6"),
}


@register
class Reversible(Style):
    id = "reversible"
    number = 21
    species = ("octopus", "blob")

    def build(self, species, palette=None, mood="happy", **opts):
        sp = self.check_species(species)
        a, b = PALETTES[palette or "pink_blue"]
        if mood == "grumpy":
            a, b = b, a
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": a, "side_b": b})
        moods = {"happy": ("happy", "весёлая сторона"), "grumpy": ("grumpy", "ворчливая сторона")}
        title = f"Reversible mood {sp} ({moods[mood][0]} side)"
        spec = self.skeleton(f"reversible_{sp}_{mood}", title, sp, colours)
        spec["title_ru"] = ("Осьминожка-перевёртыш" if sp == "octopus" else "Шарик-перевёртыш") + \
            f" ({moods[mood][1]})"
        if sp == "octopus":
            # low dome from the top; the bottom (other side's colour) closes flat under the tentacles
            body = ["mr 6", "inc 6 to 36", "inc 6 to 48 every 2", "even 7", "blo 48", "dec 6 to 6"]
            n_top = 6 + 4 + 7            # rounds before the fold (6 .. 48 every 2, even 7): 17
            C.part(spec, "body", body, stuff="firm", name_en="dome", name_ru="купол",
                   colours=[{"rounds": [n_top + 2, C.nrounds(body)], "colour": "side_b"}])
            C.entry(spec, "body", axis=[0, -1, 0])
            # 8 fat short tentacles: closed, lightly stuffed, tips curling up, tips in the other colour
            C.part(spec, "tentacle", ["mr 6", "12", "15", "even 2", "12", "10", "even 1"], stuff="light",
                   name_en="tentacle", name_ru="щупальце",
                   flatten=0.35, colours=[{"rounds": [1, 1], "colour": "side_b"},
                                          {"rounds": [2, 8], "az": [120, 240], "colour": "side_b"}],
                   bend={"deg": 45, "at": 4, "over": 2, "toward": [0, 1, 0]})
            import math
            for i in range(8):
                az = 22.5 + 45 * i
                r = math.radians(az)
                x, z = math.sin(r), math.cos(r)
                C.entry(spec, "tentacle", name=f"t{i + 1}", on="body", at={"round": n_top - 0.5, "az": az},
                        dir=[round(x, 3), -0.7, round(z, 3)], attach="end", sink=6)
            er = n_top - 5.5
            C.eyes(spec, "body", er, 21, 8)
            if mood == "happy":
                C.smile(spec, "body", er + 1.0, w=5.5, depth=0.9, thickness=1.2)
            else:
                C.frown(spec, "body", er + 1.3, w=5.5, depth=0.9, thickness=1.2)
                C.brows(spec, "body", er - 1.4, 21, w=9, angry=True, thickness=1.2)
        else:
            body = ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 4", "dec 6 to 42 every 2", "dec 6 to 6"]
            n = C.nrounds(body)
            C.part(spec, "body", body, stuff="firm", name_en="ball", name_ru="шарик",
                   colours=[{"rounds": [n - 6, n], "colour": "side_b"}])
            C.entry(spec, "body", axis=[0, -1, 0])
            er = n / 2
            C.eyes(spec, "body", er, 20, 9)
            if mood == "happy":
                C.smile(spec, "body", er + 1.3, w=5, depth=0.9, thickness=1.2)
                C.blush(spec, "body", er + 1.2, 34, 8)
            else:
                C.frown(spec, "body", er + 1.6, w=5, depth=0.9, thickness=1.2)
                C.brows(spec, "body", er - 1.6, 20, w=9, angry=True, thickness=1.2)
            C.part(spec, "foot", ["mr 6", "9", "even 1"], colour="side_b", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            C.entry(spec, "foot", on="body", at={"round": n - 2.5, "az": 30}, dir=[0.1, -1, 0.4], mirror=True)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)

    def pair(self, species="octopus", palette=None):
        """Both states of one reversible toy (the engine cannot flip it): [happy, grumpy]."""
        return [self.build(species, palette, mood="happy"), self.build(species, palette, mood="grumpy")]
