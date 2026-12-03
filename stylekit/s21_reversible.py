"""21 Reversible mood: a toy that turns inside out to show the other colour and the other mood.

What makes the style (style-references/21-reversible, almost all octopuses):
- A cute wide dome head, sitting directly on a flat ring of 8 short, fat horizontally-flattened tentacles that
  splay out on the table with their tips curling gently up. No neck, no arms, no ears.
- Two strongly contrasting colours: one per side / mood. The other side's colour shows cleanly on the tentacle
  undersides, tips, and flat bottom rim (the inside-out half peeking through).
- The face sits low on the dome (~0.55 from top): shiny black eyes set wide, pink cheek blush, a tiny happy smile
  (happy side) or a frown with angry slanted brows (grumpy side).
- Engine note: a crochet mesh cannot flip inside out at runtime, so the two states are built as two variants of
  one spec (`mood="happy"` and `mood="grumpy"` via `pair()`).
"""
from __future__ import annotations

import math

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
        if mood not in ("happy", "grumpy"):
            raise ValueError(f"mood must be 'happy' or 'grumpy', got {mood!r}")
        a, b = PALETTES.get(palette or "teal_pink", PALETTES["teal_pink"])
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
            # Wide dome from the top; the flat bottom (side_b) starts cleanly right at the blo fold
            body = ["mr 6", "inc 6 to 36", "inc 6 to 48 every 2", "even 8", "blo 48", "dec 6 to 6"]
            n_top = C.nrounds(body[:4])              # exact rounds before the blo fold (17)
            C.part(spec, "body", body, stuff="firm", name_en="dome", name_ru="купол",
                   colours=[{"rounds": [n_top + 1, C.nrounds(body)], "colour": "side_b"}])
            C.entry(spec, "body", axis=[0, -1, 0])
            # 8 plump short tentacles, ALL horizontally flattened (front=[0,1,0]) so side_b sits on their
            # UNDERSIDES (az 115..245) and tips, resting flat around the base (body_minY ~0, zero ground flags)
            C.part(spec, "tentacle", ["mr 6", "12", "15", "even 2", "12", "10", "even 1"], stuff="light",
                   name_en="tentacle", name_ru="щупальце",
                   flatten=0.35, colours=[{"rounds": [1, 1], "colour": "side_b"},
                                          {"rounds": [2, 8], "az": [115, 245], "colour": "side_b"}],
                   bend={"deg": 35, "at": 4, "over": 2, "toward": [0, 1, 0]})
            for i in range(8):
                az = 22.5 + 45 * i
                r = math.radians(az)
                x, z = math.sin(r), math.cos(r)
                C.entry(spec, "tentacle", name=f"t{i + 1}", on="body", at={"round": n_top + 0.5, "az": az},
                        dir=[round(x, 3), -0.28, round(z, 3)], front=[0, 1, 0], attach="end", sink=5)
            # Face at ~0.55 from top of dome
            er = n_top - 4.0
            C.eyes(spec, "body", er, 22, 8.5)
            if mood == "happy":
                C.smile(spec, "body", er + 1.0, w=5.5, depth=0.9, thickness=1.2)
                C.blush(spec, "body", er + 1.0, 36, 7.5)
            else:
                C.frown(spec, "body", er + 1.4, w=5.5, depth=0.9, thickness=1.3)
                C.brows(spec, "body", er - 1.5, 22, w=11.0, angry=True, thickness=1.6)
                C.blush(spec, "body", er + 1.0, 36, 6.5)
        else:
            # Bigger grounded reversible blob (~6.5 cm tall) with flat blo base so it sits solidly without tipping
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 7", "blo 54", "dec 6 to 42", "dec 6 to 6"]
            n_top = C.nrounds(body[:4])
            C.part(spec, "body", body, stuff="firm", name_en="ball", name_ru="шарик",
                   colours=[{"rounds": [n_top - 2, C.nrounds(body)], "colour": "side_b"}])
            C.entry(spec, "body", axis=[0, -1, 0])
            er = n_top - 4.8
            C.eyes(spec, "body", er, 21, 9.5)
            if mood == "happy":
                C.smile(spec, "body", er + 1.3, w=5.5, depth=0.9, thickness=1.2)
                C.blush(spec, "body", er + 1.2, 35, 8.0)
            else:
                C.frown(spec, "body", er + 1.6, w=5.5, depth=0.9, thickness=1.2)
                C.brows(spec, "body", er - 1.5, 21, w=9.5, angry=True, thickness=1.4)
                C.blush(spec, "body", er + 1.2, 35, 7.0)
            # Grounded sitting feet resting flush with the flat base (no tipping)
            C.part(spec, "foot", ["mr 6", "9", "even 1"], colour="side_b", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            C.entry(spec, "foot", on="body", at={"round": n_top - 0.8, "az": 32}, dir=[0.2, -0.05, 1.0],
                    mirror=True, sink=2.5)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        spec["notes"] = ("Reversible construction: crochet two domes (happy in colour A, grumpy in colour B) and "
                         "seam rim-to-rim so the toy flips inside out; pair() builds both mood states.")
        return C.finish(spec)

    def pair(self, species="octopus", palette=None):
        """Both states of one reversible toy (the engine cannot flip it): [happy, grumpy]."""
        return [self.build(species, palette, mood="happy"), self.build(species, palette, mood="grumpy")]
