"""Style 15, Classic: the base sitting animal everything else is built on.

What the references (style-references/15-classic) and the site's previews share: a head that is nearly a ball, set on a plump
body a little narrower than it, with the neck seen; arms hanging from just under the head to the hips; legs sitting forward,
a little apart, with contrasting round soles; eyes near the middle of the face, just above a light muzzle; small raised brows
and a warm blush; a bow tie at the neck. DK, 15-20 cm.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal

PALETTES = {
    "bear": {
        "honey": {"main": "#c69569", "light": "#f5e8d3", "pad": "#f5e8d3", "nose": "#4a2c1d"},
        "brown": {},
        "cream": {"main": "#efe2c6", "light": "#f8f1e2", "pad": "#f8f1e2", "nose": "#5a3a28"},
    },
    "bunny": {"cream": {}, "grey": {"main": "#b9b6b3", "light": "#f3efe9"}},
    "cat": {"grey": {}, "ginger": {"main": "#df8f4c", "light": "#f8ecdc"}},
    "dog": {"beige": {}, "white": {"main": "#f4efe6", "light": "#fbf8f2", "dark": "#a8774f"}},
    "pig": {"pink": {}},
}
ACCENTS = {"red": "#b9262a", "blue": "#2f5fa8", "green": "#6d8b74", "teal": "#3fa5a1"}


@register
class Classic(Style):
    id = "classic"
    number = 15
    species = ("bear", "bunny", "cat", "dog", "pig")

    def look(self, species: str) -> Look:
        return Look(yarn=self.yarn(), ear="drops" if species == "dog" else None, ear_slim=0.88, snout="light",
                    ear_size=0.82 if species == "cat" else 1.0)

    def build(self, species: str, palette: str | None = None, accent: str | None = "red", bow: bool = True,
              **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES[sp_]
        pal = pals.get(palette or next(iter(pals))) or None
        sp = Spec(self.skeleton(f"classic_{sp_}", f"Classic {sp_}", sp_, {}))
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        info = animal(sp, sp_, L, pal=pal)
        if bow and accent:
            col = sp.colour("accent", ACCENTS.get(accent, accent))
            # a neat bow tie on the chest right under the chin (presets.py)
            sp.part(id="bow", preset="bow", where="neck", colour=col)
            sp.place(part="bow", on=info["body"])
        return sp.s
