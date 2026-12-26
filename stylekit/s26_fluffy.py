"""26 Fluffy: the chibi toy in a brushed coat (style library, "fur").

What the references share (the cat board above all - the fluffy kittens on the owner's own screenshot): a big
round head and small body, big shiny eyes, and fur instead of visible stitches: the toy is crocheted in plain
acrylic or wool and brushed out with a slicker brush (or worked in a fluffy yarn), so a soft halo hides the
stitches. The muzzle, inner ears and paws are brushed lightly or not at all. Built on the chibi (stylegen 03)
with the engine's brushed coat (coats.py).
"""
from __future__ import annotations

from .base import Style, register


@register
class Fluffy(Style):
    id = "fluffy"
    number = 26

    @property
    def species(self):     # every chibi animal
        from ..stylegen.species import SPECIES
        return tuple(SPECIES)

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        from .. import stylegen
        from ..starter import apply_safely
        sp = self.check_species(species)
        spec = stylegen.make("chibi", sp, **{"as_card": False, **opts})
        spec["name"] = spec["name"].replace("chibi", "fluffy", 1) if "chibi" in spec["name"] else f"fluffy_{sp}"
        spec["notes"] = f"stylekit: {self.id}"
        spec, _, _ = apply_safely(spec, [{"op": "coat", "kind": "brushed", "amount": 1.0}])
        return spec
