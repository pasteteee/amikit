"""23 Sprawl: the animal lying flat on its belly, all four legs stretched out (style library, "lying").

What the references share (cat, dog, frog, bear boards): the low loaf body, but the legs are NOT tucked: the
front legs reach forward on each side of the face, the hind legs stretch straight back beside the tail, all
four lying on the floor (the "splat" / "lazy" pose). Eyes open, often sleepy-happy. Legs are plain tubes with
a light paw-pad tip, sewn flat by their open end. Built on the loaf body (s09).
"""
from __future__ import annotations

from ..stylegen.base import sewn_flat
from .base import Style, register
from ._s0610_common import species_of
from .rounds_util import body_rounds_count
from .s09_loaf import Loaf

LEG = {"cat": ["mr 6", "10", "even 8"], "dog": ["mr 6", "10", "even 7"], "fox": ["mr 6", "10", "even 8"],
       "bunny": ["mr 6", "10", "even 7"], "bear": ["mr 6", "12", "even 6"]}


@register
class Sprawl(Style):
    id = "sprawl"
    number = 23
    species = Loaf.species

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        spec = Loaf().build(sp, palette=palette, **opts)
        spec["name"] = spec["name"].replace("loaf_", "sprawl_", 1)
        spec["title"] = spec["title"].replace("loaf", "sprawled out")
        spec["notes"] = f"stylekit: {self.id}"
        spec["yarn"] = self.yarn()
        pads = "dark" if sp == "fox" else "light" if "light" in spec["colours"] else "main"
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "paw"]
        spec["assembly"] = [a for a in spec["assembly"] if a["part"] != "paw"]
        body = next(p for p in spec["parts"] if p["id"] == "body")
        N = body_rounds_count(body["rounds"])
        main = body.get("colour", "main")
        for pid, name_ru, at, d in (
                ("front_leg", "передняя лапка", {"round": N - 9.5, "az": 126}, [0.45, -0.45, 1]),      # (down to the table)
                ("hind_leg", "задняя лапка", {"round": 7.5, "az": 138}, [0.55, -0.45, -1])):
            spec["parts"].append({"id": pid, "name_ru": name_ru, "name_en": pid.replace("_", " "),
                                  "rounds": sewn_flat(LEG[sp]), "colour": main, "end": "open", "stuff": "light",
                                  "colours": [{"rounds": [1, 2], "colour": pads}]})
            spec["assembly"].append({"part": pid, "on": "body", "at": at, "dir": d, "mirror": True,
                                     "seam": "flat"})
        return spec
