"""25 Jointed: a standing toy whose arms and legs are closed pieces joined at one point, so they swing
(style library, "jointed standing" - the teddy / button-joint look).

What the references share (bear, bunny, cat, dog boards): the toy stands on its legs; each limb is worked
closed and stuffed, then fixed to the body through one point at its top with a button (or a thread joint) on
the outside, so it rotates instead of being sewn along a seam. Built on the classic body (s15) stood up
(posture.stand), limbs closed and pressed lightly onto the body, a button on each.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import species_of
from .s15_classic import Classic


@register
class Jointed(Style):
    id = "jointed"
    number = 25
    species = Classic.species

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        from .. import posture
        from ..rounds import counts
        sp = self.check_species(species_of(species))
        spec = Classic().build(sp, palette=palette, **opts)
        spec, _ = posture.stand(spec)
        spec["name"] = spec["name"].replace("classic", "jointed", 1) if "classic" in spec["name"] \
            else f"jointed_{sp}"
        spec["notes"] = f"stylekit: {self.id}"
        spec["colours"]["button"] = "#6b4a2f"
        limbs = {"arm": [0.12, -1.0, 0.18], "leg": [0.08, -1.0, 0.1]}
        for p in spec["parts"]:
            if p["id"] in limbs:
                p["end"] = "closed"
                p["stuff"] = "firm"
        for e in spec["assembly"]:
            if e["part"] in limbs:
                for k in ("seam", "seam_line", "avoid", "contact"):
                    e.pop(k, None)
                e["dir"] = limbs[e["part"]]
                e["sink"] = 1.5
        for pid in limbs:
            p = next((q for q in spec["parts"] if q["id"] == pid), None)
            if p is None:
                continue
            N = len(counts(p["rounds"]))
            spec["parts"].append({"id": f"{pid}_joint_button", "name_ru": "пуговица-шарнир", "name_en": "joint button",
                                  "colour": "button", "rounds": ["mr 6", "inc 6 to 12"], "end": "open",
                                  "stuff": "none"})
            spec["assembly"].append({"part": f"{pid}_joint_button", "on": pid, "at": {"round": N - 2.5, "az": 90},
                                     "applique": True, "mirror": True})
        return spec
