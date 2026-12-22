"""25 Jointed: a sitting toy whose arms and legs are closed pieces joined at one point, so they swing
(style library, "jointed" - the teddy / button-joint look).

What the references share (bear, bunny, cat, dog boards): a soft round toy, usually SITTING, with plump
bean-shaped limbs worked closed and stuffed, each fixed to the body through one point near its top with a
button (or a thread joint) on the outside, so it rotates instead of being sewn along a seam. The limbs are
rounded at both ends and longer than a chibi's nubs; arms rest forward on the tummy, legs stick out in front.
Built on the chibi (stylegen 03, rounder and friendlier than the classic body) with a smaller head.
"""
from __future__ import annotations

from .base import Style, register

ARM = ["mr 6", "10", "12", "even 6", "10", "8"]
LEG = ["mr 6", "12", "15", "even 4", "12", "even 2", "10", "8"]


@register
class Jointed(Style):
    id = "jointed"
    number = 25

    @property
    def species(self):     # every chibi animal
        from ..stylegen.species import SPECIES
        return tuple(SPECIES)

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        from .. import stylegen
        from ..rounds import counts
        sp = self.check_species(species)
        spec = stylegen.make("chibi", sp, **{"head": 54, "bow": None, **opts})
        spec["name"] = spec["name"].replace("chibi", "jointed", 1) if "chibi" in spec["name"] else f"jointed_{sp}"
        spec["notes"] = f"stylekit: {self.id}"
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "bow"]
        spec["assembly"] = [a for a in spec["assembly"] if a["part"] != "bow"]
        spec["colours"].setdefault("button", "#7a5a43")
        shape = {"arm": (ARM, [0.55, -0.75, 0.5]), "leg": (LEG, [0.3, -0.1, 1.0])}
        for p in spec["parts"]:
            if p["id"] in shape:
                p["rounds"] = list(shape[p["id"]][0])
                p["end"] = "closed"
                p["stuff"] = "medium"
                p.pop("flatten", None)
        for e in spec["assembly"]:
            if e["part"] in shape:
                for k in ("seam", "seam_line", "avoid", "contact"):
                    e.pop(k, None)
                e["dir"] = shape[e["part"]][1]
                e["sink"] = 2.0
        for pid in shape:
            p = next((q for q in spec["parts"] if q["id"] == pid), None)
            if p is None:
                continue
            N = len(counts(p["rounds"]))
            spec["parts"].append({"id": f"{pid}_joint_button", "name_ru": "пуговица-шарнир", "name_en": "joint button",
                                  "colour": "button", "rounds": ["mr 6", "inc 6 to 12"], "end": "open",
                                  "stuff": "none"})
            spec["assembly"].append({"part": f"{pid}_joint_button", "on": pid, "at": {"round": N - 2.0, "az": 90},
                                     "applique": True, "mirror": True, "pad": 1.5})
        return spec
