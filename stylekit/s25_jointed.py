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

ARM = ["mr 6", "12", "even 3", "11", "10", "even 2", "9", "8"]     # wider at the paw
LEG = ["mr 6", "12", "16", "even 3", "13", "even 3", "11", "9"]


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
        spec = stylegen.make("chibi", sp, **{"head": 54, "bow": None, "as_card": False, **opts})
        spec["name"] = spec["name"].replace("chibi", "jointed", 1) if "chibi" in spec["name"] else f"jointed_{sp}"
        spec["notes"] = f"stylekit: {self.id}"
        spec["parts"] = [p for p in spec["parts"] if p["id"] != "bow"]
        spec["assembly"] = [a for a in spec["assembly"] if a["part"] != "bow"]
        coat = str(spec["colours"].get("main", "#a5764e")).lstrip("#")       # small buttons, a shade darker than the coat
        spec["colours"].setdefault("button", "#" + "".join(f"{round(int(coat[i:i + 2], 16) * 0.72):02x}"
                                                           for i in (0, 2, 4)))
        shape = {"arm": (ARM, [0.62, -0.5, 0.45]), "leg": (LEG, [0.45, -0.12, 1.0])}   # arms ~25 deg out, soles forward-out
        for p in spec["parts"]:
            if p["id"] in shape:
                p["rounds"] = list(shape[p["id"]][0])
                p["end"] = "closed"
                p["stuff"] = "medium"
                p.pop("flatten", None)
                if p["id"] == "arm":    # a soft elbow: the paw turns in toward the tummy
                    p["bend"] = {"deg": 25, "at": 4, "over": 3, "toward": [-0.4, 0, 1]}
        for e in spec["assembly"]:
            if e["part"] in shape:
                for k in ("seam", "seam_line", "avoid", "contact"):
                    e.pop(k, None)
                e["dir"] = shape[e["part"]][1]
                e["sink"] = 2.0
                if e["part"] == "arm" and isinstance(e.get("at", {}).get("round"), (int, float)):
                    e["at"] = {**e["at"], "round": e["at"]["round"] + 1.5}    # shoulders, clear of the legs
        for pid in shape:
            p = next((q for q in spec["parts"] if q["id"] == pid), None)
            if p is None:
                continue
            N = len(counts(p["rounds"]))
            spec["parts"].append({"id": f"{pid}_joint_button", "name_ru": "пуговица-шарнир", "name_en": "joint button",
                                  "colour": "button", "rounds": ["mr 8"], "end": "open",
                                  "stuff": "none"})
            spec["assembly"].append({"part": f"{pid}_joint_button", "on": pid, "at": {"round": N - 2.0, "az": 90},
                                     "applique": True, "mirror": True, "pad": 1.0})
        return spec
