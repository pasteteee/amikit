"""22 Sleepy: the animal asleep, curled up in a ball (style library, "sleeping curled").

What the references share (cat, fox, dog, bunny boards): a loaf-like body lying low, the face resting on the
front, eyes CLOSED (two embroidered arcs, no safety eyes - also the safest toy for a baby), and the tail
wrapped snugly round the rump. Few pieces, one or two yarns: an easy
first project. Built on the loaf body (s09) so the shared numbers stay in one place.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import species_of
from .s09_loaf import Loaf

# tail long enough to reach round the side to the chin, per species (rounds after the magic ring)
TAILS = {
    "cat": ["mr 6", "10", "12", "even 22", "10"],
    "dog": ["mr 6", "10", "12", "even 18", "10"],
    "fox": ["mr 6", "12", "18", "even 14", "12"],
    "bear": ["mr 6", "10", "even 2", "8"],          # a bear's stub stays a stub
    "bunny": ["mr 6", "12", "even 2", "8"],         # a pompom tail
}
WRAP = {"cat", "dog", "fox"}


def close_eyes(spec: dict, colour: str = "dark") -> None:
    """Safety eyes -> two sleeping arcs stitched in their place (curving down: a calm, closed lid)."""
    eyes = [f for f in spec.get("face", []) if f.get("type") == "safety_eye"]
    spec["face"] = [f for f in spec.get("face", []) if f.get("type") != "safety_eye"]
    hexv = str(spec.setdefault("colours", {}).get(colour, ""))
    if len(hexv) != 7 or sum(int(hexv[i:i + 2], 16) for i in (1, 3, 5)) > 300:
        colour = "lash"                          # a pale coat's "dark" is still pale: the lids need a dark thread
        spec["colours"].setdefault(colour, "#3a2a24")
    for e in eyes:
        r, az = float(e["at"]["round"]), float(e["at"]["az"])
        w = max(3.0, e.get("size_mm", 9) * 0.55)
        for sg in ((1, -1) if e.get("mirror") else (1,)):
            a = sg * az
            spec["face"].append({"type": "stitch", "on": e["on"], "colour": colour, "thickness_mm": 1.2,
                                 "id": f"sleep_eye_{'l' if sg > 0 else 'r'}",
                                 "points": [[r + 0.2, a - w], [r - 0.5, a], [r + 0.2, a + w]]})


@register
class Sleepy(Style):
    id = "sleepy"
    number = 22
    species = Loaf.species

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        spec = Loaf().build(sp, palette=palette, **{"variant": "headed", **opts})
        spec["name"] = spec["name"].replace("loaf_", "sleepy_", 1)
        spec["title"] = spec["title"].replace("loaf", "asleep")
        spec["notes"] = f"stylekit: {self.id}"
        spec["yarn"] = self.yarn()
        close_eyes(spec)
        tail = next((p for p in spec["parts"] if p["id"] == "tail"), None)
        if tail is not None:
            tail["rounds"] = list(TAILS[sp])
            if sp in WRAP:
                # bent near the seam (rounds count from the tip), round the rump and along the far side
                n = len(TAILS[sp]) + int(TAILS[sp][3].split()[1]) - 1
                tail["bend"] = {"deg": 110 if sp == "fox" else 220, "at": n - 3, "over": n - 7, "toward": [-1, 0, 0]}
                e = next(a for a in spec["assembly"] if a["part"] == "tail")
                e["dir"] = [0.9, -0.1, -0.4]
                e.pop("seam", None)
            else:
                tail.pop("bend", None)
                tail["end"] = "closed"
        return spec
