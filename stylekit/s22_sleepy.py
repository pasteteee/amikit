"""22 Sleepy: the animal asleep, curled up in a ball (style library, "sleeping curled").

What the references share (cat, fox, dog, bunny boards): a loaf-like body lying low, the face resting on the
front, eyes CLOSED (two embroidered arcs, no safety eyes - also the safest toy for a baby), and the tail
wrapped snugly round the rump. Few pieces, one or two yarns: an easy
first project. Built on the loaf body (s09) so the shared numbers stay in one place.
"""
from __future__ import annotations

from ..coats import closed_lid, eye_contrast, face_frame, lightness
from .base import Style, register
from ._s0610_common import nrounds, species_of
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
LID, LID_THREAD = 1.25, 1.9     # a closed eye: its width, of the bead's; how thick its line is (mm)


def close_eyes(spec: dict, colour: str = "dark") -> None:
    """Safety eyes -> two sleeping arcs stitched in their place (they hang in the middle: a calm, closed lid)."""
    eyes = [f for f in spec.get("face", []) if f.get("type") == "safety_eye"]
    down = face_frame(spec)[3]
    spec["face"] = [f for f in spec.get("face", []) if f.get("type") != "safety_eye"]
    colours = spec.setdefault("colours", {})
    if colour not in colours or lightness(spec, colour) > 45.0 or lightness(spec, "main") - lightness(spec, colour) < 30.0:
        colour = "lash"                          # a pale or a ginger coat's own "dark" does not show on it
        colours.setdefault(colour, "#3a2a24")
    for e in eyes:
        for sg in ((1, -1) if e.get("mirror") else (1,)):
            at = {"round": e["at"]["round"], "az": sg * float(e["at"]["az"])}
            spec["face"].append({"type": "stitch", "on": e["on"], "colour": colour, "thickness_mm": LID_THREAD,
                                 "id": f"sleep_eye_{'l' if sg > 0 else 'r'}",
                                 "points": closed_lid(spec, e["on"], at, LID * e.get("size_mm", 9), down)})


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
        eye_contrast(spec)                       # (a black cat's closed eyes in a light thread)
        tail = next((p for p in spec["parts"] if p["id"] == "tail"), None)
        if tail is not None:
            tail["rounds"] = list(TAILS[sp])
            if sp in WRAP:
                # bent evenly over its whole length: it lies on the floor along the side of the body, its tip in
                # sight from the front
                n, thick = nrounds(TAILS[sp]), sp == "fox"
                tail["bend"] = {"deg": 130 if thick else 160, "at": round((0.5 if thick else 0.55) * n, 1), "over": n - 4,
                                "toward": [0, 0, 1]}
                e = next(a for a in spec["assembly"] if a["part"] == "tail")
                e.update(at={"round": 4.2, "az": 115 if thick else 112}, seam="flat",
                         dir=[0.75, -0.05, -0.65] if thick else [0.9, -0.05, -0.55])
            else:
                tail.pop("bend", None)
                tail["end"] = "closed"
        return spec
