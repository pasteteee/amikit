"""24 Lovey: a baby comforter - the animal's head on a small flat blanket (style library, "lovey").

What the references share (bunny, bear, cat, dog, fox boards): only the head is a stuffed toy; it sits in the
middle of a soft square blanket worked flat in rows (often a second, lighter yarn), the blanket's corners free
to hold. No safety eyes (a baby's first toy): embroidered eyes. Head, ears and face come from the classic
style (s15) so each species keeps its own head; the body, limbs and tail are left out.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import species_of
from .s15_classic import Classic

BLANKET_ROUNDS = 26    # a round blanket ~19 cm across in DK


def head_colour(spec: dict) -> str:
    return next(p.get("colour", "main") for p in spec["parts"] if p["id"] == "head")


@register
class Lovey(Style):
    id = "lovey"
    number = 24
    species = Classic.species

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        src = Classic().build(sp, palette=palette, **opts)
        head_parts = {"head", "ear", "muzzle", "snout", "nose", "horn", "hair", "cheek"}
        keep = {p["id"] for p in src["parts"] if p["id"] in head_parts}
        keep |= {a["part"] for a in src["assembly"] if a.get("on") in keep}
        spec = self.skeleton(f"lovey_{sp}", f"{sp.title()} lovey", sp, src["colours"])
        spec["yarn"] = self.yarn()
        spec["parts"] = [p for p in src["parts"] if p["id"] in keep]
        hentry = next(a for a in src["assembly"] if a["part"] == "head")
        spec["assembly"] = [{"part": "blanket", "axis": [0, -1, 0]},
                            {"part": "head", "on": "blanket", "at": {"round": 1, "az": 0}, "attach": "end",
                             "dir": [0, 1, 0.06], "sink": 2, "sink_dir": "axis"}] + [
            a for a in src["assembly"] if a.get("on") in keep and a["part"] in keep]
        # embroidered eyes: no hard parts on a baby's comforter
        spec["face"] = []
        for f in src["face"]:
            if f.get("on") not in keep:
                continue
            if f.get("type") == "safety_eye":
                r, az = f["at"]["round"], f["at"]["az"]
                for sg in ((1, -1) if f.get("mirror") else (1,)):
                    spec["face"].append({"type": "stitch", "on": f["on"], "colour": "dark" if "dark" in
                                         spec["colours"] else next(iter(spec["colours"])), "thickness_mm": 2.2,
                                         "id": f"eye_{'l' if sg > 0 else 'r'}",
                                         "points": [[r - 0.4, sg * az - 1.5], [r + 0.4, sg * az + 1.5]]})
                continue
            spec["face"].append(f)
        # the blanket is its own soft pastel yarn: the head's colour mixed toward white
        base = spec["colours"].get(head_colour(spec), "#c8a27a").lstrip("#")
        rgb = [int(base[i:i + 2], 16) for i in (0, 2, 4)]
        spec["colours"]["blanket"] = "#" + "".join(f"{round(c + (255 - c) * 0.62):02x}" for c in rgb)
        blanket = "blanket"
        # a flat round blanket worked in rounds (+6 every round lies flat), the root the head is sewn onto
        spec["parts"].insert(0, {"id": "blanket", "name_ru": "одеяльце", "name_en": "blanket", "colour": blanket,
                                 "rounds": ["mr 6", f"inc 6 to {6 * BLANKET_ROUNDS}"], "end": "open",
                                 "stuff": "none"})
        return spec
