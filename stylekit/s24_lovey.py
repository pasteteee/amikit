"""24 Lovey: a baby comforter - the animal's head on a small flat blanket (style library, "lovey").

What the references share (bunny, bear, cat, dog, fox boards): only the head is a stuffed toy; it sits in the
middle of a soft square blanket worked flat in rows (often a second, lighter yarn), the blanket's corners free
to hold. No safety eyes (a baby's first toy): embroidered eyes. Head, ears and face come from the chibi
(stylegen 03: a big round head and a friendly face), two little paws peep out on the blanket; the body, legs
and tail are left out.
"""
from __future__ import annotations

from ..coats import eye_contrast
from .base import Style, register

BLANKET_ROUNDS = 20    # a round blanket ~15 cm across in DK: the head stays the star


def head_colour(spec: dict) -> str:
    return next(p.get("colour", "main") for p in spec["parts"] if p["id"] == "head")


@register
class Lovey(Style):
    id = "lovey"
    number = 24

    @property
    def species(self):     # every chibi animal
        from ..stylegen.species import SPECIES
        return tuple(SPECIES)

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        from .. import stylegen
        sp = self.check_species(species)
        src = stylegen.make("chibi", sp, **{"bow": None, **opts})
        placed = {a["part"] for a in src["assembly"]}
        keep = {"head"}
        grew = True
        while grew:                 # the head and everything sewn on it (ears, inner ears, muzzle ...)
            grew = False
            for a in src["assembly"]:
                if a.get("on") in keep and a["part"] not in keep:
                    keep.add(a["part"]); grew = True
        keep |= {p["id"] for p in src["parts"] if p["id"] not in placed and p["id"] != "bow"}
        spec = self.skeleton(f"lovey_{sp}", f"{sp.title()} lovey", sp, src["colours"])
        spec["yarn"] = self.yarn()
        spec["parts"] = [p for p in src["parts"] if p["id"] in keep]
        hentry = next(a for a in src["assembly"] if a["part"] == "head")
        spec["assembly"] = [{"part": "blanket", "axis": [0, -1, 0]},
                            {"part": "head", "on": "blanket", "at": {"round": 1, "az": 0}, "attach": "end",
                             "dir": [0, 1, 0.06], "sink": 3, "sink_dir": "axis"}] + [
            a for a in src["assembly"] if a.get("on") in keep and a["part"] in keep]
        # two little paws peeping out in front of the chin, lying on the blanket
        arm = next((p for p in src["parts"] if p["id"] == "arm"), None)
        if arm is not None:
            spec["parts"].append({**arm, "end": "closed", "stuff": "light"})
            spec["assembly"].append({"part": "arm", "on": "blanket", "at": {"round": 5, "az": 28},
                                     "dir": [0.25, -0.15, 1], "mirror": True, "sink": 2})
        # embroidered eyes: no hard parts on a baby's comforter
        spec["face"] = []
        dark = next((c for c in ("dark", "nose", "mouth", "black") if c in spec["colours"]), None)
        if dark is None:
            dark = "eye_thread"
            spec["colours"][dark] = "#2b1d18"
        if sp in ("panda", "sloth", "blackcat") and "light" in spec["colours"]:
            dark = "light"                       # closed lids on a dark eye patch are stitched in the pale yarn
        for f in src["face"]:
            if f.get("on") not in keep:
                continue
            if f.get("type") == "safety_eye":
                r, az = f["at"]["round"], f["at"]["az"]
                patch = next((e for e in spec["assembly"] if e["part"] == "eye_patch"), None)
                if patch is not None:
                    # a panda's patches lie over the head there: its eyes are stitched on the patches
                    patch.pop("anchor", None)
                    patch["at"] = {"round": r, "az": az}
                    spec["face"].append({"type": "stitch", "on": "eye_patch", "colour": dark, "thickness_mm": 2.4,
                                         "id": "eye", "points": [[1.7, -95], [1.1, -35], [1.1, 35], [1.7, 95]],
                                         "mirror": True})
                    continue
                for sg in ((1, -1) if f.get("mirror") else (1,)):
                    w = max(2.0, f.get("size_mm", 10) * 0.28)
                    spec["face"].append({"type": "stitch", "on": f["on"], "colour": dark, "thickness_mm": 2.4,
                                         "id": f"eye_{'l' if sg > 0 else 'r'}",
                                         "points": [[r + 0.3, sg * az - w], [r - 0.4, sg * az], [r + 0.3, sg * az + w]]})
                continue
            spec["face"].append(f)
        # the blanket is its own soft pastel yarn: the head's colour mixed toward white
        base = spec["colours"].get(head_colour(spec), "#c8a27a").lstrip("#")
        rgb = [int(base[i:i + 2], 16) for i in (0, 2, 4)]
        pale = min(rgb) > 215                    # a white cat on a white cloth would vanish: a sky-blue cloth
        spec["colours"]["blanket"] = "#bfdcec" if pale else "#" + "".join(
            f"{round(c + (255 - c) * 0.62):02x}" for c in rgb)
        # a flat round blanket worked in rounds (+6 every round lies flat), the root the head is sewn onto
        spec["parts"].insert(0, {"id": "blanket", "name_ru": "одеяльце", "name_en": "blanket", "colour": "blanket",
                                 "rounds": ["mr 6", f"inc 6 to {6 * BLANKET_ROUNDS}"], "end": "open",
                                 "stuff": "none", "colours": [
                                     {"rounds": [BLANKET_ROUNDS - 3, BLANKET_ROUNDS - 3], "colour": head_colour(spec)},
                                     {"rounds": [BLANKET_ROUNDS - 1, BLANKET_ROUNDS], "colour": head_colour(spec)}]})
        eye_contrast(spec)                       # (a closed eye on a cow's dark patch in a light thread)
        return spec
