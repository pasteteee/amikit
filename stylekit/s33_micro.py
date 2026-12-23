"""33 Micro: a thread animal 3 cm tall that sits on a fingertip (style library: micro amigurumi boards).

What the references share: embroidery thread and a 1 mm hook, the fewest stitches that still read as the animal, a
head as big as the rest, stub limbs, 2-3 mm bead eyes, one tiny detail in a bright colour.
"""
from __future__ import annotations

from ..custom import apply_op
from ..farm import pig_ears
from ..stylegen import species as S
from .base import Style, register

SCARF = {"cat": "#ef8fa3", "bunny": "#8cc7e8", "bear": "#e8636b", "fox": "#5fb0a6", "panda": "#e8636b",
         "koala": "#f3c65b", "pig": "#8fcfae", "frog": "#f7c95f", "mouse": "#b9a2e0", "capybara": "#f59345"}


@register
class Micro(Style):
    id = "micro"
    number = 33
    species = tuple(SCARF)
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, **opts) -> dict:
        sp = S.get(self.check_species(species), colours)
        spec = self.skeleton(f"micro_{sp.id}", f"Micro {sp.title}", sp.subject, sp.colours)
        spec["colours"].update(blush="#ff9eb5", scarf=SCARF[sp.id])
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        limb = "dark" if sp.id in ("fox", "panda") else "main"
        belly = [] if sp.id in ("mouse", "pig", "capybara") else [
            {"ellipse": {"center": [4.6, 0], "radii": [2.2, 48]}, "colour": "light"}]

        def add(pid, en, ru, rounds, colour, entry, **kw):
            P.append({"id": pid, "name_en": en, "name_ru": ru, "rounds": rounds, "colour": colour,
                      **{"end": "open", "stuff": "light", **kw}})
            A.append({"part": pid, **entry})

        add("body", "body", "тельце", ["mr 6", "12", "18", "even 3", "15", "12"], "main", {"axis": [0, 1, 0]},
            colours=belly, stuff="firm")
        hz = []
        if sp.id == "fox":
            hz = [{"ellipse": {"center": [8.0, a], "radii": [2.0, 34]}, "colour": "light"} for a in (34, -34)]
        add("head", "head", "голова", ["mr 6", "12", "18", "24", "even 4", "18", "12"], "main",
            {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 1.5, "sink_dir": "axis"},
            colours=hz, stuff="firm")
        add("arm", "arm", "лапка", ["mr 5", "even 3"], limb,
            {"on": "body", "at": {"round": 6.3, "az": 72}, "dir": [0.8, -0.5, 0.55], "mirror": True}, stuff="none")
        add("leg", "leg", "ножка", ["mr 6", "even 2"], limb,
            {"on": "body", "at": {"round": 2.6, "az": 42}, "dir": [0.35, -0.1, 1], "mirror": True}, stuff="none")
        self._ears(sp, add)
        add("scarf", "scarf", "шарфик", ["ring 17", "even 1"], "scarf",
            {"on": "body", "at": {"round": 7.4}, "around": True}, stuff="none")
        eye = {"type": "safety_eye", "on": "head", "at": {"round": 6.4, "az": 32}, "size_mm": 5, "mirror": True,
               "highlight": True, "sink": 0.4, "id": "eye"}
        if sp.ear == "frog":
            eye.update(on="bump", at={"round": 1.3, "az": 0}, size_mm=4.5)
        F.append(eye)
        if sp.muzzle == "pig":
            add("snout", "snout", "пятачок", ["mr 6", "9"], "inner",
                {"on": "head", "at": {"round": 7.3, "az": 0}, "dir": [0, 0, 1]})
            F.append({"type": "satin", "on": "snout", "at": {"round": 0.9, "az": 90}, "width_mm": 1.2, "height_mm": 2,
                      "shape": "oval", "colour": "dark", "strands": 5, "mirror": True, "id": "nostril"})
        elif sp.id == "capybara":               # a broad brown snout, the eyes just above its corners
            eye.update(at={"round": 5.9, "az": 36})
            add("snout", "snout", "мордашка", ["ch 3", "12", "even 1"], "light",
                {"on": "head", "at": {"round": 7.9, "az": 0}, "dir": [0, 0, 1]})
            F.append({"type": "satin", "on": "snout", "at": {"round": 1.0, "az": 72}, "width_mm": 1.1, "height_mm": 1.8,
                      "shape": "oval", "colour": "nose", "strands": 5, "mirror": True, "id": "nostril"})
            F.append({"type": "stitch", "on": "snout", "colour": "nose", "thickness_mm": 0.8, "id": "mouth",
                      "points": [[1.5, 180], [1.9, 158], [1.7, 134]], "mirror": True})
        else:
            if sp.nose != "none":
                F.append({"type": "satin", "on": "head", "at": {"round": 7.0, "az": 0}, "width_mm": 3.6,
                          "height_mm": 2.6, "shape": "oval", "colour": "nose", "strands": 7, "id": "nose"})
            F.append({"type": "stitch", "on": "head", "colour": "dark", "thickness_mm": 0.9, "id": "mouth",
                      "points": [[7.6, 0], [8.0, 6], [7.8, 12]], "mirror": True})
        F.append({"type": "blush", "on": "head", "at": {"round": 7.7, "az": 46}, "size_mm": 5, "colour": "blush",
                  "mirror": True, "strength": 0.6, "id": "cheek"})
        spec["notes"] += ". Embroidery thread and a 1 mm hook make it about 3 cm tall; in DK yarn it is about 8 cm"
        if sp.id == "pig":
            pig_ears(spec, "inner")
        if sp.id in ("koala", "panda"):
            apply_op(spec, {"op": "marking", "kind": sp.id, "colour": "dark"})
        return spec

    @staticmethod
    def _ears(sp, add):
        inner = [{"inner": True, "colour": "inner", "from": 2, "width": 0.5}]
        at, d = {"round": 3.0, "az": 72}, [0.55, 1, 0.05]
        if sp.ear in ("pointed", "pig"):
            tip = [{"rounds": [1, 1], "colour": "dark"}] if sp.id == "fox" else []
            add("ear", "ear", "ушко", ["mr 5", "8", "11", "even 1"], "main", {"on": "head", "at": at, "dir": d, "mirror": True},
                stuff="none", spoon=0.38, colours=[{"inner": True, "colour": "inner"}] + tip)
        elif sp.ear == "long":
            add("ear", "ear", "ушко", ["mr 5", "8", "even 5", "7"], "main",
                {"on": "head", "at": {"round": 2.2, "az": 68}, "dir": [0.28, 1, 0], "mirror": True}, stuff="none",
                flatten=0.5, colours=inner)
        elif sp.id in ("koala", "mouse"):                 # big open discs, their inside to the front
            add("ear", "ear", "ушко", ["mr 6", "12", "18", "even 1", "15"], "main",
                {"on": "head", "at": {"round": 3.6, "az": 76}, "dir": [1, 0.5, 0], "face": [0.2, 0.1, 1], "attach": "edge",
                 "sink": 4.0, "mirror": True}, stuff="none", dish=0.5, colours=[{"inner": True, "colour": "inner"}])
        elif sp.ear == "frog":
            add("bump", "eye bump", "бугорок для глаза", ["mr 6", "9", "even 1"], "main",
                {"on": "head", "at": {"round": 3.2, "az": 58}, "dir": [0.5, 0.8, 0.5], "mirror": True})
        elif sp.ear == "round" and sp.id != "capybara":   # (a bear's: a small one, half of it in the seam)
            add("ear", "ear", "ушко", ["mr 9", "even 1"], "dark" if sp.id == "panda" else "main",
                {"on": "head", "at": {"round": 3.4, "az": 72}, "dir": [0.8, 1, 0], "face": [0.12, 0.2, 1], "attach": "edge",
                 "sink": 7.0, "mirror": True}, stuff="none", dish=0.5,
                colours=[] if sp.id == "panda" else [{"rounds": [1, 1], "colour": "inner"}])
        elif sp.id == "capybara":                         # (a tiny round button)
            add("ear", "ear", "ушко", ["mr 6", "even 1"], "main",
                {"on": "head", "at": {"round": 3.2, "az": 80}, "dir": [0.7, 1, 0], "mirror": True}, stuff="none", flatten=0.6)
        else:
            add("ear", "ear", "ушко", ["mr 6", "8", "even 1"], "main",
                {"on": "head", "at": {"round": 3.0, "az": 80}, "dir": [0.7, 1, 0], "mirror": True}, stuff="none", flatten=0.5,
                colours=[{"inner": True, "colour": "inner", "from": 1, "width": 0.5}])
