"""33 Micro: a thread animal 3 cm tall that sits on a fingertip (style library: micro amigurumi boards).

What the references share: embroidery thread and a 1 mm hook, the fewest stitches that still read as the animal, a
head as big as the rest, stub limbs, 2-3 mm bead eyes, one tiny detail in a bright colour.
"""
from __future__ import annotations

from ..custom import apply_op
from ..stylegen import species as S
from . import _late_common as C
from .base import Style, register

HEAD = ["mr 6", "12", "18", "24", "even 4", "18", "12"]
MARKS = {"fox": ["fox_face", "ear_tips"], "panda": ["panda"], "capybara": ["small_muzzle"], "cow": ["small_muzzle"]}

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
        P, A = spec["parts"], spec["assembly"]
        limb = "dark" if sp.id in ("fox", "panda") else "main"
        belly = [] if sp.id in ("mouse", "pig", "capybara") else [
            {"id": "belly", "ellipse": {"center": [4.6, 0], "radii": [2.2, 48]}, "colour": "light"}]

        def add(pid, en, ru, rounds, colour, entry, **kw):
            P.append({"id": pid, "name_en": en, "name_ru": ru, "rounds": rounds, "colour": colour,
                      **{"end": "open", "stuff": "light", **kw}})
            A.append({"part": pid, **entry})

        add("body", "body", "тельце", ["mr 6", "12", "18", "even 3", "15", "12"], "main", {"axis": [0, 1, 0]},
            colours=belly, stuff="firm")
        add("head", "head", "голова", HEAD, "main",
            {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 1.5, "sink_dir": "axis"}, stuff="firm")
        add("arm", "arm", "лапка", ["mr 5", "even 3"], limb,
            {"on": "body", "at": {"round": 6.3, "az": 72}, "dir": [0.8, -0.5, 0.55], "mirror": True}, stuff="none")
        add("leg", "leg", "ножка", ["mr 6", "even 2"], limb,
            {"on": "body", "at": {"round": 2.6, "az": 42}, "dir": [0.35, -0.1, 1], "mirror": True}, stuff="none")
        # the ears and the face it has in every style, as few stitches as they take; the light inside of a round ear is worked
        # into it: a disc of its own would be 5 mm across
        own = {"marks": MARKS[sp.id]} if sp.id in MARKS else None
        dish = sp.id in ("bear", "koala", "mouse", "capybara")
        C.shared_ears(spec, sp.id, HEAD, on="head", crown=True, own=own, size={"mouse": 1.0, "koala": 0.7}.get(sp.id, 0.85),
                      inner=not dish)
        if dish:
            next(p for p in P if p["id"] == "ear")["colours"] = [{"inner": True, "colour": "inner"}]
        add("scarf", "scarf", "шарфик", ["ring 17", "even 1"], "scarf",
            {"on": "body", "at": {"round": 7.4}, "around": True}, stuff="none")
        C.shared_face(spec, sp.id, HEAD, (0.56 if sp.muzzle == "none" else 0.52, 30, 5.5), on="head", crown=True, own=own,
                      nose_mm=4.0, blush_mm=5.5)
        if sp.id == "panda":                                          # (patches so small are embroidered)
            apply_op(spec, {"op": "marking", "kind": "panda", "colour": "dark"})
        spec["notes"] += ". Embroidery thread and a 1 mm hook make it about 3 cm tall; in DK yarn it is about 8 cm"
        return spec
