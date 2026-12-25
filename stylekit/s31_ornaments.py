"""31 Christmas ornaments: a small round character on a hanging loop (style library: ornament boards).

What the references share: one ball or cone 5-7 cm tall that is the whole character, colour changes instead of sewn
clothes (Santa's face, beard and hat are one ball), one soft sign on top (a pompom, antlers, a star), a loop.
"""
from __future__ import annotations

from .base import Style, register
from .s27_friends import _face, _n

FACE = dict(dark="#4a332a", blush="#ff9eb5")
HEROES = {
    "santa": ("Santa ornament", "Дед Мороз на ёлку", dict(main="#d8434d", skin="#fbd9c2", light="#fdfaf3")),
    "reindeer": ("Reindeer ornament", "Оленёнок на ёлку", dict(main="#b98556", light="#f6e6cf", nose="#dd4450",
                                                               antler="#7a4f33")),
    "snowman": ("Snowman ornament", "Снеговик на ёлку", dict(main="#fdfaf3", scarf="#d8434d", carrot="#f59345")),
    "gingerbread": ("Gingerbread ornament", "Пряничный человечек", dict(main="#b9763f", light="#fdfaf3",
                                                                       button="#d8434d")),
    "tree": ("Christmas tree ornament", "Ёлочка", dict(main="#5fa86a", star="#f8cf5a", trunk="#9a6a44", red="#e0575f",
                                                       light="#fdfaf3")),
}


@register
class Ornaments(Style):
    id = "ornaments"
    number = 31
    species = tuple(HEROES)
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, loop: bool = True,
              **opts) -> dict:
        sp = self.check_species(species)
        en, ru, cols = HEROES[sp]
        spec = self.skeleton(f"ornament_{sp}", en, sp, {**cols, **FACE, **(colours or {})})
        spec["title_ru"] = ru
        spec["craft"] = {"accessory_max": 3}
        self.P, self.A, self.F = spec["parts"], spec["assembly"], spec["face"]
        top = getattr(self, f"_{sp}")()
        if loop:
            on, at, colour = top
            self._p("loop", "петелька", None, colour, {"on": on, "at": at, "dir": [0, 1, 0], "toward": [1, 0, 0]},
                    en="hanging loop", cord={"length_mm": 70, "thickness_mm": 2.0, "ring": True})
        return spec

    def _p(self, pid, ru, rounds, colour, entry, *, en=None, end="open", stuff="firm", **kw):
        part = {"id": pid, "name_en": en or pid.replace("_", " "), "name_ru": ru, "colour": colour, **kw}
        if rounds is not None:
            part.update(rounds=rounds, end=end, stuff=stuff)
        self.P.append(part)
        self.A.append({"part": pid, **entry})

    def _santa(self):
        r = ["mr 6", "8", "10", "12", "15", "18", "21", "25", "30", "36", "42", "48", "even 9", "42", "36", "dec 6 to 6"]
        self._p("body", "голова", r, "main", {"axis": [0, -1, 0]}, end="closed", en="head and hat", colours=[
            {"rounds": [12, 13], "colour": "light"},
            {"rounds": [14, _n(r)], "colour": "light"},
            {"ellipse": {"center": [15.8, 0], "radii": [2.6, 62]}, "colour": "skin"}])
        self._p("hat_ball", "шарик на колпаке", ["mr 6", "12", "even 1", "8"], "light",
                {"on": "body", "at": {"round": "start"}, "dir": [0, 1, 0]}, stuff="light")
        self._p("nose", "носик", ["mr 6", "9", "7"], "skin", {"on": "body", "at": {"round": 16.8, "az": 0},
                                                              "dir": [0, 0, 1]}, stuff="light")
        self._p("moustache", "усы", ["mr 5", "8", "10", "even 1", "8"], "light",
                {"on": "body", "at": {"round": 18.4, "az": 7}, "dir": [1, -0.25, 0.55], "mirror": True}, stuff="light",
                flatten=0.3)
        f = _face("body", 15.8, 27, 7.5)
        self.F += [f[0], {**f[2], "at": {"round": 17.0, "az": 42}}]
        return "hat_ball", {"round": "start"}, "main"

    def _reindeer(self):
        self._p("body", "голова", ["mr 6", "inc 6 to 48", "even 8", "42", "36", "dec 6 to 6"], "main",
                {"axis": [0, -1, 0]}, end="closed", en="head")
        self._p("muzzle", "мордочка", ["ch 5", "14", "20", "26", "even 1"], "light",
                {"on": "body", "at": {"round": 13.6, "az": 0}, "dir": [0, -0.05, 1]}, stuff="light")
        self._p("nose", "красный нос", ["mr 6", "12", "even 1", "8"], "nose",
                {"on": "muzzle", "at": {"round": 1.3, "az": 0}, "dir": [0, 0.15, 1]}, en="red nose", stuff="light")
        self._p("ear", "ушко", ["mr 4", "8", "11", "even 3", "8"], "main",
                {"on": "body", "at": {"round": 7.8, "az": 82}, "dir": [1, 0.25, 0], "mirror": True}, stuff="none",
                spoon=0.45, colours=[{"inner": True, "colour": "light"}])
        self._p("antler", "рожки", ["mr 6", "8", "even 7"], "antler",
                {"on": "body", "at": {"round": 4.6, "az": 72}, "dir": [0.45, 1, 0], "mirror": True},
                bend={"deg": 25, "at": 4, "over": 4, "toward": [-1, 0, 0]})
        self._p("branch", "веточка рога", ["mr 6", "even 3"], "antler",
                {"on": "antler", "at": {"round": 5, "az": 90}, "dir": [1, 0.75, 0], "mirror": True}, stuff="light",
                en="antler branch")
        f = _face("body", 10.6, 31, 8.5)
        self.F += [f[0], {**f[2], "at": {"round": 12.8, "az": 56}}]
        self.F.append({"type": "stitch", "on": "muzzle", "colour": "dark", "thickness_mm": 1.2, "id": "mouth",
                       "points": [[2.9, 135], [3.3, 160], [3.4, 180], [3.3, 200], [2.9, 225]]})
        return "body", {"round": "start"}, "nose"

    def _snowman(self):
        r = ["mr 6", "inc 6 to 48", "even 7", "42", "36", "30", "24"]
        self._p("body", "тельце", r, "main", {"axis": [0, 1, 0]}, en="body")
        self._p("head", "голова", ["mr 6", "inc 6 to 42", "even 6", "36", "30", "24"], "main",
                {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0]})
        self._p("scarf", "шарфик", ["ring 34", "even 1"], "scarf",
                {"on": "body", "at": {"round": _n(r) - 0.8}, "around": True}, stuff="none")
        self._p("carrot", "нос-морковка", ["mr 4", "5", "6", "7"], "carrot",
                {"on": "head", "at": {"round": 9.8, "az": 0}, "dir": [0, 0, 1]}, en="carrot nose", stuff="light")
        self._p("muff", "наушник", ["mr 6", "12", "18", "even 1", "12"], "scarf",
                {"on": "head", "at": {"round": 9, "az": 90}, "dir": [1, 0, 0], "mirror": True}, en="ear muff",
                stuff="light", squash=0.6)
        self.F += [{"type": "strap", "on": "head", "colour": "scarf", "thickness_mm": 4, "id": "band",
                    "points": [[8, 90], [5, 90], [2.5, 90], [0.5, 90], [2.5, -90], [5, -90], [8, -90]]}]
        f = _face("head", 8.8, 30, 8, smile=11)
        f[1]["points"] = [[p[0] + 1.6, p[1]] for p in f[1]["points"]]
        self.F += f
        for k, rr in enumerate((10, 13)):
            self.F.append({"type": "safety_eye", "on": "body", "at": {"round": rr, "az": 0}, "size_mm": 5,
                           "id": f"button{k}"})
        return "head", {"round": "start"}, "scarf"

    def _gingerbread(self):
        self._p("body", "тельце", ["mr 6", "inc 6 to 30", "even 6", "24", "18"], "main", {"axis": [0, 1, 0]},
                en="body", flatten=0.25)
        self._p("head", "голова", ["mr 6", "inc 6 to 36", "even 7", "30", "24", "18"], "main",
                {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0]}, flatten=0.15)
        limb = ["mr 6", "12", "15", "even 3", "12"]
        ice = [{"rounds": [4, 4], "colour": "light"}]
        self._p("arm", "ручка", limb, "main", {"on": "body", "at": {"round": 11, "az": 84}, "dir": [1, 0.1, 0.1],
                                               "mirror": True}, stuff="light", colours=ice)
        self._p("leg", "ножка", limb, "main", {"on": "body", "at": {"round": 3.6, "az": 90}, "dir": [0.35, -1, 0.1],
                                               "mirror": True}, stuff="light", colours=ice)
        f = _face("head", 9, 29, 7.5, smile=13)
        f[1].update(colour="light", thickness_mm=2.0)
        self.F += f
        zig = [[3.6 + (0.9 if i % 2 else 0), a] for i, a in enumerate(range(-84, 85, 21))]
        self.F.append({"type": "stitch", "on": "head", "points": zig, "colour": "light", "thickness_mm": 2.0, "id": "icing"})
        for k, rr in enumerate((7, 10)):
            self.F.append({"type": "satin", "on": "body", "at": {"round": rr, "az": 0}, "width_mm": 5, "height_mm": 5,
                           "shape": "oval", "colour": "button", "strands": 9, "id": f"button{k}"})
        return "head", {"round": "start"}, "button"

    def _tree(self):
        tiers = ["mr 6", "9", "12", "18", "24", "30", "blo 24", "30", "36", "42", "blo 36", "42", "48", "54", "even 1",
                 "blo 48", "dec 6 to 12"]
        self._p("body", "ёлочка", tiers, "main", {"axis": [0, -1, 0]}, en="tree")
        self._p("trunk", "ствол", ["mr 6", "12", "18", "blo 18", "even 2"], "trunk",
                {"on": "body", "at": {"round": "end"}, "dir": [0, -1, 0]}, en="tree trunk")
        self._p("star", "звёздочка", ["mr 6", "12", "even 1", "7"], "star",
                {"on": "body", "at": {"round": "start"}, "dir": [0, 1, 0]}, stuff="light", en="gold ball")
        self.F += _face("body", 12.0, 27, 8)
        for k, (rr, a, c) in enumerate(((5, 20, "red"), (5.4, -40, "light"), (8.6, -18, "light"), (9.4, 60, "red"),
                                        (9, -75, "red"), (14.3, 4, "red"), (14, 62, "light"), (14, -58, "light"),
                                        (9, 130, "light"), (9, -140, "red"), (14, 120, "red"), (14, -125, "red"))):
            self.F.append({"type": "satin", "on": "body", "at": {"round": rr, "az": a}, "width_mm": 5, "height_mm": 5,
                           "shape": "oval", "colour": c, "strands": 9, "id": f"bauble{k}"})
        return "star", {"round": "start"}, "main"
