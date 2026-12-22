"""30 Play sets and fidgets: nesting dolls, a stacking pyramid, a snapping-leg spider, a pop caterpillar, a palm.

What the references share: the toy does something in the hand (lines up by size, stacks, snaps, squeezes) and still has a face.
The bear pyramid is the exception: its rings are sewn together. Colour is the play: each ring, segment or doll has its own bright yarn, so these are the only styles where many
yarns are wanted - leftovers of a few grams each.
"""
from __future__ import annotations

from .base import Style, register
from .s27_friends import _cos, _face, _n, _sin

RAINBOW = dict(c1="#ee7b7b", c2="#f7a96b", c3="#f8d56c", c4="#8fcb8b", c5="#7fbfe0", c6="#b9a2e0")
FACE = dict(dark="#4a332a", blush="#ff9eb5")
TOYS = {
    "matryoshka": ("Nesting doll", "Матрёшка", dict(main="#e0575f", skin="#fbdcc4", hair="#7a4a32", apron="#fdf3dd",
                                                    flower="#e0575f", leaf="#6fa86a")),
    "stacker": ("Bear stacking pyramid", "Пирамидка с мишкой", dict(main="#c99768", light="#f8e6cc", **RAINBOW)),
    "spider": ("Snapping-leg spider", "Паучок с лапками-щёлкалками", dict(main="#9a86d6", accent="#6fc7bb",
                                                                          light="#fdfaf3")),
    "caterpillar": ("Pop caterpillar", "Гусеничка-попрыгушка", dict(main="#cfe58c", **RAINBOW)),
    "palm": ("Palm tree", "Пальма", dict(main="#d2a677", leaf="#6fbf73", coconut="#7a4a32")),
}
SIZES = {"L": 48, "M": 36, "S": 24}


@register
class PlaySet(Style):
    id = "playset"
    number = 30
    species = tuple(TOYS)
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, size: str = "L",
              **opts) -> dict:
        sp = self.check_species(species)
        if size not in SIZES:
            raise ValueError(f"size: {', '.join(SIZES)} (got {size!r})")
        en, ru, cols = TOYS[sp]
        name = f"playset_{sp}" + (f"_{size.lower()}" if sp == "matryoshka" else "")
        spec = self.skeleton(name, en, sp, {**cols, **FACE, **(colours or {})})
        spec["title_ru"] = ru
        self.P, self.A, self.F = spec["parts"], spec["assembly"], spec["face"]
        getattr(self, f"_{sp}")(spec, SIZES[size])
        return spec

    def _p(self, pid, ru, rounds, colour, entry, *, en=None, end="open", stuff="firm", **kw):
        self.P.append({"id": pid, "name_en": en or pid.replace("_", " "), "name_ru": ru, "rounds": rounds,
                       "colour": colour, "end": end, "stuff": stuff, **kw})
        self.A.append({"part": pid, **entry})

    def _matryoshka(self, spec, w):
        spec["craft"] = {"accessory_max": 3}
        spec["notes"] += ". Stuffed and closed: three sizes stand in a row, they do not open"
        k = w // 6                                          # rounds scale with the width: the same doll in every size
        h = w * 3 // 4
        r = ["mr 6", f"inc 6 to {w}", f"even {k}"] + [str(n) for n in range(w - 6, h - 1, -6)] + ["even 1"] + \
            [f"even {max(2, k - 2)}", "dec 6 to 6"]
        N = _n(r)
        top = N - (h // 6 - 1)                              # the round where the crown starts to close
        fr = top - max(2, k - 2) * 0.35                     # the middle of the face
        self._p("body", "матрёшка", r, "main", {"axis": [0, 1, 0]}, end="closed", en="doll", colours=[
            {"ellipse": {"center": [fr + 0.5, 0], "radii": [k * 0.52 + 0.9, 64]}, "colour": "hair"},
            {"ellipse": {"center": [fr - 0.3, 0], "radii": [k * 0.46 + 0.5, 54]}, "colour": "skin"},
            {"ellipse": {"center": [k + k * 0.42, 0], "radii": [k * (0.62 if w > 24 else 0.48), 46]}, "colour": "apron"}])
        eye = {48: 7, 36: 5.5, 24: 4}[w]
        self.F += _face("body", fr, 24, eye, up=1, smile=8, blush_az=12)
        if w == 24:                                         # on the tiny doll the smile is one thin thread
            next(f for f in self.F if f.get("id") == "mouth").update(
                thickness_mm=0.8, points=[[fr - 0.45, -8], [fr - 0.75, 0], [fr - 0.45, 8]])
        fc = k + k * 0.45
        for i in range(5):
            a = 72 * i
            self.F.append({"type": "stitch", "on": "body", "colour": "flower", "thickness_mm": {48: 3.4, 36: 2.8, 24: 2}[w],
                           "id": f"petal{i}", "points": [[fc + 0.35 * _cos(a), 5 * _sin(a)],
                                                         [fc + k * 0.2 * _cos(a), 17 * _sin(a)]]})
        for m in (-1, 1):
            self.F.append({"type": "stitch", "on": "body", "colour": "leaf", "thickness_mm": 2.2, "id": f"leaf{m}",
                           "points": [[fc - k * 0.28, m * 4], [fc - k * 0.42, m * 20]]})
        if w > 24:
            self._p("knot", "узелок платка", ["mr 6", "9", "even 1", "6"], "main",
                    {"on": "body", "at": {"round": fr - k * 0.62, "az": 14}, "dir": [0.9, -0.5, 0.9], "mirror": True},
                    en="kerchief knot", stuff="light", flatten=0.5)

    def _stacker(self, spec, w):
        spec["craft"] = {"accessory_max": 9}
        prev = None
        for i, n in enumerate((72, 66, 60, 54), 1):
            r = [f"ring {n - 18}", str(n - 9), str(n), "even 3", str(n - 9), str(n - 18)]
            entry = {"axis": [0, 1, 0]} if prev is None else \
                {"on": prev, "at": {"round": "end"}, "attach": "start", "dir": [0, 1, 0], "sink": 3}
            self._p(f"ring{i}", f"кольцо {i}", r, f"c{i}", entry, en=f"ring {i}")
            prev = f"ring{i}"
        head = ["mr 6", "inc 6 to 48", "even 7", "42", "36", "30"]
        self._p("head", "голова мишки", head, "main",
                {"on": prev, "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 7, "sink_dir": "axis"},
                en="bear head")
        self._p("ear", "ушко", ["mr 6", "12", "15", "even 1", "12"], "main",
                {"on": "head", "at": {"round": 5.5, "az": 80}, "dir": [0.8, 1, 0], "mirror": True}, stuff="light",
                flatten=0.5, colours=[{"inner": True, "colour": "light", "from": 1, "width": 0.55}])
        self._p("muzzle", "мордочка", ["mr 6", "12", "18", "even 1"], "light",
                {"on": "head", "at": {"round": 12.2, "az": 0}, "dir": [0, 0, 1]}, stuff="light")
        self.F += [{"type": "safety_eye", "on": "head", "at": {"round": 10.2, "az": 34}, "size_mm": 9, "mirror": True,
                    "highlight": True, "sink": 0.5, "id": "eye"},
                   {"type": "satin", "on": "muzzle", "at": {"round": 1.0, "az": 0}, "width_mm": 5.5, "height_mm": 4,
                    "shape": "oval", "colour": "dark", "strands": 9, "id": "nose"},
                   {"type": "stitch", "on": "muzzle", "colour": "dark", "thickness_mm": 1.1, "id": "mouth",
                    "points": [[1.7, 125], [1.9, 155], [1.3, 180], [1.9, 205], [1.7, 235]]},
                   {"type": "blush", "on": "head", "at": {"round": 12.3, "az": 52}, "size_mm": 8, "colour": "blush",
                    "mirror": True, "strength": 0.6, "id": "cheek"}]
        # a loose ring needs an inner wall (a true doughnut), which a piece worked in rounds does not have yet
        spec["notes"] += ". The rings are sewn one on another: a pyramid to hold and squeeze, not to take apart"

    def _spider(self, spec, w):
        r = ["mr 6", "inc 6 to 48", "even 10", "dec 6 to 6"]
        self._p("body", "тельце", r, "main", {"axis": [0, -1, 0]}, end="closed")
        # a snapping leg: hard little beads of stitches with a waist between them, so it clicks from pose to pose
        seg = ["15", "even 1", "9"]
        leg = ["mr 6", "12"] + seg + seg + seg + seg[:2]
        cols = [{"rounds": [a, b], "colour": "accent"} for a, b in ((1, 4), (9, 11))]
        for i, az in enumerate((46, 76, 106, 136), 1):
            self._p(f"leg{i}", f"лапка {i}", leg, "main",
                    {"on": "body", "at": {"round": 13.5, "az": az}, "dir": [_sin(az), 0.3, _cos(az)], "mirror": True},
                    en=f"leg {i}", colours=cols, bend={"deg": 85, "at": 8, "over": 4, "toward": [0, -1, 0]})
        self.F += _face("body", 9.4, 24, 11, smile=6, blush_az=20)
        self.F.append({"type": "safety_eye", "on": "body", "at": {"round": 6.6, "az": 46}, "size_mm": 6, "mirror": True,
                       "highlight": True, "sink": 0.5, "id": "eye2"})

    def _caterpillar(self, spec, w):
        spec["craft"] = {"accessory_max": 9}
        r, zones, at = ["mr 6"], [], 1
        for i in range(1, 7):
            seg = ["18", "30", "even 1", "18"] if i > 1 else ["12", "18", "30", "even 1", "18"]
            n = _n(["mr 6"] + seg) - 1
            zones.append({"rounds": [at if i == 1 else at + 1, at + n], "colour": f"c{7 - i}"})
            r += seg
            at += n
        head = ["mr 6", "inc 6 to 42", "even 6", "dec 6 to 6"]
        self._p("head", "голова", head, "main", {"axis": [0, -1, 0]}, end="closed")
        self._p("body", "тельце", r, "c1", {"on": "head", "at": {"round": 11, "az": 180}, "dir": [0.25, -0.12, -1],
                                            "sink": 3}, en="body", colours=zones)
        self._p("antenna", "усик", ["mr 6", "9", "6", "even 4"], "c1",
                {"on": "head", "at": {"round": 3.2, "az": 80}, "dir": [0.4, 1, 0], "mirror": True}, stuff="light")
        self.F += _face("head", 8.2, 30, 9)

    def _palm(self, spec, w):
        trunk = ["mr 6", "inc 6 to 42", "even 8", "36", "even 3", "30", "even 2", "24", "even 2"]
        N = _n(trunk)
        self._p("body", "ствол", trunk, "main", {"axis": [0, 1, 0]}, en="trunk",
                bend={"deg": 16, "at": 8, "over": 8, "toward": [1, 0, 0]})
        leaf = ["mr 4", "6", "8", "10", "12", "14", "16", "even 5", "12", "9", "6"]
        self._p("crown", "верхушка", ["mr 6", "12", "18", "24", "even 1"], "leaf",
                {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0]}, stuff="light")
        for i in range(6):
            a = 60 * i + 30
            self._p(f"leaf{i + 1}", f"лист {i + 1}", leaf, "leaf",
                    {"on": "crown", "at": {"round": 2.6, "az": a if a <= 180 else a - 360},
                     "dir": [_sin(a), 0.45, _cos(a)]}, en=f"leaf {i + 1}", stuff="none", flatten=0.6,
                    bend={"deg": 70, "at": 7, "over": 7, "toward": [0, -1, 0]})
        self._p("coconut", "кокос", ["mr 6", "12", "15", "even 1", "9"], "coconut",
                {"on": "body", "at": {"round": N - 1.5, "az": 42}, "dir": [0.7, -0.1, 1]})
        self._p("coconut2", "второй кокос", ["mr 6", "9", "12", "even 1", "8"], "coconut",
                {"on": "body", "at": {"round": N - 2.2, "az": 88}, "dir": [1, -0.15, 0.1]}, en="second coconut")
        self.F += _face("body", 13.5, 29, 9, up=1)
