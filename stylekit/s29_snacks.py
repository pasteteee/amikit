"""29 Snacks: play food with a face - fruit, sushi, a cupcake, bubble tea (style library: play food, food with faces).

What the references share: one plump body that is the food itself, two dark eyes wide apart and low, a tiny smile
between them, cheeks; the food is told by one or two clear signs (a leaf cap, a nori band, a straw), never by many
small pieces. Sold as sets for a play kitchen, so every item is quick and stands on its own base.
"""
from __future__ import annotations

from .base import Style, register
from .s27_friends import _face, _n

FACE = dict(dark="#4a332a", blush="#ff9eb5")
FOOD = {
    "strawberry": ("Strawberry", "Клубничка", dict(main="#e8505b", leaf="#7dbb6a", light="#fff3dc")),
    "avocado": ("Avocado", "Авокадо", dict(main="#6f9e4f", light="#eaf0b4", pit="#a8693f")),
    "watermelon": ("Watermelon slice", "Долька арбуза", dict(main="#f0616d", light="#fdf6ea", rind="#6fb06a")),
    "carrot": ("Carrot", "Морковка", dict(main="#f59345", leaf="#7dbb6a")),
    "nigiri": ("Salmon nigiri", "Нигири с лососем", dict(main="#fdfaf3", salmon="#f89a72")),
    "onigiri": ("Onigiri", "Онигири", dict(main="#fdfaf3", nori="#3d5145")),
    "boba": ("Bubble tea", "Бабл-ти", dict(main="#e2bd94", pearl="#5a3a2c", light="#fdf6ea", straw="#f3a6b8")),
    "cupcake": ("Cupcake", "Капкейк", dict(main="#f7c6d2", liner="#d9a873", cherry="#dc4453")),
    "egg": ("Fried egg", "Яичница", dict(main="#fdfaf3", yolk="#f8c13f")),
}


@register
class Snacks(Style):
    id = "snacks"
    number = 29
    species = tuple(FOOD)
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, **opts) -> dict:
        sp = self.check_species(species)
        en, ru, cols = FOOD[sp]
        spec = self.skeleton(f"snack_{sp}", en, sp, {**cols, **FACE, **(colours or {})})
        spec["title_ru"] = ru
        spec["craft"] = {"accessory_max": 2}
        self.P, self.A, self.F = spec["parts"], spec["assembly"], spec["face"]
        getattr(self, f"_{sp}")()
        return spec

    def _p(self, pid, ru, rounds, colour, entry, *, en=None, end="open", stuff="firm", **kw):
        self.P.append({"id": pid, "name_en": en or pid.replace("_", " "), "name_ru": ru, "rounds": rounds,
                       "colour": colour, "end": end, "stuff": stuff, **kw})
        self.A.append({"part": pid, **entry})

    def _strawberry(self):
        r = ["mr 6", "9", "15", "21", "27", "30", "33", "36", "39", "42", "45", "48", "even 5", "dec 6 to 6"]
        N = _n(r)
        self._p("body", "ягодка", r, "main", {"axis": [0, 1, 0]}, end="closed")
        self._p("leaf_cap", "листики", ["mr 6", "12", "18", "24", "shells 5 every 4"], "leaf",
                {"on": "body", "at": {"round": "end"}, "attach": "start", "dir": [0, 1, 0], "around": True}, stuff="none")
        self._p("stem", "хвостик", ["mr 5", "even 3"], "leaf",
                {"on": "body", "at": {"round": "end"}, "dir": [0.15, 1, 0], "sink": 1}, stuff="light")
        self.F += _face("body", N - 9.5, 27, 8, up=1)
        # seeds in rows, each row between those of the one below it, none on the face
        rows = ((4.2, (0, 72, 144)), (6.8, (36, 108, 180)), (9.4, (0, 72, 108, 144)), (12.0, (54, 90, 126, 180)),
                (14.6, (72, 108, 144)), (17.2, (90, 126, 180)), (19.6, (0, 45, 90, 135)))
        for k, (rr, az) in enumerate((rr, az) for rr, row in rows for az in row):
            self.F.append({"type": "stitch", "on": "body", "points": [[rr, az], [rr + 0.6, az]], "colour": "light",
                           "thickness_mm": 2.0, "id": f"seed{k}", **({} if az in (0, 180) else {"mirror": True})})

    def _avocado(self):
        r = ["mr 6", "inc 6 to 48", "even 6", "42", "even 2", "36", "even 2", "30", "even 2", "24", "dec 6 to 6"]
        N = _n(r)
        self._p("body", "авокадо", r, "main", {"axis": [0, 1, 0]}, end="closed", flatten=0.3,
                colours=[{"ellipse": {"center": [N * 0.52, 0], "radii": [N * 0.4, 66]}, "colour": "light"}])
        self._p("pit", "косточка", ["mr 6", "12", "18", "even 1"], "pit",
                {"on": "body", "at": {"round": 9.5, "az": 0}, "dir": [0, 0, 1]}, stuff="firm")
        self.F += _face("body", 17.2, 34, 7.5, up=1)

    def _wedge(self, **kw):
        # a rounded triangle: the crown grows by three a round, then a flat base
        r = ["mr 6", "12", "18", "21", "24", "27", "30", "33", "36", "39", "42", "45", "48", "even 2", "blo 48",
             "dec 6 to 6"]
        self._p("body", kw.pop("ru"), r, "main", {"axis": [0, -1, 0]}, end="closed", flatten=0.45, **kw)

    def _watermelon(self):
        self._wedge(ru="долька", colours=[{"rounds": [13, 13], "colour": "light"}, {"rounds": [14, 23], "colour": "rind"}])
        self.F += _face("body", 9.0, 30, 7.5)
        for k, (rr, az) in enumerate(((4.5, 20), (5.5, -30), (11.8, 6), (11.6, 62), (11.6, -56))):
            self.F.append({"type": "stitch", "on": "body", "points": [[rr, az], [rr + 0.55, az]], "colour": "dark",
                           "thickness_mm": 2.0, "id": f"seed{k}"})

    def _onigiri(self):
        self._wedge(ru="рисовый треугольник", colours=[{"shape": [[11.2, -38], [11.2, 38], [18, 60], [18, -60]],
                                                        "colour": "nori"}])
        self.F += _face("body", 8.6, 30, 7.5)

    def _carrot(self):
        r = ["mr 6", "9", "12", "15", "18", "even 1", "21", "even 1", "24", "even 1", "27", "even 1", "30", "even 1",
             "33", "even 1", "36", "even 4", "30", "24", "18", "12", "6"]
        N = _n(r)
        self._p("body", "морковка", r, "main", {"axis": [0, 1, 0]}, end="closed")
        for k, d in enumerate(([0, 1, 0], [0.55, 1, 0.1], [-0.55, 1, 0.1]), 1):
            self._p(f"leaf{k}", "ботва", ["mr 5", "8", "10", "even 4", "8", "6"], "leaf",
                    {"on": "body", "at": {"round": N - 1.2, "az": 0 if k == 1 else 90 if k == 2 else -90}, "dir": d,
                     "sink": 2}, en="carrot top", stuff="none", flatten=0.35)
        self.F += _face("body", N - 9, 30, 7.5, up=1)
        for k, (rr, a, b) in enumerate(((9, 20, 55), (12, -60, -25), (6, -30, 10), (16, 70, 105))):
            self.F.append({"type": "stitch", "on": "body", "points": [[rr, a], [rr, b]], "colour": "dark",
                           "thickness_mm": 0.9, "id": f"line{k}"})

    def _nigiri(self):
        # a low pillow of rice worked up from a long chain, the slice of salmon over it like a blanket
        rice = ["ch 12", "inc 6 to 48", "even 7", "dec 6 to 36 every 2", "dec 6 to 24"]
        self._p("body", "рис", rice, "main", {"axis": [0, 1, 0]}, en="rice")
        self._p("salmon", "ломтик лосося", ["ch 12", "inc 6 to 48", "even 1"], "salmon",
                {"on": "body", "at": {"round": "end"}, "applique": True, "pad": 5, "lift": 1.0}, en="slice of salmon", stuff="none",
                colours=[{"rounds": [1, 6], "az": [a, a + 9], "colour": "main"} for a in (-44, -18, 9, 35, 136, 162, -171, -145)])
        self.F += _face("body", 9.4, 20, 7.5, up=1)

    def _boba(self):
        cup = ["mr 6", "inc 6 to 36", "blo 36", "even 2", "39", "even 3", "42", "even 5", "45", "even 2"]
        N = _n(cup)
        self._p("body", "стаканчик", cup, "main", {"axis": [0, 1, 0]}, en="cup")
        self._p("lid", "крышечка", ["mr 6", "inc 6 to 42", "48", "even 1"], "light",
                {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 6, "sink_dir": "axis"})
        self._p("straw", "трубочка", ["mr 6", "blo 6", "even 9"], "straw",
                {"on": "lid", "at": {"round": 3.2, "az": 120}, "dir": [0.22, 1, 0]}, stuff="firm")
        self.F += _face("body", N - 4.2, 28, 8, up=1)
        # the pearls lie at the bottom in two rows, embroidered as round dots
        for k, (rr, az) in enumerate([(8.4, a) for a in (0, 40, 80, 120, 160)] + [(10.9, a) for a in (20, 60, 100, 140, 180)]):
            self.F.append({"type": "satin", "on": "body", "at": {"round": rr, "az": az}, "width_mm": 7, "height_mm": 7,
                           "shape": "oval", "colour": "pearl", "id": f"pearl{k}", **({} if az in (0, 180) else {"mirror": True})})

    def _cupcake(self):
        liner = ["mr 6", "inc 6 to 36", "blo 36", "39", "42", "45", "48", "even 3"]
        N = _n(liner)
        self._p("body", "корзиночка", liner, "liner", {"axis": [0, 1, 0]}, en="cupcake liner")
        top = ["mr 6", "12", "18", "24", "blo 30", "36", "even 1", "blo 42", "48", "54", "even 2", "48"]
        self._p("cream", "крем", top, "main",
                {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 4, "sink_dir": "axis"})
        self._p("cherry", "вишенка", ["mr 6", "12", "15", "even 2", "12"], "cherry",
                {"on": "cream", "at": {"round": "start"}, "dir": [0, 1, 0], "sink": 1})
        self.F += _face("body", N - 2.6, 26, 7.5, up=1)
        for k, (rr, a) in enumerate(((4.5, 30), (6.5, -20), (8.5, 45), (9.5, 5), (8.5, -50), (6.5, 80), (9.5, 95),
                                     (6.5, -95), (9, 150), (7, -150))):
            self.F.append({"type": "stitch", "on": "cream", "points": [[rr, a], [rr + 0.4, a + 8]], "colour": "cherry",
                           "thickness_mm": 2.0, "id": f"sprinkle{k}"})

    def _egg(self):
        white = ["mr 6", "inc 6 to 72", "shells 5 every 12"]
        self._p("body", "белок", white, "main", {"axis": [0, 0, -1]}, en="egg white", stuff="none")
        self._p("yolk", "желток", ["mr 6", "inc 6 to 36", "even 3"], "yolk",
                {"on": "body", "at": {"round": "start"}, "dir": [0, 0, 1]}, stuff="firm")
        self.F += [{"type": "safety_eye", "on": "yolk", "at": {"round": 3.8, "az": 84}, "size_mm": 7.5, "mirror": True,
                    "highlight": True, "sink": 0.5, "id": "eye"},
                   {"type": "stitch", "on": "yolk", "colour": "dark", "thickness_mm": 1.3, "id": "mouth",
                    "points": [[1.3, 90], [1.7, 135], [1.9, 180], [1.7, 225], [1.3, 270]]},
                   {"type": "blush", "on": "yolk", "at": {"round": 5.0, "az": 112}, "size_mm": 7, "colour": "blush",
                    "mirror": True, "strength": 0.6, "id": "cheek"}]
