"""32 Home decor: a garland, a cot mobile, a basket with ears, a flower coaster (style library: decor boards).

What the references share: a useful thing first and a toy second - a plain shape everybody knows, soft colours, and
one small sleepy or smiling face that makes it a friend. The repeated pieces are one pattern worked several times.
"""
from __future__ import annotations

from .base import Style, register
from .s27_friends import _face, _n

FACE = dict(dark="#4a332a", blush="#ff9eb5")
THINGS = {
    "garland": ("Animal garland", "Гирлянда со зверятами",
                dict(main="#f3ead9", bear="#c28f62", bunny="#f6b9c6", cat="#9fc7e6", frog="#9ccb84")),
    "mobile": ("Rain cloud mobile", "Мобиль «Облачко с дождиком»",
               dict(main="#fdfaf3", drop1="#f3a3b3", drop2="#f8d272", drop3="#8cc7e8")),
    "basket": ("Bear basket", "Корзинка-мишка", dict(main="#c99768", light="#f8e6cc")),
    "coaster": ("Daisy coaster", "Подставка-ромашка", dict(main="#f8c85a", petal="#fdfaf3")),
}


@register
class Home(Style):
    id = "home"
    number = 32
    species = tuple(THINGS)
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, **opts) -> dict:
        sp = self.check_species(species)
        en, ru, cols = THINGS[sp]
        spec = self.skeleton(f"home_{sp}", en, sp, {**cols, **FACE, **(colours or {})})
        spec["title_ru"] = ru
        spec["craft"] = {"accessory_max": 4}
        self.P, self.A, self.F = spec["parts"], spec["assembly"], spec["face"]
        getattr(self, f"_{sp}")(spec)
        return spec

    def _p(self, pid, ru, rounds, colour, entry, *, en=None, end="open", stuff="firm", **kw):
        self.P.append({"id": pid, "name_en": en or pid.replace("_", " "), "name_ru": ru, "rounds": rounds,
                       "colour": colour, "end": end, "stuff": stuff, **kw})
        self.A.append({"part": pid, **entry})

    def _garland(self, spec):
        # five little heads on one crocheted cord; only the ears tell who is who
        ears = {"bear": (["mr 6", "11", "even 1", "9"], 58, [0.8, 0.8, 0], 0.5),
                "bunny": (["mr 6", "9", "even 6", "8"], 34, [0.25, 1, 0], 0.5),
                "cat": (["mr 4", "6", "9", "12"], 48, [0.55, 1, 0], 0.45),
                "frog": (["mr 6", "10", "even 1"], 48, [0.5, 0.8, 0.5], 0.0)}
        n = 74
        self._p("rope", "шнур", ["mr 6", f"even {n}"], "main", {"axis": [1, 0, 0]}, stuff="none", en="cord")
        for i, who in enumerate(("bear", "bunny", "cat", "frog", "bear"), 1):
            pid = f"head{i}"
            self._p(pid, "голова", ["mr 6", "inc 6 to 36", "even 5", "30", "dec 6 to 6"], who,
                    {"on": "rope", "at": {"round": 5 + 16 * (i - 1), "az": 180}, "attach": "start", "dir": [0, -1, 0],
                     "sink": 2}, end="closed", stuff="light", en=f"{who} head", flatten=0.2)
            rounds, az, d, flat = ears[who]
            self._p(f"ear{i}", "ушко", rounds, who,
                    {"on": pid, "at": {"round": 3.4, "az": az if who != "bunny" else 60}, "dir": d, "mirror": True},
                    stuff="light", en=f"{who} ear", **({"flatten": flat} if flat else {}))
            self.F += [{**f, "id": f"{f['id']}{i}"} for f in _face(pid, 7.8, 30, 6.5, smile=11)]

    def _mobile(self, spec):
        # the cloud is three balls sewn in a row; the drops hang under it on cords of different length
        self._p("body", "облачко", ["mr 6", "inc 6 to 54", "even 7", "dec 6 to 6"], "main", {"axis": [0, -1, 0]},
                en="cloud", end="closed")
        self._p("puff", "бочок облачка", ["mr 6", "inc 6 to 30", "even 4", "24"], "main",
                {"on": "body", "at": {"round": 14.5, "az": 90}, "dir": [1, -0.1, 0], "mirror": True, "sink": 6},
                en="side of the cloud")
        self.F += _face("body", 10.8, 25, 9)
        for i, (az, r, n) in enumerate(((-90, 18.5, 9), (0, 20, 17), (90, 18.5, 9)), 1):
            self._p(f"string{i}", f"шнурок {i}", ["mr 4", f"even {n}"], "main",
                    {"on": "body", "at": {"round": r, "az": az}, "dir": [0, -1, 0]}, stuff="none", en=f"string {i}")
            self._p(f"drop{i}", f"капелька {i}", ["mr 5", "7", "10", "14", "18", "22", "even 3", "16", "8"], f"drop{i}",
                    {"on": f"string{i}", "at": {"round": "start"}, "attach": "start", "dir": [0, -1, 0]},
                    en=f"raindrop {i}", end="closed")
            self.F += [{**f, "id": f"{f['id']}{i}"} for f in _face(f"drop{i}", 6.4, 32, 5, smile=13)[:2]]
        self._p("loop", "петля", ["mr 5", "even 13"], "main",
                {"on": "body", "at": {"round": "start"}, "dir": [0, 1, 0]}, stuff="none", en="hanging cord")

    def _basket(self, spec):
        r = ["mr 6", "inc 6 to 60", "blo 60", "even 13"]
        N = _n(r)
        self._p("body", "корзинка", r, "main", {"axis": [0, 1, 0]}, en="basket", stuff="none",
                colours=[{"rounds": [N - 1, N], "colour": "light"}])
        self._p("ear", "ушко", ["mr 6", "12", "18", "even 2", "15"], "main",
                {"on": "body", "at": {"round": N - 1, "az": 52}, "dir": [0.35, 1, 0.1], "mirror": True}, stuff="light",
                flatten=0.5, colours=[{"inner": True, "colour": "light", "from": 1, "width": 0.55}])
        self._p("muzzle", "мордочка", ["mr 6", "12", "18", "24", "even 1"], "light",
                {"on": "body", "at": {"round": N - 8, "az": 0}, "dir": [0, 0, 1]}, stuff="light")
        self.F += [{"type": "safety_eye", "on": "body", "at": {"round": N - 5.5, "az": 34}, "size_mm": 9, "mirror": True,
                    "highlight": True, "sink": 0.5, "id": "eye"},
                   {"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 7, "height_mm": 5,
                    "shape": "oval", "colour": "dark", "strands": 11, "id": "nose"},
                   {"type": "stitch", "on": "muzzle", "colour": "dark", "thickness_mm": 1.2, "id": "mouth",
                    "points": [[2.3, 125], [2.6, 155], [1.7, 180], [2.6, 205], [2.3, 235]]},
                   {"type": "blush", "on": "body", "at": {"round": N - 8, "az": 50}, "size_mm": 9, "colour": "blush",
                    "mirror": True, "strength": 0.6, "id": "cheek"}]

    def _coaster(self, spec):
        self._p("body", "подставка", ["mr 6", "inc 6 to 48", "54", "60", "shells 7 every 6"], "main", {"axis": [0, 0, -1]},
                en="coaster", stuff="none", colours=[{"rounds": [8, 11], "colour": "petal"}])
        self.F += [{"type": "satin", "on": "body", "at": {"round": 4.0, "az": 78}, "width_mm": 5, "height_mm": 6.5,
                    "shape": "oval", "colour": "dark", "strands": 9, "mirror": True, "id": "eye"},
                   {"type": "stitch", "on": "body", "colour": "dark", "thickness_mm": 1.4, "id": "mouth",
                    "points": [[1.6, 100], [2.0, 140], [2.2, 180], [2.0, 220], [1.6, 260]]},
                   {"type": "blush", "on": "body", "at": {"round": 5.4, "az": 108}, "size_mm": 8, "colour": "blush",
                    "mirror": True, "strength": 0.6, "id": "cheek"}]
