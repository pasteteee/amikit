"""27 Friends: small heroes that are not animals with ears - a mushroom, a jellyfish, a snail (style library, "heroes").

What the references share: ONE idea carries the toy (a spotted cap, curly tentacles, a swirl shell), the face sits
low on a plump plain shape, big shiny eyes far apart, a small smile between them, rosy cheeks, and stubby paws or
feet at most. Two to four yarns, few pieces to sew: a weekend project.
"""
from __future__ import annotations

import math

from ..rounds import counts
from .base import Style, register

PALETTES = {
    "mushroom": dict(main="#fbf1e2", cap="#d9483b", light="#fffaf2", dark="#4a332a", blush="#ff9eb5"),
    "jellyfish": dict(main="#b9a7e6", frill="#f3b6d2", light="#fdf6ff", dark="#3d3158", blush="#ff9eb5"),
    "snail": dict(main="#f4dcb8", shell="#e58fa6", swirl="#fbeee0", dark="#4a332a", blush="#ff9eb5"),
    "tooth": dict(main="#fdfaf3", pocket="#f6b3c4", bow="#f6b3c4", dark="#4a332a", blush="#ff9eb5"),
    "cactus": dict(main="#8cc48a", pot="#f1c9a5", bloom="#f59ab5", dark="#4a332a", blush="#ff9eb5"),
    "dumplings": dict(main="#d9b079", band="#b98a52", bun1="#fdf8ef", bun2="#f9cfd6",
                      dark="#4a332a", blush="#ff9eb5"),
}
NAMES = {"mushroom": ("Mushroom friend", "Грибочек"), "jellyfish": ("Jellyfish friend", "Медуза"),
         "snail": ("Snail friend", "Улитка"), "dumplings": ("Dumplings in a steamer", "Пельмешки в пароварке"),
         "tooth": ("Tooth fairy pillow", "Подушечка для зубика"), "cactus": ("Cactus in a pot", "Кактус в горшочке")}


def _sin(deg):
    return round(math.sin(math.radians(deg)), 3)


def _cos(deg):
    return round(math.cos(math.radians(deg)), 3)


def _n(steps):
    return len(counts(steps))


def _face(on, r, az, eye, *, up=-1, smile=8.0, blush_az=18):
    """Eyes, a smile between them and cheeks. `up` = -1 when rounds count from the crown down, +1 from the base."""
    d = -up
    return [
        {"type": "safety_eye", "on": on, "at": {"round": r, "az": az}, "size_mm": eye, "mirror": True,
         "highlight": True, "sink": 0.5, "id": "eye"},
        {"type": "stitch", "on": on, "colour": "dark", "thickness_mm": 1.3, "id": "mouth",
         "points": [[r + 0.5 * d, -smile], [r + 1.05 * d, -smile * 0.5], [r + 1.25 * d, 0], [r + 1.05 * d, smile * 0.5],
                    [r + 0.5 * d, smile]]},
        {"type": "blush", "on": on, "at": {"round": r + 1.4 * d, "az": az + blush_az}, "size_mm": eye, "colour": "blush",
         "mirror": True, "strength": 0.6, "id": "cheek"}]


@register
class Friends(Style):
    id = "friends"
    number = 27
    species = ("mushroom", "jellyfish", "snail", "dumplings", "tooth", "cactus")
    charm = None                       # these faces are already drawn with their smile

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, **opts) -> dict:
        sp = self.check_species(species)
        en, ru = NAMES[sp]
        spec = self.skeleton(f"friend_{sp}", en, sp, {**PALETTES[sp], **(colours or {})})
        spec["title_ru"] = ru
        getattr(self, f"_{sp}")(spec)
        return spec

    @staticmethod
    def _add(spec, pid, en, ru, rounds, colour, entry=None, **kw):
        spec["parts"].append({"id": pid, "name_en": en, "name_ru": ru, "rounds": rounds, "colour": colour, **kw})
        if entry is not None:
            spec["assembly"].append({"part": pid, **entry})

    def _mushroom(self, s):
        stem = ["mr 6", "inc 6 to 48", "blo 48", "even 6", "42", "even 3", "36", "even 2"]
        N = _n(stem)
        self._add(s, "body", "stem", "ножка", stem, "main", {"axis": [0, 1, 0]}, end="open", stuff="firm")
        cap = ["mr 6", "inc 6 to 48", "inc 6 to 72 every 2", "even 2", "blo 66", "54", "42", "36"]
        C = _n(cap)
        rim = C - 4
        self._add(s, "cap", "cap", "шляпка", cap, "cap",
                  {"on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0.09, 1, 0.05], "sink": 5,
                   "sink_dir": "axis"},
                  end="open", stuff="medium", colours=[{"rounds": [rim + 1, C], "colour": "main"}])
        # white crocheted dots, bigger near the crown, never two in a row at the same height
        self._add(s, "dot", "big spot", "большое пятнышко", ["mr 6", "12"], "light", end="open", stuff="none")
        self._add(s, "dot_small", "small spot", "маленькое пятнышко", ["mr 7"], "light", end="open", stuff="none")
        for i, (pid, r, az) in enumerate((("dot", 4.0, -20), ("dot", 9.5, 30), ("dot_small", 8.5, -42), ("dot", 9.5, 100),
                                          ("dot_small", 6.5, 75), ("dot", 9.0, 170), ("dot", 9.5, -100),
                                          ("dot_small", 6.0, 140), ("dot_small", 11.0, -8))):
            s["assembly"].append({"part": pid, "name": f"spot{i}", "on": "cap", "at": {"round": r, "az": az},
                                  "applique": True})
        self._add(s, "arm", "arm", "ручка", ["mr 6", "9", "even 2", "6"], "main",
                  {"on": "body", "at": {"round": N - 6.5, "az": 78}, "dir": [0.8, -0.45, 0.45], "mirror": True,
                   "seam": "flat"}, end="open", stuff="light")
        self._add(s, "foot", "foot", "ножка-лапка", ["mr 6", "12", "even 2", "10"], "main",
                  {"on": "body", "at": {"round": 9.5, "az": 34}, "dir": [0.2, 0, 1], "mirror": True},
                  end="open", stuff="light", flatten=0.25)
        s["face"] = _face("body", N - 6.0, 25, 10, up=1, smile=9)

    def _jellyfish(self, s):
        bell = ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 8", "blo 60", "dec 6 to 6"]
        N = _n(bell)
        rim = N - 9                                             # the last round of the wall, before the flat underside
        self._add(s, "body", "bell", "купол", bell, "main", {"axis": [0, -1, 0]}, stuff="firm")
        # one ruffle round the rim and wavy arms from under it: long ones in the frill's colour, short lilac
        self._add(s, "frill", "ruffle", "оборка", ["ring 60", "60", "90", "120"], "frill",
                  {"on": "body", "at": {"round": rim}, "around": True, "dir": [0, -1, 0]}, end="open", stuff="none")
        for pid, colour, length, first, rnd in (("arm", "frill", 15, 0, 2.6), ("arm_short", "main", 12, 45, 3.4)):
            self._add(s, pid, "wavy arm", "волнистое щупальце", ["mr 6", "8", f"even {length}"], colour,
                      end="open", stuff="light")
            for i in range(4):
                az = first + 90 * i
                out = [_sin(az), 0.0, _cos(az)]
                s["assembly"].append({"part": pid, "name": f"{pid}{i}", "on": "body",
                                      "at": {"round": rim + rnd, "az": az if az <= 180 else az - 360},
                                      "dir": [0.35 * out[0], -1, 0.35 * out[2]]})
        s["parts"][-1]["bend"] = {"deg": 60, "at": 4, "over": 4, "toward": [0, 1, 0]}
        s["parts"][-2]["bend"] = {"deg": 75, "at": 5, "over": 5, "toward": [0, 1, 0]}
        s["face"] = _face("body", N * 0.50, 25, 12, up=-1, smile=8)

    def _snail(self, s):
        body = ["mr 6", "12", "18", "even 3", "24", "even 4", "30", "even 8", "24", "18", "12", "6"]
        N = _n(body)
        self._add(s, "body", "body", "тельце", body, "main", {"axis": [0, 0, 1]}, stuff="firm", flatten=0.25)
        head = ["mr 6", "inc 6 to 36", "inc 6 to 42 every 2", "even 4", "dec 6 to 30 every 2", "dec 6 to 6"]
        H = _n(head)
        self._add(s, "head", "head", "голова", head, "main",
                  {"on": "body", "at": {"round": N - 6.0, "az": 0}, "attach": "end", "dir": [0.08, 1, 0.25], "sink": 7,
                   "sink_dir": "axis"}, stuff="firm")
        # the shell is a flat ball standing on its edge: its colour rounds show as a swirl from the side
        shell = ["mr 6", "inc 6 to 48", "even 5", "dec 6 to 6"]
        S = _n(shell)
        bands = [{"rounds": [r, r], "colour": "swirl"} for r in (2, 4, 6, 8)]
        bands += [{"rounds": [S + 1 - r, S + 1 - r], "colour": "swirl"} for r in (2, 4, 6, 8)]
        self._add(s, "shell", "shell", "ракушка", shell, "shell",
                  {"on": "body", "at": {"round": 10.5, "az": 0}, "attach": "edge", "dir": [0, 1, -0.12],
                   "face": [1, 0, 0], "sink": 6}, stuff="firm", colours=bands)
        self._add(s, "horn", "feeler", "рожка", ["mr 6", "9", "6", "5", "even 4"], "main",
                  {"on": "head", "at": {"round": 3.0, "az": 60}, "dir": [0.45, 1, 0.1], "mirror": True},
                  end="open", stuff="light", colours=[{"rounds": [1, 3], "colour": "shell"}])
        s["face"] = _face("head", H * 0.56, 27, 10, up=-1, smile=9)

    def _dumplings(self, s):
        s["craft"] = {"accessory_max": 2}
        # a low bamboo steamer with two filled dumplings sitting loose in it: play food that is also a toy
        basket = ["mr 6", "inc 6 to 78", "blo 78", "even 2"]
        N = _n(basket)
        self._add(s, "steamer", "steamer", "пароварка", basket, "main", {"axis": [0, 1, 0]}, end="open", stuff="none",
                  colours=[{"rounds": [N, N], "colour": "band"}])
        bun = ["mr 6", "inc 6 to 36", "even 6", "30", "24", "18", "12", "9", "12"]
        B = _n(bun)
        for i, az in enumerate((90, -90), 1):
            pid = f"dumpling{i}"
            self._add(s, pid, f"dumpling {i}", f"пельмешек {i}", bun, f"bun{i}",
                      {"on": "steamer", "at": {"round": 6.3, "az": az}, "attach": "start", "dir": [0, 1, 0.1], "sink": 2},
                      end="open", stuff="firm")
            for f in _face(pid, 11.0, 26, 6.5, up=1, smile=11, blush_az=22):
                s["face"].append({**f, "id": f"{f['id']}{i}"})
            # the pleats: long stitches from the twist down to the shoulders
            for k in range(8):
                a = 45 * k + 22
                s["face"].append({"type": "stitch", "on": pid, "colour": f"bun{i}", "thickness_mm": 2.0,
                                  "id": f"pleat{i}_{k}", "points": [[B - 1.5, a if a <= 180 else a - 360],
                                                                    [B - 4.2, (a if a <= 180 else a - 360) + 10]]})

    def _tooth(self, s):
        s["notes"] = (s.get("notes") or "") + ". Sew the pocket on by its sides and bottom only: the top stays open."
        # a plump tooth on two roots with a pocket under the smile for the milk tooth and the coin
        body = ["mr 6", "inc 6 to 42", "48", "even 10", "42", "36", "dec 6 to 6"]
        B = _n(body)
        self._add(s, "body", "tooth", "зубик", body, "main", {"axis": [0, 1, 0]}, stuff="firm", flatten=0.2)
        self._add(s, "root", "root", "корешок", ["mr 6", "12", "15", "18", "even 1", "21", "even 2"], "main",
                  {"on": "body", "at": {"round": 4.6, "az": 90}, "dir": [0.1, -1, 0], "mirror": True},
                  end="open", stuff="firm")
        self._add(s, "pocket", "pocket", "кармашек", ["ch 8", "18", "24"], "pocket",
                  {"on": "body", "at": {"round": 9.6, "az": 0}, "applique": True}, end="open", stuff="none")
        self._add(s, "bow", "bow", "бантик", ["mr 6", "9", "even 2", "6"], "bow",
                  {"on": "body", "at": {"round": 22, "az": 62}, "dir": [0.75, 0.75, 0.5]},
                  end="open", stuff="light", flatten=0.6)
        s["face"] += _face("body", B - 8.6, 31, 8.5, up=1)

    def _cactus(self, s):
        s["craft"] = {"accessory_max": 2}
        # the smile is on the pot; the cactus is a ribbed ball with an arm and a flower bud
        pot = ["mr 6", "inc 6 to 36", "blo 36", "39", "even 3", "42", "even 3", "blo 36", "dec 6 to 12"]
        self._add(s, "pot", "pot", "горшочек", pot, "pot", {"axis": [0, 1, 0]}, end="open", stuff="firm")
        self._add(s, "body", "cactus", "кактус", ["mr 6", "inc 6 to 36", "even 9", "30", "even 1"], "main",
                  {"on": "pot", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 5, "sink_dir": "axis"}, end="open",
                  stuff="firm")
        self._add(s, "arm", "small cactus", "отросток", ["mr 6", "12", "15", "even 3", "12"], "main",
                  {"on": "body", "at": {"round": 9, "az": 75}, "dir": [0.8, 0.75, 0.15]}, end="open", stuff="light")
        self._add(s, "flower", "flower bud", "бутон", ["mr 6", "12", "even 2", "dec 6 to 6"], "bloom",
                  {"on": "body", "at": {"round": "start"}, "attach": "end", "dir": [-0.1, 1, 0.1], "sink": 1.5}, end="open", stuff="light")
        s["face"] += _face("pot", 11.5, 28, 7.5, up=1)
