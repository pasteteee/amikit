"""16 Spooky cute: ghosts, bats and little cryptids, cute not scary.

What makes the style (from the 10 references in style-references/16-spooky):
- ONE soft mass carries the face: no separate head. A ghost is a tall bell (height ~1.1-1.3 x width) worked from
  the crown down, straight sides, flaring in the last 3-4 rounds into a wavy (shell) hem, open and standing on it.
- Stub arms (one short tube each side) sticking out at the middle of the height.
- Black eyes, small to medium (7-10 mm on a 42-st body), wide set (~16-20 deg), at ~45 % of the height from the
  crown; a tiny U smile or a little open mouth between them; pink blush on the cheeks.
- Pastel-goth palette: mostly WHITE (ghosts) or one pastel / black, with one accent (orange pumpkin, black bow).
- Props: a pumpkin, a bow, a witch hat; a cat ghost has cat ears on the crown; a bat has half-circle wings with
  pointed edging and a fang.
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

PALETTES = {
    "white": {"main": "#f6f3ee"},
    "lilac": {"main": "#c9b6e8"},
    "mint": {"main": "#bfe6d2"},
    "black": {"main": "#2e2b31"},
    "pink": {"main": "#f6c6d3"},
}


def _ghost_body(spec, M=42, tall=12, colour="main"):
    """Bell body from the crown down: dome to M, `tall` straight rounds, flare +6/round for 3 rounds, shell hem."""
    rounds = ["mr 6", f"inc 6 to {M - 6}", f"inc 6 to {M} every 2", f"even {tall}", str(M + 6), "even 1",
              str(M + 12), str(M + 18), str(M + 24), "shells 7 every 6"]
    C.part(spec, "body", rounds, colour=colour, end="open", stuff="firm", name_en="ghost body",
           name_ru="тельце-привидение")
    C.entry(spec, "body", axis=[0, -1, 0])
    return rounds


@register
class Spooky(Style):
    id = "spooky"
    number = 16
    species = ("ghost", "cat", "bat", "monster", "bunny")

    def build(self, species, palette=None, prop=None, bow=None, mood="happy", **opts):
        sp = self.check_species(species)
        pal = PALETTES.get(palette or ("black" if sp == "bat" else "lilac" if sp == "monster" else "white"))
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": pal["main"], "inner": "#f6b6c1", "accent": "#f6f3ee"})
        if pal["main"] == "#2e2b31":
            colours["mouth"] = "#f6f3ee"
        title = {"ghost": "Little ghost", "cat": "Ghost kitty", "bat": "Baby bat", "monster": "Pastel cryptid",
                 "bunny": "Ghost bunny"}[sp]
        title_ru = {"ghost": "Привидение-малыш", "cat": "Котик-привидение", "bat": "Летучая мышка",
                    "monster": "Пастельный монстрик", "bunny": "Зайка-привидение"}[sp]
        spec = self.skeleton(f"spooky_{sp}", title, sp if sp not in ("ghost", "monster") else sp, colours)
        spec["title_ru"] = title_ru
        colours = spec["colours"]
        if sp in ("ghost", "cat", "bunny"):
            M = 42
            rounds = _ghost_body(spec, M=M, tall=12)
            # face at ~45 % of the height from the crown: eyes on round 11-12 of ~25
            er = 12.5
            C.eyes(spec, "body", er, 17, 10)
            C.blush(spec, "body", er + 1.6, 31, 9)
            if mood == "boo":
                C.face(spec, type="satin", on="body", at={"round": er + 2.4, "az": 0}, width_mm=6, height_mm=7,
                       shape="oval", colour="mouth", thickness_mm=1.4, id="mouth")
            else:
                C.smile(spec, "body", er + 1.4, w=4.5, depth=0.9)
            part = C.part(spec, "arm", ["mr 6", "9", "even 3"], colour="main", end="open", stuff="light",
                          name_en="arm", name_ru="ручка")
            C.entry(spec, "arm", on="body", at={"round": er + 3, "az": 86}, dir=[1, 0.15, 0.15], mirror=True,
                    seam="flat")
            if sp == "cat":
                C.add_ears(spec, "cat", "body", M, 5, az=50, scale=1.35, lean=(0.55, 1.0, 0.05))
            if sp == "bunny":
                C.add_ears(spec, "bunny", "body", M, 3.5, az=26, scale=0.9, lean=(0.3, 1.0, -0.05))
        elif sp == "bat":
            rounds = ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 6", "dec 6 to 42 every 2", "dec 6 to 6"]
            C.part(spec, "body", rounds, colour="main", stuff="firm", name_en="body", name_ru="тельце")
            C.entry(spec, "body", axis=[0, -1, 0])
            C.add_ears(spec, "cat", "body", 48, 4.0, az=40, scale=0.9, lean=(0.5, 1.0, 0.0))
            colours["inner"] = "#c9b6e8"
            spec["colours"]["wing"] = "#4a4452"
            spec["parts"].append({"id": "wing", "motif": {"kind": "half_circle", "rows": 4,
                                  "edging": {"kind": "point", "every": 5, "length": 3, "where": "curve"}},
                                  "colour": "wing", "name_en": "wing", "name_ru": "крылышко"})
            C.entry(spec, "wing", on="body", at={"round": 11, "az": 96}, attach="edge", dir=[1, 0.7, -0.35],
                    face=[0.2, 0.1, 1], mirror=True)
            C.eyes(spec, "body", 11.5, 20, 10)
            C.blush(spec, "body", 13.3, 34, 8)
            C.smile(spec, "body", 13.3, w=4, depth=0.7, colour="mouth")
            C.face(spec, type="satin", on="body", at={"round": 14.7, "az": 2.5}, width_mm=2.4, height_mm=3,
                   shape="triangle", colour="white", thickness_mm=1.2, id="fang")
            C.part(spec, "foot", ["mr 6", "even 1"], colour="main", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            C.entry(spec, "foot", on="body", at={"round": 20, "az": 22}, dir=[0.1, -1, 0.3], mirror=True)
        elif sp == "monster":
            rounds = ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 9", "dec 6 to 48 every 2", "dec 6 to 6"]
            C.part(spec, "body", rounds, colour="main", stuff="firm", name_en="body", name_ru="тельце", squash=0)
            C.entry(spec, "body", axis=[0, -1, 0])
            C.add_ears(spec, "monster", "body", 60, 4.0, az=40)
            # one big cyclops eye, a fang, blush
            C.face(spec, type="safety_eye", on="body", at={"round": 13.5, "az": 0}, size_mm=16, highlight=True,
                   id="eye")
            C.blush(spec, "body", 16.5, 30, 10)
            C.smile(spec, "body", 17.0, w=6, depth=1.0)
            C.face(spec, type="satin", on="body", at={"round": 18.3, "az": 3}, width_mm=2.6, height_mm=3.2,
                   shape="triangle", colour="white", thickness_mm=1.2, id="fang")
            C.part(spec, "arm", ["mr 6", "9", "even 3"], colour="main", end="open", stuff="light",
                   name_en="arm", name_ru="ручка")
            C.entry(spec, "arm", on="body", at={"round": 17, "az": 82}, dir=[1, -0.25, 0.2], mirror=True,
                    seam="flat")
            C.part(spec, "foot", ["mr 6", "9", "even 1"], colour="main", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            C.entry(spec, "foot", on="body", at={"round": 23, "az": 26}, dir=[0.1, -1, 0.35], mirror=True)
        if prop == "pumpkin":
            C.add_pumpkin(spec, "body", 17 if sp != "monster" else 19, 0, size=0.7)
        if bow:
            C.add_bow(spec, "body", 7.5, -42)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
