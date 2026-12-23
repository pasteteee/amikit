"""16 Spooky cute: ghosts, bats and little cryptids, cute not scary.

What makes the style (from the 10 references in style-references/16-spooky):
- ONE soft mass carries the face: no separate head. A ghost is a tall bell (W/H ~0.85-0.95) worked from
  the crown down, straight sides, flaring gently in the last rounds into a wavy (shell) hem, open and standing on it.
- Stub arms (one short tube each side) at the middle of the height (angling forward when holding a pumpkin).
- Black eyes, small to medium (10-11 mm on a 48-st body), wide set (~18-20 deg), at ~45-50 % of the height from the
  crown; a tiny U smile or a little open mouth between them; pink blush on the cheeks.
- Pastel-goth palette: mostly WHITE (ghosts) or one pastel / black, with one accent (orange pumpkin, black bow).
- Props: an upright ribbed pumpkin with top stem, a bow; a cat ghost has cat ears on the crown; a bat has half-circle
  wings with pointed edging and a fang.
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


def _ghost_body(spec, M=48, tall=13, colour="main"):
    """Tall bell body from the crown down: dome to M, `tall` straight rounds, gentle flare to M+12, shell hem."""
    rounds = ["mr 6", f"inc 6 to {M - 12}", f"inc 6 to {M} every 2", f"even {tall}", str(M + 6), "even 1",
              str(M + 12), "shells 5 every 6"]
    C.part(spec, "body", rounds, colour=colour, end="open", stuff="firm", name_en="ghost body",
           name_ru="тельце-привидение")
    C.entry(spec, "body", axis=[0, -1, 0])
    return rounds


@register
class Spooky(Style):
    id = "spooky"
    number = 16
    charm = ("smile", "blush")
    species = ("ghost", "cat", "bat", "monster", "bunny")

    def build(self, species, palette=None, prop=None, bow=None, mood="happy", **opts):
        sp = self.check_species(species)
        default_pal = "black" if sp == "bat" else ("lilac" if sp == "monster" else "white")
        pal = PALETTES.get(palette or default_pal, PALETTES[default_pal])
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": pal["main"], "inner": "#f6b6c1", "accent": "#f6f3ee"})
        if pal["main"] == "#2e2b31":
            colours["mouth"] = "#f6f3ee"
        title = {"ghost": "Little ghost", "cat": "Ghost kitty", "bat": "Baby bat", "monster": "Pastel cryptid",
                 "bunny": "Ghost bunny"}[sp]
        title_ru = {"ghost": "Привидение-малыш", "cat": "Котик-привидение", "bat": "Летучая мышка",
                    "monster": "Пастельный монстрик", "bunny": "Зайка-привидение"}[sp]
        spec = self.skeleton(f"spooky_{sp}", title, sp, colours)
        spec["title_ru"] = title_ru
        colours = spec["colours"]
        if sp in ("ghost", "cat", "bunny"):
            M = 48
            _ghost_body(spec, M=M, tall=13)
            # face at ~46-50 % of the height from the crown
            er = 15.5
            C.eyes(spec, "body", er, 19, 11)
            C.blush(spec, "body", er + 1.5, 33, 9)
            if mood == "boo":
                C.face(spec, type="satin", on="body", at={"round": er + 2.2, "az": 0}, width_mm=6, height_mm=7,
                       shape="oval", colour="mouth", thickness_mm=1.4, id="mouth")
            else:
                C.smile(spec, "body", er + 1.1, w=5.0, depth=0.9, thickness=1.2)
            C.part(spec, "arm", ["mr 6", "9", "even 3"], colour="main", end="open", stuff="light",
                   name_en="arm", name_ru="ручка")
            if prop == "pumpkin":
                # stub arms reach forward to hug the sides of the held pumpkin
                C.entry(spec, "arm", on="body", at={"round": er + 4.5, "az": 42}, dir=[-0.12, -0.05, 1.0],
                        mirror=True, seam="flat")
            else:
                C.entry(spec, "arm", on="body", at={"round": er + 3.0, "az": 80}, dir=[0.9, 0.05, 0.35],
                        mirror=True, seam="flat")
            if sp == "cat":
                C.add_ears(spec, "cat", "body", M, 5.5, az=58, scale=1.15, lean=(0.65, 1.0, 0.05))
            if sp == "bunny":
                C.add_ears(spec, "bunny", "body", M, 4.5, az=44, scale=0.9, lean=(0.35, 1.0, -0.05))
        elif sp == "bat":
            rounds = ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 11", "dec 6 to 42 every 2", "dec 6 to 6"]
            n_bat = C.nrounds(rounds)
            C.part(spec, "body", rounds, colour="main", stuff="firm", name_en="body", name_ru="тельце")
            C.entry(spec, "body", axis=[0, -1, 0])
            C.add_ears(spec, "cat", "body", 48, 4.5, az=56, scale=0.88, lean=(0.55, 1.0, 0.0))
            colours["inner"] = "#c9b6e8"
            spec["colours"]["wing"] = "#4a4452"
            spec["parts"].append({"id": "wing", "motif": {"kind": "half_circle", "rows": 3,
                                  "edging": {"kind": "point", "every": 4, "length": 3, "where": "curve"}},
                                  "colour": "wing", "name_en": "wing", "name_ru": "крылышко"})
            C.entry(spec, "wing", on="body", at={"round": 13.5, "az": 96}, attach="edge", dir=[1, 0.7, -0.35],
                    face=[0.2, 0.1, 1], mirror=True)
            C.eyes(spec, "body", 13.0, 21, 10.5)
            C.blush(spec, "body", 14.7, 35, 8.5)
            C.smile(spec, "body", 14.5, w=5.0, depth=0.8, colour="mouth", thickness=1.1)
            # Fang attached right on the smile line (not floating below)
            C.face(spec, type="satin", on="body", at={"round": 15.3, "az": 3.0}, width_mm=2.2, height_mm=2.8,
                   shape="triangle", colour="white", thickness_mm=1.1, id="fang")
            C.part(spec, "foot", ["mr 6", "even 1"], colour="main", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            # Grounded sitting feet tucked forward at floor level, wide enough to stay clear of held pumpkin
            foot_az = 36 if prop != "pumpkin" else 44
            C.entry(spec, "foot", on="body", at={"round": n_bat - 3.5, "az": foot_az}, dir=[0.2, -0.25, 1.0],
                    mirror=True, sink=2.0)
        elif sp == "monster":
            rounds = ["mr 6", "inc 6 to 48", "inc 6 to 60 every 2", "even 9", "dec 6 to 48 every 2", "dec 6 to 6"]
            n_mon = C.nrounds(rounds)
            C.part(spec, "body", rounds, colour="main", stuff="firm", name_en="body", name_ru="тельце", squash=0)
            C.entry(spec, "body", axis=[0, -1, 0])
            C.add_ears(spec, "monster", "body", 60, 4.0, az=44)
            # one big cyclops eye, a fang on the smile, blush
            C.face(spec, type="safety_eye", on="body", at={"round": 14.5, "az": 0}, size_mm=16, highlight=True,
                   id="eye")
            C.blush(spec, "body", 17.0, 30, 10)
            C.smile(spec, "body", 17.5, w=6, depth=1.0, thickness=1.2)
            C.face(spec, type="satin", on="body", at={"round": 18.4, "az": 3.2}, width_mm=2.4, height_mm=3.0,
                   shape="triangle", colour="white", thickness_mm=1.1, id="fang")
            C.part(spec, "arm", ["mr 6", "9", "even 3"], colour="main", end="open", stuff="light",
                   name_en="arm", name_ru="ручка")
            C.entry(spec, "arm", on="body", at={"round": 17.5, "az": 82}, dir=[1, -0.2, 0.25], mirror=True,
                    seam="flat")
            C.part(spec, "foot", ["mr 6", "9", "even 1"], colour="main", end="open", stuff="light",
                   name_en="foot", name_ru="лапка")
            C.entry(spec, "foot", on="body", at={"round": n_mon - 3.5, "az": 30}, dir=[0.15, -0.25, 1.0],
                    mirror=True, sink=2.0)
        if prop == "pumpkin":
            # Upright pumpkin held right at belly height cleanly below the smile
            if sp in ("ghost", "cat", "bunny"):
                C.add_pumpkin(spec, "body", 23.0, 0, size=0.8)
            elif sp == "bat":
                C.add_pumpkin(spec, "body", 21.0, 0, size=0.65)
            else:
                C.add_pumpkin(spec, "body", 23.8, 0, size=0.75)
        if bow:
            # Place bow cleanly clear of ears/horns on every species
            if sp == "cat":
                C.add_bow(spec, "body", 8.8, -32)
            elif sp == "bat":
                C.add_bow(spec, "body", 8.2, -32)
            elif sp == "monster":
                C.add_bow(spec, "body", 8.5, -46)
            elif sp == "bunny":
                C.add_bow(spec, "body", 7.0, -48)
            else:
                C.add_bow(spec, "body", 6.5, -28)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
