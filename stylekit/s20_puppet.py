"""20 Finger puppet: an open, unstuffed tube that fits a finger, with the animal's face at the top.

What makes the style (style-references/20-puppet):
- The whole toy is ONE straight tube, ~2 cm wide (18 sc in DK) and 6-8 cm tall, closed and rounded at the top,
  open at the bottom; no stuffing, no separate head, no legs, no arms (or two tiny flat ones).
- The face sits in the top third (rounds 3-7 from the top): small safety or embroidered eyes, a snout or beak that
  sticks out, ears on the very top. The animal is read from the head only.
- Below the face the tube is plain or striped: a belly colour, a clothing band, a scarf or bow at the neck.
- Bright, simple colours; sold as sets of 5 (farm, zoo).
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

TUBE = ["mr 6", "12", "18", "even 20"]
FACE_ROUND = 5.0


@register
class Puppet(Style):
    id = "puppet"
    number = 20
    species = ("bunny", "bear", "pig", "dog", "cat", "chick", "lion", "elephant", "frog", "fox", "mouse", "cow")

    def build(self, species, palette=None, scarf=None, **opts):
        sp = self.check_species(species)
        info = C.SPECIES[sp]
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": info["main"], "accent": info["accent"], "scarf": "#e2474b"})
        if info.get("inner"):
            colours["inner"] = info["inner"]
        spec = self.skeleton(f"puppet_{sp}", f"{sp.capitalize()} finger puppet", sp, colours)
        spec["title_ru"] = f"Пальчиковая игрушка: {C.species_ru(sp)}"
        colours = spec["colours"]
        zones = []
        if sp == "fox":
            zones.append({"ellipse": {"center": [7.0, 0], "radii": [2.2, 50]}, "colour": "accent"})
        if sp == "cow":
            colours["spots"] = info["spots"]
            zones += [{"ellipse": {"center": [12, 60], "radii": [3, 40]}, "colour": "spots"},
                      {"ellipse": {"center": [18, -100], "radii": [3, 45]}, "colour": "spots"},
                      {"ellipse": {"center": [3, -40], "radii": [2, 30]}, "colour": "spots"}]
        if sp in ("bear", "cat", "frog", "bunny", "dog"):
            zones.append({"ellipse": {"center": [15.0, 0], "radii": [4.5, 62]}, "colour": "accent"})
        if sp == "dog":
            zones = [{"ellipse": {"center": [15.5, 0], "radii": [5, 40]}, "colour": "main"},
                     {"ellipse": {"center": [4.0, 40], "radii": [2.2, 22]}, "colour": "accent"}]
        C.part(spec, "tube", TUBE, colour="main", end="open", stuff="none", name_en="tube (head and body)",
               name_ru="трубочка (голова и тельце)", colours=zones)
        C.entry(spec, "tube", axis=[0, -1, 0])
        er = FACE_ROUND
        # ears / top pieces
        if sp in ("bunny",):
            C.part(spec, "ear", ["mr 6", "9", "even 6", "8", "even 2"], end="open", stuff="none", spoon=0.45,
                   colours=[{"inner": True, "colour": "inner"}], name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.0, "az": 40}, dir=[0.25, 1, 0], mirror=True)
        elif sp in ("bear", "lion", "mouse"):
            C.part(spec, "ear", ["mr 6", "even 1"] if sp != "mouse" else ["mr 6", "12"], end="open",
                   stuff="none", dish=0.5, name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.5, "az": 62}, mirror=True, attach="edge",
                    face=[0.1, 0.25, 1.0], sink=2.5)
        elif sp in ("cat", "fox", "pig"):
            C.part(spec, "ear", ["mr 4", "6", "8", "even 1"], end="open", stuff="none", spoon=0.35,
                   name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.5, "az": 55}, dir=[0.6, 1, 0.15 if sp != "pig" else 0.5],
                    mirror=True)
        elif sp in ("dog", "cow"):
            C.part(spec, "ear", ["mr 6", "9", "even 4", "7"], end="open", stuff="none", spoon=0.5,
                   colour="accent" if sp == "dog" else "main", name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.5, "az": 75}, dir=[1, -0.6, 0.05], mirror=True,
                    seam="flat")
        elif sp == "elephant":
            C.part(spec, "ear", ["mr 6", "12", "18"], end="open", stuff="none",
                   colours=[{"rounds": [1, 2], "colour": "inner"}], name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 4.5, "az": 85}, mirror=True, attach="edge",
                    face=[0.3, 0.0, 1.0], dir=[1, 0.1, -0.2])
        elif sp == "frog":
            C.part(spec, "eyebump", ["mr 6", "12", "even 1"], end="open", stuff="light",
                   name_en="eye bump", name_ru="бугорок для глаза")
            C.entry(spec, "eyebump", on="tube", at={"round": 2.0, "az": 34}, dir=[0.5, 1, 0.3], mirror=True)
        elif sp == "chick":
            C.part(spec, "tuft", ["mr 4", "even 2"], end="open", stuff="none", name_en="tuft",
                   name_ru="хохолок")
            C.entry(spec, "tuft", on="tube", at={"round": "start"}, dir=[0.15, 1, 0])
        # face
        if sp == "frog":
            C.face(spec, type="safety_eye", on="eyebump", at={"round": 2.0, "az": 0}, size_mm=5, mirror=True,
                   highlight=True, id="eye")
            C.smile(spec, "tube", er, w=14, depth=0.6)
        else:
            C.eyes(spec, "tube", er - (0.6 if sp in ("pig", "cow", "elephant") else 0), 24, 5)
        if sp in ("bear", "dog", "lion"):
            C.part(spec, "muzzle", ["ch 3", "10", "even 1"], colour="accent" if sp != "lion" else "snout",
                   end="open", stuff="light", name_en="muzzle", name_ru="мордочка")
            if sp == "lion":
                colours["snout"] = "#fbe6b8"
            C.entry(spec, "muzzle", on="tube", at={"round": er + 2.6, "az": 0}, dir=[0, -0.05, 1])
            C.face(spec, type="satin", on="muzzle", at={"round": 0.8, "az": 0}, width_mm=4, height_mm=2.8,
                   shape="oval" if sp != "lion" else "triangle", colour="mouth", thickness_mm=1.1, id="nose")
        elif sp in ("pig", "cow"):
            r = ["mr 6", "12", "blo 12"] if sp == "pig" else ["ch 4", "12", "even 1"]
            C.part(spec, "snout", r, colour="accent", end="open", stuff="light", name_en="snout",
                   name_ru="пятачок" if sp == "pig" else "мордочка")
            C.entry(spec, "snout", on="tube", at={"round": er + 2.2, "az": 0}, dir=[0, 0, 1])
            C.face(spec, type="stitch", on="snout", points=[[1.4, 55], [1.4, 55]], colour="mouth",
                   thickness_mm=1.8, mirror=True, id="nostril")
        elif sp == "chick":
            colours["beak"] = "#f39a3c"
            C.part(spec, "beak", ["mr 4", "6"], colour="beak", end="open", stuff="light", name_en="beak",
                   name_ru="клювик")
            C.entry(spec, "beak", on="tube", at={"round": er + 1.6, "az": 0}, dir=[0, -0.1, 1])
        elif sp == "elephant":
            C.part(spec, "trunk", ["mr 6", "blo 6", "even 5", "7", "even 2"], end="open", stuff="light",
                   name_en="trunk", name_ru="хобот", bend={"deg": 60, "at": 5, "over": 2, "toward": [0, 1, 0.3]})
            C.entry(spec, "trunk", on="tube", at={"round": er + 2.0, "az": 0}, dir=[0, -0.3, 1])
        elif sp in ("cat", "bunny", "fox", "mouse"):
            C.face(spec, type="satin", on="tube", at={"round": er + 1.4, "az": 0}, width_mm=3.4, height_mm=2.4,
                   shape="triangle" if sp in ("cat", "bunny") else "oval",
                   colour="mouth" if sp == "fox" else "inner", thickness_mm=1.0, id="nose")
            C.smile(spec, "tube", er + 2.0, w=6, depth=0.5, thickness=0.8)
        if sp == "lion":
            colours["mane"] = info["mane"]
            pts = [[3.0, a] for a in range(-130, 131, 20)] + [[8.6, 130], [9.0, 100], [9.3, 70]]
            C.face(spec, type="fringe", on="tube", points=[[1.5, a] for a in range(-150, 151, 15)] +
                   [[r, s * 75] for r in (4, 6, 8) for s in (-1, 1)], count=36, length_mm=8, colours=["mane"],
                   droop=0.8, curl=1.2, spread=0.3, id="mane")
        if sp not in ("chick", "frog", "pig", "cow", "elephant"):
            C.blush(spec, "tube", er + 1.6, 40, 5)
        if scarf or sp in ("bunny", "bear"):
            C.face(spec, type="strap", on="tube", points=[[9.5, a] for a in range(0, 361, 45)],
                   colour="scarf", thickness_mm=3.4, id="scarf")
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
