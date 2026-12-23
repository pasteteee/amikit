"""20 Finger puppet: an open, unstuffed tube that fits a finger, with the animal's face at the top.

What makes the style (style-references/20-puppet):
- The whole toy is ONE straight tube, ~2 cm wide (18 sc in DK) and 6-8 cm tall, closed and rounded at the top,
  open at the bottom; no stuffing, no separate head, no legs, no arms.
- The face sits in the top third (rounds 3-7 from the top): small safety or embroidered eyes, a snout or beak that
  sticks out, ears on the very top. The animal is read from the head only.
- Below the face the tube is plain or striped: a clothing band or a scarf neatly below the face/muzzle.
- Bright, simple colours; sold as sets of 5 (farm, zoo).
"""
from __future__ import annotations

from ..farm import cow_ears, pig_ears
from . import _late_common as C
from .base import Style, register

# a round 24-st head that narrows to an 18-st body, still one open tube worked in one go
TUBE = ["mr 6", "12", "18", "24", "even 5", "18", "even 7"]
FACE_ROUND = 6.0
NECK = 10                                    # the round where the head becomes the body
JUMPER = {"fox": "#5fa8a3", "cat": "#f2a5b5", "bear": "#7fb4dc", "dog": "#f3c65b", "pig": "#8fcfae",
          "frog": "#f7d774", "mouse": "#f4a6b8", "cow": "#8cc7e8", "elephant": "#f6c667"}


@register
class Puppet(Style):
    id = "puppet"
    number = 20
    species = ("bunny", "bear", "pig", "dog", "cat", "chick", "lion", "elephant", "frog", "fox", "mouse", "cow")

    def build(self, species, palette=None, scarf=None, **opts):
        sp = self.check_species(species)
        info = C.SPECIES[sp]
        has_scarf = bool(scarf) or (scarf is None and sp == "bunny")
        colours = dict(C.BASE_COLOURS)
        colours.update({"main": info["main"], "accent": info["accent"]})
        if has_scarf:
            colours["scarf"] = "#e2474b"
        if info.get("inner"):
            colours["inner"] = info["inner"]
        spec = self.skeleton(f"puppet_{sp}", f"{sp.capitalize()} finger puppet", sp, colours)
        spec["title_ru"] = f"Пальчиковая игрушка: {C.species_ru(sp)}"
        colours = spec["colours"]
        n_tube = C.nrounds(TUBE)
        zones = []
        if sp == "fox":
            zones.append({"ellipse": {"center": [7.0, 0], "radii": [2.2, 50]}, "colour": "accent"})
        if sp == "cow":
            colours["spots"] = info["spots"]
            zones += [{"ellipse": {"center": [12, 60], "radii": [3, 40]}, "colour": "spots"},
                      {"ellipse": {"center": [16, -100], "radii": [3, 45]}, "colour": "spots"},
                      {"ellipse": {"center": [3, -40], "radii": [2, 30]}, "colour": "spots"}]
        # Plain tubes or full-width colour bands near the lower body
        if sp in JUMPER:                     # a bright jumper from the neck down
            colours["jumper"] = JUMPER[sp]
            zones.append({"rounds": [NECK + 1, n_tube], "colour": "jumper"})
        C.part(spec, "tube", TUBE, colour="main", end="open", stuff="none", name_en="tube (head and body)",
               name_ru="трубочка (голова и тельце)", colours=zones)
        C.entry(spec, "tube", axis=[0, -1, 0])
        C.part(spec, "arm", ["mr 5", "even 3"], colour="main", end="open", stuff="none", name_en="arm",
               name_ru="лапка")
        C.entry(spec, "arm", on="tube", at={"round": NECK + 1.6, "az": 72}, dir=[0.85, -0.55, 0.5], mirror=True)
        er = FACE_ROUND
        # Ears / top pieces (cleanly spaced for zero midline overlap)
        if sp == "bunny":
            C.part(spec, "ear", ["mr 6", "8", "even 6", "7", "even 2"], end="open", stuff="none", spoon=0.45,
                   colours=[{"inner": True, "colour": "inner"}], name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.5, "az": 60}, dir=[0.35, 1, 0], mirror=True)
        elif sp in ("bear", "lion", "mouse"):
            C.part(spec, "ear", ["mr 6", "even 1"] if sp != "mouse" else ["mr 6", "12"], end="open",
                   stuff="none", dish=0.5, name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.5, "az": 65}, mirror=True, attach="edge",
                    face=[0.1, 0.25, 1.0], sink=2.5)
        elif sp in ("cat", "fox", "pig"):
            C.part(spec, "ear", ["mr 4", "6", "8", "even 1"], end="open", stuff="none", spoon=0.35,
                   name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 2.6, "az": 62}, dir=[0.65, 1, 0.15], mirror=True)
        elif sp in ("dog", "cow"):
            # Drape neatly down the sides of the tube instead of sticking rigidly sideways
            C.part(spec, "ear", ["mr 6", "9", "even 4", "7"], end="open", stuff="light", spoon=0.5,
                   colour="accent" if sp == "dog" else "main", name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 3.0, "az": 80}, dir=[0.42, -1.0, 0.08], mirror=True,
                    seam="flat")
        elif sp == "elephant":
            # Compact finger-puppet elephant ears
            C.part(spec, "ear", ["mr 6", "12"], end="open", stuff="none",
                   colours=[{"rounds": [1, 1], "colour": "inner"}], name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 4.5, "az": 85}, mirror=True, attach="edge",
                    face=[0.3, 0.0, 1.0], dir=[1, 0.05, -0.2], sink=2.5)
        elif sp == "frog":
            C.part(spec, "eyebump", ["mr 6", "9", "even 1"], end="open", stuff="light",
                   name_en="eye bump", name_ru="бугорок для глаза")
            C.entry(spec, "eyebump", on="tube", at={"round": 2.6, "az": 62}, dir=[0.65, 1, 0.25], mirror=True)
        elif sp == "chick":
            C.part(spec, "tuft", ["mr 4", "even 2"], end="open", stuff="none", name_en="tuft",
                   name_ru="хохолок")
            C.entry(spec, "tuft", on="tube", at={"round": "start"}, dir=[0.15, 1, 0])
        # Face
        if sp == "frog":
            C.face(spec, type="safety_eye", on="eyebump", at={"round": 1.8, "az": 0}, size_mm=4.5, mirror=True,
                   highlight=True, id="eye")
            C.smile(spec, "tube", er, w=16, depth=0.6)
        else:
            e_off = 1.0 if sp == "pig" else (0.6 if sp in ("cow", "elephant") else 0)
            e_az = 31 if sp == "pig" else 26
            C.eyes(spec, "tube", er - e_off, e_az, 6)
        if sp in ("bear", "dog", "lion"):
            C.part(spec, "muzzle", ["ch 3", "10", "even 1"], colour="accent" if sp != "lion" else "snout",
                   end="open", stuff="light", name_en="muzzle", name_ru="мордочка")
            if sp == "lion":
                colours["snout"] = "#fbe6b8"
            C.entry(spec, "muzzle", on="tube", at={"round": er + 2.4, "az": 0}, dir=[0, -0.05, 1])
            C.face(spec, type="satin", on="muzzle", at={"round": 0.9, "az": 0}, width_mm=3.8, height_mm=2.6,
                   shape="oval" if sp != "lion" else "triangle", colour="mouth", thickness_mm=1.0, id="nose")
            # Cute tiny vertical mouth line on the muzzle below the nose
            C.face(spec, type="stitch", on="muzzle", points=[[1.2, 180], [2.2, 180]], colour="mouth",
                   thickness_mm=0.9, id="mouth")
        elif sp in ("pig", "cow"):
            r = ["mr 6", "12", "blo 12"] if sp == "pig" else ["ch 4", "12", "even 1"]
            C.part(spec, "snout", r, colour="accent", end="open", stuff="light", name_en="snout",
                   name_ru="пятачок" if sp == "pig" else "мордочка")
            C.entry(spec, "snout", on="tube", at={"round": er + (2.4 if sp == "pig" else 2.1), "az": 0}, dir=[0, 0, 1])
            # Real satin oval nostrils (never zero-length identical-point stitches!)
            C.face(spec, type="satin", on="snout", at={"round": 1.6, "az": 85}, width_mm=1.6, height_mm=2.5,
                   shape="oval", colour="mouth", thickness_mm=0.9, mirror=True, id="nostril")
        elif sp == "chick":
            colours["beak"] = "#f39a3c"
            C.part(spec, "beak", ["mr 4", "6"], colour="beak", end="open", stuff="light", name_en="beak",
                   name_ru="клювик")
            C.entry(spec, "beak", on="tube", at={"round": er + 1.6, "az": 0}, dir=[0, -0.1, 1])
        elif sp == "elephant":
            # Compact finger-puppet trunk
            C.part(spec, "trunk", ["mr 5", "blo 5", "even 4", "6", "even 1"], end="open", stuff="light",
                   name_en="trunk", name_ru="хобот", bend={"deg": 55, "at": 4, "over": 2, "toward": [0, 1, 0.3]})
            C.entry(spec, "trunk", on="tube", at={"round": er + 2.0, "az": 0}, dir=[0, -0.3, 1])
        elif sp in ("cat", "bunny", "fox", "mouse"):
            C.face(spec, type="satin", on="tube", at={"round": er + 1.8, "az": 0}, width_mm=3.4, height_mm=2.4,
                   shape="triangle" if sp in ("cat", "bunny") else "oval",
                   colour="mouth" if sp == "fox" else "inner", thickness_mm=1.0, id="nose")
            C.smile(spec, "tube", er + 2.5, w=10, depth=0.6, thickness=1.0)
        if sp == "lion":
            colours["mane"] = info["mane"]
            # Continuous perimeter arc around the face (left cheek -> crown behind ears -> right cheek -> chin)
            # so fringe NEVER crosses over the eyes or muzzle!
            mane_ring = [
                [9.8, 72], [7.5, 82], [5.0, 84], [2.8, 76], [2.2, 115], [2.2, 160],
                [2.2, -160], [2.2, -115], [2.8, -76], [5.0, -84], [7.5, -82], [9.8, -72],
            ]
            C.face(spec, type="fringe", on="tube", points=mane_ring, count=28, length_mm=6.5, colours=["mane"],
                   droop=0.35, curl=1.1, spread=0.25, id="mane")
            C.face(spec, type="fringe", on="tube", points=[[10.4, -58], [10.8, 0], [10.4, 58]], count=8,
                   length_mm=5.5, colours=["mane"], droop=0.5, curl=1.0, spread=0.2, id="mane_chin")
        if sp not in ("cow", "elephant"):
            C.blush(spec, "tube", er + 1.5, 46, 6)
        if has_scarf:
            # Neatly below the muzzle on bear and at the neck on bunny
            C.face(spec, type="strap", on="tube", points=[[10.2, a] for a in range(0, 361, 45)],
                   colour="scarf", thickness_mm=3.2, id="scarf")
        if sp == "pig":
            pig_ears(spec, "accent")
        if sp == "cow":
            next(p for p in spec["parts"] if p["id"] == "ear")["colour"] = "spots"
            cow_ears(spec, "accent")
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
