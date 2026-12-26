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

from . import _late_common as C
from .base import Style, register

# a round 24-st head that narrows to an 18-st body, still one open tube worked in one go
TUBE = ["mr 6", "12", "18", "24", "even 5", "18", "even 7"]
HEAD = TUBE[:6]                              # ... the rounds of the head
SHARED = ("bunny", "bear", "pig", "dog", "cat", "lion", "frog", "fox", "mouse", "cow")
EAR = {"cow": 0.8, "lion": 0.8, "bear": 0.85, "mouse": 0.85, "pig": 0.85, "dog": 0.9}
# a puppy's ears start on the side of so small a head: from the crown they stood out like a handlebar
EAR_AT = {"dog": {"at": {"round": 4.6, "az": 84.0}, "dir": [0.75, -0.6, 0.15]}}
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
            zones.append({"id": "belly", "ellipse": {"center": [7.0, 0], "radii": [2.2, 50]}, "colour": "accent"})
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
        # the ears and the face each animal has in every style, on the head end of the tube; the lion wears a bear's, the
        # chick and the elephant have their own
        own = {"fox": {"marks": ["ear_tips"]}, "cow": {"marks": ["small_muzzle", "tiny_muzzle"], "eye_lift": 0.06}}.get(sp)
        if sp in SHARED:
            C.shared_ears(spec, sp, HEAD, on="tube", crown=True, own=own, size=EAR.get(sp, 1.0), at=EAR_AT.get(sp))
            C.shared_face(spec, sp, HEAD, (0.54, 28, 6), on="tube", crown=True, own=own, nose_mm=4.2, blush_mm=6)
        # Ears / top pieces (cleanly spaced for zero midline overlap)
        if sp == "elephant":
            # Compact finger-puppet elephant ears
            C.part(spec, "ear", ["mr 6", "12"], end="open", stuff="none",
                   colours=[{"rounds": [1, 1], "colour": "inner"}], name_en="ear", name_ru="ушко")
            C.entry(spec, "ear", on="tube", at={"round": 4.5, "az": 85}, mirror=True, attach="edge",
                    face=[0.3, 0.0, 1.0], dir=[1, 0.05, -0.2], sink=2.5)
        elif sp == "chick":
            C.part(spec, "tuft", ["mr 4", "even 2"], end="open", stuff="none", name_en="tuft",
                   name_ru="хохолок")
            C.entry(spec, "tuft", on="tube", at={"round": "start"}, dir=[0.15, 1, 0])
        # Face
        if sp in ("chick", "elephant"):
            C.eyes(spec, "tube", er - (0.6 if sp == "elephant" else 0), 26, 6)
        if sp == "chick":
            colours["beak"] = "#f39a3c"
            C.part(spec, "beak", ["mr 4", "6"], colour="beak", end="open", stuff="light", name_en="beak",
                   name_ru="клювик")
            C.entry(spec, "beak", on="tube", at={"round": er + 1.6, "az": 0}, dir=[0, -0.1, 1])
        elif sp == "elephant":
            # Compact finger-puppet trunk
            C.part(spec, "trunk", ["mr 5", "blo 5", "even 4", "6", "even 1"], end="open", stuff="light",
                   name_en="trunk", name_ru="хобот", bend={"deg": 55, "at": 4, "over": 2, "toward": [0, 1, 0.3]})
            C.entry(spec, "trunk", on="tube", at={"round": er + 2.0, "az": 0}, dir=[0, -0.3, 1])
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
        if sp == "chick":
            C.blush(spec, "tube", er + 1.5, 46, 6)
        if has_scarf:
            # Neatly below the muzzle on bear and at the neck on bunny
            C.face(spec, type="strap", on="tube", points=[[10.2, a] for a in range(0, 361, 45)],
                   colour="scarf", thickness_mm=3.2, id="scarf")
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
