"""07 Dressed up: a lanky animal wearing real crocheted clothes as separate pieces.

From the 10 reference photos (07-clothes/), 8 bunnies and 2 bears:
- NOT chibi: a long body and long thin arms and legs (a "tilda"-like doll animal); the head is ~1.1-1.25x the
  body's width; the legs stick out forward when it sits (refs 02, 06, 08) and are 0.8-1x the body's height;
- the garment is the point: overalls / dungarees (7 of 10) with a bib, two straps over the shoulders and buttons,
  trouser legs covering the top of the legs; a sweater (refs 01, 10) with ribbed hem and sleeves; garment colours
  are blue / pink / green / pastel stripes, never the animal's colour;
- small eyes (often wide apart, sometimes embroidered), a tiny pink nose, no big muzzle; bunnies with long ears
  (often with an inner colour), bears with round ears and a cream muzzle;
- extras: a flower or bow by an ear, a carrot or a pocket on the bib.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, palette as get_palette, set_yarn, species_of

GARMENT = {"blue": ("#5b8fcf", "#f4f1ec"), "pink": ("#f2a7bd", "#ffffff"), "green": ("#5a9a5b", "#f9e08b"),
           "denim": ("#4a6f9e", "#f2c94c"), "lilac": ("#b9a3dc", "#ffffff"), "mint": ("#93d1bd", "#ffffff")}


@register
class Clothes(Style):
    id = "clothes"
    number = 7
    species = ("bunny", "bear", "cat", "dog")

    def build(self, species: str, palette: str | None = None, outfit: str = "overalls", garment: str = "blue",
              flower: bool | None = None, yarn: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = get_palette(sp, palette)
        g1, g2 = GARMENT.get(garment, (garment, "#ffffff"))
        spec = self.skeleton(f"clothes_{sp}_{pname}_{outfit}_{garment}", f"{sp.title()} in {outfit}", sp,
                             colours_from(pal, {"garment": g1, "trim": g2, "button": "#f2c94c", "flower": "#f27da0",
                                                "flowerc": "#f9e08b"}))
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        # body: a tall egg, open at the neck; 6 + 13 + 2 = 21 rounds
        P.append({"id": "body", "rounds": ["mr 6", "inc 6 to 36", "even 4", "dec 6 to 30", "even 6", "dec 6 to 24",
                                           "even 2"], "colour": "main", "end": "open", "stuff": "firm"})
        A.append({"part": "body", "axis": [0, 1, 0]})
        NB = 6 + 4 + 1 + 6 + 1 + 2
        # head: 42 st, a little wider than the body; 7 + 2 + 5 + 2 + 6 = 22 rounds
        P.append({"id": "head", "rounds": ["mr 6", "inc 6 to 48", "inc 6 to 54 every 2", "even 5",
                                           "dec 6 to 48 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"})
        A.append({"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 5,
                  "sink_dir": "axis"})
        # ears
        if sp == "bunny":
            P.append({"id": "ear", "rounds": ["mr 6", "12", "15", "18", "21", "even 10", "18", "even 4", "15",
                                              "even 2"], "colour": "main", "end": "open", "stuff": "light",
                      "spoon": 0.45, "colours": [{"inner": True, "colour": "inner"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 5, "az": 28}, "dir": [0.3, 1, -0.05],
                      "mirror": True})
        elif sp == "bear":
            P.append({"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
                      "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 6, "az": 60}, "dir": [0.75, 1, 0], "mirror": True,
                      "attach": "edge", "face": [0.1, 0.25, 1], "sink": 6})
        elif sp == "cat":
            P.append({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1"], "colour": "main", "end": "open",
                      "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 5.5, "az": 54}, "dir": [0.5, 1, 0.05],
                      "mirror": True})
        else:
            P.append({"id": "ear", "preset": "ear", "kind": "floppy", "max": 18, "length": 5, "hang": True,
                      "colour": "dark"})
            A.append({"part": "ear", "on": "head", "at": {"round": 8, "az": 72}, "mirror": True,
                      "front": [0, -1, 0.45], "toward": [0.05, -1, 0]})
        # long thin arms (paw-shaped: a little wider hand) hanging from just under the head
        P.append({"id": "arm", "rounds": ["mr 6", "12", "even 2", "10", "even 9"], "colour": "main", "end": "open",
                  "stuff": "light"})
        A.append({"part": "arm", "on": "body", "at": {"round": NB - 2.5, "az": 86}, "dir": [0.25, -1, 0.15],
                  "mirror": True, "seam": "flat", "avoid": True, "contact": 0.5})
        # long legs pointing forward (sitting)
        P.append({"id": "leg", "rounds": ["mr 6", "12", "15", "even 2", "12", "even 10"], "colour": "main", "end": "open",
                  "stuff": "firm"})
        A.append({"part": "leg", "on": "body", "at": {"round": 4.5, "az": 30}, "dir": [0.08, -0.25, 1],
                  "mirror": True, "seam": "flat", "seam_line": [1, 0, 0]})
        NL = 1 + 1 + 1 + 2 + 1 + 10
        # face
        F.append({"type": "safety_eye", "on": "head", "at": {"round": 14, "az": 25}, "size_mm": 10, "mirror": True,
                  "highlight": True, "id": "eye"})
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["ch 3", "12", "15", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            A.append({"part": "muzzle", "on": "head", "at": {"round": 17, "az": 0}, "dir": [0, -0.1, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.3, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                   "thickness_mm": 1.0, "id": "line"}]
        else:
            F += [{"type": "satin", "on": "head", "at": {"round": 16, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                  {"type": "stitch", "on": "head", "points": [[16.5, 0], [17.4, 0]], "colour": "black",
                   "thickness_mm": 0.9, "id": "line"},
                  {"type": "stitch", "on": "head", "points": [[17.4, 0], [17.8, 6], [17.5, 12]], "colour": "black",
                   "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        F.append({"type": "blush", "on": "head", "at": {"round": 16.5, "az": 40}, "size_mm": 9, "colour": "blush",
                  "mirror": True, "strength": 0.45})

        if outfit == "overalls":
            # shorts: a worn ring around the hips going down over the top of the legs + trouser legs as the legs'
            # top rounds in the garment colour (worked in the garment yarn: a colour change, not paint)
            P.append({"id": "pants", "name_en": "overalls (pants)", "name_ru": "комбинезон (штанишки)",
                      "rounds": ["ring 36", "even 1", "42", "even 5"], "colour": "garment", "end": "open",
                      "stuff": "none"})
            A.append({"part": "pants", "on": "body", "at": {"round": 13}, "around": True})
            for p in P:
                if p["id"] == "leg":
                    p["colours"] = [{"rounds": [NL - 6, NL], "colour": "garment"}, {"rounds": [NL - 6, NL - 6],
                                                                                    "colour": "trim"}]
            # bib: a flat panel on the chest, straps over the shoulders, two buttons
            P.append({"id": "bib", "name_en": "bib", "name_ru": "нагрудник", "colour": "garment",
                      "flat": {"width_st": 10, "rows": 7}})
            A.append({"part": "bib", "on": "body", "at": {"round": 14.5, "az": 0}, "lift": 1.2, "conform": True})
            F.append({"type": "strap", "on": "body", "points": [[16.5, 20], [NB - 0.5, 34], [NB - 1, 110],
                                                                [13.5, 160]], "colour": "garment",
                      "thickness_mm": 4.0, "mirror": True, "id": "strap"})
            F.append({"type": "satin", "on": "body", "at": {"round": 16.8, "az": 20}, "width_mm": 4.5,
                      "height_mm": 4.5, "shape": "oval", "colour": "button", "thickness_mm": 1.6, "mirror": True,
                      "id": "button"})
            F.append({"type": "satin", "on": "body", "at": {"round": 13.5, "az": 0}, "width_mm": 9,
                      "height_mm": 6, "shape": "oval", "colour": "trim", "thickness_mm": 1.2, "id": "pocket"})
        else:  # sweater: ribbed body sleeve from the neck down + sleeves on the arms' top rounds
            P.append({"id": "sweater", "name_en": "sweater", "name_ru": "свитер",
                      "rounds": ["ring 30", "even 1", "36", "even 6", "42", "rib 42 x1"], "colour": "garment",
                      "end": "open", "stuff": "none", "colours": [{"rounds": [r, r], "colour": "trim"}
                                                                  for r in (4, 7)]})
            A.append({"part": "sweater", "on": "body", "at": {"round": NB - 0.5}, "around": True})
            for p in P:
                if p["id"] == "arm":
                    p["colours"] = [{"rounds": [5, 16], "colour": "garment"}, {"rounds": [5, 5], "colour": "trim"}]
        # a flower by the left ear (bunnies by default)
        if flower if flower is not None else sp == "bunny":
            P.append({"id": "flower", "name_en": "flower", "name_ru": "цветочек", "colour": "flower",
                      "motif": {"kind": "lobed", "lobes": 5, "tall": "tr", "stitches": 5}})
            A.append({"part": "flower", "on": "head", "at": {"round": 7, "az": 50}, "applique": True, "pad": 4,
                      "lift": 1.0})
            F.append({"type": "satin", "on": "head", "at": {"round": 7, "az": 50}, "width_mm": 5, "height_mm": 5,
                      "shape": "oval", "colour": "flowerc", "thickness_mm": 2.2, "id": "flower_c"})
        set_yarn(spec, yarn)
        return spec
