"""07 Dressed up: a lanky animal wearing real crocheted clothes as separate pieces.

From the 10 reference photos (07-clothes/), 8 bunnies and 2 bears:
- NOT chibi: a long body and long thin arms and legs (a "tilda"-like doll animal); the head is ~1.1-1.3x the
  body's width; the legs stick out forward when it sits (refs 02, 06, 08) and are 0.8-1x the body's height;
- the garment is the point: overalls / dungarees (7 of 10) with a bib, two straps over the shoulders and buttons,
  trouser legs covering the top of the legs; a sweater (refs 01, 10) with ribbed hem and sleeves; garment colours
  are blue / pink / green / pastel stripes, never the animal's colour;
- small eyes (often wide apart, sometimes embroidered), a tiny pink nose, no big muzzle; bunnies with long ears
  (often with an inner colour), bears with round ears and a cream muzzle;
- extras: a flower or bow by an ear, a scarf, a pocket and wooden buttons on the bib.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, nrounds, palette as get_palette, set_yarn, species_of

GARMENT = {"blue": ("#5278a8", "#f4f1ec"), "pink": ("#f2a7bd", "#ffffff"), "green": ("#5a9a5b", "#f9e08b"),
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
                             colours_from(pal, {"garment": g1, "trim": g2, "button": "#c99252", "scarf": "#b68c67",
                                                "stripe": "#8c6548", "flower": "#f27da0", "flowerc": "#f9e08b"}))
        P, A, F = spec["parts"], spec["assembly"], spec["face"]

        # body: seated pear with crisp flat blo base, wide enough for ~1.25x head-to-body ratio
        body_rounds = ["mr 6", "inc 6 to 42", "blo 42", "even 5", "dec 6 to 36", "even 5", "dec 6 to 30", "even 2"]
        body = {"id": "body", "rounds": body_rounds, "colour": "main", "end": "open", "stuff": "firm"}
        NB = nrounds(body_rounds)
        P.append(body)
        A.append({"part": "body", "axis": [0, 1, 0]})

        # head: 54 st on 42-st body (~1.25x width), nestled onto the shoulders (no pinched lollipop neck)
        head_rounds = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 5",
                       "dec 6 to 42 every 2", "dec 6 to 6"]
        NH = nrounds(head_rounds)
        P.append({"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm"})
        # scarf collar ring placed before the head in overalls mode (matches refs_06_10 panel 2)
        if outfit == "overalls":
            P.append({"id": "scarf", "name_en": "scarf", "name_ru": "шарфик",
                      "rounds": ["ring 32", "even 2"], "colour": "scarf", "end": "open", "stuff": "none"})
            A.append({"part": "scarf", "on": "body", "at": {"round": NB - 1.5}, "around": True, "dir": [0, -1, 0]})
        A.append({"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 9,
                  "sink_dir": "axis"})

        # ears
        if sp == "bunny":
            P.append({"id": "ear", "rounds": ["mr 6", "12", "15", "18", "21", "even 10", "18", "even 4", "15",
                                              "even 2"], "colour": "main", "end": "open", "stuff": "light",
                      "spoon": 0.45, "colours": [{"inner": True, "colour": "inner"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 5.5, "az": 38}, "dir": [0.34, 1, -0.05],
                      "mirror": True})
        elif sp == "bear":
            P.append({"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
                      "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 6, "az": 60}, "dir": [0.75, 1, 0], "mirror": True,
                      "attach": "edge", "face": [0.1, 0.25, 1], "sink": 6})
        elif sp == "cat":
            P.append({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1"], "colour": "main",
                      "end": "open", "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]})
            A.append({"part": "ear", "on": "head", "at": {"round": 5.5, "az": 62}, "dir": [0.55, 1, 0.05],
                      "mirror": True})
        else:
            P.append({"id": "ear", "preset": "ear", "kind": "floppy", "max": 18, "length": 5, "hang": True,
                      "colour": "dark"})
            A.append({"part": "ear", "on": "head", "at": {"round": 7.5, "az": 82}, "mirror": True,
                      "front": [0, -1, 0.45], "toward": [0.05, -1, 0]})

        # arms: relaxed outward hang so they clear the overalls/sweater cleanly with zero avoid flags
        arm_rounds = ["mr 6", "12", "even 2", "10", "even 8"]
        NA = nrounds(arm_rounds)
        arm = {"id": "arm", "rounds": arm_rounds, "colour": "main", "end": "open", "stuff": "light"}
        P.append(arm)
        A.append({"part": "arm", "on": "body", "at": {"round": NB - 3.5, "az": 88}, "dir": [0.44, -1, 0.16],
                  "mirror": True, "seam": "flat"})

        # sitting legs: attached on the lower front edge above the blo base, pointing forward level with floor
        leg_rounds = ["mr 6", "12", "16", "even 2", "dec 4 to 12", "even 8"]
        NL = nrounds(leg_rounds)
        leg = {"id": "leg", "rounds": leg_rounds, "colour": "main", "end": "open", "stuff": "firm"}
        P.append(leg)
        A.append({"part": "leg", "on": "body", "at": {"round": 9.2, "az": 42}, "dir": [0.22, -0.02, 1],
                  "mirror": True, "seam": "flat", "seam_line": [1, 0, 0]})

        # face: sweet doll-style eyes, nose, cute smile, rosy cheeks
        eye_r = round(NH * 0.56, 1)
        F.append({"type": "safety_eye", "on": "head", "at": {"round": eye_r, "az": 25}, "size_mm": 9.5, "mirror": True,
                  "highlight": True, "id": "eye"})
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["ch 3", "12", "15", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            A.append({"part": "muzzle", "on": "head", "at": {"round": round(NH * 0.69, 1), "az": 0},
                      "dir": [0, -0.08, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.3, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                   "thickness_mm": 1.0, "id": "line"},
                  {"type": "stitch", "on": "muzzle", "points": [[2.4, 180], [2.7, 154], [2.4, 130]], "colour": "black",
                   "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        else:
            nose_r = round(eye_r + 1.8, 1)
            F += [{"type": "satin", "on": "head", "at": {"round": nose_r, "az": 0}, "width_mm": 5.5, "height_mm": 3.8,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                  {"type": "stitch", "on": "head", "points": [[nose_r + 0.5, 0], [nose_r + 1.4, 0]], "colour": "black",
                   "thickness_mm": 0.9, "id": "line"},
                  {"type": "stitch", "on": "head", "points": [[nose_r + 1.4, 0], [nose_r + 1.8, 6], [nose_r + 1.5, 12]],
                   "colour": "black", "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        F.append({"type": "blush", "on": "head", "at": {"round": round(eye_r + 2.2, 1), "az": 40}, "size_mm": 9,
                  "colour": "blush", "mirror": True, "strength": 0.45})

        if outfit == "overalls":
            # striped long-sleeve shirt under the overalls (upper body + sleeves)
            body["colours"] = ([{"rounds": [15, NB], "colour": "trim"}] +
                               [{"rounds": [r, r], "colour": "stripe"} for r in range(16, NB, 2)])
            arm["colours"] = ([{"rounds": [5, NA], "colour": "trim"}] +
                              [{"rounds": [r, r], "colour": "stripe"} for r in range(6, NA + 1, 2)])
            # shorts: worn ring around the hips + trouser legs covering top of legs
            P.append({"id": "pants", "name_en": "overalls (pants)", "name_ru": "комбинезон (штанишки)",
                      "rounds": ["ring 36", "even 1", "42", "even 6"], "colour": "garment", "end": "open",
                      "stuff": "none"})
            A.append({"part": "pants", "on": "body", "at": {"round": 15.0}, "around": True})
            leg["colours"] = [{"rounds": [NL - 5, NL], "colour": "garment"},
                              {"rounds": [NL - 5, NL - 5], "colour": "trim"}]
            # bib: flat panel sitting neatly on the chest, with buttons & crocheted front pocket proud of its face
            P.append({"id": "bib", "name_en": "bib", "name_ru": "нагрудник", "colour": "garment",
                      "flat": {"width_st": 9, "rows": 6}})
            A.append({"part": "bib", "on": "body", "at": {"round": 16.5, "az": 0}, "lift": 0.4, "conform": True})
            P.append({"id": "pocket", "name_en": "pocket", "name_ru": "кармашек", "colour": "trim",
                      "flat": {"width_st": 4, "rows": 2}})
            A.append({"part": "pocket", "on": "body", "at": {"round": 14.8, "az": 0}, "lift": 0.8, "conform": True})
            # shoulder straps connecting top corners of bib over shoulders to back rim of pants
            F.append({"type": "strap", "on": "body",
                      "points": [[18.4, 21], [NB - 2.6, 36], [NB - 2.6, 86], [NB - 2.8, 136], [15.4, 152]],
                      "colour": "garment", "thickness_mm": 3.8, "mirror": True, "id": "strap"})
            # wooden buttons lifted cleanly onto the top corners of the bib
            F.append({"type": "satin", "on": "body", "at": {"round": 18.2, "az": 20}, "width_mm": 4.8,
                      "height_mm": 4.8, "shape": "oval", "colour": "button", "thickness_mm": 1.6, "lift_mm": 2.4,
                      "mirror": True, "id": "button"})
        else:  # sweater: ribbed body sleeve from the neck down + sleeves on the arms' top rounds
            P.append({"id": "sweater", "name_en": "sweater", "name_ru": "свитер",
                      "rounds": ["ring 32", "even 1", "38", "even 5", "44", "rib 44 x1"], "colour": "garment",
                      "end": "open", "stuff": "none", "colours": [{"rounds": [r, r], "colour": "trim"}
                                                                  for r in (4, 7)]})
            A.append({"part": "sweater", "on": "body", "at": {"round": NB - 1.5}, "around": True})
            arm["colours"] = [{"rounds": [5, NA], "colour": "garment"}, {"rounds": [5, 5], "colour": "trim"}]

        # a flower cleanly in front of the left ear base (bunnies by default), center on flower, zero ear overlap
        if flower if flower is not None else sp == "bunny":
            P.append({"id": "flower", "name_en": "flower", "name_ru": "цветочек", "colour": "flower",
                      "motif": {"kind": "lobed", "lobes": 5, "tall": "tr", "stitches": 5}})
            A.append({"part": "flower", "on": "head", "at": {"round": 9.4, "az": 36}, "applique": True, "pad": 2.5,
                      "lift": 0.6})
            F.append({"type": "satin", "on": "flower", "at": {"round": "start", "az": 0}, "width_mm": 5.5,
                      "height_mm": 5.5, "shape": "oval", "colour": "flowerc", "thickness_mm": 1.8, "lift_mm": 1.0,
                      "id": "flower_c"})
        set_yarn(spec, yarn)
        return spec
