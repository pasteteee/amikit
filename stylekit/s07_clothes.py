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

from ..stylegen.base import sewn_flat
from ..stylegen.styles0105 import head_steps
from .base import Style, register
from ._s0610_common import colours_from, features, nrounds, palette as get_palette, set_yarn, species_of

GARMENT = {"blue": ("#4a7aa8", "#f7f3ec"), "pink": ("#f2a7bd", "#ffffff"), "green": ("#5a9a5b", "#f9e08b"),
           "denim": ("#4a6f9e", "#f2c94c"), "lilac": ("#b9a3dc", "#ffffff"), "mint": ("#93d1bd", "#ffffff")}
COAT = {"dog": "slate"}                              # the palettes these wear in this style
EARS = {"bunny": {"size": 1.2, "lean": 0.4, "spread": 1.2}, "cat": {"size": 0.82}}       # (options of `add_ears`)


@register
class Clothes(Style):
    id = "clothes"
    number = 7
    species = ("bunny", "bear", "cat", "dog")

    def build(self, species: str, palette: str | None = None, outfit: str = "overalls", garment: str = "blue",
              flower: bool | None = None, yarn: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = get_palette(sp, palette or COAT.get(sp))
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

        # head: a ball of 54 on the 42 of the body, nestled onto the shoulders (no pinched lollipop neck)
        head_rounds = head_steps(54, 7)
        NH = nrounds(head_rounds)
        P.append({"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm"})
        # the shirt's rolled collar, put on before the head (under overalls)
        if outfit == "overalls":
            P.append({"id": "scarf", "name_en": "collar", "name_ru": "воротничок",
                      "rounds": ["ring 32", "even 2"], "colour": "scarf", "end": "open", "stuff": "none",
                      "colours": [{"rounds": [1, 1], "colour": "trim"}]})
            A.append({"part": "scarf", "on": "body", "at": {"round": NB - 1.5}, "around": True, "dir": [0, -1, 0]})
        A.append({"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0], "sink": 9,
                  "sink_dir": "axis"})

        # arms: relaxed outward hang so they clear the overalls/sweater cleanly with zero avoid flags
        arm_rounds = sewn_flat(["mr 6", "12", "even 2", "10", "even 8"])
        NA = nrounds(arm_rounds)
        arm = {"id": "arm", "rounds": arm_rounds, "colour": "main", "end": "open", "stuff": "light"}
        P.append(arm)
        A.append({"part": "arm", "on": "body", "at": {"round": NB - 3.5, "az": 88}, "dir": [0.44, -1, 0.16],
                  "mirror": True, "seam": "flat"})

        # sitting legs: attached on the lower front edge above the blo base, pointing forward level with floor
        leg_rounds = sewn_flat(["mr 6", "12", "16", "even 2", "dec 4 to 12", "even 8"])
        NL = nrounds(leg_rounds)
        leg = {"id": "leg", "rounds": leg_rounds, "colour": "main", "end": "open", "stuff": "firm"}
        P.append(leg)
        A.append({"part": "leg", "on": "body", "at": {"round": 8.4, "az": 42}, "dir": [0.22, -0.12, 1],
                  "mirror": True, "seam": "flat", "seam_line": [1, 0, 0]})

        features(spec, sp, pal, head_rounds, (0.55, 30, 10), ears=EARS.get(sp))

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
                      "flat": {"width_st": 4, "rows": 3}})
            A.append({"part": "pocket", "on": "body", "at": {"round": 15.0, "az": 0}, "lift": 1.3, "conform": True})
            # shoulder straps connecting top corners of bib over shoulders to back rim of pants
            F.append({"type": "strap", "on": "body",
                      "points": [[18.4, 21], [NB - 2.6, 36], [NB - 2.6, 86], [NB - 2.8, 136], [15.4, 152]],
                      "colour": "garment", "thickness_mm": 3.8, "mirror": True, "id": "strap"})
            # wooden buttons on the top corners of the bib
            F.append({"type": "button", "on": "body", "at": {"round": 18.2, "az": 20}, "size_mm": 6.5, "colour": "button",
                      "material": "wood", "mirror": True, "id": "button"})
        else:  # sweater: ribbed body sleeve from the neck down + sleeves on the arms' top rounds
            P.append({"id": "sweater", "name_en": "sweater", "name_ru": "свитер",
                      "rounds": ["ring 32", "even 1", "38", "even 5", "44", "rib 44 x1"], "colour": "garment",
                      "end": "open", "stuff": "none", "colours": [{"rounds": [r, r], "colour": "trim"}
                                                                  for r in (4, 7)]})
            A.append({"part": "sweater", "on": "body", "at": {"round": NB - 1.5}, "around": True})
            arm["colours"] = [{"rounds": [5, NA], "colour": "garment"}, {"rounds": [5, 5], "colour": "trim"}]

        # a flower at the foot of the left ear, clear of the brow (bunnies by default), its middle sewn over it
        if flower if flower is not None else sp == "bunny":
            P.append({"id": "flower", "name_en": "flower", "name_ru": "цветочек", "colour": "flower",
                      "motif": {"kind": "lobed", "lobes": 5, "tall": "tr", "stitches": 5}})
            A.append({"part": "flower", "on": "head", "at": {"round": round(0.29 * NH, 1), "az": 36}, "applique": True, "pad": 2.5,
                      "lift": 0.6})
            F.append({"type": "satin", "on": "flower", "at": {"round": "start", "az": 0}, "width_mm": 5.5,
                      "height_mm": 5.5, "shape": "oval", "colour": "flowerc", "thickness_mm": 1.8, "lift_mm": 1.0,
                      "id": "flower_c"})
        set_yarn(spec, yarn)
        return spec
