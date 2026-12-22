"""08 In an object: a small animal sitting IN a teacup, an eggshell or a basket.

From the 8 reference photos (08-inobject/):
- the container is the base and ~half of the toy: a teacup with a handle (+ saucer / doily) in 5 of 8, a basket
  or bowl, a moon; it is a pale or pastel colour, often with contrast pastel stripes or a small motif;
- only the head, shoulders and two paws show above the rim; the paws rest neatly on top of the rim (refs 04, 08);
- the head is big (chibi: ~0.75-0.85 of the cup's opening), eyes low and wide apart, blush, muzzle & mouth well above
  the rim;
- bunnies (long ears often with flowers on the head), cats and bears are most common; a flower crown is the usual extra.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, nrounds, palette as get_palette, set_yarn, species_of

CUP = {"cup": "#fbf7f1", "rim": "#c8b3d8", "stripe1": "#b8dbc8", "stripe2": "#f2d6c4", "saucer": "#e6dcee",
       "flower1": "#f6b6c8", "flower2": "#a9dcc8", "flower3": "#f9e08b", "leaf": "#8cbf88",
       "egg": "#b9dde2", "basket": "#d9b27c", "basket2": "#a87a45"}


def _ears(sp, r):
    if sp == "bunny":
        return ({"id": "ear", "rounds": ["mr 6", "9", "12", "15", "even 9", "12", "even 2"], "colour": "main",
                 "end": "open", "stuff": "light", "spoon": 0.45, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r - 1, "az": 36}, "dir": [0.32, 1, -0.05], "mirror": True})
    if sp == "bear":
        return ({"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
                 "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]},
                {"part": "ear", "on": "head", "at": {"round": r, "az": 60}, "dir": [0.75, 1, 0], "mirror": True,
                 "attach": "edge", "face": [0.1, 0.25, 1], "sink": 6})
    if sp == "cat":
        return ({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1"], "colour": "main", "end": "open",
                 "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r - 0.5, "az": 60}, "dir": [0.55, 1, 0.05], "mirror": True})
    if sp == "mouse":
        return ({"id": "ear", "rounds": ["mr 6", "inc 6 to 24", "even 2", "dec 6 to 6"], "colour": "main",
                 "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r + 1, "az": 70}, "dir": [0.85, 0.7, 0], "mirror": True,
                 "attach": "edge", "face": [0.15, 0.25, 1], "sink": 7})
    # dog: soft floppy hang ears
    return ({"id": "ear", "preset": "ear", "kind": "floppy", "max": 18, "length": 4, "hang": True, "colour": "dark"},
            {"part": "ear", "on": "head", "at": {"round": r + 1.5, "az": 82}, "mirror": True,
             "front": [0, -1, 0.45], "toward": [0.05, -1, 0]})


@register
class InObject(Style):
    id = "inobject"
    number = 8
    species = ("bunny", "bear", "cat", "mouse", "dog")

    def build(self, species: str, palette: str | None = None, container: str = "teacup", crown: bool | None = None,
              yarn: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = get_palette(sp, palette)
        spec = self.skeleton(f"inobject_{sp}_{pname}_{container}", f"{sp.title()} in a {container}", sp,
                             colours_from(pal, CUP))
        if sp == "bunny" and container == "teacup":        # a pale bunny would melt into a white cup
            spec["colours"]["cup"] = "#f3c4cf"
        # the container is half of the toy: it keeps its own two yarns (three in the striped cup)
        spec["craft"] = {"accessory_max": 3 if container == "teacup" else 2}
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        if container == "teacup":
            # pastel striped teacup worked from the flat blo base up to a 60-st rim, plus saucer & outside C-handle
            cup_rounds = ["mr 6", "inc 6 to 36", "blo 36", "42", "even 2", "48", "even 2", "54", "even 2", "60",
                          "even 1"]
            NC = nrounds(cup_rounds)
            P += [{"id": "cup", "name_en": "teacup", "name_ru": "чашка",
                   "rounds": cup_rounds, "colour": "cup", "end": "open", "stuff": "none",
                   "colours": [{"rounds": [8, 9], "colour": "stripe1"},
                               {"rounds": [10, 12], "colour": "stripe2"},
                               {"rounds": [13, 15], "colour": "stripe1"},
                               {"rounds": [16, NC], "colour": "rim"}]},
                  {"id": "saucer", "name_en": "saucer", "name_ru": "блюдце",
                   "rounds": ["ring 36", "45", "54", "63", "72", "shells 5 every 6"], "colour": "saucer",
                   "end": "open", "stuff": "none",
                   "colours": [{"rounds": [3, 3], "colour": "stripe1"}, {"rounds": [5, 6], "colour": "cup"}]},
                  {"id": "handle", "name_en": "cup handle", "name_ru": "ручка",
                   "rounds": ["mr 6", "even 14"], "colour": "rim", "end": "open", "stuff": "light",
                   "bend": {"deg": 190, "at": 9.5, "over": 9, "toward": [0, -1, 0]}}]
            A += [{"part": "cup", "axis": [0, 1, 0]},
                  {"part": "saucer", "on": "cup", "at": {"round": 7}, "around": True},
                  {"part": "handle", "on": "cup", "at": {"round": NC - 2.0, "az": 90}, "dir": [1, 0.25, 0], "sink": 2.0}]
            root, rim, body_even = "cup", NC - 0.5, 7
        elif container == "egg":
            # wide 60-st eggshell with jagged shell rim (container_to_head_width >= 1.2)
            egg_rounds = ["mr 6", "inc 6 to 42", "inc 6 to 60 every 2", "even 5", "shells 3 tr every 4"]
            NC = nrounds(egg_rounds)
            P.append({"id": "egg", "name_en": "eggshell", "name_ru": "скорлупка",
                      "rounds": egg_rounds, "colour": "egg", "end": "open", "stuff": "none"})
            A.append({"part": "egg", "axis": [0, 1, 0]})
            root, rim, body_even = "egg", NC - 1.0, 8
        elif container == "pot":
            # a terracotta flower pot with a thick rim; the animal grows out of it with a sprout on its head
            spec["colours"].update(pot="#c8734a", pot_rim="#d98a60", leaf="#7dbb6a")
            pot_rounds = ["mr 6", "inc 6 to 42", "blo 42", "even 2", "48", "even 2", "54", "even 2", "60", "even 1"]
            NC = nrounds(pot_rounds)
            P += [{"id": "pot", "name_en": "flower pot", "name_ru": "цветочный горшок", "rounds": pot_rounds,
                   "colour": "pot", "end": "open", "stuff": "none"},
                  {"id": "pot_rim", "name_en": "pot rim", "name_ru": "край горшка",
                   "rounds": ["ring 62", "even 3"], "colour": "pot_rim", "end": "open", "stuff": "none"},
                  *([] if sp == "bunny" else [{"id": "leaf", "name_en": "sprout leaf", "name_ru": "листик", "colour": "leaf",
                   "rounds": ["mr 4", "6", "9", "12", "even 2", "9", "6", "4"], "end": "open", "stuff": "none", "flatten": 0.4}])]
            A += [{"part": "pot", "axis": [0, 1, 0]},
                  {"part": "pot_rim", "on": "pot", "at": {"round": "end"}, "around": True, "fall": True}]
            root, rim, body_even = "pot", NC - 0.5, 7
        else:  # basket: round 60-st woven basket with flat base, evenly-dividing 40-deg checkerboard & dark rim
            basket_rounds = ["mr 6", "inc 6 to 48", "blo 48", "54", "even 3", "60", "even 4"]
            NC = nrounds(basket_rounds)
            P += [{"id": "basket", "name_en": "basket", "name_ru": "корзинка",
                   "rounds": basket_rounds, "colour": "basket", "end": "open", "stuff": "none",
                   "colours": [{"rounds": [r, min(r + 1, NC)], "az": [a, a + 20], "colour": "basket2"}
                               for r in range(10, NC, 4) for a in range(-180, 180, 40)] +
                              [{"rounds": [r, min(r + 1, NC)], "az": [a + 20, a + 40], "colour": "basket2"}
                               for r in range(12, NC, 4) for a in range(-180, 180, 40)]},
                  {"id": "rim", "name_en": "rim", "name_ru": "бортик", "rounds": ["ring 60", "even 1"],
                   "colour": "basket2", "end": "open", "stuff": "none"}]
            A += [{"part": "basket", "axis": [0, 1, 0]},
                  {"part": "rim", "on": "basket", "at": {"round": "end"}, "around": True, "fall": True}]
            root, rim, body_even = "basket", NC - 0.5, 7

        # animal body centered dead-center on container floor ("start"), tall enough so muzzle & mouth sit well above rim
        P.append({"id": "body", "rounds": ["mr 6", "inc 6 to 30", f"even {body_even}", "dec 6 to 6"], "colour": "main",
                  "stuff": "firm"})
        A.append({"part": "body", "on": root, "at": {"round": "start"}, "attach": "end", "dir": [0, 1, 0], "sink": 0.5})

        head_rounds = ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 7",
                       "dec 6 to 42 every 2", "dec 6 to 6"]
        NH = nrounds(head_rounds)
        P.append({"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm"})
        A.append({"part": "head", "on": "body", "at": {"round": "start"}, "attach": "end", "dir": [0, 1, 0],
                  "sink": 5, "sink_dir": "axis"})

        if container == "pot" and sp != "bunny":      # a bunny wears its flowers instead
            A.append({"part": "leaf", "on": "head", "at": {"round": 1.8, "az": 70}, "dir": [0.7, 0.75, 0.35],
                      "mirror": True})

        ear, ear_e = _ears(sp, 6.0)
        P.append(ear)
        A.append(ear_e)

        # cute rounded closed paws resting cleanly over the top lip of the container rim
        P.append({"id": "paw", "rounds": ["mr 6", "12", "even 2", "dec 6 to 6"], "colour": "main",
                  "stuff": "firm"})
        A.append({"part": "paw", "on": root, "at": {"round": rim, "az": 24}, "attach": "end",
                  "dir": [0.05, -0.18, 1], "mirror": True, "sink": 4.5})

        # face: sweet chibi face well above the rim on all species (eyes cleanly clear muzzle on bear/dog)
        eye_r = round(NH * (0.50 if sp in ("bear", "dog") else 0.54), 1)
        eye_az = 30 if sp in ("bear", "dog") else 25
        F.append({"type": "safety_eye", "on": "head", "at": {"round": eye_r, "az": eye_az}, "size_mm": 9.5, "mirror": True,
                  "highlight": True, "id": "eye"})
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["ch 3", "12", "15", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            A.append({"part": "muzzle", "on": "head", "at": {"round": round(NH * 0.65, 1), "az": 0},
                      "dir": [0, -0.06, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.3, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.3, 180]], "colour": "black",
                   "thickness_mm": 1.0, "id": "line"},
                  {"type": "stitch", "on": "muzzle", "points": [[2.3, 180], [2.6, 152], [2.3, 128]], "colour": "black",
                   "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        else:
            nose_r = round(eye_r + 1.4, 1)
            F += [{"type": "satin", "on": "head", "at": {"round": nose_r, "az": 0}, "width_mm": 5, "height_mm": 3.5,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                  {"type": "stitch", "on": "head", "points": [[nose_r + 0.5, 0], [nose_r + 1.2, 0]], "colour": "black",
                   "thickness_mm": 0.9, "id": "line"},
                  {"type": "stitch", "on": "head", "points": [[nose_r + 1.2, 0], [nose_r + 1.6, 8], [nose_r + 1.3, 15]],
                   "colour": "black", "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        F.append({"type": "blush", "on": "head", "at": {"round": round(eye_r + 1.8, 1), "az": 42}, "size_mm": 8,
                  "colour": "blush", "mirror": True, "strength": 0.5})

        # flower crown (bunnies by default): 5 well-spaced flowers across the front brow arc cleanly in front of ears
        if crown if crown is not None else sp == "bunny":
            # in the pot all the flowers are one pink yarn, so they stay flowers when the yarns are counted
            for k in (1,) if container == "pot" else (1, 2, 3):
                P.append({"id": f"flower{k}", "name_en": "flower", "name_ru": "цветочек", "colour": f"flower{k}",
                          "motif": {"kind": "lobed", "lobes": 5, "tall": "dc", "stitches": 4}})
            for ch, (az, col) in zip("abcde", ((0, "flower1"), (24, "flower2"), (-24, "flower3"),
                                               (48, "flower1"), (-48, "flower2"))):
                A.append({"part": "flower1" if container == "pot" else col, "name": f"flower_{ch}", "on": "head",
                          "at": {"round": 6.6 if abs(az) < 30 else 7.2, "az": az}, "applique": True, "pad": 2.4,
                          "lift": 0.9})
        set_yarn(spec, yarn)
        return spec
