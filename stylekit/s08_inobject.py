"""08 In an object: a small animal sitting IN a teacup, an eggshell or a basket.

From the 8 reference photos (08-inobject/):
- the container is the base and ~half of the toy: a teacup with a handle (+ saucer / doily) in 5 of 8, a basket
  or bowl, a moon; it is a pale or pastel colour, often with a contrast rim stripe or a small motif;
- only the head, shoulders and two paws show above the rim; the paws hold the rim (refs 04, 08);
- the head is big (chibi: ~as wide as the cup's opening, 0.75-0.85 of it), eyes low and wide apart, blush;
- bunnies (long ears often with flowers on the head) and bears are most common; a flower crown or a scarf is the
  usual extra.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, palette as get_palette, set_yarn, species_of

CUP = {"cup": "#fbf7f1", "rim": "#9fc4e8", "saucer": "#dcebf7", "flower1": "#f6b6c8", "flower2": "#a9dcc8",
       "flower3": "#f9e08b", "leaf": "#8cbf88", "egg": "#fbf7f1", "basket": "#c99a62", "basket2": "#a87a45"}


def _ears(sp, r):
    if sp == "bunny":
        return ({"id": "ear", "rounds": ["mr 6", "9", "12", "15", "even 9", "12", "even 2"], "colour": "main",
                 "end": "open", "stuff": "light", "spoon": 0.45, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r - 1, "az": 28}, "dir": [0.3, 1, -0.05], "mirror": True})
    if sp == "bear":
        return ({"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
                 "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]},
                {"part": "ear", "on": "head", "at": {"round": r, "az": 60}, "dir": [0.75, 1, 0], "mirror": True,
                 "attach": "edge", "face": [0.1, 0.25, 1], "sink": 6})
    if sp == "cat":
        return ({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1"], "colour": "main", "end": "open",
                 "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r, "az": 54}, "dir": [0.5, 1, 0.05], "mirror": True})
    if sp == "mouse":
        return ({"id": "ear", "rounds": ["mr 6", "inc 6 to 24", "even 2", "dec 6 to 6"], "colour": "main",
                 "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": "head", "at": {"round": r + 1, "az": 70}, "dir": [0.85, 0.7, 0], "mirror": True,
                 "attach": "edge", "face": [0.15, 0.25, 1], "sink": 7})
    # bunny lop (dog-like floppy)
    return ({"id": "ear", "preset": "ear", "kind": "floppy", "max": 18, "length": 4, "hang": True, "colour": "main"},
            {"part": "ear", "on": "head", "at": {"round": r + 2, "az": 72}, "mirror": True,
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
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        if container == "teacup":
            # cup worked from the base: flat blo base, flaring walls, a contrast rim
            P += [{"id": "cup", "name_en": "teacup", "name_ru": "чашка",
                   "rounds": ["mr 6", "inc 6 to 36", "blo 36", "42", "even 2", "48", "even 2", "54", "even 2", "60",
                              "even 1"], "colour": "cup", "end": "open", "stuff": "none",
                   "colours": [{"rounds": [17, 18], "colour": "rim"}, {"rounds": [12, 12], "colour": "rim"}]},
                  {"id": "saucer", "name_en": "saucer", "name_ru": "блюдце",
                   "rounds": ["ring 36", "45", "54", "63", "72", "shells 5 every 6"], "colour": "saucer",
                   "end": "open", "stuff": "none", "colours": [{"rounds": [6, 6], "colour": "cup"}]},
                  {"id": "handle", "name_en": "cup handle", "name_ru": "ручка",
                   "rounds": ["mr 6", "even 12"], "colour": "cup", "end": "open", "stuff": "light",
                   "bend": {"deg": 160, "at": 12, "over": 6, "toward": [0, -1, 0]}}]
            A += [{"part": "cup", "axis": [0, 1, 0]},
                  {"part": "saucer", "on": "cup", "at": {"round": 7}, "around": True},
                  {"part": "handle", "on": "cup", "at": {"round": 15, "az": 90}, "dir": [1, 0.2, 0]}]
            root, rim = "cup", 17.5
        elif container == "egg":
            P.append({"id": "egg", "name_en": "eggshell", "name_ru": "скорлупка",
                      "rounds": ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 6", "shells 3 tr every 4"],
                      "colour": "egg", "end": "open", "stuff": "none"})
            A.append({"part": "egg", "axis": [0, 1, 0]})
            root, rim = "egg", 16.5
        else:  # basket: chain-oval base, checkerboard sides, dark rim
            P += [{"id": "basket", "name_en": "basket", "name_ru": "корзинка",
                   "rounds": ["ch 10", "inc 6 to 50", "blo 50", "even 8"], "colour": "basket", "end": "open",
                   "stuff": "none",
                   "colours": [{"rounds": [r, r + 1], "az": [a, a + 22], "colour": "basket2"}
                               for r in range(8, 16, 4) for a in range(-180, 180, 44)] +
                              [{"rounds": [r, r + 1], "az": [a + 22, a + 44], "colour": "basket2"}
                               for r in range(10, 17, 4) for a in range(-180, 180, 44)]},
                  {"id": "rim", "name_en": "rim", "name_ru": "бортик", "rounds": ["ring 50", "even 1"],
                   "colour": "basket2", "end": "open", "stuff": "none"}]
            A += [{"part": "basket", "axis": [0, 1, 0]},
                  {"part": "rim", "on": "basket", "at": {"round": "end"}, "around": True, "fall": True}]
            root, rim = "basket", 15.5
        # the animal: a short chest inside, raised so the shoulders show over the rim, a big head on it
        P.append({"id": "body", "rounds": ["mr 6", "inc 6 to 30", "even 5", "dec 6 to 6"], "colour": "main",
                  "stuff": "firm"})
        A.append({"part": "body", "on": root, "at": {"round": 2}, "attach": "end", "dir": [0, 1, 0], "sink": 10})
        P.append({"id": "head", "rounds": ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 5",
                                           "dec 6 to 42 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"})
        A.append({"part": "head", "on": "body", "at": {"round": "start"}, "attach": "end", "dir": [0, 1, 0],
                  "sink": 6})
        ear, ear_e = _ears(sp, 6.5)
        P.append(ear)
        A.append(ear_e)
        # paws on the rim
        P.append({"id": "paw", "rounds": ["mr 6", "10", "even 1", "6"], "colour": "main", "stuff": "firm"})
        A.append({"part": "paw", "on": root, "at": {"round": rim, "az": 32}, "attach": "end", "dir": [0, 0.4, 1],
                  "mirror": True, "sink": 2})
        # face: chibi, low
        F.append({"type": "safety_eye", "on": "head", "at": {"round": 12.5, "az": 25}, "size_mm": 10, "mirror": True,
                  "highlight": True, "id": "eye"})
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["ch 3", "12", "15", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            A.append({"part": "muzzle", "on": "head", "at": {"round": 15.5, "az": 0}, "dir": [0, -0.1, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.3, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                   "thickness_mm": 1.0, "id": "line"}]
        else:
            F += [{"type": "satin", "on": "head", "at": {"round": 14, "az": 0}, "width_mm": 5, "height_mm": 3.5,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                  {"type": "stitch", "on": "head", "points": [[14.6, 0], [15.3, 9], [15.0, 17]], "colour": "black",
                   "thickness_mm": 0.9, "mirror": True, "id": "mouth"}]
        F.append({"type": "blush", "on": "head", "at": {"round": 14.5, "az": 42}, "size_mm": 8, "colour": "blush",
                  "mirror": True})
        # flower crown (bunnies by default): 5 small lobed flowers over the forehead
        if crown if crown is not None else sp == "bunny":
            for k in (1, 2, 3):
                P.append({"id": f"flower{k}", "name_en": "flower", "name_ru": "цветочек", "colour": f"flower{k}",
                          "motif": {"kind": "lobed", "lobes": 5, "tall": "dc", "stitches": 4}})
            for i, (az, col) in enumerate(((0, "flower1"), (28, "flower2"), (-28, "flower3"), (54, "flower1"),
                                           (-54, "flower2"))):
                A.append({"part": col, "name": f"flower_{i}", "on": "head",
                          "at": {"round": 4.5 if abs(az) < 40 else 6, "az": az}, "applique": True, "pad": 3,
                          "lift": 1.0})
        set_yarn(spec, yarn)
        return spec
