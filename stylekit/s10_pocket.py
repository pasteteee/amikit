"""10 Pocket hug: a tiny (6-8 cm) animal hugging a heart.

From the 10 reference photos (10-pocket/) and the site's own pictures of the style:
- a round head, the biggest piece, on a small seated body as tall as two thirds of it; 4 of 10 are one bean - both are
  offered (`variant`: "head" | "bean");
- a compact PUFFY heart (red or pink, 0.6 of the head's width) held at the belly, a tiny paw on each side of it;
- round ears and cream soles on a bear, a pale muzzle on a bear and a dog, black eyes, a cute mouth and rosy blush;
- short stubby legs sticking forward (sitting) grounded solidly with the flat body base;
- plush / velvet yarn is common (chunky stitches), one animal colour + the heart colour (+ optional bow).
"""
from __future__ import annotations

from ..stylegen.styles0105 import head_steps
from .base import Style, register
from ._s0610_common import colours_from, features, nrounds, palette as get_palette, set_yarn, species_of

HEART = {"red": "#cc1220", "pink": "#f39ab4", "rose": "#e9567b"}
COAT = {"cat": "beige", "bunny": "white"}             # the palettes these wear in this style
EARS = {"bunny": {"size": 1.25, "lean": 0.6}, "dog": {"size": 0.95, "slim": 0.7}}       # (options of `add_ears`)


@register
class Pocket(Style):
    id = "pocket"
    number = 10
    species = ("bear", "cat", "bunny", "dog")

    def build(self, species: str, palette: str | None = None, variant: str = "head", heart: str = "red",
              yarn: str | None = None, bow: bool = False, heart_kind: str = "puffy", **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = get_palette(sp, palette or COAT.get(sp))
        cols = colours_from(pal, {"heart": HEART.get(heart, heart), "bow": "#cc1220"})
        spec = self.skeleton(f"pocket_{sp}_{pname}", f"Pocket hug {sp}", sp, cols)
        P, A = spec["parts"], spec["assembly"]
        bean = variant == "bean"

        if bean:                                      # head and body in one, worked from the flat base up
            head, steps = "body", ["mr 6", "inc 6 to 30", "blo 30", "inc 6 to 36 every 2", "even 9",
                                   "dec 6 to 30 every 2", "dec 6 to 6"]
            P.append({"id": "body", "rounds": steps, "colour": "main", "stuff": "firm"})
            A.append({"part": "body", "axis": [0, 1, 0]})
            shoulder = 10.5
        else:
            head, steps = "head", head_steps(36, 3)
            body = ["mr 6", "inc 6 to 36", "blo 36", "even 4", "dec 6 to 24", "even 1"]
            P += [{"id": "body", "rounds": body, "colour": "main", "end": "open", "stuff": "firm"},
                  {"id": "head", "rounds": steps, "colour": "main", "stuff": "firm"}]
            A += [{"part": "body", "axis": [0, 1, 0]},
                  {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0],
                   "sink": 4.5, "sink_dir": "axis"}]
            shoulder = round(nrounds(body) - 2.0, 1)

        features(spec, sp, pal, steps, (0.5 if sp in ("bear", "dog") else 0.55, 32 if sp == "dog" else 28, 8.5), on=head,
                 ear="drops" if sp == "dog" else None, ears={"colour": "main", **EARS.get(sp, {})}, brows=sp == "bear")

        if heart_kind == "flat":
            P.append({"id": "heart", "colour": "heart", "motif": {"kind": "heart", "rounds": 1}})
            A.append({"part": "heart", "on": "body", "at": {"round": 8.0, "az": 0}, "applique": True, "lift": 1.8, "pad": 4})
        else:                                         # worked in one piece from its point, the top pulled in with a stitch
            P.append({"id": "heart", "name_en": "heart", "name_ru": "сердечко", "colour": "heart", "stuff": "firm",
                      "rounds": ["mr 4", "6", "9", "12", "15", "18", "even 1", "12", "6"], "flatten": 0.5, "cleft": 4.5})
            A.append({"part": "heart", "on": "body", "at": {"round": 6.8, "az": 0}, "attach": "start",
                      "dir": [0, 1, 0.12], "sink": 5.0, "sink_dir": [0, 0, 1]})

        # the arms come round the body, a paw on each side of the heart (round at the shoulder too: they lie along the body's
        # side, where an open end sewn on flat stood off it with its two corners)
        P.append({"id": "arm", "rounds": ["mr 6", "12", "even 2", "10", "even 3", "6"], "colour": "main", "stuff": "light"})
        A.append({"part": "arm", "on": "body", "at": {"round": round(shoulder + 0.6, 1), "az": 84}, "dir": [0.05, -0.25, 1],
                  "mirror": True, "sink": 3.0, "sink_dir": [-1, 0, 0]})

        # stubby sitting legs above the flat base, level with the floor
        P.append({"id": "leg", "rounds": ["mr 6", "12", "even 2", "10"], "colour": "main", "end": "open",
                  "stuff": "light", "colours": [{"rounds": [1, 2], "colour": "light"}] if sp == "bear" else []})
        A.append({"part": "leg", "on": "body", "at": {"round": 6.6, "az": 42}, "dir": [0.22, -0.02, 1], "mirror": True})

        if bow:
            P.append({"id": "bow", "preset": "bow", "where": "ear_L", "colour": "bow"})
            A.append({"part": "bow", "on": head})
        set_yarn(spec, yarn)
        return spec
