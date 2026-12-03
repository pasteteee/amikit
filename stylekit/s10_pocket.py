"""10 Pocket hug: a tiny (5-7 cm) animal hugging a heart.

From the 10 reference photos (10-pocket/):
- tiny and squat: the head is the biggest piece (1.1-1.3x the body's width, ~55% of the height); 6 of 10 are a
  separate head on a small body, 4 are one bean - both are offered (`variant`: "head" | "bean");
- a compact PUFFY heart (red or pink, 0.55-0.68 of the body's width) held at the belly with both tiny paws
  resting cleanly on its sides;
- bears in 9 of 10: round ears, a cream muzzle patch, small black eyes wide apart, cute mouth and rosy blush;
- short stubby legs sticking forward (sitting) grounded solidly with the flat body base;
- plush / velvet yarn is common (chunky stitches), one animal colour + the heart colour (+ optional bow).
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, nrounds, palette, set_yarn, species_of

HEART = {"red": "#d8262f", "pink": "#f39ab4", "rose": "#e9567b"}


def _ears(sp: str, on: str, r: float, is_bean: bool):
    if sp == "bear":
        return ({"id": "ear", "rounds": ["mr 4", "8", "even 1", "6"], "colour": "main", "end": "closed",
                 "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]},
                {"part": "ear", "on": on, "at": {"round": r, "az": 58}, "dir": [0.75, 1, 0], "mirror": True,
                 "attach": "edge", "face": [0.1, 0.25, 1], "sink": 4.5})
    if sp == "cat":
        return ({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15"], "colour": "main", "end": "open",
                 "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": on, "at": {"round": r if is_bean else r + 0.2, "az": 70},
                 "dir": [0.60, 1, 0.08], "mirror": True})
    if sp == "bunny":
        return ({"id": "ear", "rounds": ["mr 6", "9", "12", "even 6", "10", "even 2"], "colour": "main", "end": "open",
                 "stuff": "none", "flatten": 0.6, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": on, "at": {"round": r if is_bean else r + 0.2, "az": 46},
                 "dir": [0.36, 1, -0.06], "mirror": True})
    # dog: soft floppy ears with natural gravity drape (zero head collision)
    return ({"id": "ear", "rounds": ["mr 6", "10", "12", "even 4", "10"], "colour": "dark", "end": "open",
             "stuff": "none", "flatten": 0.7,
             "bend": {"drape": True, "deg": 85, "at": 5, "over": 3, "toward": [0.25, -1, 0.1]}},
            {"part": "ear", "on": on, "at": {"round": r - 1.2 if is_bean else r + 1.0, "az": 88},
             "dir": [1, 0.28, 0.08], "front": [0, 1, 0], "mirror": True, "seam": "flat", "seam_line": [0, 0, 1]})


@register
class Pocket(Style):
    id = "pocket"
    number = 10
    species = ("bear", "cat", "bunny", "dog")

    def build(self, species: str, palette: str | None = None, variant: str = "head", heart: str = "red",
              yarn: str | None = None, bow: bool = False, heart_kind: str = "puffy", **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = palette_for(sp, palette)
        cols = colours_from(pal, {"heart": HEART.get(heart, heart), "bow": "#d8262f"})
        spec = self.skeleton(f"pocket_{sp}_{pname}", f"Pocket hug {sp}", sp, cols)
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        is_bean = variant == "bean"

        if is_bean:
            # one piece: head and body in one seated bean with a flat blo base
            body_rounds = ["mr 6", "inc 6 to 30", "blo 30", "inc 6 to 36 every 2", "even 9",
                           "dec 6 to 30 every 2", "dec 6 to 6"]
            NB = nrounds(body_rounds)
            P.append({"id": "body", "rounds": body_rounds, "colour": "main", "stuff": "firm"})
            A.append({"part": "body", "axis": [0, 1, 0]})
            # worked bottom-up: face on upper-front wall well above the heart, ears near crown (<= NB)
            head = "body"
            eye_r = round(NB * (0.75 if sp in ("bear", "dog") else 0.72), 1)
            eye_az = 33 if sp in ("bear", "dog") else 24
            ear_r = round(NB - 3.2, 1)
            belly_r = 8.5
            arm_r = 10.5
            heart_r = 5.4
            leg_r = 6.6
        else:
            body_rounds = ["mr 6", "inc 6 to 30", "blo 30", "even 4", "dec 6 to 24", "even 1"]
            head_rounds = ["mr 6", "inc 6 to 30", "inc 6 to 36 every 2", "even 3",
                           "dec 6 to 30 every 2", "dec 6 to 6"]
            NB = nrounds(body_rounds)
            NH = nrounds(head_rounds)
            P += [{"id": "body", "rounds": body_rounds, "colour": "main", "end": "open", "stuff": "firm"},
                  {"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm"}]
            A += [{"part": "body", "axis": [0, 1, 0]},
                  {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0],
                   "sink": 4.5, "sink_dir": "axis"}]
            head = "head"
            eye_r = round(NH * (0.50 if sp in ("bear", "dog") else 0.56), 1)
            eye_az = 33 if sp in ("bear", "dog") else 25
            ear_r = 4.2
            belly_r = 8.0
            arm_r = round(NB - 2.0, 1)
            heart_r = 5.4
            leg_r = 6.6

        ear, ear_e = _ears(sp, head, ear_r, is_bean)
        P.append(ear)
        A.append(ear_e)

        # face: sweet eyes, muzzle/nose, cute smile mouth, and warm rosy blush on ALL species
        F.append({"type": "safety_eye", "on": head, "at": {"round": eye_r, "az": eye_az}, "size_mm": 7.0,
                  "mirror": True, "highlight": True, "id": "eye"})
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["mr 6", "12", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            mr = round(eye_r + 2.3, 1) if not is_bean else round(eye_r - 2.3, 1)
            A.append({"part": "muzzle", "on": head, "at": {"round": mr, "az": 0}, "dir": [0, -0.06, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 5.5, "height_mm": 3.8,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.2, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.2, 180]], "colour": "black",
                   "thickness_mm": 0.9, "id": "line"},
                  {"type": "stitch", "on": "muzzle", "points": [[2.2, 180], [2.5, 152], [2.2, 128]], "colour": "black",
                   "thickness_mm": 0.85, "mirror": True, "id": "mouth"}]
        else:
            mr = round(eye_r + 1.3, 1) if not is_bean else round(eye_r - 1.3, 1)
            d_m = 1.0 if not is_bean else -1.0
            F += [{"type": "satin", "on": head, "at": {"round": mr, "az": 0}, "width_mm": 4.5, "height_mm": 3.0,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.1, "id": "nose"},
                  {"type": "stitch", "on": head, "points": [[mr + 0.4 * d_m, 0], [mr + 1.0 * d_m, 0]],
                   "colour": "black", "thickness_mm": 0.8, "id": "line"},
                  {"type": "stitch", "on": head,
                   "points": [[mr + 1.0 * d_m, 0], [mr + 1.35 * d_m, 7], [mr + 1.05 * d_m, 14]],
                   "colour": "black", "thickness_mm": 0.8, "mirror": True, "id": "mouth"}]
        blush_r = round(eye_r + 1.6, 1) if not is_bean else round(eye_r - 1.6, 1)
        F.append({"type": "blush", "on": head, "at": {"round": blush_r, "az": 42}, "size_mm": 7.5,
                  "colour": "blush", "mirror": True, "strength": 0.5})

        # compact, cohesive PUFFY 3D heart (0.55-0.68x body width, lobes meeting cleanly with zero center split)
        if heart_kind == "flat":
            P.append({"id": "heart", "colour": "heart", "motif": {"kind": "heart", "rounds": 1}})
            A.append({"part": "heart", "on": "body", "at": {"round": belly_r, "az": 0}, "applique": True, "lift": 1.8,
                      "pad": 4})
        else:
            P += [{"id": "heart", "name_en": "heart", "name_ru": "сердечко",
                   "rounds": ["mr 4", "8", "12", "14", "10"], "colour": "heart",
                   "stuff": "firm", "flatten": 0.45},
                  {"id": "heart_lobe", "name_en": "heart lobe", "name_ru": "долька сердечка",
                   "rounds": ["mr 6", "10", "even 1", "6"], "colour": "heart", "stuff": "firm",
                   "flatten": 0.40}]
            A += [{"part": "heart", "on": "body", "at": {"round": heart_r, "az": 0}, "attach": "start",
                   "dir": [0, 1, 0.25], "sink": 2.8, "sink_dir": [0, 0, 1]},
                  {"part": "heart_lobe", "on": "heart", "at": {"round": 3.5, "az": 34}, "attach": "end",
                   "dir": [0.18, 1, 0.02], "mirror": True, "sink": 3.6, "front": [0, 0, 1]}]

        # tiny arms resting cleanly on the outer sides of the heart (zero avoid collisions)
        P.append({"id": "arm", "rounds": ["mr 6", "9", "even 2", "8", "even 2"], "colour": "main", "end": "open",
                  "stuff": "light"})
        A.append({"part": "arm", "on": "body", "at": {"round": arm_r, "az": 76}, "dir": [-0.14, -0.22, 1],
                  "mirror": True, "seam": "flat"})

        # stubby sitting legs attached above the flat blo base, level with the floor (grounded, zero overlap)
        P.append({"id": "leg", "rounds": ["mr 6", "10", "even 2", "9"], "colour": "main", "end": "open",
                  "stuff": "light", "colours": [{"rounds": [1, 1], "colour": "light"}] if sp == "bear" else []})
        A.append({"part": "leg", "on": "body", "at": {"round": leg_r, "az": 42}, "dir": [0.22, -0.02, 1],
                  "mirror": True})

        if bow:
            P.append({"id": "bow", "colour": "bow", "flat": {"width_st": 6, "rows": 3}, "pinch": 0.85})
            # placed cleanly in front of the ear base so it is never OOR or sitting on the ear
            bow_r = 5.0 if not is_bean else round(NB - 4.0, 1)
            A.append({"part": "bow", "on": head, "at": {"round": bow_r, "az": 38}, "lift": 0.3})
        set_yarn(spec, yarn)
        return spec


def palette_for(sp, name):
    return palette(sp, name)
