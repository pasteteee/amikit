"""10 Pocket hug: a tiny (5-7 cm) animal hugging a heart.

From the 10 reference photos (10-pocket/):
- tiny and squat: the head is the biggest piece (1.1-1.3x the body's width, ~55% of the height); 6 of 10 are a
  separate head on a small body, 4 are one bean - both are offered (`variant`: "head" | "bean");
- a PUFFY heart (red or pink, 0.55-0.7 of the body's width) held at the belly with both arms wrapped over it;
  the heart is what the toy is about, so it is big and in front;
- bears in 9 of 10: round ears, a cream muzzle patch (or none), small black eyes wide apart, a short line mouth;
- short stubby legs sticking forward (sitting) or down (standing), no tail visible from the front;
- plush / velvet yarn is common (chunky stitches), one animal colour + the heart colour (+ a red bow in 2 of 10).
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, palette, set_yarn, species_of

HEART = {"red": "#d8262f", "pink": "#f39ab4", "rose": "#e9567b"}


def _ears(sp: str, on: str, r: float):
    if sp == "bear":
        return ({"id": "ear", "rounds": ["mr 4", "8", "even 1", "6"], "colour": "main", "end": "closed",
                 "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]},
                {"part": "ear", "on": on, "at": {"round": r, "az": 50}, "dir": [0.75, 1, 0], "mirror": True,
                 "attach": "edge", "face": [0.1, 0.25, 1], "sink": 5})
    if sp == "cat":
        return ({"id": "ear", "rounds": ["mr 4", "6", "9", "12", "15", "even 1"], "colour": "main", "end": "open",
                 "stuff": "none", "spoon": 0.5, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": on, "at": {"round": r - 0.5, "az": 44}, "dir": [0.3, 1, 0.1], "mirror": True})
    if sp == "bunny":
        return ({"id": "ear", "rounds": ["mr 6", "9", "12", "even 6", "10", "even 2"], "colour": "main", "end": "open",
                 "stuff": "none", "flatten": 0.6, "colours": [{"inner": True, "colour": "inner"}]},
                {"part": "ear", "on": on, "at": {"round": r - 1, "az": 26}, "dir": [0.25, 1, -0.05], "mirror": True})
    # dog: small hanging ears
    return ({"id": "ear", "rounds": ["mr 6", "10", "12", "even 4", "10"], "colour": "dark", "end": "open",
             "stuff": "none", "flatten": 0.7, "bend": {"deg": 90, "at": 7, "over": 3, "toward": [0.2, -1, 0.1]}},
            {"part": "ear", "on": on, "at": {"round": r + 1, "az": 88}, "dir": [1, 0.2, 0.1], "front": [0, 1, 0],
             "mirror": True, "seam": "flat", "seam_line": [0, 0, 1]})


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
        if variant == "bean":
            # one piece: head and body in one bean (refs 02, 06, 09)
            P.append({"id": "body", "rounds": ["mr 6", "inc 6 to 30", "inc 6 to 36 every 2", "even 8",
                                               "dec 6 to 30 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"})
            A.append({"part": "body", "axis": [0, 1, 0]})
            # 5 + 2 + 8 + 2 + 4 = 21 rounds; worked from the bottom: the face near the top (rounds 14-17)
            head, eye_r, eye_az, ear_r, belly_r, arm_r, heart_r = "body", 15.5, 24, 19.5, 9, 12, 4
        else:
            P += [{"id": "body", "rounds": ["mr 6", "inc 6 to 24", "inc 6 to 30 every 2", "even 4", "dec 6 to 24",
                                            "even 1"], "colour": "main", "end": "open", "stuff": "firm"},
                  {"id": "head", "rounds": ["mr 6", "inc 6 to 30", "inc 6 to 36 every 2", "even 3",
                                            "dec 6 to 30 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"}]
            A += [{"part": "body", "axis": [0, 1, 0]},
                  {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0],
                   "sink": 4, "sink_dir": "axis"}]
            # head: 5 + 2 + 3 + 2 + 4 = 16 rounds from the crown
            head, eye_r, eye_az, ear_r, belly_r, arm_r, heart_r = "head", 9, 25, 4.5, 7, 10, 2.5
        ear, ear_e = _ears(sp, head, ear_r)
        if variant == "bean" and sp != "bunny":
            ear_e["at"]["round"] = ear_r
        P.append(ear)
        A.append(ear_e)
        # muzzle: a cream patch for bears and dogs (refs 01, 07), none for cats and bunnies
        if sp in ("bear", "dog"):
            P.append({"id": "muzzle", "rounds": ["ch 3", "12", "15", "even 1"], "colour": "light", "end": "open",
                      "stuff": "light"})
            mr = eye_r + 2.5 if head == "head" else eye_r - 2.5
            A.append({"part": "muzzle", "on": head, "at": {"round": mr, "az": 0}, "dir": [0, -0.1, 1]})
            F += [{"type": "satin", "on": "muzzle", "at": {"round": 1.2, "az": 0}, "width_mm": 6, "height_mm": 4,
                   "shape": "oval", "colour": "black", "thickness_mm": 1.3, "id": "nose"},
                  {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                   "thickness_mm": 1.0, "id": "line"}]
        else:
            mr = eye_r + 1.5 if head == "head" else eye_r - 1.5
            F += [{"type": "satin", "on": head, "at": {"round": mr, "az": 0}, "width_mm": 4.5, "height_mm": 3,
                   "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"}]
        F.insert(0, {"type": "safety_eye", "on": head, "at": {"round": eye_r, "az": eye_az}, "size_mm": 7,
                     "mirror": True, "highlight": True, "id": "eye"})
        # the heart: a PUFFY 3D heart (refs: every heart is stuffed, not a flat applique): a flattened cone from the
        # point up + two flattened lobes on its top corners, standing on the belly with the point down
        if heart_kind == "flat":
            P.append({"id": "heart", "colour": "heart", "motif": {"kind": "heart", "rounds": 1}})
            A.append({"part": "heart", "on": "body", "at": {"round": belly_r, "az": 0}, "applique": True, "lift": 2,
                      "pad": 4})
        else:
            P += [{"id": "heart", "name_en": "heart", "name_ru": "сердечко",
                   "rounds": ["mr 4", "8", "12", "16", "20", "even 1", "dec 4 to 12"], "colour": "heart",
                   "stuff": "firm", "flatten": 0.5},
                  {"id": "heart_lobe", "name_en": "heart lobe", "name_ru": "долька сердечка",
                   "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 6"], "colour": "heart", "stuff": "firm",
                   "flatten": 0.45}]
            A += [{"part": "heart", "on": "body", "at": {"round": heart_r, "az": 0}, "attach": "start",
                   "dir": [0, 1, 0.45], "sink": 3, "sink_dir": [0, 0, 1]},
                  {"part": "heart_lobe", "on": "heart", "at": {"round": 5, "az": 50}, "attach": "end",
                   "dir": [0.35, 1, 0.05], "mirror": True, "sink": 4.5, "front": [0, 0, 1]}]
        # arms wrap over the heart's top corners
        P.append({"id": "arm", "rounds": ["mr 6", "9", "even 2", "8", "even 2"], "colour": "main", "end": "open",
                  "stuff": "light"})
        A.append({"part": "arm", "on": "body", "at": {"round": arm_r, "az": 65}, "dir": [-0.45, -0.35, 1],
                  "mirror": True, "seam": "flat", "avoid": True, "avoid_toward": [0, 0, 1], "contact": 0.7})
        # legs: stubby, forward (sitting)
        P.append({"id": "leg", "rounds": ["mr 6", "10", "even 2", "9"], "colour": "main", "end": "open",
                  "stuff": "light", "colours": [{"rounds": [1, 1], "colour": "light"}] if sp == "bear" else []})
        A.append({"part": "leg", "on": "body", "at": {"round": 2.5, "az": 32}, "dir": [0.25, -0.35, 1],
                  "mirror": True})
        if bow:
            P.append({"id": "bow", "colour": "bow", "flat": {"width_st": 7, "rows": 3}, "pinch": 0.85})
            # a bow at the neck (refs 03, 08): just under the head, or under the face of a bean
            A.append({"part": "bow", "on": "body", "at": {"round": 11.5 if head == "head" else 12.5, "az": 0},
                      "lift": 1.5})
        set_yarn(spec, yarn)
        return spec


def palette_for(sp, name):
    return palette(sp, name)
