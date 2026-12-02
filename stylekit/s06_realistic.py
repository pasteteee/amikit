"""06 Realistic: true anatomy, sitting on four legs.

What separates it from the kawaii styles (from the 10 reference photos, 06-realistic/):
- head about as wide as the chest (0.85-1.0), not 1.3-1.5x; the body is taller than the head;
- long straight FRONT LEGS that hold the chest up (front-leg length ~ head height), haunches with the hind feet
  forward - the classic sitting-dog / sitting-cat triangle seen from the side;
- a muzzle that sticks out (dogs: 0.35-0.5 of the head; cats: short, wide whisker pads);
- breed-true ears (huskies / chihuahuas tall and wide, labs / goldens hanging), eyes at mid-head, 9-12 mm,
  coloured irises for cats and huskies, no blush;
- natural coats with markings: husky mask + white chest and socks, tabby stripes, tuxedo bib.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import apply_ops, colours_from, eye, palette, species_of

# per-palette breed details: ears, muzzle length, markings (custom ops)
BREEDS = {
    ("dog", "husky"): dict(ear="pointed_big", muzzle=8, ops=[
        {"op": "marking", "kind": "mask", "colour": "light", "amount": 0.55},
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.75},
        {"op": "marking", "kind": "socks", "colour": "light", "amount": 0.45},
        {"op": "marking", "kind": "tail_tip", "colour": "light", "amount": 0.3},
        {"op": "marking", "kind": "inner_ears", "colour": "light"}], tail="curl_up"),
    ("dog", "chihuahua"): dict(ear="huge", muzzle=3, ops=[
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.6},
        {"op": "marking", "kind": "muzzle", "colour": "light"},
        {"op": "marking", "kind": "inner_ears", "colour": "light"}], tail="curl_up"),
    ("dog", "lab"): dict(ear="floppy", muzzle=8, ops=[], tail="straight"),
    ("dog", "golden"): dict(ear="floppy", muzzle=8, ops=[
        {"op": "marking", "kind": "muzzle", "colour": "light"}], tail="straight"),
    ("dog", "beagle"): dict(ear="floppy_long", muzzle=8, ops=[
        {"op": "marking", "kind": "saddle", "colour": "dark", "amount": 0.55},
        {"op": "marking", "kind": "blaze", "colour": "light", "amount": 0.4},
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.7},
        {"op": "marking", "kind": "socks", "colour": "light", "amount": 0.5},
        {"op": "marking", "kind": "tail_tip", "colour": "light", "amount": 0.3}], tail="curl_up"),
    ("cat", "tabby"): dict(ear="pointed", muzzle=0, ops=[
        {"op": "marking", "kind": "stripes", "colour": "dark", "every": 4, "on": ["tail", "body", "head"]},
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.6},
        {"op": "marking", "kind": "muzzle", "colour": "light"},
        {"op": "marking", "kind": "socks", "colour": "light", "amount": 0.25}], tail="wrap"),
    ("cat", "grey"): dict(ear="pointed", muzzle=0, ops=[], tail="wrap"),
    ("cat", "ginger"): dict(ear="pointed", muzzle=0, ops=[
        {"op": "marking", "kind": "stripes", "colour": "dark", "every": 4, "on": ["tail", "body", "head"]},
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.6},
        {"op": "marking", "kind": "muzzle", "colour": "light"}], tail="wrap"),
    ("cat", "tuxedo"): dict(ear="pointed", muzzle=0, ops=[
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.75},
        {"op": "marking", "kind": "muzzle", "colour": "light"},
        {"op": "marking", "kind": "socks", "colour": "light", "amount": 0.3}], tail="wrap"),
    ("cat", "calico"): dict(ear="pointed", muzzle=0, ops=[
        {"op": "marking", "kind": "spots", "colour": "patch", "count": 5, "size_mm": 26, "seed": 4},
        {"op": "marking", "kind": "spots", "colour": "dark", "count": 4, "size_mm": 20, "seed": 9}], tail="wrap"),
    ("cat", "white"): dict(ear="pointed", muzzle=0, ops=[], tail="wrap"),
}


def _ear(kind: str) -> tuple[dict, dict]:
    """(part, assembly entry) for the ear."""
    if kind == "pointed":        # cat: a slow cone from mr 4, cupped, inner pink
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 3 to 20", "22", "even 1"], "colour": "main",
             "end": "open", "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]}
        e = {"part": "ear", "on": "head", "at": {"round": 5.5, "az": 58}, "dir": [0.45, 1, 0.05], "mirror": True}
        return p, e
    if kind == "pointed_big":    # husky: tall, upright, a little apart
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 2 to 16", "inc 4 to 24", "even 2"], "colour": "main",
             "end": "open", "stuff": "light", "spoon": 0.55}
        e = {"part": "ear", "on": "head", "at": {"round": 5.0, "az": 52}, "dir": [0.35, 1, 0.0], "mirror": True}
        return p, e
    if kind == "huge":           # chihuahua: big triangles leaning out at 45 deg
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 2 to 18", "inc 3 to 30", "even 2"], "colour": "main",
             "end": "open", "stuff": "light", "spoon": 0.55}
        e = {"part": "ear", "on": "head", "at": {"round": 6.5, "az": 66}, "dir": [1, 0.9, 0.05], "mirror": True}
        return p, e
    n_even = 6 if kind == "floppy" else 10
    p = {"id": "ear", "rounds": ["mr 6", "12", "18", "21", f"even {n_even}", "18", "even 2", "15", "even 1"],
         "colour": "main", "end": "open", "stuff": "none", "flatten": 0.7,
         "bend": {"deg": 100, "at": 15 + (n_even - 6), "over": 3, "toward": [0.3, -1, 0.1]}}
    e = {"part": "ear", "on": "head", "at": {"round": 6.5, "az": 92}, "dir": [1, 0.2, 0.1], "front": [0, 1, 0],
         "mirror": True, "seam": "flat", "seam_line": [0, 0, 1]}
    return p, e


@register
class Realistic(Style):
    id = "realistic"
    number = 6
    species = ("cat", "dog")

    def build(self, species: str, palette_name: str | None = None, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = _pal(sp, palette or palette_name)
        breed = BREEDS[(sp, pname)]
        title = f"Realistic {pname} {'cat' if sp == 'cat' else 'dog'}"
        spec = self.skeleton(f"realistic_{sp}_{pname}", title, sp, colours_from(pal))
        is_dog = sp == "dog"

        # head: a ball a little wider than tall, not a chibi bun; 42 st vs the body's 48
        head = {"id": "head", "rounds": ["mr 6", "inc 6 to 36", "42", "even 1", "48", "even 4", "42",
                                         "even 1", "dec 6 to 6"], "colour": "main", "stuff": "firm"}
        # body: a chain oval front-to-back, worked from the seat up, tall chest, narrowing to the neck
        body = {"id": "body", "rounds": ["ch 6", "inc 6 to 48", "even 4", "dec 6 to 42", "even 3", "dec 6 to 36",
                                         "even 3", "dec 6 to 30", "even 1"],
                "oval_axis": "front", "colour": "main", "end": "open", "stuff": "firm"}
        if is_dog:
            ml = breed["muzzle"]
            muzzle = {"id": "muzzle", "rounds": ["ch 5", "inc 6 to 22", f"even {ml - 2}", "dec 2 to 18"] if ml >= 5 else
                      ["ch 3", "inc 6 to 18", f"even {ml}"], "colour": "main", "end": "open", "stuff": "light"}
        else:   # cat: short, wide whisker pads
            muzzle = {"id": "muzzle", "rounds": ["ch 4", "inc 6 to 20", "even 2"], "colour": "main",
                      "end": "open", "stuff": "light"}
        # front legs: long and straight (the realistic tell), a paw a little wider than the leg
        front_leg = {"id": "front_leg", "rounds": ["mr 6", "12", "15", "even 2", "dec 3 to 12", "even 11"],
                     "colour": "main", "end": "open", "stuff": "firm"}
        haunch = {"id": "haunch", "rounds": ["mr 6", "inc 6 to 30"], "colour": "main", "end": "open", "stuff": "none"}
        hind_foot = {"id": "hind_foot", "rounds": ["mr 6", "12", "15", "even 4", "dec 3 to 12"],
                     "colour": "main", "end": "open", "stuff": "firm"}
        ear, ear_e = _ear(breed["ear"])
        tail_kind = breed["tail"]
        if tail_kind == "wrap":   # cat: long tail curled round the front paws
            tail = {"id": "tail", "rounds": ["mr 6", "10", "even 24"], "colour": "main", "end": "open",
                    "stuff": "light", "bend": {"deg": 120, "at": 20, "over": 14, "toward": [0, 0, 1]}}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 2.5, "az": 150}, "dir": [1, -0.05, -0.5],
                      "seam": "flat"}
        elif tail_kind == "curl_up":   # husky / chihuahua: a plume over the back
            tail = {"id": "tail", "rounds": ["mr 6", "10", "14", "even 8", "12", "even 4"], "colour": "main",
                    "end": "open", "stuff": "light", "bend": {"deg": 60, "at": 9, "over": 6, "toward": [0, 1, 0]}}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 4, "az": 180}, "dir": [0, 0.7, -1], "seam": "flat"}
        else:
            tail = {"id": "tail", "rounds": ["mr 6", "9", "12", "even 10"], "colour": "main", "end": "open",
                    "stuff": "light"}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 3, "az": 180}, "dir": [0, 0.1, -1], "seam": "flat"}

        spec["parts"] = [head, body, muzzle, ear, front_leg, haunch, hind_foot, tail]
        spec["assembly"] = [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.25], "sink": 6,
             "sink_dir": "axis"},
            {"part": "muzzle", "on": "head", "at": {"round": 15 if is_dog else 15.5, "az": 0},
             "dir": [0, -0.25 if is_dog else -0.1, 1]},
            ear_e,
            {"part": "front_leg", "on": "body", "at": {"round": 16, "az": 27}, "dir": [0.06, -1, 0.32],
             "mirror": True, "avoid": True, "avoid_toward": [0, 0, 1], "contact": 0.25, "seam": "flat",
             "seam_line": [1, 0, 0], "pinch": 0.6, "max_turn": 25},
            {"part": "haunch", "on": "body", "at": {"round": 6, "az": 108}, "applique": True, "pad": 7,
             "mirror": True},
            {"part": "hind_foot", "on": "body", "at": {"round": 3, "az": 76}, "dir": [0.35, -0.3, 1],
             "mirror": True},
            tail_e,
        ]
        eyes = eye("head", 11, 27 if not is_dog else 29, 10 if not is_dog else 9, pal)
        face = [eyes]
        if is_dog:
            face += [
                {"type": "safety_nose", "on": "muzzle", "at": {"round": 1.4, "az": 0}, "size_mm": [11, 8],
                 "shape": "triangle", "colour": "nose", "id": "nose"},
                {"type": "stitch", "on": "muzzle", "points": [[1.6, 180], [3.4, 180]], "colour": "black",
                 "thickness_mm": 1.1, "id": "line"},
            ]
        else:
            face += [
                {"type": "satin", "on": "muzzle", "at": {"round": 1.3, "az": 0}, "width_mm": 7, "height_mm": 5,
                 "shape": "triangle", "colour": "nose", "thickness_mm": 1.3, "id": "nose"},
                {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                 "thickness_mm": 0.9, "id": "line"},
                {"type": "stitch", "on": "muzzle", "points": [[2.4, 180], [2.8, 160], [2.6, 140]],
                 "colour": "black", "thickness_mm": 0.9, "mirror": True, "id": "mouth"},
            ]
        if not is_dog:   # whiskers: three long light stitches from each whisker pad (refs 07-09)
            face += [{"type": "stitch", "on": "muzzle", "points": [[2.2, 112 + d], [3.6, 98 + 1.8 * d]],
                      "colour": "light", "thickness_mm": 0.6, "mirror": True, "id": f"whisker{i}"}
                     for i, d in enumerate((-12, 0, 12))]
        # toe lines on the front paws: the small detail that reads "real paw"
        face += [{"type": "stitch", "on": "front_leg", "points": [[1.0, az], [3.0, az]], "colour": "dark",
                  "thickness_mm": 0.9, "mirror": True, "id": f"toe{i}"} for i, az in enumerate((-14, 14))]
        spec["face"] = face
        spec = apply_ops(spec, breed["ops"])
        return spec


def _pal(sp, name):
    return palette(sp, name)
