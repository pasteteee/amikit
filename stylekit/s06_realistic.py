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
from ._s0610_common import apply_ops, colours_from, eye, nrounds, palette, species_of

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
        {"op": "marking", "kind": "stripes", "colour": "dark", "every": 4, "on": ["tail", "body", "head", "front_legs"]},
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
    ("bunny", "cream"): dict(ear="long", muzzle=0, ops=[
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.5}], tail="pom"),
    ("bunny", "white"): dict(ear="long", muzzle=0, ops=[], tail="pom"),
    ("bunny", "grey"): dict(ear="long", muzzle=0, ops=[
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.5}], tail="pom"),
    ("bunny", "tan"): dict(ear="long", muzzle=0, ops=[
        {"op": "marking", "kind": "chest", "colour": "light", "amount": 0.5}], tail="pom"),
    ("bear", "brown"): dict(ear="round", muzzle=4, ops=[
        {"op": "marking", "kind": "muzzle", "colour": "light"}], tail="pom"),
    ("bear", "honey"): dict(ear="round", muzzle=4, ops=[
        {"op": "marking", "kind": "muzzle", "colour": "light"}], tail="pom"),
    ("bear", "white"): dict(ear="round", muzzle=4, ops=[], tail="pom"),
    ("bear", "pink"): dict(ear="round", muzzle=4, ops=[
        {"op": "marking", "kind": "muzzle", "colour": "light"}], tail="pom"),
}


def _ear(kind: str) -> tuple[dict, dict]:
    """(part, assembly entry) for the ear."""
    if kind == "pointed":        # cat: a slow cone from mr 4, cupped, inner pink, cleanly spaced
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 3 to 20", "even 1"], "colour": "main",
             "end": "open", "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]}
        e = {"part": "ear", "on": "head", "at": {"round": 5.8, "az": 80}, "dir": [0.60, 1, 0.05], "mirror": True}
        return p, e
    if kind == "pointed_big":    # husky: tall, upright, cleanly separated at the crown
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 2 to 16", "inc 3 to 22", "even 1"], "colour": "main",
             "end": "open", "stuff": "none", "spoon": 0.55}
        e = {"part": "ear", "on": "head", "at": {"round": 6.6, "az": 88}, "dir": [0.62, 1, 0.05], "mirror": True}
        return p, e
    if kind == "huge":           # chihuahua: big triangles leaning out cleanly (zero collision)
        p = {"id": "ear", "rounds": ["mr 4", "inc 2 to 8", "inc 2 to 18", "inc 3 to 24", "even 1"], "colour": "main",
             "end": "open", "stuff": "none", "spoon": 0.55}
        e = {"part": "ear", "on": "head", "at": {"round": 7.0, "az": 92}, "dir": [1.0, 0.44, 0.28], "mirror": True}
        return p, e
    if kind == "long":           # bunny: tall upright spoon ears sweeping slightly back
        p = {"id": "ear", "rounds": ["mr 6", "12", "15", "18", "even 8", "15", "even 3", "12", "even 1"],
             "colour": "main", "end": "open", "stuff": "none", "spoon": 0.5,
             "colours": [{"inner": True, "colour": "inner"}]}
        e = {"part": "ear", "on": "head", "at": {"round": 4.2, "az": 42}, "dir": [0.38, 1, -0.15], "mirror": True}
        return p, e
    if kind == "round":          # bear: small rounded dish ears on upper sides
        p = {"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
             "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]}
        e = {"part": "ear", "on": "head", "at": {"round": 5.5, "az": 64}, "dir": [0.75, 1, 0], "mirror": True,
             "attach": "edge", "face": [0.1, 0.25, 1], "sink": 5}
        return p, e
    # floppy / floppy_long (lab, golden, beagle): natural gravity drape over the cheek
    n_even = 5 if kind == "floppy" else 9
    p = {"id": "ear", "rounds": ["mr 6", "12", "18", "21", f"even {n_even}", "18", "even 2", "15", "even 1"],
         "colour": "main", "end": "open", "stuff": "none", "flatten": 0.7,
         "bend": {"drape": True, "deg": 90, "at": 13 + (n_even - 5), "over": 3, "toward": [0.25, -1, 0.08]}}
    e = {"part": "ear", "on": "head", "at": {"round": 5.8, "az": 90}, "dir": [1, 0.28, 0.08], "front": [0, 1, 0],
         "mirror": True, "seam": "flat", "seam_line": [0, 0, 1]}
    return p, e


@register
class Realistic(Style):
    id = "realistic"
    number = 6
    charm = ("smile", "blush")
    species = ("cat", "dog", "bunny", "bear")

    def build(self, species: str, palette_name: str | None = None, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = _pal(sp, palette or palette_name)
        breed = BREEDS[(sp, pname)]
        title = f"Realistic {pname} {sp}"
        spec = self.skeleton(f"realistic_{sp}_{pname}", title, sp, colours_from(pal))
        is_dog = sp == "dog"
        is_bear = sp == "bear"

        # head: proportional 42-st realistic dome (head_to_body_width ~0.85-0.98)
        head = {"id": "head", "rounds": ["mr 6", "inc 6 to 30", "inc 6 to 42 every 2", "even 4",
                                         "dec 6 to 30 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"}
        NH = nrounds(head["rounds"])
        # body: broad seated chain-oval base with crisp blo fold, tapering gracefully up to the neck
        body = {"id": "body", "rounds": ["ch 6", "inc 6 to 54", "blo 54", "even 3", "dec 6 to 48", "even 3",
                                         "dec 6 to 42", "even 3", "dec 6 to 36", "even 3", "dec 6 to 30", "even 1"],
                "oval_axis": "front", "colour": "main", "end": "open", "stuff": "firm"}
        NB = nrounds(body["rounds"])
        if is_dog:
            ml = breed["muzzle"]
            muzzle = {"id": "muzzle", "rounds": ["ch 5", "inc 6 to 22", f"even {ml - 2}", "dec 2 to 18"] if ml >= 5 else
                      ["ch 3", "inc 6 to 18", f"even {ml}"], "colour": "main", "end": "open", "stuff": "light"}
        elif is_bear:
            muzzle = {"id": "muzzle", "rounds": ["ch 4", "inc 6 to 20", "even 3"], "colour": "main",
                      "end": "open", "stuff": "light"}
        elif sp == "bunny":
            muzzle = {"id": "muzzle", "rounds": ["ch 3", "inc 6 to 18", "even 1"], "colour": "main",
                      "end": "open", "stuff": "light"}
        else:   # cat: short, wide whisker pads
            muzzle = {"id": "muzzle", "rounds": ["ch 4", "inc 6 to 20", "even 2"], "colour": "main",
                      "end": "open", "stuff": "light"}

        # front legs: straight, graceful, flared paw at the bottom with a gentle forward paw bend
        front_leg = {"id": "front_leg", "rounds": ["mr 6", "12", "18", "even 1", "dec 6 to 12", "even 12"],
                     "colour": "main", "end": "open", "stuff": "firm",
                     "bend": {"deg": 20, "at": 3.5, "over": 2.5, "toward": [0, 0, 1]}}
        haunch = {"id": "haunch", "rounds": ["mr 6", "inc 6 to 30"], "colour": "main", "end": "open", "stuff": "none"}
        hind_foot = {"id": "hind_foot", "rounds": ["mr 6", "12", "16", "even 4", "dec 4 to 12"],
                     "colour": "main", "end": "open", "stuff": "firm"}
        ear, ear_e = _ear(breed["ear"])
        tail_kind = breed["tail"]
        if tail_kind == "wrap":   # cat: long tail curled round the front paws along the floor
            tail = {"id": "tail", "rounds": ["mr 6", "10", "even 24"], "colour": "main", "end": "open",
                    "stuff": "light", "bend": {"deg": 120, "at": 18, "over": 14, "toward": [0, 0, 1]}}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 11.0, "az": 152}, "dir": [1, 0.02, -0.45],
                      "seam": "flat"}
        elif tail_kind == "curl_up":   # husky / chihuahua: a plume over the back
            tail = {"id": "tail", "rounds": ["mr 6", "10", "14", "even 8", "12", "even 4"], "colour": "main",
                    "end": "open", "stuff": "light", "bend": {"deg": 60, "at": 9, "over": 6, "toward": [0, 1, 0]}}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 11.5, "az": 180}, "dir": [0, 0.7, -1], "seam": "flat"}
        elif tail_kind == "pom":       # bunny / bear: rounded tail at the rear
            tail = {"id": "tail", "rounds": ["mr 6", "12", "even 2", "dec 6 to 6"],
                    "colour": "light" if sp == "bunny" else "main", "stuff": "medium"}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 10.5, "az": 180}, "attach": "end",
                      "dir": [0, 0.25, -1], "sink": 3}
        else:
            tail = {"id": "tail", "rounds": ["mr 6", "9", "12", "even 10"], "colour": "main", "end": "open",
                    "stuff": "light"}
            tail_e = {"part": "tail", "on": "body", "at": {"round": 10.5, "az": 180}, "dir": [0, 0.15, -1], "seam": "flat"}

        spec["parts"] = [head, body, muzzle, ear, front_leg, haunch, hind_foot, tail]
        spec["assembly"] = [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.05], "sink": 5,
             "sink_dir": "axis"},
            {"part": "muzzle", "on": "head", "at": {"round": round(NH * 0.67, 1), "az": 0},
             "dir": [0, -0.18 if is_dog else -0.08, 1]},
            ear_e,
            {"part": "front_leg", "on": "body", "at": {"round": NB - 4.2, "az": 36}, "dir": [0.08, -1, 0.24],
             "mirror": True, "seam": "flat", "seam_line": [1, 0, 0], "pinch": 0.6},
            {"part": "haunch", "on": "body", "at": {"round": 12.0, "az": 108}, "applique": True, "pad": 7,
             "mirror": True},
            {"part": "hind_foot", "on": "body", "at": {"round": 9.8, "az": 80}, "dir": [0.35, -0.04, 1],
             "mirror": True},
            tail_e,
        ]
        eye_r = round(NH * (0.43 if sp in ("cat", "bear") else 0.46), 1)
        eye_az = 31 if sp in ("cat", "bear") else (29 if is_dog else 27)
        eyes = eye("head", eye_r, eye_az, 9.5 if sp == "cat" else 9, pal)
        face = [eyes]
        if is_dog or is_bear:
            face += [
                {"type": "safety_nose", "on": "muzzle", "at": {"round": 1.4, "az": 0}, "size_mm": [10, 7.5],
                 "shape": "triangle" if is_dog else "oval", "colour": "nose", "id": "nose"},
                {"type": "stitch", "on": "muzzle", "points": [[1.6, 180], [3.1, 180]], "colour": "black",
                 "thickness_mm": 1.0, "id": "line"},
                {"type": "stitch", "on": "muzzle", "points": [[3.1, 180], [3.5, 152], [3.1, 128]], "colour": "black",
                 "thickness_mm": 0.9, "mirror": True, "id": "mouth"},
            ]
        else:
            face += [
                {"type": "satin", "on": "muzzle", "at": {"round": 1.3, "az": 0}, "width_mm": 6.5, "height_mm": 4.5,
                 "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                {"type": "stitch", "on": "muzzle", "points": [[1.2, 180], [2.4, 180]], "colour": "black",
                 "thickness_mm": 0.9, "id": "line"},
                {"type": "stitch", "on": "muzzle", "points": [[2.4, 180], [2.8, 160], [2.5, 138]],
                 "colour": "black", "thickness_mm": 0.9, "mirror": True, "id": "mouth"},
            ]
        if sp == "cat":   # whiskers: three long light stitches from each whisker pad
            face += [{"type": "stitch", "on": "muzzle", "points": [[2.2, 112 + d], [3.6, 98 + 1.8 * d]],
                      "colour": "light", "thickness_mm": 0.6, "mirror": True, "id": f"whisker{i}"}
                     for i, d in enumerate((-12, 0, 12))]
        # toe lines on the front paws: the small detail that reads "real paw"
        face += [{"type": "stitch", "on": "front_leg", "points": [[1.0, az], [3.0, az]], "colour": "dark",
                  "thickness_mm": 0.9, "mirror": True, "id": f"toe{i}"} for i, az in enumerate((-14, 14))]
        spec["face"] = face
        spec = apply_ops(spec, breed["ops"])
        # Keep any patch anchor rounds produced by custom markings strictly inside each piece's round count
        for p in spec["parts"]:
            if "rounds" not in p:
                continue
            pn = nrounds(p["rounds"])
            for z in p.get("colours", []):
                pat = z.get("patch")
                if isinstance(pat, dict) and isinstance(pat.get("at"), dict):
                    r = pat["at"].get("round")
                    if isinstance(r, (int, float)) and r > pn - 0.5:
                        pat["at"]["round"] = round(pn - 0.5, 1)
        return spec


def _pal(sp, name):
    return palette(sp, name)
