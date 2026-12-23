"""09 Loaf: the animal lying like a bun of bread.

From the 10 reference photos (09-loaf/), what makes a loaf:
- ONE horizontal bean: in 8 of 10 photos head and body are a single piece; the face is simply the front end of
  the bean (no neck, no separate head). Width : height ~1.4-1.8, length ~1.3x the width;
- the face sits LOW on the front end: small eyes wide apart, a tiny nose, a w-mouth, whiskers as long stitches;
- small pointed ears right on the top-front, a tail curled snugly along the rear/side of the body,
  paws are 2 tiny nubs tucked under the front;
- coats: calico / bicolour patches, tabby stripes over the back only, plain velvet colours; chunky (velvet) yarn
  is common, so the stitches read big.
The `headed` variant (refs 01, 09) presses a separate wide head upright onto the front end of the body instead.
"""
from __future__ import annotations

from .base import Style, register
from ..coats import fox_mask
from ._s0610_common import colours_from, nrounds, palette, set_yarn, species_of


def _ear(sp: str, on_face: str, N: int) -> tuple[dict, dict]:
    """Species-specific ear part + assembly entry for one-piece (`body`) or `headed` (`head`)."""
    if sp in ("cat", "fox"):
        p = {"id": "ear", "rounds": ["mr 4", "8", "12", "16", "20", "22"], "colour": "main",
             "end": "open", "stuff": "none", "spoon": 0.55, "colours": [{"inner": True, "colour": "inner"}]}
        if sp == "fox":                       # taller ears with dark tips
            p["rounds"] = ["mr 4", "8", "12", "16", "20", "even 1", "24"]
            p["colours"].append({"rounds": [1, 2], "colour": "dark"})
        if on_face == "body":
            e = {"part": "ear", "on": "body", "at": {"round": N - 7.0, "az": 40}, "dir": [0.38, 1, 0.12], "mirror": True}
        else:
            e = {"part": "ear", "on": "head", "at": {"round": 5.8, "az": 76}, "dir": [0.60, 1, 0.05], "mirror": True}
        return p, e
    if sp == "dog":
        p = {"id": "ear", "rounds": ["mr 6", "10", "14", "even 5", "12", "even 1"], "colour": "dark",
             "end": "open", "stuff": "none", "flatten": 0.7,
             "bend": {"drape": True, "deg": 95, "at": 6, "over": 3, "relax_mm": 6.5, "min_radius_mm": 4.5,
                      "toward": [0.15, -1, 0.15]}}
        if on_face == "body":
            e = {"part": "ear", "on": "body", "at": {"round": N - 7.5, "az": 72}, "dir": [0.80, -0.16, 0.15],
                 "front": [0, 1, 0], "mirror": True, "seam": "flat", "seam_line": [0, 0, 1], "sink": 1.0}
        else:
            e = {"part": "ear", "on": "head", "at": {"round": 6.5, "az": 88}, "dir": [0.95, 0.12, 0.1],
                 "front": [0, 1, 0], "mirror": True, "seam": "flat", "seam_line": [0, 0, 1], "sink": 2.0}
        return p, e
    if sp == "bunny":
        p = {"id": "ear", "rounds": ["mr 6", "12", "15", "even 8", "12", "even 2"], "colour": "main",
             "end": "open", "stuff": "none", "flatten": 0.65, "colours": [{"inner": True, "colour": "inner"}]}
        if on_face == "body":
            e = {"part": "ear", "on": "body", "at": {"round": N - 7.5, "az": 24}, "dir": [0.16, 0.8, -0.75],
                 "mirror": True}
        else:
            e = {"part": "ear", "on": "head", "at": {"round": 4.8, "az": 36}, "dir": [0.34, 1, -0.25], "mirror": True}
        return p, e
    # bear: round dish ears
    p = {"id": "ear", "rounds": ["mr 6", "12", "15", "even 1", "dec 3 to 12"], "colour": "main",
         "end": "closed", "stuff": "none", "dish": 0.5, "colours": [{"inner": True, "colour": "light"}]}
    if on_face == "body":
        e = {"part": "ear", "on": "body", "at": {"round": N - 7.5, "az": 48}, "dir": [0.65, 1, 0], "mirror": True,
             "attach": "edge", "face": [0, 0.2, 1], "sink": 5}
    else:
        e = {"part": "ear", "on": "head", "at": {"round": 5.5, "az": 62}, "dir": [0.75, 1, 0], "mirror": True,
             "attach": "edge", "face": [0.1, 0.25, 1], "sink": 5}
    return p, e


@register
class Loaf(Style):
    id = "loaf"
    number = 9
    species = ("cat", "dog", "bunny", "bear", "fox")

    def build(self, species: str, palette: str | None = None, variant: str = "onepiece", yarn: str | None = None,
              **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = palette_for(sp, palette)
        spec = self.skeleton(f"loaf_{sp}_{pname}", f"{pname.title()} {sp} loaf", sp, colours_from(pal))
        # horizontal bean: axis toward front (round 1 = rump, round N_BODY = front dome), low & wide
        body_rounds = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 12",
                       "dec 6 to 42 every 2", "dec 6 to 6"]
        N_BODY = nrounds(body_rounds)
        body = {"id": "body", "rounds": body_rounds, "colour": "main", "stuff": "firm",
                "flatten": 0.22 if variant == "onepiece" else 0.40, "colours": []}
        spec["parts"].append(body)
        spec["assembly"].append({"part": "body", "axis": [0, 0, 1]})

        on_face = "body"
        N_FACE = N_BODY
        if variant == "headed":
            head_rounds = ["mr 6", "inc 6 to 42", "inc 6 to 48 every 2", "even 4",
                           "dec 6 to 36 every 2", "dec 6 to 6"]
            N_HEAD = nrounds(head_rounds)
            head = {"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm", "colours": []}
            spec["parts"].append(head)
            spec["assembly"].append({"part": "head", "on": "body", "at": {"round": N_BODY - 8.5, "az": 0},
                                     "attach": "end", "dir": [0, 1, 0.05], "sink": 20, "sink_dir": "axis"})
            on_face, N_FACE = "head", N_HEAD

        ear, ear_e = _ear(sp, on_face, N_FACE)
        spec["parts"].append(ear)
        spec["assembly"].append(ear_e)

        # tail: curled snugly around the rear/side of the loaf for cats & dogs (matching refs_06_10 panel 4);
        # bunnies & bears get a rear pompom anchored at "start" (exact rump pole)
        if sp == "cat":
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "10", "12", "even 15", "10"],
                                  "colour": "main", "end": "open", "stuff": "light",
                                  "bend": {"deg": 145, "at": 9, "over": 10, "toward": [0, 0, 1]}})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": 4.2, "az": 115},
                                     "dir": [0.75, -0.05, -0.65], "seam": "flat"})
        elif sp == "fox":
            # a thick brush with a white tip, laid round the side of the body
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "12", "18", "even 9", "15", "12"],
                                  "colour": "main", "end": "open", "stuff": "medium",
                                  "colours": [{"rounds": [1, 5], "colour": "light",
                                               "zigzag": {"teeth": 6, "amp": 0.9, "edge": "end"}}],
                                  "bend": {"deg": 95, "at": 8, "over": 7, "toward": [0, 0, 1]}})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": 4.2, "az": 112},
                                     "dir": [0.8, 0, -0.6], "seam": "flat"})
        elif sp == "dog":
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "10", "even 8"],
                                  "colour": "main", "end": "open", "stuff": "light",
                                  "bend": {"deg": 85, "at": 5, "over": 5, "toward": [0, 0, 1]}})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": 4.0, "az": 118},
                                     "dir": [0.80, -0.05, -0.60], "seam": "flat"})
        else:
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "12", "even 2", "dec 6 to 6"],
                                  "colour": "light" if sp == "bunny" else "main", "stuff": "medium"})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": "start"},
                                     "attach": "end", "dir": [0, 0.25, -1], "sink": 3})

        # paws: two tiny tucked nubs peeking out under the front
        paw_col = "light" if (sp == "cat" and pname in ("tabby", "ginger", "calico", "tuxedo")) else "dark" if sp == "fox" else "main"
        spec["parts"].append({"id": "paw", "rounds": ["mr 6", "9", "even 1"], "colour": paw_col,
                              "end": "open", "stuff": "light"})
        spec["assembly"].append({"part": "paw", "on": "body",
                                 "at": {"round": N_BODY - 6.5, "az": 158},
                                 "dir": [0.18, -0.42, 1], "mirror": True})

        # face: small eyes wide apart, nose below eyes, upright w-mouth BELOW nose (eye_Y > nose_Y > mouth_Y)
        if on_face == "body":
            eye_r = round(N_BODY - 3.9, 1)
            nose_r = round(N_BODY - 1.4, 1)  # at az=180 (lower half of front dome), smaller round = LOWER Y!
            spec["face"] = [
                {"type": "safety_eye", "on": "body", "at": {"round": eye_r, "az": 72}, "size_mm": 11, "mirror": True,
                 "highlight": True, "id": "eye"},
                {"type": "satin", "on": "body", "at": {"round": nose_r, "az": 180},
                 "width_mm": 6, "height_mm": 4, "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                {"type": "stitch", "on": "body", "points": [[nose_r - 0.3, 180], [nose_r - 1.1, 180]],
                 "colour": "black", "thickness_mm": 0.95, "id": "line"},
                {"type": "stitch", "on": "body",
                 "points": [[nose_r - 1.1, 180], [nose_r - 1.6, 162], [nose_r - 1.0, 144]],
                 "colour": "black", "thickness_mm": 0.95, "mirror": True, "id": "mouth"},
                *[{"type": "stitch", "on": "body", "points": [[nose_r - 0.5, 126 + d], [nose_r - 2.2, 114 + d * 1.3]],
                   "colour": "black", "thickness_mm": 0.85, "mirror": True, "id": f"whisker{i}"}
                  for i, d in enumerate((-8, 6)) if sp == "cat"],
            ]
            if sp == "fox":
                next(f for f in spec["face"] if f["id"] == "nose").update(shape="oval", colour="black", width_mm=7,
                                                                          height_mm=5)
            if sp in ("dog", "bear"):
                body["colours"].append({"ellipse": {"center": [nose_r - 0.5, 180], "radii": [2.6, 40]},
                                        "colour": "light"})
                for f in spec["face"]:
                    if f["id"] == "nose":
                        f.update(shape="oval", colour="black", width_mm=7, height_mm=5)
        else:
            eye_r = round(N_FACE * 0.54, 1)
            nose_r = round(eye_r + 1.6, 1)
            spec["face"] = [
                {"type": "safety_eye", "on": "head", "at": {"round": eye_r, "az": 28}, "size_mm": 9, "mirror": True,
                 "highlight": True, "id": "eye"},
                {"type": "satin", "on": "head", "at": {"round": nose_r, "az": 0},
                 "width_mm": 6, "height_mm": 4, "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
                {"type": "stitch", "on": "head", "points": [[nose_r + 0.4, 0], [nose_r + 1.1, 0]],
                 "colour": "black", "thickness_mm": 0.95, "id": "line"},
                {"type": "stitch", "on": "head",
                 "points": [[nose_r + 1.1, 0], [nose_r + 1.6, 8], [nose_r + 1.2, 16]],
                 "colour": "black", "thickness_mm": 0.95, "mirror": True, "id": "mouth"},
            ]
            if sp in ("dog", "bear"):
                head = next(p for p in spec["parts"] if p["id"] == "head")
                head["colours"].append({"ellipse": {"center": [nose_r + 0.4, 0], "radii": [2.6, 26]},
                                        "colour": "light"})
                for f in spec["face"]:
                    if f["id"] == "nose":
                        f.update(shape="oval", colour="black", width_mm=7, height_mm=5)

        _coat(spec, sp, pname, N_BODY, on_face, N_FACE)
        set_yarn(spec, yarn)
        return spec


def palette_for(sp, name):
    if sp == "cat" and name in ("bicolour", "bicolor"):
        name = "grey"
    return palette(sp, name)


def _coat(spec, sp, pname, N, on_face, N_FACE):
    """Markings as stitch-exact colour zones on the bean (az 0 = top: the bean's axis points forward)."""
    body = spec["parts"][0]
    z = body["colours"]
    head = next((p for p in spec["parts"] if p["id"] == "head"), None)
    hz = head["colours"] if head is not None else None

    if sp == "cat" and pname in ("tabby", "ginger"):
        # stripes across the back only, lower face & belly stay light
        z.append({"rounds": [N - 8, N], "az": [105, 255], "colour": "light"})
        for r in range(6, N - 5, 3):
            z.append({"rounds": [r, r], "az": [-60, 60], "colour": "dark"})
        if hz is not None:
            for r in range(3, N_FACE - 6, 3):
                hz.append({"rounds": [r, r], "az": [60, 300], "colour": "dark"})
            hz.append({"ellipse": {"center": [round(N_FACE * 0.64, 1), 0], "radii": [2.8, 30]}, "colour": "light"})
    elif sp == "fox":
        # white cheeks and chest: the lower front, rising to a point under each eye with an orange bridge between
        z.append({"shape": [[N - 9, 100], [N - 4.6, 92], [N - 3.0, 100], [N - 1.6, 140], [N + 0.4, 150],
                            [N + 0.4, 210], [N - 1.6, 220], [N - 3.0, 260], [N - 4.6, 268], [N - 9, 260]],
                  "colour": "light"})
        if hz is not None:
            hz.append({"shape": fox_mask(N_FACE * 0.54, 28, 1, N_FACE), "colour": "light"})
            next(f for f in spec["face"] if f["id"] == "nose").update(shape="oval", colour="black", width_mm=7,
                                                                      height_mm=5)
    elif sp == "cat" and pname == "grey":
        # bicolour cat: grey saddle & cap, white belly, muzzle, and white paws
        grey_hex = spec["colours"]["main"]
        spec["colours"]["main"] = "#f4f1ec"
        spec["colours"]["light"] = grey_hex
        z.append({"rounds": [3, N - 6], "az": [-75, 75], "colour": "light"})
        z.append({"ellipse": {"center": [N - 5, 40], "radii": [4, 40]}, "colour": "light"})
        z.append({"ellipse": {"center": [N - 5, -40], "radii": [4, 40]}, "colour": "light"})
        if hz is not None:
            hz.append({"rounds": [1, round(N_FACE * 0.45)], "colour": "light"})
        for p in spec["parts"]:
            if p["id"] in ("ear", "tail"):
                p["colour"] = "light"
            elif p["id"] == "paw":
                p["colour"] = "main"
    elif sp == "cat" and pname == "calico":
        spec["colours"]["patch"] = spec["colours"].get("patch", "#d9823b")
        z += [{"patch": {"at": {"round": 12, "az": 40}, "size_mm": [34, 26], "wobble": 0.3, "seed": 3},
               "colour": "patch"},
              {"patch": {"at": {"round": 20, "az": -30}, "size_mm": [28, 22], "wobble": 0.3, "seed": 8},
               "colour": "dark"},
              {"patch": {"at": {"round": N - 6, "az": 35}, "size_mm": [22, 18], "wobble": 0.25, "seed": 5},
               "colour": "patch"},
              {"patch": {"at": {"round": 6, "az": -60}, "size_mm": [24, 18], "wobble": 0.3, "seed": 2},
               "colour": "patch"}]
        if hz is not None:
            hz += [{"patch": {"at": {"round": 6, "az": 45}, "size_mm": [22, 18], "wobble": 0.25, "seed": 5},
                    "colour": "patch"},
                   {"patch": {"at": {"round": 7, "az": -50}, "size_mm": [20, 16], "wobble": 0.25, "seed": 9},
                    "colour": "dark"}]
        for p in spec["parts"]:
            if p["id"] == "tail":
                p["colour"] = "patch"
            if p["id"] == "ear":
                p["colour"] = "dark"
    elif sp == "cat" and pname == "tuxedo":
        z.append({"rounds": [N - 7, N], "az": [110, 250], "colour": "light"})
        z.append({"rounds": [1, N], "az": [140, 220], "colour": "light"})
        if hz is not None:
            hz.append({"ellipse": {"center": [round(N_FACE * 0.65, 1), 0], "radii": [3.0, 32]}, "colour": "light"})
