"""09 Loaf: the animal lying like a bun of bread.

From the 10 reference photos (09-loaf/), what makes a loaf:
- ONE horizontal bean: in 8 of 10 photos head and body are a single piece; the face is simply the front end of
  the bean (no neck, no separate head). Width : height ~1.4-1.8, length ~1.3x the width;
- the face sits LOW on the front end: small eyes wide apart, a tiny nose, a w-mouth, whiskers as long stitches;
- small pointed ears right on the top-front, a tail standing straight UP from the back end (or curled on the side),
  paws are 2-4 tiny nubs under the front (often none visible);
- coats: calico / bicolour patches, tabby stripes over the back only, plain velvet colours; chunky (velvet) yarn
  is common, so the stitches read big.
The `headed` variant (refs 01, 09) presses a separate wide head onto the front end of the body instead.
"""
from __future__ import annotations

from .base import Style, register
from ._s0610_common import colours_from, palette, set_yarn, species_of

EARS = {
    "cat": {"rounds": ["mr 4", "8", "12", "16", "20", "22"], "spoon": 0.55, "az": 34, "round_back": 10,
            "dir": [0.3, 1, 0.1]},
    "dog": {"rounds": ["mr 6", "10", "12", "even 2", "10"], "flatten": 0.7, "az": 62, "round_back": 8,
            "dir": [1, 0.1, 0.2], "hang": True},
    "bunny": {"rounds": ["mr 6", "12", "15", "even 8", "12", "even 2"], "flatten": 0.65, "az": 25, "round_back": 9,
              "dir": [0.25, 0.5, -1]},
    "bear": {"rounds": ["mr 6", "12", "15", "even 1", "12"], "dish": 0.5, "az": 45, "round_back": 8,
             "dir": [0.6, 1, 0]},
}


@register
class Loaf(Style):
    id = "loaf"
    number = 9
    species = ("cat", "dog", "bunny", "bear")

    def build(self, species: str, palette: str | None = None, variant: str = "onepiece", yarn: str | None = None,
              **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = palette_for(sp, palette)
        spec = self.skeleton(f"loaf_{sp}_{pname}", f"{pname.title()} {sp} loaf", sp, colours_from(pal))
        # the bean: axis toward the front (start = the rump, end = the face), pressed a little flat
        N_EVEN = 12
        body = {"id": "body", "rounds": ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", f"even {N_EVEN}",
                                         "dec 6 to 42 every 2", "dec 6 to 6"],
                "colour": "main", "stuff": "firm", "flatten": 0.3, "colours": []}
        # rounds: 7 (to 42) + 4 (to 54 every 2) + 12 + 4 + 6 = 33
        N = N_BODY = 7 + 4 + N_EVEN + 4 + 6
        face_r = N - 4.5          # the face: on the front dome, below its middle
        spec["parts"].append(body)
        spec["assembly"].append({"part": "body", "axis": [0, 0, 1]})
        on_face = "body"
        if variant == "headed":
            head = {"id": "head", "rounds": ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 5",
                                             "dec 6 to 42 every 2", "dec 6 to 6"], "colour": "main", "stuff": "firm"}
            spec["parts"].append(head)
            spec["assembly"].append({"part": "head", "on": "body", "at": {"round": N - 9, "az": 0}, "attach": "end",
                                     "dir": [0, 1, 0.35], "sink": 18, "sink_dir": "axis"})
            on_face, face_r, N = "head", 13.5, 21
        e = EARS[sp]
        ear = {"id": "ear", "rounds": list(e["rounds"]), "colour": "main", "end": "open", "stuff": "none"}
        for k in ("spoon", "flatten", "dish"):
            if k in e:
                ear[k] = e[k]
        if sp == "cat":
            ear["colours"] = [{"inner": True, "colour": "inner"}]
        ear_e = {"part": "ear", "on": on_face, "mirror": True, "dir": list(e["dir"])}
        if on_face == "body":
            ear_e["at"] = {"round": N - e["round_back"], "az": e["az"]}
        else:
            ear_e["at"] = {"round": 5.5, "az": 58}
            ear_e["dir"] = [0.5, 1, 0.05]
        if sp == "dog":
            ear["bend"] = {"deg": 90, "at": 5, "over": 2, "toward": [0.2, -1, 0.2]}
            ear["colour"] = "dark"
            ear_e.update(seam="flat", front=[0, 1, 0], seam_line=[0, 0, 1])
        if sp == "bear":
            ear_e.update(attach="edge", face=[0, 0.2, 1], sink=6)
        spec["parts"].append(ear)
        spec["assembly"].append(ear_e)
        # tail: cats and dogs stand it straight up from the rump; bunnies and bears get a pompom
        if sp in ("cat", "dog"):
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "10", "12", "even 7", "10"] if sp == "cat" else
                                  ["mr 6", "9", "even 6"], "colour": "main", "end": "open", "stuff": "light",
                                  "bend": {"deg": 25, "at": 8, "over": 4, "toward": [0, 0, 1]}})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": 5, "az": 0}, "dir": [0, 1, -0.25],
                                     "seam": "flat"})
        else:
            spec["parts"].append({"id": "tail", "rounds": ["mr 6", "12", "even 2", "dec 6 to 6"],
                                  "colour": "light" if sp == "bunny" else "main", "stuff": "medium"})
            spec["assembly"].append({"part": "tail", "on": "body", "at": {"round": 2.5, "az": 0},
                                     "attach": "end", "dir": [0, 0.3, -1], "sink": 3})
        # paws: two tiny nubs peeking out under the front
        spec["parts"].append({"id": "paw", "rounds": ["mr 6", "9", "even 1"], "colour": "light"
                              if pname in ("tabby", "ginger", "grey", "calico", "tuxedo") else "main",
                              "end": "open", "stuff": "light"})
        spec["assembly"].append({"part": "paw", "on": "body", "at": {"round": N - 7 if on_face == "body" else 27,
                                                                     "az": 160}, "dir": [0.2, -0.6, 1],
                                 "mirror": True})
        # face: small eyes far apart and low, tiny nose, w-mouth, whiskers
        fr, faz = (face_r, 62) if on_face == "body" else (13.5, 30)
        mr = face_r + 1.6 if on_face == "body" else 15
        spec["face"] = [
            {"type": "safety_eye", "on": on_face, "at": {"round": fr, "az": faz}, "size_mm": 9, "mirror": True,
             "highlight": True, "id": "eye"},
            {"type": "satin", "on": on_face, "at": {"round": mr, "az": 180 if on_face == "body" else 0},
             "width_mm": 6, "height_mm": 4, "shape": "triangle", "colour": "nose", "thickness_mm": 1.2, "id": "nose"},
        ]
        if on_face == "body":
            spec["face"] += [
                {"type": "stitch", "on": "body", "points": [[mr + 0.6, 180], [mr + 1.4, 160], [mr + 1.1, 140]],
                 "colour": "black", "thickness_mm": 1.0, "mirror": True, "id": "mouth"},
                *[{"type": "stitch", "on": "body", "points": [[mr - 0.2, 120 + d], [mr - 3.2, 104 + d * 1.6]],
                   "colour": "black", "thickness_mm": 0.9, "mirror": True, "id": f"whisker{i}"}
                  for i, d in enumerate((-10, 6)) if sp == "cat"],
            ]
        else:
            spec["face"] += [
                {"type": "stitch", "on": "head", "points": [[15.2, 0], [15.8, 7], [15.5, 13]], "colour": "black",
                 "thickness_mm": 1.0, "mirror": True, "id": "mouth"}]
        if sp in ("dog", "bear") and on_face == "body":   # a light muzzle patch and a black oval nose
            body["colours"].append({"ellipse": {"center": [mr, 180], "radii": [2.6, 38]}, "colour": "light"})
            for f in spec["face"]:
                if f["id"] == "nose":
                    f.update(shape="oval", colour="black", width_mm=7, height_mm=5)
        _coat(spec, pname, N_BODY, on_face)
        set_yarn(spec, yarn)
        return spec


def palette_for(sp, name):
    if sp == "cat" and name in ("bicolour", "bicolor"):
        name = "grey"
    return palette(sp, name)


def _coat(spec, pname, N, on_face):
    """Markings as stitch-exact colour zones on the bean (az 0 = top: the bean's axis points forward)."""
    body = spec["parts"][0]
    z = body["colours"]
    if pname in ("tabby", "ginger"):            # stripes across the back only, the belly / face stay light
        z.append({"rounds": [N - 9, N], "az": [100, 260], "colour": "light"})
        for r in range(6, N - 6, 3):
            z.append({"rounds": [r, r], "az": [-60, 60], "colour": "dark"})
    elif pname == "grey":                        # bicolour: grey saddle and cap, white belly and muzzle
        spec["colours"]["main"], spec["colours"]["light"] = spec["colours"]["light"], spec["colours"]["main"]
        spec["colours"]["main"] = "#f4f1ec"
        z.append({"rounds": [3, N - 7], "az": [-75, 75], "colour": "light"})
        z.append({"ellipse": {"center": [N - 6, 40], "radii": [4, 40]}, "colour": "light"})
        z.append({"ellipse": {"center": [N - 6, -40], "radii": [4, 40]}, "colour": "light"})
        for p in spec["parts"]:
            if p["id"] in ("ear", "tail"):
                p["colour"] = "light"
    elif pname == "calico":
        spec["colours"]["patch"] = spec["colours"].get("patch", "#d9823b")
        z += [{"patch": {"at": {"round": 12, "az": 40}, "size_mm": [34, 26], "wobble": 0.3, "seed": 3},
               "colour": "patch"},
              {"patch": {"at": {"round": 20, "az": -30}, "size_mm": [28, 22], "wobble": 0.3, "seed": 8},
               "colour": "dark"},
              {"patch": {"at": {"round": N - 6, "az": 35}, "size_mm": [22, 18], "wobble": 0.25, "seed": 5},
               "colour": "patch"},
              {"patch": {"at": {"round": 6, "az": -60}, "size_mm": [24, 18], "wobble": 0.3, "seed": 2},
               "colour": "patch"}]
        for p in spec["parts"]:
            if p["id"] == "tail":
                p["colour"] = "patch"
            if p["id"] == "ear":
                p["colour"] = "dark"
    elif pname == "tuxedo":
        z.append({"rounds": [N - 8, N], "az": [110, 250], "colour": "light"})
        z.append({"rounds": [1, N], "az": [140, 220], "colour": "light"})
