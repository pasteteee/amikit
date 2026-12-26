"""09 Loaf: the animal lying like a bun of bread.

From the 10 reference photos (09-loaf/) and the site's own pictures of the style, what makes a loaf:
- ONE horizontal bean: in 8 of 10 photos head and body are a single piece; the face is simply the front end of
  the bean (no neck, no separate head). A plump egg: 0.75 as high as it is wide, 1.3x as long, narrower to the rump;
- the face sits on the front end: eyes wide apart at half its height, brows, a small nose low between them, a wide smile,
  rosy cheeks, a cat's whiskers as short stitches;
- the ears every style has on the upper front corners, a tail curled snugly along the rear/side of the body,
  paws are 2 little balls that peek out under the front, apart from each other;
- coats: calico / bicolour patches, tabby stripes over the back only, plain velvet colours; chunky (velvet) yarn
  is common, so the stitches read big.
The `headed` variant (refs 01, 09) presses a separate round head upright onto the front end of the body instead.
"""
from __future__ import annotations

from ..coats import fox_mask
from ..custom import apply_op
from ..facemap import Face
from ..stylegen import species as S
from ..stylegen.base import Host
from ..stylegen.styles0105 import head_steps
from ..wild import muzzle
from ._kit1115 import Spec
from .base import Style, register
from ._s0610_common import colours_from, features, kind_of, nrounds, palette, set_yarn, species_of

COAT = {"bear": "caramel"}                                                  # the palettes these wear in this style
EAR = {"dog": "hound"}
# the ears on the bean: how big, how many rounds behind the front of it, how many degrees from its top, which way they stand
EAR_AT = {"cat": (0.95, 7.5, 42, [0.56, 0.92, 0.1]), "fox": (1.05, 9.0, 40, [0.5, 0.96, 0.1]),
          "bear": (1.2, 8.5, 48, [0.7, 0.95, 0.0]), "bunny": (0.83, 9.0, 28, [0.6, 1.0, -0.2]),
          "dog": (0.8, 10.0, 72, [0.95, -0.3, 0.0])}
OWN = {"fox": {"marks": ["ear_tips"], "muzzle": "none"}}


def _bean_face(spec: dict, sp: str, N: int) -> None:
    """The face on the front dome of the bean, whose rounds run round the nose: drawn on the sheet of the face."""
    st = Spec(spec, thread="black")
    st.colour("blush", "#f2978c")
    size = 11.5
    st.add_face(type="safety_eye", on="body", at={"round": N - 4.3, "az": 80}, size_mm=size, mirror=True, highlight=True, id="eye")
    face = Face(spec)                                    # (in halves of the distance between the eyes, y down from them)
    u = face.u

    def at(x, y):
        r, az = face.places([(x * u, y * u)])[0]
        return {"round": r, "az": az}

    def thread(fid, points, mm, mirror=True):
        st.add_face(type="stitch", on="body", points=face.places([(x * u, y * u) for x, y in points]), colour="dark",
                    thickness_mm=mm, id=fid, **({"mirror": True} if mirror else {}))

    if sp not in ("fox", "dog"):
        thread("brow", [(0.76, -0.52), (1.0, -0.63), (1.25, -0.53)], 1.0)
    if sp == "bear":
        # a broad pale muzzle low on the face, the nose and the smile on it
        steps = ["ch 5", "12", "18", "even 1"]
        st.part("muzzle", rounds=steps, colour="light", end="open", stuff="light")
        st.place("muzzle", on="body", at=at(0, 0.66), dir=[0, -0.15, 1], sink=1)
        S.nose_and_smile(st, (1.5, 2.0, 2.75, 2.5), 0.6, 13.6, 8.6, "wide")
    else:
        dark = sp in ("dog", "fox")
        st.add_face(type="satin", on="body", at=at(0, 0.4), width_mm=round((0.42 if dark else 0.44) * u, 1),
                    height_mm=round((0.32 if dark else 0.31) * u, 1), shape="oval" if dark else "triangle",
                    colour="nose", id="nose")
        thread("line", [(0, 0.54), (0, 0.8)], 1.1, mirror=False)
        thread("mouth", [(0, 0.8), (0.27, 0.93), (0.52, 0.76)], 1.1)
    st.add_face(type="blush", on="body", at=at(1.32, 0.52), size_mm=1.45 * size, colour="blush", mirror=True, strength=0.6)
    if sp == "cat":
        for i, (y, tip) in enumerate(((0.52, 0.42), (0.68, 0.68))):
            thread(f"whisker{i}", [(0.72, y), (1.12, tip)], 0.9)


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
        headed = variant == "headed"
        # horizontal bean: axis toward front (round 1 = rump, round N_BODY = front dome), low & wide; under a head of its own a
        # shorter one
        body_rounds = [*(["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 12"] if headed else
                         ["mr 6", "inc 6 to 36", "inc 6 to 54 every 3", "even 14"]), "dec 6 to 42 every 2", "dec 6 to 6"]
        N_BODY = nrounds(body_rounds)
        spec["parts"].append({"id": "body", "rounds": body_rounds, "colour": "main", "stuff": "firm",
                              "flatten": 0.40 if headed else 0.14, "colours": []})
        spec["assembly"].append({"part": "body", "axis": [0, 0, 1]})

        ear, own = EAR.get(sp), OWN.get(sp)
        if headed:
            head_rounds = head_steps(48, 6)
            on_face, N_FACE = "head", nrounds(head_rounds)
            spec["parts"].append({"id": "head", "rounds": head_rounds, "colour": "main", "stuff": "firm", "colours": []})
            spec["assembly"].append({"part": "head", "on": "body", "at": {"round": N_BODY - 8.5, "az": 0},
                                     "attach": "end", "dir": [0, 1, 0.05], "sink": 20, "sink_dir": "axis"})
            features(spec, sp, pal, head_rounds, (0.5 if sp in ("bear", "dog") else 0.54, 29, 9), ear=ear, own=own)
        else:
            on_face, N_FACE = "body", N_BODY
            size, back, az, way = EAR_AT[sp]
            S.add_ears(Spec(spec, thread="black"), kind_of(sp, pal, ear, own), Host("body", head_steps(54), True), size=size,
                       bare=0.12)
            next(e for e in spec["assembly"] if e["part"] == "ear").update(at={"round": N_BODY - back, "az": az}, dir=way)
            _bean_face(spec, sp, N_BODY)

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
                                  "colours": [{"id": "tail_tip", "rounds": [1, 5], "colour": "light",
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

        # paws: two little balls peeking out under the front
        paw_col = "light" if (sp == "cat" and pname in ("tabby", "ginger", "calico", "tuxedo")) else "dark" if sp == "fox" else "main"
        spec["parts"].append({"id": "paw", "rounds": ["mr 6", "12", "even 3"], "colour": paw_col,
                              "end": "open", "stuff": "light"})
        spec["assembly"].append({"part": "paw", "on": "body",
                                 "at": {"round": N_BODY - 9.0, "az": 152},
                                 "dir": [0.05, -0.1, 1], "mirror": True})
        _coat(spec, sp, pname, N_BODY, on_face, N_FACE)
        set_yarn(spec, yarn)
        return spec


def palette_for(sp, name):
    if sp == "cat" and name in ("bicolour", "bicolor"):
        name = "grey"
    return palette(sp, name or COAT.get(sp))


def _coat(spec, sp, pname, N, on_face, N_FACE):
    """Markings as stitch-exact colour zones on the bean (az 0 = top: the bean's axis points forward)."""
    body = spec["parts"][0]
    z = body["colours"]
    head = next((p for p in spec["parts"] if p["id"] == "head"), None)
    hz = head["colours"] if head is not None else None

    if sp == "cat" and pname in ("tabby", "ginger"):
        # stripes over the back and on the forehead, lower face & belly stay light
        if head is not None:
            muzzle(spec, "light")
        apply_op(spec, {"op": "marking", "kind": "stripes", "colour": "dark"})
        if head is None:
            face = Face(spec)
            face.paint("chin", "light", [(0, 0.34), (1.0, 0.34), (2.0, 0.42), (2.5, 0.8), (2.3, 2.3), (0, 2.5)])
            face.done()
        else:
            body["colours"].append({"rounds": [N - 8, N], "az": [105, 255], "colour": "light"})
    elif sp == "fox":
        # white cheeks and chest: the lower front, rising to a point under each eye with an orange bridge between
        z.append({"shape": [[N - 9, 100], [N - 4.6, 92], [N - 3.0, 100], [N - 1.6, 140], [N + 0.4, 150],
                            [N + 0.4, 210], [N - 1.6, 220], [N - 3.0, 260], [N - 4.6, 268], [N - 9, 260]],
                  "colour": "light"})
        if hz is not None:
            hz.append({"shape": fox_mask(N_FACE * 0.54, 28, 1, N_FACE), "colour": "light"})
    elif sp == "dog" and pname == "grey" and head is None:
        # a small white patch round the nose and the smile
        face = Face(spec)
        face.paint("muzzle", "light", [(0, 0.24), (0.42, 0.34), (0.7, 0.66), (0.66, 1.05), (0.4, 1.25), (0, 1.3)])
        face.done()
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
        apply_op(spec, {"op": "marking", "kind": "calico", "colour": "patch", "dark": "dark"})
    elif sp == "cat" and pname == "tuxedo":
        apply_op(spec, {"op": "eyes", "colour": "iris"})
        apply_op(spec, {"op": "marking", "kind": "bicolor", "colour": "light", "amount": 0.6})
