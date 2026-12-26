"""06 Realistic: true anatomy, sitting on four legs.

What separates it from the kawaii styles (from the 10 reference photos, 06-realistic/, and the site's own pictures):
- a round head about as wide as the chest, not 1.3-1.5x; the slim body under it is taller than the head;
- two straight FRONT LEGS that stand before the chest like columns, haunches with the hind feet forward - the classic
  sitting-dog / sitting-cat triangle seen from the side;
- a muzzle that sticks out (dogs: a real snout; bears and cats: a short pale pad);
- breed-true ears (huskies / chihuahuas tall and wide, labs / goldens hanging), eyes at mid-head, 8-10 mm,
  coloured irises for cats and huskies;
- natural coats with markings: husky mask + white chest and socks, tabby stripes, tuxedo bib.
"""
from __future__ import annotations

from ..facemap import Face
from ..stylegen.styles0105 import head_steps
from .base import Style, register
from ._s0610_common import apply_ops, colours_from, features, nrounds, palette as get_palette, species_of


def _mark(kind, amount=None, colour="light", **more):
    return {"op": "marking", "kind": kind, "colour": colour, **({"amount": amount} if amount else {}), **more}


SOCKS, TIP = _mark("socks", 0.3), _mark("tail_tip", 0.3)

# the coats: which of the shared ears they have (and options of `add_ears`), how many rounds a dog's snout is long, the
# tail and the markings (custom ops)
BREEDS = {
    ("dog", "husky"): dict(ear="pointed", ears={"size": 1.2}, snout=3, tail="curl_up", mask=True,
                           ops=[_mark("chest", 0.95), SOCKS, TIP]),
    ("dog", "grey"): dict(ear="floppy", snout=2, tail="straight", ops=[_mark("chest", 0.6), SOCKS]),
    ("dog", "slate"): dict(ear="floppy", snout=2, tail="straight", ops=[_mark("chest", 0.6), SOCKS]),
    ("dog", "chihuahua"): dict(ear="pointed", ears={"size": 1.4, "spread": 1.25}, snout=1, tail="curl_up",
                               ops=[_mark("chest", 0.6)]),
    ("dog", "lab"): dict(ear="floppy", snout=3, tail="straight", ops=[]),
    ("dog", "golden"): dict(ear="floppy", snout=3, tail="straight", ops=[]),
    ("dog", "beagle"): dict(ear="hound", ears={"colour": "main"}, snout=3, tail="curl_up",
                            ops=[_mark("saddle", 0.55, "dark"), _mark("blaze", 0.4), _mark("chest", 0.7), SOCKS, TIP]),
    ("cat", "tabby"): dict(tail="wrap", ops=[_mark("stripes", colour="dark"), _mark("chest", 0.6), _mark("socks", 0.25)]),
    ("cat", "grey"): dict(tail="wrap", ops=[]),
    ("cat", "ginger"): dict(tail="wrap", ops=[_mark("stripes", colour="dark"), _mark("chest", 0.6)]),
    ("cat", "tuxedo"): dict(tail="wrap", ops=[_mark("bicolor", 0.5)]),
    ("cat", "calico"): dict(tail="wrap", ops=[_mark("calico", colour="patch", dark="dark")]),
    ("cat", "white"): dict(tail="wrap", ops=[]),
    ("cat", "beige"): dict(tail="wrap", ops=[_mark("chest", 0.6), _mark("socks", 0.25)]),
    ("bunny", "white"): dict(tail="pom", ops=[]),
    ("bunny", "cream"): dict(tail="pom", ops=[]),
    ("bunny", "grey"): dict(tail="pom", ops=[_mark("chest", 0.5)]),
    ("bunny", "tan"): dict(tail="pom", ops=[_mark("chest", 0.5)]),
    ("bear", "caramel"): dict(tail="pom", ops=[]),
    ("bear", "toffee"): dict(tail="pom", ops=[]),
    ("bear", "brown"): dict(tail="pom", ops=[]),
    ("bear", "honey"): dict(tail="pom", ops=[]),
    ("bear", "white"): dict(tail="pom", ops=[]),
    ("bear", "pink"): dict(tail="pom", ops=[]),
}
COAT = {"dog": "husky", "bear": "toffee"}                                                       # the palettes these wear in this style
EARS = {"cat": {"size": 1.0}, "bunny": {"size": 1.3}, "bear": {"size": 1.25, "low": 0.08}, "dog": {}}
EYES = {"cat": (0.47, 29, 9.5), "bunny": (0.5, 28, 8.5), "bear": (0.44, 29, 8), "dog": (0.45, 29, 9.5)}
TAILS = {
    # a cat's: long, curled round the hip to the front paws along the floor
    "wrap": ({"rounds": ["mr 6", "10", "even 24"], "colour": "main", "end": "open", "stuff": "light",
              "bend": {"deg": 120, "at": 18, "over": 14, "toward": [0, 0, 1]}},
             {"at": {"round": 11.0, "az": 152}, "dir": [1, 0.02, -0.45], "seam": "flat"}),
    # a husky's: a plume over the back, up beside it where the front sees it
    "curl_up": ({"rounds": ["mr 6", "10", "14", "even 8", "12", "even 4"], "colour": "main", "end": "open", "stuff": "light",
                 "bend": {"deg": 60, "at": 9, "over": 6, "toward": [0, 1, 0]}},
                {"at": {"round": 11.5, "az": 146}, "dir": [0.75, 0.6, -0.6], "seam": "flat"}),
    "pom": ({"rounds": ["mr 6", "12", "even 2", "dec 6 to 6"], "colour": "main", "stuff": "medium"},
            {"at": {"round": 10.5, "az": 180}, "attach": "end", "dir": [0, 0.25, -1], "sink": 3}),
    "straight": ({"rounds": ["mr 6", "9", "12", "even 10"], "colour": "main", "end": "open", "stuff": "light"},
                 {"at": {"round": 10.5, "az": 146}, "dir": [0.8, 0.3, -0.6], "seam": "flat"}),
}


def _husky(spec):
    """A white face under a dark cap, which comes down in a peak between the eyes; the white inside the ears is apart from it."""
    ear = next(p for p in spec["parts"] if p["id"] == "ear")
    for zone in ear["colours"]:
        if zone.get("inner"):
            zone["rounds"] = [zone["from"], nrounds(ear["rounds"]) - 2]
    face = Face(spec)
    low = face.mouth / face.u + 0.4
    face.paint("mask", "light", [(0, -0.1), (0.3, -0.42), (0.62, -0.74), (1.02, -0.86), (1.45, -0.7), (1.8, -0.25), (2.0, 0.6),
                                 (1.8, 0.8 * low), (0.9, 1.15 * low), (0, 1.2 * low)])
    face.done()


@register
class Realistic(Style):
    id = "realistic"
    number = 6
    species = ("cat", "dog", "bunny", "bear")

    def build(self, species: str, palette_name: str | None = None, palette: str | None = None, **opts) -> dict:
        sp = self.check_species(species_of(species))
        pname, pal = get_palette(sp, palette or palette_name or COAT.get(sp))
        breed = BREEDS[(sp, pname)]
        spec = self.skeleton(f"realistic_{sp}_{pname}", f"Realistic {pname} {sp}", sp, colours_from(pal))

        head = head_steps(42, 5)
        # a slim seated body: a flat base with a crisp fold, narrowing slowly up to the neck
        body = ["mr 6", "inc 6 to 48", "blo 48", "even 3", "dec 6 to 42", "even 3", "dec 6 to 36", "even 3", "dec 6 to 30", "even 3"]
        base, neck = 8, nrounds(body)
        tail, tail_e = TAILS[breed["tail"]]
        spec["parts"] = [
            {"id": "head", "rounds": head, "colour": "main", "stuff": "firm"},
            {"id": "body", "rounds": body, "colour": "main", "end": "open", "stuff": "firm"},
            # a straight front leg, its paw a little wider and turned to the front
            {"id": "front_leg", "rounds": ["mr 6", "12", "16", "even 2", "dec 4 to 12", "even 11"], "colour": "main", "end": "open",
             "stuff": "firm", "bend": {"deg": 20, "at": 3.5, "over": 2.5, "toward": [0, 0, 1]}},
            {"id": "haunch", "rounds": ["mr 6", "inc 6 to 24"], "colour": "main", "end": "open", "stuff": "none"},
            {"id": "hind_foot", "rounds": ["mr 6", "12", "18", "even 3", "dec 6 to 12"], "colour": "main", "end": "open",
             "stuff": "firm"},
            {"id": "tail", **tail, **({"colour": "light"} if sp == "bunny" else {})}]
        spec["assembly"] = [
            {"part": "body", "axis": [0, 1, 0]},
            {"part": "head", "on": "body", "at": {"round": "end"}, "attach": "end", "dir": [0, 1, 0.05], "sink": 5,
             "sink_dir": "axis"},
            {"part": "front_leg", "on": "body", "at": {"round": neck - 4.5, "az": 42}, "dir": [0.08, -1, 0.56], "mirror": True},
            {"part": "haunch", "on": "body", "at": {"round": base + 4.0, "az": 104}, "applique": True, "pad": 7, "mirror": True},
            {"part": "hind_foot", "on": "body", "at": {"round": base - 0.6, "az": 78}, "dir": [0.4, -0.06, 1], "mirror": True},
            {"part": "tail", "on": "body", **tail_e},
        ]
        features(spec, sp, pal, head, EYES[sp], ear=breed.get("ear"), ears={**EARS[sp], **breed.get("ears", {})},
                 own={"muzzle": "bear"} if sp == "cat" else None, muzzle={"bear": 1.3, "dog": 1.3}.get(sp, 1.15))
        face = {f.get("id"): f for f in spec["face"]}
        if pal.get("iris"):
            face["eye"].update(iris="iris", pupil=0.62)
        if sp == "dog":                               # a snout, not a pad
            muzzle = next(p for p in spec["parts"] if p["id"] == "muzzle")
            muzzle["rounds"] = [*muzzle["rounds"][:-1], f"even {breed['snout']}"]
        elif sp == "cat":
            face["nose"].update({k: round(0.75 * face["nose"][k], 1) for k in ("width_mm", "height_mm")})
        if breed.get("mask"):
            _husky(spec)
        # toe lines on the front paws: the small detail that reads "real paw"
        spec["face"] += [{"type": "stitch", "on": "front_leg", "points": [[1.0, az], [3.2, az]], "colour": "dark",
                          "thickness_mm": 0.9, "mirror": True, "id": f"toe{i}"} for i, az in enumerate((-20, 0, 20))]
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
