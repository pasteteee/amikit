"""Charm: the small things that make a crocheted toy look alive instead of like a mannequin.

Style classes write correct toys; `soften(spec)` then does what a maker does last, with the toy in their hands:
a tight zigzag mouth becomes an open smile, a face with a nose and no mouth gets a small smile, and an awake toy
without blush gets a little, and without brows two small ones. (The head is sewn on level: soft.py leans it.)
Every change is ordinary crochet or embroidery, in yarns the toy already has. Items the style places on
purpose (closed eyes, embroidered brows, felt) are not touched, and running it twice changes nothing.
"""
from __future__ import annotations

from ..rounds import counts

SMILE_AZ = 15.0                     # half width of a smile, degrees round the head
# a brow over an eye of size 1: how far above the middle of the eye, half its length, how far the inner and the outer end
# hang under its middle (an inner end that stands up is a worried or a sad face)
BROW = (1.2, 0.41, 0.03, 0.26)


def _part(spec, pid):
    return next((p for p in spec.get("parts", []) if p.get("id") == pid), None)


def _head(spec):
    """(entry, part) of a separate head sewn upright on a body, or (None, None)."""
    for e in spec.get("assembly", []):
        if e.get("part") == "head" and e.get("on"):
            return e, _part(spec, "head")
    return None, None


def _front_face(spec, on):
    """Nose and centre stitches of a head whose crown is round 1 and whose face looks along az 0."""
    items = [f for f in spec.get("face", []) if f.get("on") == on]
    # (not every satin stitch on the middle line is the nose: a tabby's forehead stripe is one too)
    nose = next((f for f in items if f.get("type") == "satin" and str(f.get("id", "nose")).startswith("nose")
                 and abs(float((f.get("at") or {}).get("az", 99))) < 0.5), None)
    mouths = [f for f in items if f.get("type") == "stitch" and f.get("points")
              and min(abs(p[1]) for p in f["points"]) < 0.5]
    return nose, mouths


def smile(spec) -> bool:
    _, head = _head(spec)
    if head is None:
        return False
    nose, mouths = _front_face(spec, "head")
    if nose is None:
        return False
    w = max((abs(p[1]) for f in mouths for p in f["points"]), default=0.0)
    wide = 360.0 * float(nose.get("width_mm", 0.0)) / (max(counts(head["rounds"])) * float(spec["yarn"]["stitch_mm"]))
    if w >= min(0.8 * SMILE_AZ, 0.75 * wide):    # (nearly as wide as SMILE_AZ, or half again as wide as the nose)
        return False
    r = round(float(nose["at"]["round"]) + 0.9, 2)
    col = mouths[0]["colour"] if mouths else ("dark" if "dark" in spec["colours"] else nose["colour"])
    mm = max(1.0, 0.27 * float(spec.get("yarn", {}).get("stitch_mm", 4.0)))
    gone = {id(f) for f in mouths}
    spec["face"] = [f for f in spec["face"] if id(f) not in gone]
    spec["face"].append({"type": "stitch", "on": "head", "colour": col, "thickness_mm": round(mm, 2), "mirror": True,
                         "id": "mouth", "points": [[r, 0], [r + 0.65, 0.45 * SMILE_AZ], [r + 0.1, SMILE_AZ]]})
    return True


def blush(spec) -> bool:
    face = spec.get("face", [])
    eye = next((f for f in face if f.get("type") == "safety_eye" and f.get("on") == "head" and f.get("mirror")), None)
    if eye is None or any(f.get("type") == "blush" for f in face) or _head(spec)[1] is None:
        return False
    spec["colours"].setdefault("blush", "#f2978c")
    face.append({"type": "blush", "on": "head", "at": {"round": round(eye["at"]["round"] + 1.7, 2),
                                                       "az": eye["at"]["az"] + 16},
                 "size_mm": round(1.4 * eye["size_mm"], 1), "colour": "blush", "mirror": True, "strength": 0.6})
    return True


def brow(counts, yarn, eye, colour, down=1):
    """The face item of a pair of small relaxed brows over the pair of eyes `eye`. counts: the stitches of the rounds of
    the piece they are on; down: 1 if its rounds run down the face, -1 if up."""
    size, at = float(eye["size_mm"]), eye["at"]
    up, half, inner, outer = (k * size for k in BROW)

    def point(out, hang):
        r = at["round"] - down * (up - hang) / yarn["round_mm"]
        n = counts[min(len(counts), max(1, int(round(r)))) - 1]
        return [round(r, 2), round(at["az"] + out * 360.0 / (n * yarn["stitch_mm"]), 1)]

    return {"type": "stitch", "on": eye["on"], "points": [point(-half, inner), point(0.0, 0.0), point(half, outer)],
            "colour": colour, "thickness_mm": round(max(0.75, 0.095 * size), 2), "mirror": True, "id": "brow"}


STEPS = {"smile": smile, "blush": blush}


def soften(spec: dict, skip: tuple[str, ...] = ()) -> dict:
    for name, step in STEPS.items():
        if name not in skip:
            step(spec)
    return spec
