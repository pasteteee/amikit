"""Charm: the small things that make a crocheted toy look alive instead of like a mannequin.

Style classes write correct toys; `soften(spec)` then does what a maker does last, with the toy in their hands:
the head is sewn on with a slight tilt, a tight zigzag mouth becomes an open smile, a face with a nose and no
mouth gets a small smile, a flat strip bow becomes a puffy one, and an awake toy without blush gets a little.
Every change is ordinary crochet or embroidery, in yarns the toy already has. Items the style places on
purpose (closed eyes, embroidered brows, felt) are not touched, and running it twice changes nothing.
"""
from __future__ import annotations

TILT = [0.08, 0.04]                 # sideways and forward lean of the head (about 5 degrees)
SMILE_AZ = 15.0                     # half width of a smile, degrees round the head
BOW_TUBE = ["mr 6", "12", "even 1", "9", "6", "9", "12", "even 1", "6"]


def _part(spec, pid):
    return next((p for p in spec.get("parts", []) if p.get("id") == pid), None)


def _head(spec):
    """(entry, part) of a separate head sewn upright on a body, or (None, None)."""
    for e in spec.get("assembly", []):
        if e.get("part") == "head" and e.get("on"):
            return e, _part(spec, "head")
    return None, None


def _hanging_ears(spec) -> bool:
    """Long hanging ears are hung for a level head: on a tilted one an ear would stick out sideways."""
    return any(p.get("kind") in ("lop", "floppy") or p.get("hang") or (p.get("bend") or {}).get("drape")
               or any(a.get("part") == p["id"] and (a.get("front") or [0, 0])[1] < -0.5 for a in spec["assembly"])
               for p in spec.get("parts", []) if str(p.get("id", "")).startswith("ear"))


def tilt_head(spec) -> bool:
    e, _ = _head(spec)
    if e is None or _hanging_ears(spec):
        return False
    d = (e or {}).get("dir")
    if not d or abs(d[0]) > 0.01 or d[1] < 0.9 * max(abs(d[0]), abs(d[2]), 0.1):
        return False
    e["dir"] = [TILT[0], d[1], round(max(d[2], TILT[1]), 3)]
    return True


def _front_face(spec, on):
    """Nose and centre stitches of a head whose crown is round 1 and whose face looks along az 0."""
    items = [f for f in spec.get("face", []) if f.get("on") == on]
    nose = next((f for f in items if f.get("type") == "satin" and abs(float((f.get("at") or {}).get("az", 99))) < 0.5), None)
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
    if w >= 0.8 * SMILE_AZ:
        return False
    r = round(float(nose["at"]["round"]) + 0.9, 2)
    col = mouths[0]["colour"] if mouths else ("dark" if "dark" in spec["colours"] else nose["colour"])
    mm = max(1.0, 0.27 * float(spec.get("yarn", {}).get("stitch_mm", 4.0)))
    gone = {id(f) for f in mouths}
    spec["face"] = [f for f in spec["face"] if id(f) not in gone]
    spec["face"].append({"type": "stitch", "on": "head", "colour": col, "thickness_mm": round(mm, 2), "mirror": True,
                         "id": "mouth", "points": [[r, 0], [r + 0.65, 0.45 * SMILE_AZ], [r + 0.1, SMILE_AZ]]})
    return True


def puffy_bow(spec) -> bool:
    done = False
    for p in spec.get("parts", []):
        if not (p.get("id") == "bow" or str(p.get("id", "")).endswith("_bow")) or not isinstance(p.get("flat"), dict):
            continue
        e = next((a for a in spec.get("assembly", []) if a.get("part") == p["id"]), None)
        if e is None or not str(e.get("on", "")).endswith(("body", "head")):
            continue
        for k in ("flat", "pinch"):
            p.pop(k, None)
        p.update(rounds=list(BOW_TUBE), stuff="light", flatten=0.35)
        for k in ("lift", "roll", "conform", "applique"):
            e.pop(k, None)
        if e["on"].endswith("body") and isinstance((e.get("at") or {}).get("round"), (int, float)):
            e["at"]["round"] = round(e["at"]["round"] + 1.5, 1)      # plumper than the strip: up under the chin
        e.update(across=True, sink=1.5)
        done = True
    return done


def blush(spec) -> bool:
    face = spec.get("face", [])
    eye = next((f for f in face if f.get("type") == "safety_eye" and f.get("on") == "head" and f.get("mirror")), None)
    if eye is None or any(f.get("type") == "blush" for f in face) or _head(spec)[1] is None:
        return False
    spec["colours"].setdefault("blush", "#ff9eb5")
    face.append({"type": "blush", "on": "head", "at": {"round": round(eye["at"]["round"] + 1.7, 2),
                                                       "az": eye["at"]["az"] + 16},
                 "size_mm": round(0.9 * eye["size_mm"], 1), "colour": "blush", "mirror": True, "strength": 0.5})
    return True


STEPS = {"tilt": tilt_head, "smile": smile, "bow": puffy_bow, "blush": blush}


def soften(spec: dict, skip: tuple[str, ...] = ()) -> dict:
    for name, step in STEPS.items():
        if name not in skip:
            step(spec)
    return spec
