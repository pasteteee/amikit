"""Customising a toy in words a person (or a vision model looking at a pet photo) would use: "a dark spot under
the left eye", "white socks", "ears stand up", "a curled tail", "the coat is grey". Each customisation is an edit
op (amikit/edit.py) that rewrites the spec in the engine's own terms - colour zones, patches, rounds, constructions -
so the model is still exactly what the written pattern makes.

Ops (all go through edit.apply, so they mix with the low-level set/add/remove ops):

  {"op": "colour",  "target": T, "colour": C}
        T = all | coat | head | body | muzzle | ears | inner_ears | tail | legs | front_legs | hind_legs | nose |
            eyes | <part id>. `all` = every animal piece in this colour and its markings removed (start a pet from
            a clean coat); `coat` = every piece and zone in the head's colour (the main colour); what it wears keeps
            its own colours (name such a part by its id). `muzzle` on a face
            without one: a cat, a dog, a bear or a mouse gets a small plump one sewn on with its nose and mouth on it,
            any other animal a patch of colour round the nose.
  {"op": "spot",    "colour": C, "near": "eye_L" | "eye_R" | "eyes", "place": around|under|over|outer|inner,
                    "size_mm": [w, h] | d, "offset_mm": [out, up], "wobble": 0.25, "rotate": 0}
  {"op": "spot",    "colour": C, "near": "nose", "place": outer|under|over, "side": "L"|"R", "size": "dot"}
        a mark by the nose: outer = on the upper lip beside the nose (a beauty mark "above the lip").
  {"op": "spot",    "colour": C, "on": <role or part id>, "where": W, ...}
        `method`: yarn (default: stitch-exact colour change in the pieces' rounds) | satin (embroidered over the
        crochet: smooth oval, best under ~14 mm) | felt | auto (satin when small).
        `size`: dot (a mole / freckle: a few satin stitches, kept apart from other spots) | small | medium | large,
        relative to the toy's eyes; instead of size_mm. A spot beside an eye or on the face (cheek, chin, front,
        forehead) stays about the eye's size (larger sizes are capped) and sits tucked against the eye; whiskers
        move out past a face spot instead of crossing it.
        W = top | forehead | back | front | chest | belly | rump | left | right | cheek_L | cheek_R | chin |
            tip | base | middle, or "at": {"round": r, "az": a}. A spot covers every piece it reaches (a patch
            under the eye spreads onto the muzzle), only on the side it is on; `mirror: true` = on both sides.
  {"op": "marking", "kind": K, "colour": C, "amount": 0..1, "side": "L"|"R"|"both"}
        K = blaze | mask | eye_patch | eyebrows | tan_points | socks | front_socks | hind_socks | tail_tip | stripes |
            ear_tips | chest | belly | saddle | spots | muzzle | inner_ears | half_face | collar |
            points | van | calico | bicolor | ticked | marble | rosettes (cat coats: cats.py, _cat_marking)
        (`amount` = how big / how far up, default per kind.)
        A toy has one blaze, chest, belly, bib, saddle, back, tail_tip, pair of ear_tips and set of socks: a new one takes
        the place of the old one, and `amount` 0 only takes it off (no `colour` then).
        blaze: a long drop of crochet sewn on between the eyes, `length` = how far up it goes (1 = to the crown).
        eye_patch: round one eye and up to the ear on its side. half_face: that whole side of the face.
        mask (a dog's): the muzzle in this colour, the eyes in a plain, friendly face; `amount` from 0.7 puts a patch round
            each eye as well. On a white dog it is the coloured head of a spaniel or a hound, both ears in it; a white
            mask is a husky's face.
        spots: `count` from 7 up = round embroidered dots all over (a Dalmatian), fewer (or none given) = large patches
            worked in the other yarn (a cow, a spaniel), more and larger ones with `amount`; `size` small|medium|large or
            `size_mm`, `seed` = another way to strew them, `method`: "sewn" = ovals of crochet sewn on.
        stripes on a cat = a tabby: the forehead, the cheeks, the back and a ringed tail.
        collar = the rounds at the neck (a collie, a Dutch rabbit); a toy in one piece and a sleeper have none to show.
        eyebrows = a dot over each eye. tan_points = a black and tan dog's (Rottweiler): those dots, the muzzle and the paws;
            a muzzle with a colour of its own (a Bernese's white one) keeps it and gets a cheek on either side.
        points = a Siamese's; calico: `colour` and `dark` = its two colours of patches.
  {"op": "ears",    "kind": pointed|upright|round|floppy|long|folded|pendant|button|rose|curl|side|petal|none, "size": 1.0,
                    "length": f, "colour": C, "inner": C, "fresh": false}
        Ears that are of the kind already stay as they are, only their size and colours change; `fresh` makes new ones.
        upright = a French bulldog's: tall, round at the top, open to the front. folded = a pug's or a pig's that tip forward
        (a cat's: a Scottish Fold's), pendant = a spaniel's, floppy on a rabbit = a lop's, side = a goat's, none = no ears to
        be seen (a sloth). long on a rabbit whose own ears stand = the same ears, longer. Ear tips in a colour of their own
        stay on every kind that has a tip.
  {"op": "tail",    "kind": curled|straight|up|stub|long|bob|plume|none, "length": 1.0, "colour": C, "add": true}
        add: sew one on where the style was made without. A tail that comes out at the side of the rump, where the front
        shows it, stays there; a stub and a bobtail are sewn in the middle.
  {"op": "shape",   "target": T, "size": f, "length": f, "width": f}       f = factor (1.2 = 20 % more)
        width of a body: a bigger flat base with the same wall on it. The front paws of a toy that sits stay on the table.
  {"op": "eyes",    "size": f | "size_mm": mm, "colour": C, "side": "L" | "R", "highlight": true}
        `side`: only that eye's colour (odd eyes: one op per eye).
  {"op": "nose",    "colour": C, "size": f}
  {"op": "muzzle",  "length": flat|short|medium|long|very_long | f, "width": f}
        an existing sewn muzzle regrown from its tip: flat = a wide short pad (pug, Persian), long = a tapered
        cone pointing a little down (collie, greyhound), very_long = a horse's snout. A name sets a width to go
        with it; `width` overrides. `shape` with target muzzle and length / width does the same.

  {"op": "hold",    "kind": heart|ball|strawberry|carrot|mushroom|acorn|fish|coffee|sign|knife, "colour": C, "size": f}
        the toy holds the thing before its belly, a paw on each side of it (held.py). It takes the place of what the toy held
        before and of a bow on its chest. Not for a toy without arms, one that lies or stands on four legs, or one so small that
        the thing has no room under its face.

Birds, fish, reptiles and other creatures (in full in the module docs of birds.py, fish.py, reptiles.py and creatures.py). Each
also takes "colour": C and "size": f; every key but the kind may be left out:
  {"op": "beak",    "kind": small|cone|pointed|hooked|owl|duck|long|toucan|puffin|flamingo, "tip": C, "lower": C}
  {"op": "bird",    "wings": folded|long|flipper|stub|spread|none, "tail": fan|feathers|long|duck|penguin|none,
                    "feet": webbed|toes, "tip": C, "bar": C, "tail_colour": C, "tail_tip": C, "feet_colour": C}
        what is left out stays as the toy has it.
  {"op": "crest",   "kind": cockatiel|cockatoo|tuft (one plume)|punk (a cardinal's, swept back)|none}
  {"op": "comb",    "lobes": 3..6}   {"op": "wattle"}      a rooster's
  {"op": "tufts",   "kind": ears (an owl's)|plumes (a crested penguin's), "tip": C}
  {"op": "eye_discs", "kind": round (an owl's)|cheeks (a macaw's)}
  {"op": "fish",    "tail": fan|heart|veil|double|crescent|fluke|none, "dorsal": sail|shark|long|none,
                    "fins": small|long|paddle|none, "mouth": o|smile|none, "gills": true, "tip": C, "belly": C, "bands": C,
                    "grooves": C}      the whole toy becomes a fish, a shark or a whale
  {"op": "shell",   "scute": C, "rim": C, "flippers": true}      a turtle's
  {"op": "spines",  "kind": spikes|plates (a stegosaurus)|sail|ridge (a crocodile)|none, "count": n}
  {"op": "frill",   "edge": C}      a triceratops'
  {"op": "horns",   "kind": three|brow|nose|dragon}
  {"op": "snout",   "kind": croc|lizard|dragon|hippo|rhino, "teeth": true}
  {"op": "smile",   "width": f, "tooth": true}      in place of the nose and the snout
  {"op": "eye_bumps"} a frog's   {"op": "gills"} an axolotl's   {"op": "tentacles", "under": C} an octopus   {"op": "ghost"}
  {"op": "spout"} a whale's   {"op": "dragon_wings"}

Sides: L / R are the TOY's (and the dog's own) left / right - the toy's left eye is on the viewer's RIGHT in a
front photo. Colours: a name already in the spec, a common name (brown, cream, ...) or "#rrggbb"; new hex colours get
a name and a Russian name for the pattern.
"""
from __future__ import annotations
import copy
import json
import re

import numpy as np

from .presets import WORN_NAME, WORN_PRESETS, folds_over, hangs_down

# ------------------------------------------------------------------------------------------------- colours
PALETTE = {   # name: (hex, Russian name) - the yarn shades a maker can buy, used to name a photo's colours
    "black": ("#2b2726", "чёрный"), "charcoal": ("#45403d", "графитовый"), "grey": ("#8a8784", "серый"),
    "silver": ("#b9b7b3", "светло-серый"), "white": ("#f2efe9", "белый"), "cream": ("#eee3cf", "кремовый"),
    "sand": ("#dcc39b", "песочный"), "fawn": ("#c9a06a", "палевый"), "caramel": ("#c4843e", "карамельный"),
    "ginger": ("#d2782f", "рыжий"), "rust": ("#a9532a", "ржаво-рыжий"), "tan": ("#b8834e", "светло-коричневый"),
    "brown": ("#7c4a2a", "коричневый"), "chocolate": ("#4e3022", "шоколадный"), "liver": ("#6a3b2e", "печёночный"),
    "golden": ("#d9a441", "золотистый"), "apricot": ("#e2a06a", "абрикосовый"), "red": ("#b8322b", "красный"),
    "pink": ("#ec9fa8", "розовый"), "nose_pink": ("#d98a8a", "розовый (нос)"), "blue": ("#3b6fb6", "синий"),
    "navy": ("#26355a", "тёмно-синий"), "green": ("#4f8a4b", "зелёный"), "yellow": ("#f1cf47", "жёлтый"),
    "orange": ("#e9822f", "оранжевый"), "purple": ("#7a4f9a", "фиолетовый"), "amber": ("#b8742a", "янтарный"),
    "hazel": ("#8a6a3a", "орехово-карий"), "eye_blue": ("#6fa7d8", "голубой"),
    "light_pink": ("#f6c3cf", "светло-розовый"), "bubblegum": ("#e87c9f", "ярко-розовый"), "peach": ("#f4bd97", "персиковый"),
    "coral": ("#ee8570", "коралловый"), "lemon": ("#f9e38c", "лимонный"), "lime": ("#a4cf78", "салатовый"),
    "mint": ("#a9dcc3", "мятный"), "turquoise": ("#58b9b2", "бирюзовый"), "sky": ("#86b8dd", "голубой"),
    "lavender": ("#c3b1e8", "лавандовый"),
}
OWN_SHADE = {"black": "#151313", "white": "#f6f3ec"}        # these two may be named without a place among a toy's colours


def _hex(c):
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(x * 2 for x in c)
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float)


def _lab(h):
    """Rough CIELAB of a hex colour (sRGB, D65) for 'is it the same yarn' comparisons."""
    rgb = _hex(h) / 255.0
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ rgb / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def colour_name(spec, c):
    """The spec's colour name for C (a name or "#hex"): reuses a spec colour of (nearly) the same shade, else adds
    one named after the nearest yarn shade, with its Russian name for the pattern."""
    from .pattern_text import colour_ru
    cols = spec.setdefault("colours", {})
    if not isinstance(c, str):
        raise ValueError(f"colour {c!r}: give a name or #rrggbb")
    if not c.startswith("#"):
        if c in cols or c in ("black", "white"):
            return c
        key = c.lower().replace(" ", "_")
        if key in PALETTE:
            cols.setdefault(key, PALETTE[key][0])
            _ru(spec, key, PALETTE[key][1])
            return key
        raise ValueError(f"unknown colour {c!r}: use a spec colour ({', '.join(cols)}), a common name or #rrggbb")
    lab = _lab(c)
    # (black yarn is drawn a shade darker than the black of the palette: a toy that wears one needs no second black)
    plain = [(k, v) for k in OWN_SHADE if k not in cols and _names(spec, k) for v in (OWN_SHADE[k], PALETTE[k][0])]
    for k, v in (*cols.items(), *plain):
        if isinstance(v, str) and v.startswith("#") and np.linalg.norm(_lab(v) - lab) < 6.0:
            # (a shade that only waits in the list and is no colour's name, "flower1", says nothing in a pattern)
            if k in PALETTE or colour_ru(k) or _names(spec, k):
                return k
    off = {k: float(np.linalg.norm(_lab(v[0]) - lab)) for k, v in PALETTE.items()}
    best = min(off, key=off.get)
    # (the name taken by another shade: the next one that fits, charcoal beside black, before "black2")
    taken = {*cols, *(k for k, _ in plain)}
    free = [k for k in sorted(off, key=off.get) if k not in taken and off[k] < off[best] + 8.0]
    name, j = (free or [best])[0], 2
    while name in taken:
        name = f"{best}{j}"; j += 1
    cols[name] = c.lower()
    _ru(spec, name, PALETTE[name if name in PALETTE else best][1])
    return name


def _names(node, colour) -> bool:
    """Is a colour named anywhere in a spec? (Black and white are, without a place among its `colours`.)"""
    if isinstance(node, dict):
        return any(_names(v, colour) for v in node.values())
    return node == colour if isinstance(node, str) else isinstance(node, (list, tuple)) and any(_names(v, colour) for v in node)


def _ru(spec, name, ru):
    from .pattern_text import colour_ru
    if name in spec.get("colour_names_ru", {}) or colour_ru(name):
        return
    spec.setdefault("colour_names_ru", {})[name] = ru


# --------------------------------------------------------------------------------------------- roles
ROLE_RULES = [  # (role, substrings) - first match wins
    ("inner_ear", ("inner_ear", "innerear", "ear_inner", "ear_lining")),
    ("ear", ("ear",)),
    ("muzzle", ("muzzle", "snout", "mouth_piece")),
    ("head", ("head",)),
    ("body", ("body", "torso")),
    ("tail", ("tail",)),
    ("front_leg", ("front_leg", "front_paw", "arm", "hand", "foreleg")),
    ("haunch", ("haunch", "thigh")),
    ("hind_leg", ("hind_leg", "hind_foot", "hind_paw", "back_leg", "leg", "foot", "feet", "paw")),
    ("wing", ("wing",)),                   # a bird's wings (birds.py); a beak has no role: `colour all` keeps it
    ("body", ("tube",)),        # a finger puppet's head-and-body tube takes the coat
    ("fin", ("caudal", "dorsal", "pectoral")),   # a fish's fins (fish.py)
]
TARGETS = {
    "ears": ["ear"], "ear": ["ear"], "inner_ears": ["inner_ear"], "head": ["head"], "body": ["body"],
    "muzzle": ["muzzle"], "snout": ["muzzle"], "tail": ["tail"], "legs": ["front_leg", "hind_leg", "haunch"],
    "paws": ["front_leg", "hind_leg"], "front_legs": ["front_leg"], "arms": ["front_leg"],
    "hind_legs": ["hind_leg", "haunch"],
}


# "ear" only as a word of the id (ear, ear2, ear_L, left_ear): a pocket toy's heart, a farm beard or a pear is no ear
_EAR_WORD = re.compile(r"(?<![a-z])ears?[lr]?(?![a-z])")


def role_of(pid):
    s = pid.lower().replace("handle", "")          # a cup's handle is not a hand
    if any(w in s for w in ("button", "hood", "costume")) or WORN_NAME.search(s):
        return None                                # nor is the button of a jointed arm an arm, a hood's ear the wearer's
    for role, keys in ROLE_RULES:
        if any(k in s for k in keys) and (role != "ear" or _EAR_WORD.search(s)):
            return role
    return None


def is_worn(p):
    """Whether a part is something the toy wears or holds, not a piece of the animal: its colours and ears are its own."""
    return p.get("layer") in ("accessory", "clothing") or p.get("preset") in WORN_PRESETS


def roles(spec):
    out = {}
    for p in spec.get("parts", []):
        r = None if is_worn(p) else role_of(p["id"])
        if r:
            out.setdefault(r, []).append(p["id"])
    return out


def _parts(spec, target):
    """Part ids for a target word, a role or a part id."""
    ids = {p["id"] for p in spec["parts"]}
    if target in ids:
        return [target]
    rs = roles(spec)
    want = TARGETS.get(target, [target])
    got = [pid for r in want for pid in rs.get(r, [])] or (rs.get("wing", []) if want == ["front_leg"] else [])      # (a bird's)
    if not got:
        raise ValueError(f"no piece for {target!r} (pieces: {', '.join(sorted(ids))})")
    return got


def _part(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


def _entries(spec, pid):
    return [e for e in spec.get("assembly", []) if e["part"] == pid]


def _eyes(spec):
    out = []
    for f in spec.get("face", []):
        if f.get("type") in ("safety_eye", "eye") or (f.get("type") == "satin" and f.get("role") == "eye"):
            out.append(f)
    return out


def _eye_d(spec):
    e = _eyes(spec)
    if not e:
        return 10.0
    f = e[0]
    return float(f.get("size_mm", f.get("width_mm", 10.0)) if not isinstance(f.get("size_mm"), list)
                 else f["size_mm"][0])


# ------------------------------------------------------------------------------------- built toy (cached)
_TOY = {}


def _toy(spec):
    """The placed toy for geometry questions (where is the top of the head, which piece is under this point).
    Colours do not move anything, so the toy is kept when only they change: many spots in a row cost one build. Its pieces
    are worked in the spec's own colours all the same (new spots keep clear of a coat that has their colour already)."""
    from .presets import expand
    from .toy import Toy
    geo = {"parts": [{k: v for k, v in p.items() if k not in ("colours", "colour")} for p in spec["parts"]],
           "assembly": spec.get("assembly"), "yarn": spec.get("yarn")}
    key = json.dumps(geo, sort_keys=True, ensure_ascii=False)
    if key not in _TOY:
        _TOY.clear()
        clean = {k: v for k, v in spec.items() if not k.startswith("_")}
        _TOY[key] = Toy(expand(clean))
    toy = _TOY[key]
    toy.spec["face"] = copy.deepcopy(spec.get("face", []))      # eyes may have moved
    plain = {p["id"]: p for p in spec["parts"] if "rounds" in p and "preset" not in p}
    for piece in (i.p for i in toy.inst.values() if i.p.id in plain):
        piece.colour, piece.zones = plain[piece.id].get("colour", "main"), plain[piece.id].get("colours", [])
    return toy


def settle_curls(spec):
    """A curled tail that would go into the body is turned out of it each time the toy is put together (Toy._unbury_bent).
    Written into the spec, the way it ends up is where every later build starts, with nothing left to correct."""
    bends = {pid: _part(spec, pid).get("bend") for pid in roles(spec).get("tail", [])}
    bent = [pid for pid, b in bends.items() if b and not b.get("drape")]
    if not bent:
        return
    try:
        turned = {e["name"]: e for e in _toy(spec).entries if e.get("_turned")}
    except Exception:       # noqa: BLE001 - a refinement: a toy that cannot be put together says so when it is built
        return
    for pid in bent:
        for e in _entries(spec, pid):
            way = turned.get(e.get("name", pid))
            if way:
                e.pop("bend_toward", None)
                e.update({k: copy.deepcopy(way[k]) for k in ("at", "dir", "bend_toward") if k in way})


DIRS = {"top": (0, 1, 0), "forehead": (0, 0.8, 1), "front": (0, 0, 1), "chest": (0, 0.45, 1),
        "belly": (0, -0.5, 1), "back": (0, 0.35, -1), "low_back": (0, -0.1, -1), "rump": (0, -0.4, -1), "bottom": (0, -1, 0),
        "left": (1, 0, 0), "right": (-1, 0, 0), "chin": (0, -0.8, 1), "cheek_L": (0.8, -0.3, 1),
        "cheek_R": (-0.8, -0.3, 1), "nape": (0, 0.5, -1)}


def surface_place(spec, pid, where):
    """(round, az) on piece `pid` for a region word: the stitch whose position looks most along the region's world
    direction (top = highest, back = rearmost, ...); tip / base / middle = along the piece (round 1 is the tip of
    a tail, an ear or a paw)."""
    toy = _toy(spec)
    names = [n for n, i in toy.inst.items() if i.p.id == pid]
    if not names:
        raise ValueError(f"piece {pid!r} is not placed")
    inst = toy.inst[names[0]]                      # the left copy of a pair (the spot side is set by the op)
    N = inst.p.N
    if where in ("tip", "base", "middle", "start", "end"):
        r = {"tip": 1.5, "start": 1.5, "base": N - 0.5, "end": N - 0.5, "middle": N / 2}[where]
        return {"round": round(r, 1), "az": 0}
    if where not in DIRS:
        raise ValueError(f"unknown place {where!r} ({', '.join(list(DIRS) + ['tip', 'base', 'middle'])})")
    d = np.array(DIRS[where], float); d /= np.linalg.norm(d)
    t = np.linspace(0.6, inst.p.M - 0.2, 60)
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    T, TH = np.meshgrid(t, th, indexing="ij")
    P = inst.base(T, TH)
    ctr = P.reshape(-1, 3).mean(0)
    s = (P - ctr) @ d
    # (a head sunk in a body bends its last rounds back: their outside looks into the toy, and no patch lies there)
    bent = np.einsum("ijk,ijk->ij", inst.base_normal(T, TH), inst.base_normal(T, TH, with_corr=False)) < 0.5
    bent = (np.abs(t[:, None] - t) <= 1.0) @ bent
    if not bent.all():
        s = np.where(bent, -np.inf, s)
    k = np.unravel_index(int(np.argmax(s)), s.shape)
    az = float((inst.az_of_theta(TH[k]) + 180) % 360 - 180)
    if inst.mirror:
        az = -az
    if abs(d[0]) < 1e-9:        # a place on the middle line (chin, forehead, chest, back): exactly on it
        # (az 0 is the front of a piece that stands, the top of one that lies)
        ahead = inst.point(0.5 * N, 0.0)[0] - inst.point(0.5 * N, 180.0)[0]
        az = 0.0 if d[1 if abs(ahead[1]) > abs(ahead[2]) else 2] >= 0 else 180.0
    return {"round": round(float(T[k]) + 0.5, 1), "az": round(az, 1)}


# on a toy in one piece that lies down the head is the end its face is on: a share of its rounds, degrees from its top
LYING_HEAD = {"top": (0.74, 0.0), "forehead": (0.86, 0.0), "nape": (0.56, 0.0), "left": (0.70, 62.0),
              "right": (0.70, -62.0)}


def _beside_the_eyes(spec, pid, at):
    """This place on the side of a toy in one piece, moved up to the eyes when it is far under them."""
    from .coats import face_frame
    try:
        host, er, eaz, *_ = face_frame(spec)
    except ValueError:
        return at
    if host != pid:
        return at
    inst = next(i for i in _toy(spec).inst.values() if i.p.id == pid)
    eye = inst.point(er, eaz)[0]
    if inst.point(at["round"], at["az"])[0][1] > eye[1] - 0.5 * abs(eye[0]):
        return at
    rows = np.arange(1.0, inst.p.N + 0.1, 0.5)
    high = [inst.point(r, at["az"])[0][1] for r in rows]
    return dict(at, round=float(rows[int(np.argmin(np.abs(np.array(high) - eye[1])))]))


def head_place(spec, pid, where):
    """`surface_place` for what sits on a head: a loaf's crown is over its eyes, not the middle of its back, and the sides
    of a tall ghost's head are beside its eyes, not half way down, where its arms are."""
    rs = roles(spec)
    alone = not rs.get("head") and pid in rs.get("body", []) and not flat_face(spec)
    if where not in LYING_HEAD or not alone or not lying(spec):
        at = surface_place(spec, pid, where)
        return _beside_the_eyes(spec, pid, at) if alone and where in ("left", "right") else at
    from .rounds import counts
    share, az = LYING_HEAD[where]
    return {"round": round(share * len(counts(_part(spec, pid)["rounds"])), 1), "az": az}


def _size_of(spec, pid):
    """(width, length) of a placed piece in mm."""
    toy = _toy(spec)
    inst = next(i for i in toy.inst.values() if i.p.id == pid)
    return 2 * float(inst.p.rb.max() + inst.p.oval / 2), float(inst.p.zb.max() - inst.p.zb.min())


# --------------------------------------------------------------------------------------------- patches
def _spot_name(spec):
    """A name for a new mark that no patch and no embroidered spot of the toy has (marks can go: counting them named a dog's
    cheek like the dot over its eye)."""
    marks = spec.get("face", []) + [z for p in spec["parts"] for z in p.get("colours", [])]
    used = {str(x.get("id", "")) for x in marks}
    return next(name for name in (f"spot{k}" for k in range(1, len(marks) + 2)) if name not in used)


def _add_patch(spec, pz, colour, parts=None, name=None):
    """Add a world-placed patch zone to every candidate piece; prune() later drops the ones it misses."""
    cname = colour_name(spec, colour)
    zid = name or _spot_name(spec)
    pz = dict(pz, exact=True)
    cands = parts or [p["id"] for p in spec["parts"] if "rounds" in p and not p.get("motif")
                      and role_of(p["id"]) not in ("inner_ear",)]
    for pid in cands:
        _part(spec, pid).setdefault("colours", []).append({"patch": copy.deepcopy(pz), "colour": cname,
                                                           "id": zid})
    spec.setdefault("_pending_prune", []).append(zid)
    return zid


def prune(spec):
    """Drop patch zones (added by spot/marking ops) from the pieces where they take no stitch."""
    ids = set(spec.pop("_pending_prune", []))
    optional = set(spec.pop("_optional_prune", []))     # scattered coat spots: one that misses is just dropped
    if not ids:
        return spec
    from .presets import expand
    from .toy import Toy
    toy = Toy(expand(spec))
    zones = {z["id"]: z for p in spec["parts"] for z in p.get("colours", []) if z.get("id") in ids}
    used = {}
    for name, inst in toy.inst.items():
        p = inst.p
        for z in p.zones:
            if z.get("id") not in ids:
                continue
            hit = False
            for i, n in enumerate(p.counts, 1):
                from .piece import LEAN
                th = 2 * np.pi * (np.arange(n) + 0.5 - LEAN * (i - 0.5)) / n
                if toy._patch_mask(inst, i, n, th, z["patch"]).any():
                    hit = True
                    break
            if hit:
                used.setdefault(z["id"], set()).add(p.id)
    for p in spec["parts"]:
        if "colours" in p:
            p["colours"] = [z for z in p["colours"] if z.get("id") not in ids or p["id"] in used.get(z["id"], ())]
            if not p["colours"]:
                del p["colours"]
    missing = sorted(zid for zid in ids - set(used) - optional if not _between_stitches(spec, zones.get(zid)))
    if missing:
        raise ValueError(f"the spot(s) {missing} land on no piece: move them onto the toy")
    return spec


def _between_stitches(spec, zone):
    """A patch on the toy that is too small to hold a stitch is embroidered where it is. False: it is not on the toy, or not small."""
    size = (zone or {}).get("patch", {}).get("size_mm")
    if size is None:
        return False
    w, h = (size, size) if np.isscalar(size) else size
    if max(w, h) > SMALL_SPOT:
        return False
    try:
        _sewn_spot(spec, zone["patch"], {"colour": zone["colour"]}, w, h, "satin")
    except ValueError:
        return False
    return True


def _eyeball(spec, side):
    """The entry of the eyeball that the eye of a side is sewn on (an ugly-cute animal's); None for an eye on the face itself."""
    from .coats import _on_face
    named = {e.get("name", e["part"]): e["part"] for e in spec.get("assembly", [])}
    for f in _eyes(spec):
        ball = named.get(f.get("on"), f.get("on"))
        if "at" not in f or _on_face(spec, f)[0] == ball:
            continue
        for e in _entries(spec, ball):
            if e.get("mirror") or (float(e["at"].get("az", 0.0)) >= 0) == (side == "L"):
                return e
    return None


SMALL_SPOT = 14             # mm: up to this a spot is embroidered rather than worked in (`method` auto)


def _spot(spec, op, name=None):
    d = _eye_d(spec)
    pz = {}
    near = op.get("near")
    if near in ("nose", "mouth", "lip"):
        return _spot_by_nose(spec, op, d)
    if near:
        m = re.fullmatch(r"eye_?([LRlr])?|eyes", near)
        if not m:
            raise ValueError(f"near: eye_L, eye_R or eyes (got {near!r})")
        side = (m.group(1) or "L").upper()
        ball = _eyeball(spec, side)
        if ball is None:
            pz["eye"] = side
        else:                       # (beside the whole eyeball, on the face it is sewn to)
            az = abs(float(ball["at"].get("az", 0.0)))
            pz.update(on=ball["on"], at={"round": ball["at"]["round"], "az": az if side == "L" else -az})
            d = _size_of(spec, ball["part"])[0]
        if near == "eyes":
            pz["mirror"] = True
        place = op.get("place", "around")
        size = _size_word(op, d) or op.get("size_mm") or ([2.3 * d, 2.1 * d] if place == "around" else
                                                           [1.0 * d, 0.75 * d])
        w, h = (size, size) if np.isscalar(size) else size
        # a mark beside an eye stays the eye's size: bigger it slides down the cheek into a blob at the mouth
        cw, ch = (2.6 * d, 2.4 * d) if place == "around" else (1.2 * d, 0.9 * d)
        w, h = min(float(w), cw), min(float(h), ch)
        r = max([d] + [float(f.get("white_mm") or 0.0) for f in _eyes(spec)]) / 2        # (with the felt round it)
        # tucked against the eye (the eye overlaps its edge a little), not a spot's height away from it; beside a closed eye
        # it leaves the whole line clear
        from . import coats
        lid = coats.lid_width(spec)
        x = r + 0.3 * w if lid is None else 0.5 * lid + 0.5 * w + 0.5
        off = {"around": [0, 0], "under": [0, -(r + 0.25 * h)], "over": [0, r + 0.25 * h],
               "outer": [x, 0], "inner": [-x, 0]}.get(place)
        if off is None:
            raise ValueError(f"place: around, under, over, outer, inner (got {place!r})")
        o2 = op.get("offset_mm", [0, 0])
        pz["offset_mm"] = [round(off[0] + o2[0], 1), round(off[1] + o2[1], 1)]
    else:
        on = op.get("on", "body")
        if "on" not in op and op.get("where") in FACE_WHERE:
            try:                    # a chin / cheek / forehead mark goes on the piece with the face
                from . import coats
                on = coats.face_frame(spec)[0]
            except ValueError:
                pass
        pid = _parts(spec, on)[0]
        side = str(op.get("side", "L")).upper()[:1]
        if "at" in op:
            at = dict(op["at"])
        else:
            at = surface_place(spec, pid, op.get("where", "top"))
        if side == "R":
            at["az"] = -at.get("az", 0)
        W, L = _size_of(spec, pid)
        face = op.get("where") in FACE_WHERE and any(e.get("on") == pid for e in _eyes(spec))
        size = _size_word(op, d) or op.get("size_mm") or ([round(d, 1), round(0.8 * d, 1)] if face else
                                                          [round(0.45 * W, 1), round(0.4 * W, 1)])
        w, h = (size, size) if np.isscalar(size) else size
        if face:        # a mark on the face is a feature's size, not a patch the size of the head
            w, h = min(float(w), 1.6 * d), min(float(h), 1.4 * d)
        pz.update(on=pid, at=at)
        if side == "R":
            pz["anchor_side"] = "R"
        if op.get("offset_mm"):
            pz["offset_mm"] = list(op["offset_mm"])
        if op.get("mirror"):
            pz["mirror"] = True
    pz["size_mm"] = [round(float(w), 1), round(float(h), 1)]
    if op.get("rotate"):
        pz["rotate"] = float(op["rotate"])
    wob = float(op.get("wobble", 0.2))
    method = op.get("method", "yarn")
    if op.get("size") == "dot":
        method = "satin"            # a mole / freckle is a few embroidered stitches
    if method == "auto":
        method = "satin" if max(w, h) <= SMALL_SPOT else "yarn"
    seat = ball["on"] if near and ball else None
    if method in ("satin", "felt"):
        return _sewn_spot(spec, pz, op, w, h, method, seat)
    if method != "yarn":
        raise ValueError(f"method: yarn (colour change), satin (embroidered), felt or auto (got {method!r})")
    if wob:
        pz["wobble"] = wob
        pz["seed"] = int(op.get("seed", 1 + len(json.dumps(spec)) % 97))
    zid = _add_patch(spec, pz, op["colour"], op.get("parts") or seat and [seat], name)
    try:
        on, at = _centre_on(spec, pz, w, h, on=seat)
        _clear_whiskers(spec, on, at, w, h, bool(pz.get("mirror")))
    except ValueError:
        pass
    return zid


def _sewn_spot(spec, pz, op, w, h, method, seat=None):
    """A spot embroidered in satin stitch (or a felt piece glued/sewn on) instead of a colour change: smooth
    round edges, good for small spots, brows and dots. Placed on the piece nearest to the spot's centre, or on `seat`."""
    toy = _toy(spec)
    inst0 = next(iter(toy.inst.values()))
    flips = (False, True) if pz.get("mirror") else (False,)
    cname = colour_name(spec, op["colour"])
    made = []
    for flip in flips[:1]:
        name, at = _centre_on(spec, pz, w, h, flip, seat)
        if op.get("size") == "dot" or max(w, h) <= 0.5 * _eye_d(spec):
            at = _keep_apart(spec, name, at, w, h)
        on = name
        item = {"type": "satin" if method == "satin" else "felt", "on": on, "at": at, "colour": cname,
                "id": _spot_name(spec)}
        if method == "satin":
            item.update(width_mm=round(w, 1), height_mm=round(h, 1), shape="oval", thickness_mm=1.4)
        else:
            item.update(size_mm=[round(w, 1), round(h, 1)])
        if op.get("rotate"):
            item["rotate"] = float(op["rotate"])
        if op.get("lift_mm"):           # stitched over another spot (a rosette's centre)
            item["lift_mm"] = float(op["lift_mm"])
        if pz.get("mirror"):
            item["mirror"] = True
        spec.setdefault("face", []).append(item)
        made.append(item["id"])
        _clear_whiskers(spec, name, at, w, h, bool(pz.get("mirror")))
    return made[0]


MASK_TILT = -25.0


def _pied_head(spec, colour, d):
    """The coloured head of a white dog (a Cavalier, a Papillon, a Shih Tzu, a hound): from the crown down to just under the
    eyes, with a blaze of the coat between them."""
    from . import coats
    from .rounds import counts
    host, er, _, down, *_ = coats.face_frame(spec)
    p = _part(spec, host)
    coat = p.get("colour", "main")
    p["colours"] = [z for z in p.get("colours", []) if z.get("id") != "mask"]
    if host in roles(spec).get("body", []) and lying(spec):
        from .facemap import Face
        face = Face(spec)
        out, under = max(2.1, face.side / face.u), 0.75 * d / face.u
        face.paint("mask", colour, [(0, -2.4), (1.2, -2.4), (2.0, -1.7), (out, -0.6), (out, 0.8 * under), (1.6, under),
                                    (0.8, under), (0, under)])
        face.done()
    else:
        N = len(counts(p["rounds"]))
        edge = int(round(er + down * (0.75 * d / float(spec.get("yarn", {}).get("round_mm", 3.6)) + 0.3)))
        p["colours"].append({"rounds": [1, edge] if down > 0 else [edge, N], "colour": colour, "id": "mask"})
    coats.blaze(spec, {"colour": coat, "muzzle": False})


def _dog_mask(spec, op, c, a, d):
    """A dog's mask. On a white dog (a Cavalier, a Papillon, a Shih Tzu, a hound) it is the coloured head: _pied_head. On any
    other (a pug, a Shepherd, a mastiff, a Malinois) the muzzle in the dark colour and the eyes in a plain, friendly face;
    `amount` from 0.7 (or `method` yarn | felt) puts a patch round each eye as well, with the coat showing between the
    two - not one band across the face. `amount` 0..1 = patch size; 0.85 and up lets them meet over the bridge of the nose.
    Patches only a few stitches wide are felt teardrops, put on under the eyes (a colour change that narrow turns
    into steps); `method` yarn | felt overrides. A dark mask round dark eyes puts a white felt rim under each eye so the eyes still read
    (`eye_rim: false` keeps them plain). A dog that sleeps has no patches round its closed eyes."""
    from . import coats
    eyes = [f for f in _eyes(spec) if "at" in f and f.get("type") in ("safety_eye", "eye")]
    dog = is_dog(spec)
    asleep = dog and not eyes and bool(coats.eye_items(spec))
    if not eyes and not asleep:
        raise ValueError("this toy has no eyes to place the mask by")
    if not 0 <= a <= 1:
        raise ValueError("mask amount is 0..1")
    cname = colour_name(spec, c)
    host = coats.face_frame(spec)[0] if asleep else eyes[0]["on"]
    if dog and "method" not in op and a > 0:
        lab = _lab(coats._hex(spec, _part(spec, host).get("colour", "main")))
        if lab[0] > 75 and np.hypot(lab[1], lab[2]) < 9 and coats.lightness(spec, cname) < lab[0] - 15:
            return _pied_head(spec, cname, d)
    for pid in roles(spec).get("muzzle", []):
        _part(spec, pid)["colour"] = cname
    if a == 0 or asleep or (dog and a < 0.7 and "method" not in op):
        if dog and not roles(spec).get("muzzle"):
            _new_muzzle(spec, {"colour": c})
        return None
    er, eaz = _eye_rounds(spec)
    try:
        sep = float(np.linalg.norm(_world(spec, host, {"round": er, "az": eaz})
                                   - _world(spec, host, {"round": er, "az": -eaz})))
    except Exception:       # noqa: BLE001 - geometry is a refinement; fall back to the eye size
        sep = 3.0 * d
    w, h = d * (1.3 + 0.7 * a), d * (1.45 + 0.6 * a)
    # (a drop that points in at the nose is a bird's or a bandit's: a dog's patch droops at its outer side, a kind eye)
    lean_in, lean_down = (-0.1 * d if dog else 0.12 * d), 0.22 * d
    join = a >= 0.85
    if not join:            # a strip of coat between the patches (the patch leans in by lean_in each side)
        w = max(1.2 * d, min(w, sep - 2 * lean_in - 0.3 * d))
    stitch = float(spec.get("yarn", {}).get("stitch_mm", 4.0))
    method = op.get("method") or ("yarn" if w / stitch >= 9 else "felt")
    if method not in ("yarn", "felt"):
        raise ValueError(f"mask method: yarn or felt (got {method!r})")
    spot = {"near": "eyes", "place": "around", "colour": c, "size_mm": [round(w, 1), round(h, 1)],
            "offset_mm": [round(-lean_in, 1), round(-lean_down, 1)], "method": method}
    if method == "felt":
        spot["rotate"] = MASK_TILT               # the drop's point leans down and in, towards the muzzle
    else:
        spot.update(wobble=0.08, seed=5)
    made = _spot(spec, spot)
    if method == "felt":
        for f in spec["face"]:
            if f.get("id") == made:
                f["shape"] = "oval" if dog else "teardrop"
    if op.get("eye_rim", True) and _low_contrast(spec, cname, eyes):
        for f in eyes:
            if not f.get("white_mm") and f.get("type") == "safety_eye":
                ed = float(f.get("size_mm", d) if np.isscalar(f.get("size_mm", d)) else f["size_mm"][0])
                f["white_mm"] = round(ed + max(1.6, 0.2 * ed), 1)
    return made


def _low_contrast(spec, cname, eyes):
    """A dark mask round dark eyes: the bead would vanish into the patch."""
    hexes = {**spec.get("colours", {}), **OWN_SHADE}
    try:
        mask_l = _lab(hexes.get(cname, cname if str(cname).startswith("#") else "#808080"))[0]
    except (ValueError, TypeError):
        return False
    for f in eyes:
        eye = f.get("iris") or f.get("colour") or "black"
        eye_hex = hexes.get(eye) or PALETTE.get(eye, (eye if str(eye).startswith("#") else "#151313",))[0]
        if mask_l < 40 and abs(_lab(eye_hex)[0] - mask_l) < 25:
            return True
    return False


def _nose(spec):
    for f in spec.get("face", []):
        if "at" in f and (f.get("type") == "safety_nose" or f.get("id") == "nose" or f.get("role") == "nose"):
            return f
    raise ValueError("this toy has no nose to place the mark by")


def _spot_by_nose(spec, op, d):
    """A mark by the nose: place outer (on the upper lip / whisker pad beside the nose: a beauty mark "above the
    lip"), under (between the nose and the mouth's corners, lower), over (the bridge above the nose). Embroidered."""
    nose = _nose(spec)
    toy = _toy(spec)
    name = next((n for n, i in toy.inst.items() if n == nose["on"] or i.p.id == nose["on"]), None)
    if name is None:
        raise ValueError("the nose's piece is not placed")
    inst = toy.inst[name]
    r0, a0 = float(nose["at"]["round"]), float(nose["at"].get("az", 0))
    cnt = inst.p.counts[max(0, min(len(inst.p.counts) - 1, int(round(r0)) - 1))]
    deg_mm = 360.0 / (cnt * float(inst.p.w))
    rnd_mm = 1.0 / float(inst.p.h)
    sz = nose.get("size_mm") or [nose.get("width_mm", 7), nose.get("height_mm", 5)]
    nw, nh = (sz, sz) if np.isscalar(sz) else sz
    size = _size_word(op, d) or op.get("size_mm") or [max(3.0, 0.3 * d)] * 2
    w, h = (size, size) if np.isscalar(size) else size
    w, h = min(float(w), 1.0 * d), min(float(h), 1.0 * d)
    sg = -1.0 if str(op.get("side", "L")).upper()[:1] == "R" else 1.0
    place = op.get("place", "outer")
    if place == "outer":
        at = {"round": r0 + 0.6, "az": a0 + sg * (nw / 2 + 2.5 + w / 2) * deg_mm}
    elif place == "under":
        at = {"round": r0 + (nh / 2 + 3.0 + h / 2) * rnd_mm, "az": a0 + sg * (w / 2 + 2.0) * deg_mm}
    elif place == "over":
        at = {"round": r0 - (nh / 2 + 2.0 + h / 2) * rnd_mm, "az": a0}
    else:
        raise ValueError(f"place by the nose: outer, under, over (got {place!r})")
    at = {"round": round(at["round"], 2), "az": round(at["az"], 1)}
    at = _keep_apart(spec, name, at, w, h)
    item = {"type": "satin", "on": name, "at": at, "colour": colour_name(spec, op["colour"]), "id": _spot_name(spec),
            "width_mm": round(w, 1), "height_mm": round(h, 1), "shape": "oval", "thickness_mm": 1.4}
    spec.setdefault("face", []).append(item)
    _clear_whiskers(spec, name, at, w, h)
    return item["id"]


FACE_WHERE = ("cheek_L", "cheek_R", "chin", "front", "forehead")
SIZE_WORDS = {"dot": 0.3, "small": 0.7, "medium": 1.0, "large": 1.4}     # x the eye's size


def _size_word(op, d):
    """size_mm for "size": dot (a mole, a freckle) | small | medium | large, relative to the toy's eyes."""
    k = SIZE_WORDS.get(str(op.get("size", "")).lower())
    if k is None:
        return None
    v = max(3.0, k * d) if k < 0.5 else k * d
    return [round(v, 1), round(v if k < 0.5 else 0.85 * v, 1)]


def _centre_on(spec, pz, w, h, flip=False, on=None):
    """(piece instance name, {round, az}) of a spot's centre: the piece nearest to it, or the piece `on`. A mark by an eye is on
    the face, however close an ear hangs (one dot over a Doberman's eyes was on its ear)."""
    toy = _toy(spec)
    inst0 = next(iter(toy.inst.values()))
    c, nrm, _, _, _ = toy.patch_frame(inst0, dict(pz, exact=True), flip)
    best = None
    skip = (None, "inner_ear", "ear") if "eye" in pz else (None, "inner_ear")
    for name, inst in toy.inst.items():
        if role_of(inst.p.id) in skip or inst.app is not None or on not in (None, inst.p.id):
            continue
        t = np.linspace(0.3, inst.p.M - 0.1, 40)
        th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        T, TH = np.meshgrid(t, th, indexing="ij")
        dd = float(np.linalg.norm(inst.base(T, TH) - c, axis=-1).min())
        if best is None or dd < best[0]:
            best = (dd, name, inst)
    if best is None or best[0] > 0.5 * max(w, h) + 3:
        raise ValueError("the spot's centre is off the toy")
    _, name, inst = best
    return name, toy._locate_on(inst, c)


def _world(spec, name, at):
    inst = _toy(spec).inst[name]
    P, _ = inst.point(float(at["round"]), float(at.get("az", 0)))
    return np.asarray(P, float)


def _inside(P, C, w, h, margin=0.0):
    """P inside the spot (centre C, w across, h up) seen from the front, grown by margin mm."""
    dy = float(P[1] - C[1])
    dx = float(np.hypot(P[0] - C[0], P[2] - C[2]))
    return (dx / (w / 2 + margin)) ** 2 + (dy / (h / 2 + margin)) ** 2 < 1.0


def _face_marks(spec, name):
    """What is already on piece `name`'s face (eyes, nose, spots, the stitch points of mouth and whisker lines):
    [(centre, w, h)], mirrored items on both sides."""
    out = []
    for f in spec.get("face", []):
        if f.get("on") != name:
            continue
        sides = (1, -1) if f.get("mirror") else (1,)
        if f.get("type") == "stitch" and f.get("points"):
            t = float(f.get("thickness_mm", 1.0)) + 1.0
            for sg in sides:
                for rd, az in f["points"]:
                    out.append((_world(spec, name, {"round": rd, "az": sg * az}), t, t))
            continue
        if "at" not in f:
            continue
        sz = f.get("size_mm") or [4, 4]
        sz = [sz, sz] if np.isscalar(sz) else sz
        w = float(f.get("width_mm", sz[0]))
        h = float(f.get("height_mm", sz[-1]))
        for sg in sides:
            out.append((_world(spec, name, dict(f["at"], az=sg * float(f["at"].get("az", 0)))), w, h))
    return out


def _keep_apart(spec, name, at, w, h, gap=1.5):
    """A small dot (a mole) that lands on another spot moves out of it, so it reads as its own mark."""
    at = dict(at)
    marks = _face_marks(spec, name)
    for _ in range(16):
        P = _world(spec, name, at)
        hit = next(((C, cw, ch) for C, cw, ch in marks
                    if _inside(P, C, cw, ch, margin=max(w, h) / 2 + gap)), None)
        if hit is None:
            break
        C = hit[0]
        up = 1.0 if P[1] >= C[1] else -1.0
        side = 1.0 if float(at.get("az", 0)) >= 0 else -1.0
        horiz = abs(float(P[1] - C[1])) < 0.3 * hit[2]
        if horiz:
            at["az"] = round(float(at.get("az", 0)) + 3.0 * side, 1)
        else:
            at["round"] = round(float(at["round"]) - 0.5 * up, 2)     # rounds count down the face (head top-down)
    return at


def _whiskers(spec, name):
    """The thin stitch lines below the eyes on piece `name` (whiskers)."""
    eyes = [e for e in _eyes(spec) if e.get("on") == name or name.startswith(str(e.get("on")))]
    er = min((float(e["at"]["round"]) for e in eyes if "at" in e), default=None)
    out = []
    for f in spec.get("face", []):
        if f.get("type") != "stitch" or f.get("on") != name or not f.get("points"):
            continue
        thin = float(f.get("thickness_mm", 1.0)) <= 0.9
        if "whisker" in str(f.get("id", "")) or (thin and f.get("mirror") and er is not None
                                                 and min(p[0] for p in f["points"]) >= er):
            out.append(f)
    return out


def _clear_whiskers(spec, name, at, w, h, mirror=False):
    """Whiskers never cross a face spot: lines that start inside it move out past its edge (both sides alike)."""
    C = _world(spec, name, at)
    Cs = [C]
    if mirror:
        Cs.append(_world(spec, name, dict(at, az=-float(at.get("az", 0)))))
    for f in _whiskers(spec, name):
        sides = (1, -1) if f.get("mirror") else (1,)

        def crosses(pts):
            for s in sides:
                for rd, az in pts:
                    P = _world(spec, name, {"round": rd, "az": s * az})
                    if any(_inside(P, c, w, h, margin=1.0) for c in Cs):
                        return True
            return False
        pts = [list(p) for p in f["points"]]
        if not crosses(pts):
            continue
        for _ in range(20):
            pts = [[rd, az + (2.0 if az >= 0 else -2.0)] for rd, az in pts]
            if not crosses(pts):
                f["points"] = [[round(rd, 2), round(az, 1)] for rd, az in pts]
                break


# --------------------------------------------------------------------------------------------- rounds edits
def _step_spans(steps):
    from .rounds import counts
    spans, prev = [], 0
    for j in range(len(steps)):
        n = len(counts(steps[:j + 1]))
        spans.append((prev + 1, n))
        prev = n
    return spans


def remap_rounds(spec, pid, fmap):
    """Renumber everything that refers to rounds of piece `pid` (its zones and bend, entries and face items on
    it) through fmap(old_round) -> new_round."""
    p = _part(spec, pid)
    for z in p.get("colours", []):
        if "rounds" in z:
            a, b = z["rounds"]
            z["rounds"] = [max(1, int(round(fmap(a)))), max(1, int(round(fmap(b))))]
        if "round" in z:
            z["round"] = int(round(fmap(z["round"])))
        if "shape" in z:
            z["shape"] = [[round(fmap(r), 2), a] for r, a in z["shape"]]
        if "ellipse" in z:
            rc = z["ellipse"]["center"][0]
            k = fmap(rc + 0.5) - fmap(rc)
            z["ellipse"]["center"][0] = round(fmap(rc), 2)
            z["ellipse"]["radii"][0] = round(z["ellipse"]["radii"][0] * 2 * k, 2)
        if isinstance(z.get("stripes"), dict) and "rounds" in z["stripes"]:
            a, b = z["stripes"]["rounds"]
            z["stripes"]["rounds"] = [max(1, int(round(fmap(a)))), max(1, int(round(fmap(b))))]
        if "spots" in z:
            z["spots"] = [[round(fmap(s[0]), 2), s[1], round(s[2] * 2 * (fmap(s[0] + 0.5) - fmap(s[0])), 2), s[3]]
                          for s in z["spots"]]
    if isinstance(p.get("bend"), dict) and "at" in p["bend"]:
        p["bend"]["at"] = round(fmap(p["bend"]["at"]), 1)
    names = {e.get("name", e["part"]) for e in spec.get("assembly", []) if e["part"] == pid} | {pid}
    for it in spec.get("assembly", []) + spec.get("face", []):
        if it.get("on") in names:
            at = it.get("at", {})
            if isinstance(at.get("round"), (int, float)):
                at["round"] = round(fmap(at["round"]) * 2) / 2
            if "points" in it:
                it["points"] = [[round(fmap(r), 2), a] for r, a in it["points"]]
    for q in spec["parts"]:
        for z in q.get("colours", []):
            pz = z.get("patch")
            if pz and pz.get("on") in names and isinstance(pz.get("at", {}).get("round"), (int, float)):
                pz["at"]["round"] = round(fmap(pz["at"]["round"]), 2)


def change_length(spec, pid, factor):
    """Longer / shorter by adding or removing straight rounds where the piece is already straight (its longest
    run of equal rounds, or right after its widest round)."""
    from .rounds import counts
    p = _part(spec, pid)
    if _reshape_ball(spec, pid, height=factor):
        return
    steps = list(p["rounds"])
    N = len(counts(steps))
    k = int(round((factor - 1.0) * N))
    if k == 0:
        return
    spans = _step_spans(steps)
    evens = [(int(s.split()[1]), j) for j, s in enumerate(steps) if re.fullmatch(r"even \d+", s)]
    if evens:
        K, j = max(evens)
    else:
        c = counts(steps)
        iw = c.index(max(c)) + 1
        j = next(jj for jj, (a, b) in enumerate(spans) if a <= iw <= b)
        steps.insert(j + 1, "even 0")
        spans = _step_spans(steps[:j + 1]) + [(spans[j][1] + 1, spans[j][1])] + spans[j + 1:]
        K, j = 0, j + 1
    newK = max(0, K + k)
    k = newK - K
    if k == 0:
        return
    a = spans[j][0]
    end = a + K - 1
    steps[j] = f"even {newK}"
    if newK == 0:
        steps.pop(j)
    p["rounds"] = steps
    counts(steps)                                    # valid

    def fmap(r):
        r = float(r)
        if r <= a - 0.5 or K == 0 and r <= end + 0.5:
            return r
        if r > end + 0.5:
            return r + k
        return (a - 0.5) + (r - (a - 0.5)) * (newK / max(K, 1e-9))
    remap_rounds(spec, pid, fmap)


def _reshape_ball(spec, pid, width=1.0, height=1.0):
    """A head worked as a ball is worked as a ball again, wider or higher. False when the piece is no ball.

    The face moves as one, by as much as its muzzle (or else its eyes) moves to where the new ball leans as the old one did
    there: on a low, wide head a muzzle at its old height sinks into the brow. The ears go by how the ball leans as well."""
    from .library import resize_ball
    from .profile import solve
    from .rounds import counts
    p, yarn = _part(spec, pid), spec.get("yarn", {})
    new = resize_ball(p["rounds"], width, height)
    if new is None:
        return False

    def shape(steps):
        c = counts(steps)
        r, z = (np.asarray(x, float)[:len(c) + 1] for x in
                solve(c, float(yarn.get("stitch_mm", 4.0)), float(yarn.get("round_mm", 3.6)))[:2])
        lean = np.maximum.accumulate(np.arctan2(-np.diff(r), np.abs(np.diff(z)))) + 1e-9 * np.arange(len(c))
        return np.arange(1, len(c) + 1), lean, float(np.ptp(z))
    (old, old_lean, old_high), (now, now_lean, now_high) = shape(p["rounds"]), shape(new)

    def leaning(q):
        return float(np.interp(np.interp(q, old, old_lean), now_lean, now))
    names = {e.get("name", e["part"]) for e in spec.get("assembly", []) if e["part"] == pid} | {pid}
    seats = [e["at"]["round"] for e in spec.get("assembly", []) if e.get("on") in names and role_of(e["part"]) == "muzzle"
             and isinstance((e.get("at") or {}).get("round"), (int, float))]
    seats = seats or [f["at"]["round"] for f in _eyes(spec) if f.get("on") in names and "at" in f] or [float(old[-1]) / 2]
    face, N = float(np.mean(seats)), len(old)
    top, grown = max(face - N / 3, 2.0), now_high / old_high
    knots = [(1.0, 1.0), (top / 2, leaning(top / 2)), (top, leaning(face) - grown * (face - top)),
             (face, leaning(face)), (float(N), float(len(now)))]
    p["rounds"] = new
    remap_rounds(spec, pid, lambda q: float(np.interp(q, *np.maximum.accumulate(np.array(knots), axis=0).T)))
    return True


def _widen_from_the_base(spec, pid, factor):
    """A piece begun as a flat circle (a step more in every round), wider or narrower: a bigger or smaller circle and the same
    wall on it, its increases and decreases where they were; a top that closes round by round closes the same way. The round
    in back loops at the edge of a body's flat base stays at the edge. False when the piece is made in another way."""
    from .library import counts_to_steps
    from .rounds import counts, expand
    p = _part(spec, pid)
    rounds = expand(p["rounds"])
    c, step = [r.n for r in rounds], rounds[0].n
    base = next((i for i, n in enumerate(c) if n != step * (i + 1)), len(c))           # (its rounds)
    edge = base < len(c) and rounds[base].loop == "blo" and c[base] == c[base - 1]
    if rounds[0].start != "mr" or base < 2 or any(r.loop not in ("both", None, "") for r in rounds[:base] + rounds[base + edge:]):
        return False
    wide = max(2, _half_up(base * factor))
    top = len(c)
    while c[-1] <= 2 * step and top - 2 >= base and c[top - 2] - c[top - 1] == step:
        top -= 1                                                                       # (c[top:] closes the piece)
    wall = [max(step, n + (wide - base) * step) for n in c[base + edge:top]]
    close = list(range((wall or [wide * step])[-1] - step, c[-1] - 1, -step)) if top < len(c) else []
    p["rounds"] = [f"mr {step}", f"inc {step} to {wide * step}", *[f"blo {wide * step}"] * edge,
                   *counts_to_steps([wide * step] + wall + close)[1:]]
    now = len(counts(p["rounds"]))
    knots = np.array([(0, 0), (base, wide), (top, top + wide - base), (len(c) + 1e-6, now)], float).T
    remap_rounds(spec, pid, lambda r: float(np.interp(r, *knots)))
    return True


def change_width(spec, pid, factor):
    """Wider / narrower: the same number of rounds and the same profile, a bigger / smaller widest round (a ball stays as
    high as it was)."""
    from .rounds import expand, counts
    from .library import synthesize, counts_to_steps
    p = _part(spec, pid)
    if _reshape_ball(spec, pid, width=factor) or _widen_from_the_base(spec, pid, factor):
        return
    rounds = expand(p["rounds"])
    c = [r.n for r in rounds]
    if rounds[0].start == "ch" or any(r.loop not in ("both", None, "") for r in rounds):
        from .edit import scale_steps
        raise ValueError(f"{pid}: change the width of a chain-oval or special-stitch piece with shape size")
    start = c[0]
    incs = [b - a for a, b in zip(c, c[1:]) if b > a]
    step = int(np.median(incs)) if incs else start
    M = max(start + step, int(round(max(c) * factor / step)) * step)
    new = synthesize(np.array(c, float) / max(c), len(c), M, start=start, step=max(2, step))
    p["rounds"] = counts_to_steps(new)
    counts(p["rounds"])


# a muzzle's length by name (rounds of the piece as a share of the style's own muzzle) and the width that goes
# with it: a flat face (pug, Persian) is a wide short pad, a long one (collie, greyhound) a tapered cone, a horse's
# a long, slightly wider snout
MUZZLE_LENGTHS = {"flat": 0.55, "short": 0.8, "medium": 1.0, "long": 1.6, "very_long": 2.2}
MUZZLE_WIDTHS = {"flat": 1.5, "short": 1.2, "medium": 1.0, "long": 0.95, "very_long": 1.0}
# a long muzzle points a little down (the dir's down component added per unit of extra length, at most
# MUZZLE_DROOP) and starts higher, between the eyes (head rounds up per unit of length past 1.3)
MUZZLE_DROOP = 0.12
MUZZLE_RISE = 0.8
# the longest a muzzle gets, in rounds as a share of its head's rounds: a realistic style's muzzle is already long
# (~0.37 of the head), a cute style's short (~0.11-0.17), so `long` on a realistic toy stays near its own length
MUZZLE_CAP = {"long": 0.42, "very_long": 0.55}
MUZZLE_CAP_ANY = 0.6
ONE_PIECE_MUZZLE = 0.52   # ... a toy in one piece is taller than a head alone: its longest muzzle is this share of those
SNOUT_GROW = 4            # a pig's snout (flat back-loop face): wall rounds added per unit of length past 1


def _half_up(x):
    return int(np.floor(x + 0.5))


def muzzle_counts(c, length=1.0, width=1.0, ring=False):
    """New stitch counts of a chain-oval muzzle worked from its tip. `c`: its counts, c[0] = the foundation chain
    worked on both sides (2 x chain). `width` changes the chain (every chain stitch adds 2 to every round: the oval
    gets wider across the face, its height and profile stay); `length` the number of rounds: a long muzzle grows
    by 4 a round (a taper) and then goes on straight, a short one grows faster (never more than 8 a round, an oval's
    flat limit) and keeps at least 3 rounds after the chain. A last round that rises after straight rounds (a seam
    flare) is kept. `ring`: the muzzle starts from a magic ring (c[0] = its stitches): a small style's round
    muzzle; its width stays (a ring has no chain to lengthen), a long one tapers by 3 a round and a short one
    never grows more than 6 a round (a flat disc)."""
    chain = 0 if ring else c[0] // 2
    body = list(c[1:])
    n = len(body)
    flare = body[-1] - body[-2] if n >= 3 and body[-1] > body[-2] == body[-3] else 0
    core = body[:-1] if flare else body
    want = 0 if ring else _half_up(chain * (width - 1.0))
    dch = 0 if ring else max(3 - chain, want)         # (a chain oval needs at least 3 chains)
    # a narrower muzzle than its chain allows (ch 3 already): the rest comes off every round instead (2 a chain
    # stitch, as a chain stitch would have taken), the first round still growing from the chain
    cut = 2 * min(0, want - dch)
    cut = max(cut, 2 * (chain + dch) + 2 - (core[0] + 2 * dch))
    most = 6 if ring else 8
    r1, W = core[0] + 2 * dch + cut, max(core) + 2 * dch + cut
    n2 = max(min(3, n), _half_up(n * length))
    m = n2 - (1 if flare else 0)                      # rounds before the flare
    if length < 1.3:
        # the style's own profile: straight rounds dropped from the end (then increases merged, at most 8 a
        # round) or added. The last straight round stays and an increase before it goes: without that wall the edge of
        # the muzzle lies among the stitches of the face, and they come through it
        out = [x + 2 * dch + cut for x in core]
        wall = len(out) > 2 and out[-1] == out[-2]
        while len(out) > m and len(out) > 2 and out[-1] == out[-2] == out[-3]:
            out.pop()
        while wall and len(out) > max(m, 3):
            out = out[:-2] + [out[-3]]
        while len(out) > max(m, 1):
            d = [b - a for a, b in zip(out, out[1:])]
            i = min(range(len(d) - 1), key=lambda k: d[k] + d[k + 1]) if len(d) > 1 else 0
            if len(d) < 2 or d[i] + d[i + 1] > most:
                break
            out.pop(i + 1)
        while len(out) < m:
            out.append(out[-1])
    else:
        g = 3 if ring else 4
        if m > 1 and r1 + g * (m - 1) < W:
            g = min(most, -(-(W - r1) // (m - 1)))
        W = min(W, r1 + g * max(0, m - 1))
        out = [r1]
        while len(out) < m:
            out.append(min(W, out[-1] + g))
    if flare:
        out.append(out[-1] + flare)
    return [c[0] if ring else 2 * (chain + dch)] + out


def _steps_of(c, ring=False):
    """Muzzle counts -> steps: 'ch N' (or 'mr N'), then one count a round, straight runs as 'even k'."""
    steps = [f"mr {c[0]}" if ring else f"ch {c[0] // 2}"]
    i = 1
    while i < len(c):
        if c[i] == c[i - 1] and i > 1:
            j = i
            while j + 1 < len(c) and c[j + 1] == c[i]:
                j += 1
            steps.append(f"even {j - i + 1}")
            i = j + 1
        else:
            steps.append(str(c[i]))
            i += 1
    return steps


def _muzzle_cap_length(spec, pid, length, cap):
    """`length` lowered so the muzzle's rounds stay within `cap` x its head's rounds."""
    from .rounds import counts
    e = next((e for e in spec.get("assembly", []) if e["part"] == pid), None)
    host = next((p for p in spec["parts"] if e and p["id"] == e.get("on")), None)
    if not host or not host.get("rounds") or length <= 1.0:
        return length
    n = len(counts(_part(spec, pid)["rounds"])) - 1
    most = cap * len(counts(host["rounds"])) * (1.0 if roles(spec).get("head") else ONE_PIECE_MUZZLE)
    return max(1.0, min(length, most / max(n, 1)))


def regrow_muzzle(spec, pid, length=1.0, width=1.0, droop=None):
    """A sewn muzzle (a chain oval worked from the tip to its open seam) made longer / shorter / wider in place:
    new rounds (muzzle_counts), the nose and mouth kept at the tip, everything else on the piece renumbered, a
    long muzzle tilted a little down (`droop`: dir's down component added; default from the length). A muzzle
    with a flat face worked in back loops (a pig's snout) keeps its face and changes its straight side rounds."""
    from .rounds import counts, expand
    p = _part(spec, pid)
    steps = list(p.get("rounds") or [])
    if not steps or not str(steps[0]).startswith(("ch ", "mr ")):
        raise ValueError(f"{pid}: the muzzle is not worked from its tip (a chain oval or a magic ring)")
    ring = str(steps[0]).startswith("mr ")
    old = counts(steps)
    rs = expand(steps)
    if any(r.loop not in ("both", None, "") for r in rs):
        # a pig's snout: the back-loop round is its flat face; the rounds after it are its side
        dch = 0 if ring else max(3 - old[0] // 2, _half_up(old[0] // 2 * (width - 1.0)))
        new_steps = []
        for s in steps:
            m = re.fullmatch(r"(ch|blo|flo)?\s*(\d+)", s.strip())
            if m and m.group(1) == "ch":
                new_steps.append(f"ch {int(m.group(2)) + dch}")
            elif m:
                new_steps.append(f"{m.group(1) + ' ' if m.group(1) else ''}{int(m.group(2)) + 2 * dch}")
            else:
                new_steps.append(s)
        j = max(i for i, r in enumerate(rs) if r.loop not in ("both", None, ""))
        side = len(old) - 1 - j
        # (a snout's wall is only a round or two: a factor of it hardly shows, so a longer snout also gets
        #  SNOUT_GROW rounds per unit of length past 1 - "long" makes a short cylinder 3-4 rounds deep)
        add = max(_half_up(side * length) - side if side else _half_up(length - 1.0),
                  _half_up((length - 1.0) * SNOUT_GROW))
        if add > 0:
            m_last = re.fullmatch(r"even (\d+)", new_steps[-1])
            if m_last:
                new_steps[-1] = f"even {int(m_last.group(1)) + add}"
            else:
                new_steps.append(f"even {add}")
        elif add < 0:
            keep = len(old) + add
            while len(counts(new_steps)) > max(keep, j + 1):
                last = new_steps[-1]
                m = re.fullmatch(r"even (\d+)", last)
                if m and int(m.group(1)) > 1:
                    new_steps[-1] = f"even {int(m.group(1)) - 1}"
                else:
                    new_steps.pop()
        new = counts(new_steps)
    else:
        new = muzzle_counts(old, length, width, ring)
        new_steps = _steps_of(new, ring)
        counts(new_steps)                                # valid
    N, N2 = len(old), len(new)
    p["rounds"] = new_steps
    p.pop("soft", None)
    if N2 != N:
        A = min(2, N - 1, N2 - 1)                      # the chain and the first round: the nose and the mouth
        # items at the tip stay exactly where they were (remap_rounds snaps rounds to halves)
        tip = [(it["at"], it["at"]["round"]) for it in spec.get("assembly", []) + spec.get("face", [])
               if it.get("on") == pid and isinstance((it.get("at") or {}).get("round"), (int, float))
               and it["at"]["round"] <= A]
        remap_rounds(spec, pid, lambda r: r if r <= A else A + (r - A) * (N2 - A) / (N - A))
        for at, r in tip:
            at["round"] = r
    if droop is None:
        droop = MUZZLE_DROOP * min(1.0, max(0.0, length - 1.0) / 0.6)
    rise = MUZZLE_RISE * max(0.0, length - 1.3)
    for e in spec.get("assembly", []):
        if e["part"] != pid:
            continue
        if droop and isinstance(e.get("dir"), list):
            d = [float(x) for x in e["dir"]]
            d[1] = round(d[1] - droop, 3)
            e["dir"] = d
        at = e.get("at") or {}
        if rise and isinstance(at.get("round"), (int, float)):
            at["round"] = round(max(1.0, at["round"] - rise), 2)


def op_muzzle(spec, op):
    """{"op": "muzzle", "length": flat|short|medium|long|very_long | factor, "width": factor, "droop": d}"""
    L = op.get("length", "medium")
    if isinstance(L, str):
        if L not in MUZZLE_LENGTHS:
            raise ValueError(f"muzzle length {L!r} (one of {', '.join(MUZZLE_LENGTHS)} or a factor)")
        length, width = MUZZLE_LENGTHS[L], MUZZLE_WIDTHS[L]
    else:
        length, width = float(L), 1.0
    if not 0.4 <= length <= 3.0:
        raise ValueError("muzzle length factor must be 0.4..3")
    width = float(op.get("width", width))
    if not 0.6 <= width <= 1.6:
        raise ValueError("muzzle width must be 0.6..1.6")
    try:
        pids = _parts(spec, "muzzle")
    except ValueError:
        pids = []
    if not pids:
        if length < 1.0:
            # (a flat face asked flat or short already is: a new pad would only add a nose bump)
            raise ValueError("this toy has no separate muzzle (use a muzzle marking)")
        pids = [add_muzzle(spec, colour=op.get("colour"))]
    cap = MUZZLE_CAP.get(L, MUZZLE_CAP_ANY) if isinstance(L, str) else MUZZLE_CAP_ANY
    for pid in pids:
        regrow_muzzle(spec, pid, _muzzle_cap_length(spec, pid, length, cap), width, op.get("droop"))
    from .coats import seat_blaze
    seat_blaze(spec)


MUZZLE_ADD_REL = 0.3       # a muzzle added to a flat face: this share of the head's widest round (the chibi dog's)
MUZZLE_ADD_BELOW = 1.0     # ... sewn this many eye diameters below the eyes' centre (chibi dog: 13 mm, 3.3 rounds)
MUZZLE_ADD_EYE_AZ = 28.0   # ... and eyes closer to the middle than this move out to it (chibi dog 31, fox 23)
NOSE_IDS = ("nose",)

MOUTH_IDS = ("mouth", "smile", "line", "mouth_line")
MUZZLED = ("cat", "kitten", "dog", "puppy", "bear", "mouse")      # the animals known by a plump muzzle of its own colour
DOGS = ("dog", "puppy", "wolf")


def is_dog(spec) -> bool:
    return str(spec.get("subject", "")).lower() in DOGS


def _new_muzzle(spec, op):
    """The colour of the muzzle on a toy whose nose and mouth are on the face itself: the animals with a plump muzzle get
    one sewn on, the others a patch of colour round the nose and the mouth."""
    from . import coats
    if str(spec.get("subject", "")).lower() in MUZZLED and op.get("amount") != 0:
        return wild.muzzle(spec, op["colour"])
    return coats.muzzle_patch(spec, op)


TOOTH_SHOWS = 18.0         # how far (CIE Lab) a muzzle's colour is from white for a tooth to be seen on it


def tooth_onto(spec, host, muzzle):
    """The buck tooth of an ugly-cute face, once the mouth it stuck out of is on a muzzle sewn over it: it goes along to the
    new smile, a little smaller; without a smile there, or on a muzzle too pale to show it, it is taken off."""
    from .coats import _apart
    smile = next((f for f in spec["face"] if f.get("on") == muzzle and f.get("id") == "smile"), None)
    shows = smile is not None and _apart(spec, _part(spec, muzzle).get("colour", "main"), "white") > TOOTH_SHOWS
    for f in [f for f in spec["face"] if f.get("on") == host and str(f.get("id", "")).startswith("tooth") and "at" in f]:
        if not shows:
            spec["face"].remove(f)
            continue
        r = max(q for q, _ in smile["points"])
        f.update(on=muzzle, at={"round": round(r + 0.35, 2), "az": -166 if f["at"].get("az", 0) < 0 else 166},
                 width_mm=round(0.75 * f["width_mm"], 1), height_mm=round(0.75 * f["height_mm"], 1))


def add_muzzle(spec, host=None, colour=None):
    """A sewn chain-oval muzzle on a face that has none (fox, cat or wolf on chibi / classic heads), made as the
    chibi dog's: about MUZZLE_ADD_REL of the head's widest round (ch 3, 12, 18, even 1 on a 60-stitch head),
    stuffed lightly and sewn below the eyes pointing forward and a little down. The nose moves onto its tip and
    the mouth becomes the dog's line and smile under it; eyes crowding the middle move out a little. In the
    colour of the face there (a fox's white lower face, a dachshund's red one) unless `colour` is given. Returns the new
    part's id."""
    from .coats import _at, _on_face, _zone_colour_at, eye_items
    from .rounds import counts
    eyes = [f for f in _eyes(spec) if "at" in f and f.get("on")] or [f for f in eye_items(spec) if f.get("on")]
    if host is None:
        if not eyes:
            raise ValueError("this toy has no eyes to place a muzzle by")
        host = _on_face(spec, eyes[0])[0]                # (the face, not the eyeball a pupil is sewn on)
    hc = counts(_part(spec, host)["rounds"])
    N, M = len(hc), max(hc)
    W = max(12, int(round(MUZZLE_ADD_REL * M / 6.0)) * 6)
    chain = max(3, W // 6)
    steps, n = [f"ch {chain}"], 2 * chain
    while n < W:
        n = min(W, n + 6)
        steps.append(str(n))
    steps.append("even 1")
    ids = {p["id"] for p in spec["parts"]}
    pid = "muzzle" if "muzzle" not in ids else next(f"muzzle{i}" for i in range(2, 99) if f"muzzle{i}" not in ids)
    hp = _part(spec, host)
    patch = next((z for z in hp.get("colours", []) if z.get("id") == "muzzle"), None)
    if patch is not None:
        # an earlier `colour muzzle` drew a patch on the face (coats.muzzle_patch): the new piece takes its
        # colour and the patch goes, so the pattern doesn't work a colour change hidden under the muzzle
        hp["colours"] = [z for z in hp["colours"] if z is not patch]
    if colour:
        colour = colour_name(spec, colour)
    elif patch is not None:
        colour = patch["colour"]
    else:
        seat = next((_at(f) for f in spec.get("face", []) if f.get("on") == host and str(f.get("id", "")).startswith(NOSE_IDS)
                     and "at" in f), None)
        colour = _zone_colour_at(spec, host, *seat) if seat else hp.get("colour")
    spec["parts"].append({"id": pid, "rounds": steps, "colour": colour, "end": "open", "stuff": "light"})
    face = spec.setdefault("face", [])
    on_host = [f for f in face if f.get("on") == host]
    seen = [r for on, r, _ in (_on_face(spec, f) for f in eyes) if on == host]
    er = float(np.mean(seen)) if seen else 0.4 * N
    nose = [f for f in on_host if str(f.get("id", "")).startswith(NOSE_IDS) and "at" in f]
    rmm = float(spec.get("yarn", {}).get("round_mm", 3.6))
    if host in roles(spec).get("body", []) and lying(spec):
        # the rounds run round the face: the seat is looked up under the eyes, on the sheet of the face
        from .facemap import Face
        sheet = Face(spec)
        y = max(MUZZLE_ADD_BELOW * sheet.d, sheet.nose + 0.5 * rmm if nose else 0.0)
        r, az = sheet.places([(0.0, y)])[0]
        at = {"round": r, "az": az}
    else:
        # which way is down in the host's rounds (a head is worked from the crown, a one-piece body from the bottom)
        # and how far a round is there
        try:
            y0 = float(_world(spec, host, {"round": er, "az": 0})[1])
            dy = float(_world(spec, host, {"round": er + 1.0, "az": 0})[1]) - y0
        except Exception:  # noqa: BLE001 - a guess is enough for a seat
            dy = -rmm
        down = 1.0 if dy < 0 else -1.0
        step = max(abs(dy), 1.0)
        below = [er + down * MUZZLE_ADD_BELOW * _eye_d(spec) / step]
        if nose:
            below.append(float(nose[0]["at"]["round"]) + down * 1.5)
        r = max(below) if down > 0 else min(below)
        at = {"round": round(float(np.clip(r, 2.0, N - 2.0)), 2), "az": 0}
    entry = {"part": pid, "on": host, "at": at, "dir": [0, -0.15, 1], "sink": 1}
    asm = spec.setdefault("assembly", [])
    after = max((i for i, e in enumerate(asm) if e.get("part") == host), default=len(asm) - 1)
    asm.insert(after + 1, entry)
    for f in nose:
        f["on"] = pid
        f["at"] = {"round": 1.0, "az": 0}
    names = spec.get("colours", {})
    dark = "dark" if "dark" in names else nose[0].get("colour", "black") if nose else "black"
    if not nose:                                         # (a face that was only eyes and a smile, a little ghost's)
        w = 0.55 * _eye_d(spec)
        face.append({"type": "satin", "on": pid, "at": {"round": 1.0, "az": 0}, "width_mm": round(w, 1), "shape": "oval",
                     "height_mm": round(0.72 * w, 1), "colour": "nose" if "nose" in names else dark, "id": "nose"})
    for f in list(on_host):
        if str(f.get("id", "")).startswith(MOUTH_IDS) and f.get("type") == "stitch":
            dark = f.get("colour", dark)
            face.remove(f)
    if not any(f.get("on") == pid and f.get("type") == "stitch" for f in face):
        face.append({"type": "stitch", "on": pid, "points": [[0.8, 180], [1.6, 180]], "colour": dark,
                     "thickness_mm": 0.9, "id": "line"})
        face.append({"type": "stitch", "on": pid, "points": [[1.6, 180], [2.05, 162], [1.85, 145]],
                     "colour": dark, "thickness_mm": 0.9, "mirror": True, "id": "smile"})
    tooth_onto(spec, host, pid)
    for f in eyes:
        out = MUZZLE_ADD_EYE_AZ - _at(f)[1]
        if f["on"] != host or not 0 < out < MUZZLE_ADD_EYE_AZ:
            continue
        if "at" in f:
            f["at"] = dict(f["at"], az=round(float(np.sign(f["at"]["az"])) * MUZZLE_ADD_EYE_AZ, 2))
        else:                                            # (a closed eye, stitched)
            side = float(np.sign(np.mean([a for _, a in f["points"]])))
            f["points"] = [[r, round(a + side * out, 2)] for r, a in f["points"]]
    return pid


def change_size(spec, pid, factor):
    from .edit import apply
    new, _ = apply(spec, [{"op": "scale_part", "part": pid, "factor": factor}], validate=False)
    spec.clear(); spec.update(new)


# --------------------------------------------------------------------------------------------- ops
BEHIND_EYES = 18.0      # where the head of a toy that lies on its belly ends, behind its eyes (mm)


def _face_half(spec, colour):
    """The head of a toy in one piece, one clean change of colour round the whole piece: every round from the end its face is
    on to just under the mouth; on a toy that lies on its belly, to a little behind the eyes."""
    from .coats import face_frame
    from .rounds import counts
    host, er, _, down, _, low = face_frame(spec)
    p = _part(spec, host)
    N = len(counts(p["rounds"]))
    if lying(spec) and not flat_face(spec):
        back = int(round(BEHIND_EYES / float(spec.get("yarn", {}).get("round_mm", 3.6))))
        a, b = (int(round(er)) - back, N) if er > 0.5 * N else (1, int(round(er)) + back)
    else:
        a, b = (1, int(round(low + down))) if down > 0 else (int(round(low + down)), N)
    zones = [z for z in p.get("colours", []) if z.get("id") != "head"]
    p["colours"] = [{"rounds": [min(max(a, 1), N), min(max(b, 1), N)], "colour": colour, "id": "head"}] + zones
    _hair_follows(spec, p.get("colour"), colour)


def _coat_colour(spec):
    """The main colour of the coat: the head's (a tricolour beagle's body saddle is a marking)."""
    main = _parts(spec, "head")[0] if roles(spec).get("head") else _parts(spec, "body")[0]
    return _part(spec, main).get("colour")


def _hair_follows(spec, old, new):
    """A tuft or a forelock in the coat's own yarn takes the coat's new colour; hair in its own colour keeps it."""
    for f in spec.get("face", []):
        if f.get("type") == "fringe" and set(f.get("colours") or [f.get("colour")]) == {old}:
            f.pop("colour", None)
            f["colours"] = [new]


def op_colour(spec, op):
    t = op["target"]
    c = colour_name(spec, op["colour"])
    if t == "all":
        from . import coats
        coats.drop_patches(spec)
        old = _coat_colour(spec)
        _hair_follows(spec, old, c)
        # a clean start for a pet photo: every animal piece in one colour, earlier markings gone (accessories,
        # inner ears, eyes and nose keep theirs; the lid drawn over an eyeball is skin)
        for p in spec["parts"]:
            r = role_of(p["id"])
            if r is None and (p["id"].endswith(("lid", "bump")) or p["id"] in ("loop", "tuft")) and p.get("colour") == old:
                p["colour"] = c                      # (and a frog's eye bumps, a chick's tuft, the loop of a keychain)
                continue
            if r is None or r == "inner_ear" or is_worn(p) or "rounds" not in p and "preset" not in p:
                continue
            p["colour"] = c
            # the style's own paw pads / soles and an ear's inner lining stay (the card's pink soles, a pig's
            # pink ear lining); markings and spots go
            keep = [z for z in p.get("colours", []) if _is_pad(z) or z.get("inner")]
            if keep:
                p["colours"] = keep
            else:
                p.pop("colours", None)
        # only the spots and a tabby's stripes go (satin / felt marks): noses (a classic style's unnamed one too),
        # nostrils, brows, freckles and the other embroidered features stay
        spec["face"] = [f for f in spec.get("face", []) if not (f.get("type") in ("satin", "felt")
                        and str(f.get("id", "")).startswith(("spot", "tabby_")))]
        return
    if t == "coat":
        # the main colour of the coat: the head's colour (a tricolour beagle's body saddle is a marking)
        old = _coat_colour(spec)
        _hair_follows(spec, old, c)
        for p in spec["parts"]:
            if is_worn(p):
                continue
            if p.get("colour") == old:
                p["colour"] = c
            for z in p.get("colours", []):
                if z.get("colour") == old:
                    z["colour"] = c
                if "runs" in z:
                    z["runs"] = [[c if a == old else a, k] for a, k in z["runs"]]
        return
    if t in ("nose", "eyes"):
        kinds = ("safety_nose",) if t == "nose" else ("safety_eye", "eye")
        hit = False
        for f in spec.get("face", []):
            if f.get("type") in kinds or (f.get("type") == "satin" and f.get("role") == t.rstrip("s")):
                if t == "eyes" and f.get("type") != "satin":
                    f["iris"] = c                     # a coloured iris round a black pupil
                    f.setdefault("pupil", 0.55)
                else:
                    f["colour"] = c
                hit = True
            elif t == "nose" and f.get("type") == "satin" and (f.get("id") == "nose" or f.get("shape") == "triangle"
                                                                 or str(f.get("id", "")).startswith("nostril")
                                                                 or f.get("colour") == "nose"):
                f["colour"] = c; hit = True             # (a pig's / cow's nose is its pair of nostrils)
        if not hit:
            raise ValueError(f"this toy has no {t}")
        return
    if t == "inner_ears":
        return op_marking(spec, {"kind": "inner_ears", "colour": op["colour"]})
    if t in ("muzzle", "snout") and not roles(spec).get("muzzle"):
        return _new_muzzle(spec, op)
    if t == "head" and not roles(spec).get("head"):
        return _face_half(spec, c)
    for pid in _parts(spec, t):
        p = _part(spec, pid)
        old = p.get("colour")
        p["colour"] = c
        for z in p.get("colours", []):          # bands in the old main colour (two-tone leg rounds) follow
            if z.get("colour") == old and "patch" not in z:
                z["colour"] = c
        if t in ("muzzle", "snout"):
            from .farm import nostrils_follow
            nostrils_follow(spec, pid)


def _is_pad(zone) -> bool:
    words = (str(zone.get("id") or ""), str(zone.get("colour") or ""))
    return "patch" not in zone and any(w in t for t in words for w in ("pad", "sole", "paw"))


def _eye_rounds(spec):
    """(round, |az|) of the eyes: the beads', else the closed eyes stitched on a sleeping face."""
    from .coats import _at, eye_items
    at = [_at(f) for f in [f for f in _eyes(spec) if "at" in f] or eye_items(spec)]
    if not at:
        raise ValueError("this toy has no eyes to place the marking by")
    return float(np.mean([r for r, _ in at])), float(np.mean([az for _, az in at]))


def _body_axis(spec):
    body = next(iter(roles(spec).get("body", [])), None)
    root = next((e for e in spec.get("assembly", []) if e.get("part") == body and "on" not in e), {})
    return root.get("axis") or [0, 1, 0]


def flat_face(spec):
    """Is the toy nothing but a face: a cushion worked from the middle of it (the flatface style)? (A mother duck lies the same
    way, but has a head.)"""
    return _body_axis(spec)[2] < -0.7 and not roles(spec).get("head")


def lying(spec):
    """Does the body lie on the table, its rounds standing up (loaf, sprawl)?"""
    return abs(_body_axis(spec)[1]) < 0.7


BROW_DOT = "spot_brow"      # the id of the dots over the eyes, _L and _R
DARK_COAT = 45.0            # a coat this dark or darker (its lightness, 0 to 100) shows tan paws


def _brow_dots(spec, op, sides, d):
    """The dots over a dog's eyes (rottweiler, schnauzer), embroidered: one over each eye however many marks ask for them (a
    card may name the brows and the tan points). They take the place of the style's own stitched brows."""
    from .coats import lightness
    apart = 0.15 if lightness(spec, op["colour"]) > 30 else 0.45                 # (a black one would run into the bead)
    for s in sides:
        name = f"{BROW_DOT}_{s}"
        spec["face"] = [f for f in spec.get("face", []) if f.get("id") != name]
        for p in spec["parts"]:
            if any(z.get("id") == name for z in p.get("colours", [])):
                p["colours"] = [z for z in p["colours"] if z.get("id") != name]
        ball = _eyeball(spec, s)
        k = d if ball is None else 0.5 * _size_of(spec, ball["part"])[0]            # (over an eyeball, not over the pupil on it)
        made = _spot(spec, {"near": f"eye_{s}", "place": "over", "colour": op["colour"], "size_mm": [0.75 * k, 0.65 * k],
                            "offset_mm": [0, apart * k], "wobble": 0, "method": op.get("method", "satin")})
        for x in spec["face"] + [z for p in spec["parts"] for z in p.get("colours", [])]:
            if x.get("id") == made:
                x["id"] = name
    if len(sides) == 2:
        spec["face"] = [f for f in spec["face"] if not str(f.get("id", "")).startswith("brow")]
        pair = [f for f in spec["face"] if str(f.get("id")).startswith(BROW_DOT) and "at" in f]
        if len(pair) == 2 and pair[0]["on"] == pair[1]["on"] and all(f.get("mirror") for f in _eyes(spec)):
            # (straight up from the eyes of a tilted head is not the same place on its two sides)
            rnd, az = (float(np.mean([abs(f["at"][k]) for f in pair])) for k in ("round", "az"))
            for f, side in zip(pair, (1, -1)):
                f["at"] = {"round": round(rnd, 2), "az": round(side * az, 1)}


def _tan_points(spec, op, sides, d):
    """The marks of a black and tan dog: a dot over each eye, the muzzle, and the paws of a dark coat that has no socks yet.
    A muzzle in a colour of its own (a Bernese's white one) keeps it and gets an embroidered cheek on either side."""
    from . import coats
    tan, coat = colour_name(spec, op["colour"]), _coat_colour(spec)
    _brow_dots(spec, op, sides, d)
    if not roles(spec).get("muzzle") and is_dog(spec):
        try:
            _new_muzzle(spec, {"colour": tan})
        except ValueError:                  # (no room for one on this face)
            pass
    own = [pid for pid in roles(spec).get("muzzle", []) if _part(spec, pid).get("colour") not in (coat, tan)]
    for pid in roles(spec).get("muzzle", []):
        if pid not in own:
            _part(spec, pid)["colour"] = tan
    if own or not roles(spec).get("muzzle"):
        for s in sides:
            _spot(spec, {"near": f"eye_{s}", "place": "under", "colour": tan, "size_mm": [1.1 * d, 0.9 * d],
                         "offset_mm": [0.45 * d, -0.4 * d], "method": "satin"})
    socks = [z for p in spec["parts"] for z in p.get("colours", []) if str(z.get("id", "")).endswith("socks")]
    if is_dog(spec) and coats.lightness(spec, coat) < DARK_COAT and not socks:
        try:
            op_marking(spec, {"kind": "socks", "colour": tan, "amount": 0.25})
        except ValueError:                  # (a toy without legs)
            pass


SOCK_KINDS = ("socks", "front_socks", "hind_socks")
# markings a toy has one of: a new one takes the place of the old one, and `amount` 0 only takes it off
ONE_OF_A_KIND = ("blaze", "chest", "belly", "bib", "saddle", "back", "tail_tip", "ear_tips") + SOCK_KINDS


def drop_marking(spec, kind):
    """Take the blaze, chest, belly, saddle, socks or tips off again: the pieces take the colour of the coat there."""
    from . import coats
    if kind == "blaze":
        return coats.drop_blaze(spec)
    limbs = None
    if kind in SOCK_KINDS:
        limbs = [pid for r in {"front_socks": ("front_leg",), "hind_socks": ("hind_leg",)}.get(kind, ("front_leg", "hind_leg"))
                 for pid in roles(spec).get(r, [])]
    names = {"saddle": ("saddle", "back"), "back": ("saddle", "back"), "bib": ("bib", "chest")}.get(
        kind, SOCK_KINDS if limbs is not None else (kind,))
    for p in spec["parts"]:
        if (limbs is None or p["id"] in limbs) and any(z.get("id") in names for z in p.get("colours", [])):
            p["colours"] = [z for z in p["colours"] if z.get("id") not in names]
            if not p["colours"]:
                del p["colours"]


def _belly(spec, op, a):
    """The pale front of a body that stands, as the styles draw their own: an oval from near the floor up to the chest.
    False for another body."""
    from .rounds import counts
    body = _parts(spec, "body")[0]
    p, e = _part(spec, body), next(iter(_entries(spec, body)), {})
    up = (e.get("axis") or [0, 1, 0])[1]
    if "rounds" not in p or "on" in e or abs(up) < 0.7 or not roles(spec).get("head"):
        return False
    n, k = len(counts(p["rounds"])), 0.6 + 0.8 * a
    middle = 0.45 * n
    p["colours"] = [*p.get("colours", []), {
        "id": "belly", "ellipse": {"center": [round(middle if up > 0 else n + 1 - middle, 2), 0],
                                   "radii": [round(0.33 * n * k, 2), round(50 * k, 1)]},
        "colour": colour_name(spec, op["colour"])}]
    return True


def op_marking(spec, op):
    k = op["kind"]
    from . import cats, coats
    if k in ONE_OF_A_KIND and op.get("amount") is not None and float(op["amount"]) == 0:
        return drop_marking(spec, k)
    if k in ("chest", "belly", "bib") and flat_face(spec):
        raise ValueError(f"a flat face has no {'belly' if k == 'belly' else 'chest'}")
    if k in coats.MARKINGS:
        return coats.marking(spec, k, op)
    if k in wild.MARKINGS:
        return wild.marking(spec, k, op)
    if k in cats.MARKINGS:
        return cats.marking(spec, k, op)
    if k == "blaze":
        return coats.blaze(spec, op)
    if k == "half_face" and not roles(spec).get("head"):
        return coats.half_face(spec, op)
    if k == "mask" and is_dog(spec) and "method" not in op and coats.lightness(spec, op["colour"]) > 80:
        return wild.marking(spec, "wolf", op)       # (a husky's white face: cheeks and brows, not rings round the eyes)
    amt = op.get("amount")
    d = _eye_d(spec)
    side = str(op.get("side", "both"))
    sides = ["L", "R"] if side == "both" else [side.upper()[:1]]
    c = op["colour"]
    if k == "mask":
        return _dog_mask(spec, op, c, 0.5 if amt is None else float(amt), d)
    if k in CAT_MARKINGS:
        return _cat_marking(spec, k, op, c, amt, d)
    if k in ("eye_patch", "patch"):
        return coats.eye_patch(spec, op)
    if k == "eyebrows":
        return _brow_dots(spec, op, sides, d)
    if k == "tan_points":
        return _tan_points(spec, op, sides, d)
    if k in SOCK_KINDS:
        tgt = {"socks": "paws", "front_socks": "front_legs", "hind_socks": "hind_legs"}[k]
        a = float(amt or 0.35)
        cname = colour_name(spec, c)
        from .presets import expand as ex
        for pid in _parts(spec, tgt):
            p = ex({"parts": [_part(spec, pid)]})["parts"][0]
            if "rounds" not in p:
                continue
            from .rounds import counts
            N = len(counts(p["rounds"]))
            last = max(1, int(round(a * N)))
            zs = _part(spec, pid).setdefault("colours", [])
            soles = [z for z in zs if _is_pad(z) and "rounds" in z]          # (a pale sole wider than the sock was a ring round it)
            last = max([last] + [int(z["rounds"][1]) for z in soles])
            zs[:] = [z for z in zs if z.get("id") not in SOCK_KINDS and z not in soles] + [
                {"rounds": [1, last], "colour": cname, "id": k}]
        return
    if k in ("tail_tip", "ear_tips"):
        a = float(amt or (0.3 if k == "tail_tip" else 0.35))
        cname = colour_name(spec, c)
        from .rounds import counts
        for pid in _parts(spec, "tail" if k == "tail_tip" else "ears"):
            p, rounds = _part(spec, pid), _rounds_of(spec, pid)
            if not rounds:
                continue
            N = len(counts(rounds))
            p["colours"] = [z for z in p.get("colours", []) if z.get("id") != k] + [
                {"rounds": [1, max(1, int(round(a * N)))], "colour": cname, "id": k}]
        return
    if k in ("chest", "belly") and "parts" not in op:
        try:                        # a one-piece toy's face is on the body: the patch goes under the face
            return coats.front_patch(spec, k, op)
        except ValueError:
            pass
    if k in ("chest", "belly", "saddle", "back"):
        body = _parts(spec, "body")[0]
        a = float(amt or 0.5)
        if "parts" not in op:
            drop_marking(spec, k)
            if k == "belly" and _belly(spec, op, a):
                return
        W, L = _size_of(spec, body)
        where = {"chest": "chest", "belly": "belly", "saddle": "back", "back": "back"}[k]
        size = {"chest": [W * (0.45 + 0.4 * a), L * (0.4 + 0.5 * a)], "belly": [W * (0.4 + 0.4 * a), L * (0.35 + 0.4 * a)],
                "saddle": [W * (0.6 + 0.5 * a), L * (0.5 + 0.5 * a)], "back": [W * (0.6 + 0.5 * a), L * (0.5 + 0.5 * a)]}[k]
        if k == "chest" and not roles(spec).get("head"):
            # one-piece toys (loaf, mochi): the front of the body is the face, so the bib goes under the chin
            where, size = "belly", [size[0] * 0.7, size[1] * 0.7]
        elif where == "back" and flat_face(spec):
            raise ValueError(f"marking: a flat face has no back for a {k}")
        elif where == "back" and not roles(spec).get("head") and not lying(spec):
            # (the upper back of a toy in one piece is the back of its head: the patch looked over the crown)
            where, size = "low_back", [size[0], min(size[1], 0.5 * L)]
        _spot(spec, {"on": body, "where": where, "colour": c, "size_mm": size, "wobble": 0.12 if k != "saddle" else 0.2,
                     "parts": op.get("parts", [body])}, name=k)
        return
    if k == "spots":
        return coats.spots(spec, op)
    if k == "stripes" and cats.is_cat(spec) and "face" in op.get("on", ["face"]):
        return cats.tabby(spec, op)
    if k == "stripes":
        # tabby stripes: single rounds in the stripe colour every `every` rounds (default 3) - full rounds on the
        # tail and legs, the back and sides only on the body and head (the chest / face stay clear)
        from .rounds import counts
        cname = colour_name(spec, c)
        every = int(op.get("every", 3))
        on = op.get("on", ["tail", "legs", "body", "head"])
        on = [on] if isinstance(on, str) else on
        for tgt in on:
            try:
                pids = _parts(spec, tgt)
            except ValueError:
                continue
            for pid in pids:
                p = _part(spec, pid)
                r = role_of(pid)
                if "rounds" not in p or (r == "body" and flat_face(spec)):          # (it is all face)
                    continue
                N = len(counts(p["rounds"]))
                zs = p.setdefault("colours", [])
                first = 2 if r in ("tail", "front_leg", "hind_leg") else 3
                over = [70, 290]
                if r == "body" and lying(spec):
                    # (rounds that stand up, az 0 on top: over the back, behind the face of a toy in one piece)
                    over = [-110, 110]
                    first = first if roles(spec).get("head") else N // 2
                for i in range(first, N, every):
                    z = {"rounds": [i, i], "colour": cname, "id": "stripes"}
                    if r in ("body", "head"):
                        z["az"] = list(over)
                    zs.append(z)
        return
    if k == "muzzle" and not roles(spec).get("muzzle"):
        return _new_muzzle(spec, op)
    if k == "muzzle":
        for pid in _parts(spec, "muzzle"):
            _part(spec, pid)["colour"] = colour_name(spec, c)
        return
    if k == "inner_ears":
        cname = colour_name(spec, c)
        rs = roles(spec)
        from .presets import INNER_SPOON
        for pid in rs.get("ear", []):
            p = _part(spec, pid)
            lining = _linings(spec, pid)
            for q in lining:                       # a lining of its own is made in that yarn
                _part(spec, q)["colour"] = cname
            if lining:
                continue
            if p.get("spoon") and float(p["spoon"]) < 0.55 and ear_kind(spec, pid) in INNER_SPOON:
                p["spoon"] = INNER_SPOON[ear_kind(spec, pid)]        # (a coloured inside needs a visible hollow)
            p.pop("inner", None)
            if not any(z.get("inner") for z in p.get("colours", [])):
                p["colours"] = [{"inner": True}] + p.get("colours", [])
            for z in p["colours"]:
                if z.get("inner"):                 # (it stays as wide as this ear has it)
                    z.update({"colour": cname, **({"width": float(amt)} if amt else {})})
        return
    if k == "half_face":
        head = _parts(spec, "head")[0]
        s = sides[0] if side != "both" else "L"
        rng_ = [0, 180] if s == "L" else [-180, 0]
        er, _ = _eye_rounds(spec)
        _part(spec, head).setdefault("colours", []).append(
            {"rounds": [1, int(round(er + 3))], "az": rng_, "colour": colour_name(spec, c), "id": "half_face"})
        return
    if k == "collar":
        # the rounds of the body at the neck, under the chin
        if not roles(spec).get("head"):                 # (it went round the crown, on a loaf round the nose)
            raise ValueError("marking: a toy in one piece has no neck for a collar")
        if lying(spec):
            raise ValueError("marking: the head of a toy asleep lies on its neck, a collar does not show")
        body = _parts(spec, "body")[0]
        from .rounds import counts
        bp = _part(spec, body)
        N = len(counts(bp["rounds"]))
        n = min(1 + int(round(4 * float(0.5 if amt is None else amt))), max(N // 3, 1))
        starts = any(e["part"] in roles(spec)["head"] and e.get("on") == body and (e.get("at") or {}).get("round") in ("start", 1)
                     for e in spec.get("assembly", []))
        bp.setdefault("colours", []).append({"id": "collar", "rounds": [1, n] if starts else [N - n + 1, N],
                                             "colour": colour_name(spec, c)})
        return
    raise ValueError(f"unknown marking {k!r}")


# ------------------------------------------------------------------------------------- cat coat patterns
CAT_MARKINGS = ("ticked", "marble", "rosettes")            # (the coats drawn on the face are in cats.py)


def _face_frame(spec):
    """(face piece id, eye round, eye az, eye spacing mm, nose round) of the toy's main pair of eyes."""
    eyes = [f for f in _eyes(spec) if "at" in f]
    if not eyes:
        raise ValueError("this toy has no eyes to place the marking by")
    host = eyes[0]["on"]
    er, eaz = _eye_rounds(spec)
    try:
        sep = float(np.linalg.norm(_world(spec, host, {"round": er, "az": eaz})
                                   - _world(spec, host, {"round": er, "az": -eaz})))
    except Exception:       # noqa: BLE001 - geometry is a refinement; fall back to the eye size
        sep = 3.0 * _eye_d(spec)
    nose = [f for f in spec.get("face", []) if f.get("id") == "nose" and f.get("on") == host and "at" in f]
    nr = float(nose[0]["at"]["round"]) if nose else er + 1.5
    return host, er, eaz, sep, nr


def _cat_marking(spec, k, op, c, amt, d):
    """Cat coats as the colour changes a maker would crochet (patch zones on the pieces, so the pattern says
    where each colour starts):
      ticked   - Abyssinian / Somali / Singapura: no stripes; darker ear tips, tail tip and spine line, a pale chin
                 (`light` = the pale colour, default cream)
      marble   - classic (blotched) tabby: a bull's-eye on each flank (a dark ring round a coat-coloured centre),
                 rings on the legs and tail, an M on the forehead
      rosettes - Bengal / Ocicat / Savannah / Egyptian Mau: open spots, each a dark ring round a warm centre
                 (`centre` colour, default the coat lightened; `count`, `seed`)."""
    rs = roles(spec)
    cname = colour_name(spec, c)
    a = float(amt) if amt is not None else None
    if k == "ticked":
        light = op.get("light", "cream")
        for sub in ({"kind": "ear_tips", "colour": c, "amount": 0.3}, {"kind": "tail_tip", "colour": c, "amount": 0.3}):
            try:
                op_marking(spec, sub)
            except (ValueError, KeyError, IndexError):
                pass
        body = (rs.get("body") or [None])[0]
        if body and body not in [e.get("on") for e in _eyes(spec)]:
            W, L = _size_of(spec, body)
            _spot(spec, {"on": body, "where": "back", "colour": c, "size_mm": [round(0.18 * W, 1), round(0.8 * L, 1)],
                         "wobble": 0.05, "parts": [body]})
        if rs.get("muzzle"):
            for pid in rs["muzzle"]:
                _part(spec, pid)["colour"] = colour_name(spec, light)
        else:
            try:
                host, er, eaz, sep, nr = _face_frame(spec)
                _spot(spec, {"on": host, "at": {"round": round(nr + 1.5, 2), "az": 0}, "colour": light,
                             "size_mm": [round(sep * 0.7, 1), round(sep * 0.45, 1)], "wobble": 0.05, "parts": [host]})
            except ValueError:
                pass
        return
    if k == "marble":
        body = (rs.get("body") or [None])[0]
        base = op.get("centre") or (_part(spec, body)["colour"] if body else None)
        if body and body not in [e.get("on") for e in _eyes(spec)]:
            W, L = _size_of(spec, body)
            r = 0.55 if a is None else 0.35 + 0.4 * a
            for side in ("L", "R"):
                _spot(spec, {"on": body, "where": "left", "side": side, "colour": c, "wobble": 0.15,
                             "size_mm": [round(r * W, 1), round(r * W * 0.9, 1)], "seed": 4, "parts": [body]})
                _spot(spec, {"on": body, "where": "left", "side": side, "colour": base, "wobble": 0.1,
                             "size_mm": [round(0.45 * r * W, 1), round(0.4 * r * W, 1)], "seed": 6, "parts": [body]})
        op_marking(spec, {"kind": "stripes", "colour": c, "on": ["tail", "legs"], "every": int(op.get("every", 3))})
        from . import cats
        cats.forehead(spec, cname)
        return
    if k == "rosettes":
        rng = np.random.default_rng(int(op.get("seed", 5)))
        centre = op.get("centre")
        if not centre:
            base = _part(spec, (rs.get("body") or rs.get("head"))[0])["colour"]
            hx = spec.get("colours", {}).get(base) or PALETTE.get(base, ("#c9a06a",))[0]
            rgb = np.array([int(hx[i:i + 2], 16) for i in (1, 3, 5)], float)
            warm = np.clip(rgb * 0.85 + np.array([30, 12, -10]), 0, 255).astype(int)
            centre = "#%02x%02x%02x" % tuple(warm)
        on = op.get("on", ["body", "head"])
        on = [on] if isinstance(on, str) else on
        n = int(op.get("count", 14))
        sz = float(op.get("size_mm", 1.25 * d))
        regions = ["left", "right", "back", "rump", "top", "left", "right", "back"]
        hosts = []
        for t in on:
            try:
                hosts.append(_parts(spec, t)[0])
            except ValueError:
                pass
        if not hosts:
            raise ValueError("rosettes: no body or head to put them on")
        made = tries = 0
        placed = []
        while made < n and tries < 8 * n:
            tries += 1
            pid = hosts[int(rng.integers(len(hosts)))]
            from .rounds import counts as _counts
            nr = len(_counts(_part(spec, pid)["rounds"]))
            eyes_here = any(e.get("on") == pid for e in _eyes(spec))
            if role_of(pid) == "head" or eyes_here:
                # crown and sides of the head, clear of the face: above the eyes or behind the cheeks
                er_ = _eye_rounds(spec)[0] if eyes_here else nr * 0.5
                if rng.uniform() < 0.6:     # crown, above the eyes: any direction
                    lo, hi = 0.12 * nr, max(0.15 * nr, er_ - 2.5)
                    az = float(rng.uniform(10, 160))
                else:                       # side of the head behind the cheeks
                    lo, hi = 0.3 * nr, 0.7 * nr
                    az = float(rng.uniform(75, 165))
            else:
                lo, hi = 0.25 * nr, 0.8 * nr
                az = float(rng.uniform(45, 160))
            az = az if rng.uniform() < 0.5 else -az
            at = {"round": round(float(rng.uniform(lo, hi)), 1), "az": round(az, 1)}
            s = sz * float(rng.uniform(0.8, 1.2))
            if any(q == pid and abs(r0 - at["round"]) < 3 and abs((a0 - at["az"] + 180) % 360 - 180) < 38
                   for q, r0, a0 in placed):
                continue                    # keep the spots apart: a coat, not a cluster
            try:
                # embroidered (satin) open spots: a dark oval with a warm centre stitched over it - smooth round
                # edges at toy size, where a colour-change patch this small turns into a stepped blob
                meth = op.get("method", "satin")
                z1 = _spot(spec, {"on": pid, "at": at, "colour": c, "size_mm": [s, 0.8 * s], "wobble": 0.25,
                                  "seed": int(rng.integers(1, 999)), "method": meth, "parts": [pid],
                                  "rotate": float(rng.uniform(-40, 40))})
                z2 = _spot(spec, {"on": pid, "at": at, "colour": centre, "size_mm": [0.5 * s, 0.38 * s], "wobble": 0.2,
                                  "seed": int(rng.integers(1, 999)), "method": meth, "parts": [pid], "lift_mm": 0.4})
                if meth == "yarn":
                    spec.setdefault("_optional_prune", []).extend([z for z in (z1, z2) if isinstance(z, str)])
                made += 1
                placed.append((pid, at["round"], at["az"]))
            except ValueError:
                pass
        return


EAR_PLACE = {   # kind ->(round as a share of the head's rounds, az, dir, extra entry keys)
    "pointed": (0.24, 58, [0.5, 1, 0.05], {}),
    "round": (0.26, 62, [0.6, 1, 0.0], {}),
    "long": (0.16, 30, [0.25, 1, -0.05], {}),
    # hound ears (the beagle construction that held up in blind A/B): sewn flat on the side of the head by a
    # front-to-back seam, pressed flat, falling down from the seam
    "floppy": (0.25, 95, [1, 0.2, 0.1], {"front": [0, 1, 0], "seam": "flat", "seam_line": [0, 0, 1]}),
    # button / rose ears (terriers, rottweiler): a pointed ear whose top half folds forward and down
    "folded": (0.24, 62, [0.45, 1, 0.15], {}),
    "upright": (0.23, 59, [0.48, 1, 0.06], {}),
}
PENDANT_AT = (0.36, 84)  # a spaniel / basset ear's seam: this share of the head's rounds, this far round from the front
UPRIGHT_SHARE = 0.32     # a wide cupped ear (a shepherd's, a corgi's) beside the widest round of the head


BUTTON_SUBJECTS = ("dog", "puppy", "fox", "wolf", "pig", "cow", "horse", "goat", "sheep")
# a floppy ear on these is a lop: the long soft ear sewn on top that hangs past the cheek (a dog's floppy teardrop
# sewn on the side stood off a bunny's head with its lining turned out)
LOP_SUBJECTS = ("bunny", "rabbit", "hare")


def _remove_parts(spec, pids):
    """Take pieces off the toy with everything sewn on them."""
    from .edit import apply
    for pid in list(pids):
        if any(p["id"] == pid for p in spec["parts"]):
            new, _ = apply(spec, [{"op": "remove", "path": f"parts.{pid}"}], validate=False)
            spec.clear()
            spec.update(new)


def _linings(spec, pid):
    """The linings sewn on ear `pid`: the light disc in a bear's, the leaf on a rabbit's."""
    names = {pid} | {e["name"] for e in _entries(spec, pid) if e.get("name")}
    return [q for q in roles(spec).get("inner_ear", []) if any(e.get("on") in names for e in _entries(spec, q))]


def lining_off(spec, pid):
    """Take the lining sewn on ear `pid` off, before the ear gets another shape: it was made to fit the old one. -> its yarn,
    for the inside of the new ear (None: there was none)."""
    own = _linings(spec, pid)
    yarn = _part(spec, own[0]).get("colour") if own else None
    _remove_parts(spec, own)
    return yarn


LONG_EAR = 0.25          # a rabbit asked for long ears has at least so many rounds in them for a stitch of its head's widest round


def _grow_ears(spec, pid, rounds):
    """A rabbit's own ears made so many rounds long: plain rounds added where they are widest. The lining sewn on grows with
    them and stays in their middle."""
    from .rounds import counts
    yarn = spec.get("yarn", {})
    more = rounds - len(counts(_part(spec, pid)["rounds"]))
    if more <= 0:
        return
    linings = _linings(spec, pid)
    seats = [(e["at"], float(e["at"]["round"])) for q in linings for e in _entries(spec, q)]
    change_length(spec, pid, rounds / (rounds - more))
    for at, r in seats:
        at["round"] = round(r + more / 2, 1)
    chains = int(round(more * float(yarn.get("round_mm", 3.6)) / float(yarn.get("stitch_mm", 4.0))))
    for q in linings:
        steps = _part(spec, q)["rounds"]
        if str(steps[0]).startswith("ch "):
            chain = int(steps[0].split()[1]) + chains
            _part(spec, q)["rounds"] = [f"ch {chain}"] + [str(n + 2 * chains) for n in counts(steps)[1:]]


def ear_kind(spec, pid):
    """The construction kind of an existing ear: round | pointed | long | floppy | folded (None if unclear)."""
    from .rounds import counts
    p = _part(spec, pid)
    if p.get("preset") == "ear":
        k = p.get("kind", "round")
        return "button" if k == "flop_triangle" else k
    if p.get("dish"):
        return "round"
    es = _entries(spec, pid)
    az = abs(float(es[0].get("at", {}).get("az", 0))) if es else 0
    bend = p.get("bend") or {}
    if bend and abs(float(bend.get("deg", 0))) >= 60:
        return "floppy" if az >= 75 or hangs_down(p) and not folds_over(p) else "folded"
    way = (es[0].get("dir") if es else None) or [1.0, 0.0, 0.0]
    if p.get("spoon") and az >= 75 and way[1] <= abs(way[0]):    # (a husky's stands up from the side of the head)
        return "floppy"
    if "rounds" in p:
        c = counts(p["rounds"])
        if c.index(max(c)) == 0:
            return "round"                  # as wide at its first round as anywhere: a little ball, not a point
        return "long" if len(c) > 1.6 * (c.index(max(c)) + 1) + 4 else "pointed"
    return None


LYING_EARS = (0.71, 54.0)       # hanging ears of a loaf: this share of its rounds, this far round from the top


def beside_the_eyes(spec, entry, az=42.0):
    """A long lop ear of a toy that lies: sewn on the shoulder of the bean behind the eyes. (On top it fell over them.)"""
    from .rounds import counts
    host = {e.get("name", e["part"]): e["part"] for e in spec.get("assembly", [])}.get(entry.get("on"), entry.get("on"))
    if not lying(spec) or flat_face(spec) or role_of(host) != "body":
        return
    side = -1.0 if float((entry.get("at") or {}).get("az", 1.0)) < 0 else 1.0
    entry["at"] = {"round": round(LYING_EARS[0] * len(counts(_part(spec, host)["rounds"])), 1), "az": side * az}


def _hang_ears(spec, op, host):
    """A dog's hanging ears in place of ears of another kind on a toy in one piece (a cat, a bear) or on a small head:
    soft flaps sewn beside the crown that end a little under the eyes, a `pendant` pair under the muzzle but clear of
    the floor. (Made as wide as the old ear and left at its seat on top they fell over the whole toy: a bunny's; a
    pendant pair as long as a head is tall stood a one-piece toy on its ears.)"""
    from .coats import _on_face, eye_items
    from .presets import _mult
    from .rounds import counts
    inst = next(i for i in _toy(spec).inst.values() if i.p.id == host)
    c, size, pendant = counts(_part(spec, host)["rounds"]), float(op.get("size", 1.0)), op.get("kind") == "pendant"
    M = _mult((0.32 if pendant else 0.29) * max(c) * size, 6, 12 if max(c) >= 36 else 9)
    rmm = float(spec.get("yarn", {}).get("round_mm", 3.6))
    if flat_face(spec):                                   # (from its top round the rim)
        seat, way = {"round": c.index(max(c)) + 1.0, "az": 52}, [0.85, 0.35, 0.0]
        drop = room = (1.15 if pendant else 0.75) * inst.p.max_radius()
    else:
        eyes = [inst.point(r, az)[0][1] for h, r, az in (_on_face(spec, f) for f in eye_items(spec)) if h == host]
        eye_y = float(np.mean(eyes)) if eyes else float(inst.point(0.5 * len(c), 0.0)[0][1])
        if lying(spec):                                   # (behind the eyes, on the shoulder of the bean)
            seat, way = {"round": round(LYING_EARS[0] * len(c), 1), "az": LYING_EARS[1]}, [0.8, 0.3, 0.1]
            goal, low, top = (float(inst.point(seat["round"], az)[0][1]) for az in (LYING_EARS[1], 180.0, 0.0))
            tall = 0.5 * (top - low)
        else:
            rows = np.arange(1.0, len(c), 0.5)
            y = np.array([inst.point(float(r), 76.0)[0][1] for r in rows])
            goal, low, tall = eye_y + 0.62 * (float(y.max()) - eye_y), float(y.min()), inst.p.max_radius()
            seat, way = {"round": float(rows[int(np.argmin(np.abs(y - goal)))]), "az": 76}, [0.95, 0.14, 0.06]
        drop = goal - eye_y + (0.8 if pendant else 0.45) * tall
        room = goal - low - 0.12 * tall                                  # (down to the floor)
    length = float(op.get("length", 1.0))
    if length < 3:                                        # (a pendant ear counts all its rounds, a flap the straight ones)
        length = max(6.0, min(length * drop, room) / rmm) if pendant else max(2.0, length * drop / rmm - M / 6.0)
    for pid in roles(spec)["ear"]:
        lining_off(spec, pid)
        p = _part(spec, pid)
        colour = p.get("colour", "main")
        keep = {k: p[k] for k in ("id", "name_en", "name_ru", "layer", "group") if k in p}
        p.clear()
        p.update(keep, preset="ear", kind=op["kind"], max=int(M), length=int(round(length)), hang=True,
                 colour=colour_name(spec, op["colour"]) if op.get("colour") else colour)
        for e in _entries(spec, pid):
            side = 1.0 if e.get("mirror") or float((e.get("at") or {}).get("az", 1.0)) >= 0 else -1.0
            for key in list(e):
                if key not in ("part", "on", "mirror", "name", "name_r"):
                    e.pop(key)
            e.update(at={"round": seat["round"], "az": side * seat["az"]}, dir=[side * way[0], *way[1:]],
                     front=[0, -1, 0.45], sink=2.0)


WAYS = ("dir", "front", "face", "seam_line", "bend_toward", "toward", "avoid_toward", "sink_dir")


def _turn_over(p, e):
    """A piece and its entry made their own mirror image, in place: done twice it is the same piece again."""
    if isinstance((e.get("at") or {}).get("az"), (int, float)):
        e["at"] = dict(e["at"], az=-e["at"]["az"])
    for key in WAYS:
        if isinstance(e.get(key), list):
            e[key] = [-e[key][0], *e[key][1:]]
    if isinstance(e.get("roll"), (int, float)):
        e["roll"] = -e["roll"]
    toward = (p.get("bend") or {}).get("toward")
    if isinstance(toward, list):
        p["bend"] = dict(p["bend"], toward=[-toward[0], *toward[1:]])


def _written_out(spec, p, e):
    """An ear and its entry as the preset writes them out, with rounds and a seat of its own."""
    from .presets import expand
    host = [q for q in spec["parts"] if q["id"] == e.get("on")]
    out = expand({"parts": [p] + host, "assembly": [e], "yarn": spec.get("yarn", {})})
    return out["parts"][0], out["assembly"][0]


def _rounds_of(spec, pid):
    """The rounds of a piece, also of a preset's, which are only written when the toy is built."""
    p, entries = _part(spec, pid), _entries(spec, pid)
    return p.get("rounds") or p.get("preset") and entries and _written_out(spec, p, entries[0])[0].get("rounds")


# the ears worked from the tip down to the seam: only these have a tip to colour
TIPPED_EARS = ("pointed", "upright", "long", "floppy", "lop", "pendant", "button", "folded", "fold")


def _put_marks_back(spec, pid, marks, n):
    """The colours of an ear made anew: the tips (a fox's, a lynx's) and the spots of the one it replaces, which had `n`
    rounds, moved to the same share of its own. Its lining is its own."""
    from .rounds import counts
    rounds = _rounds_of(spec, pid)
    if not rounds:
        return
    if ear_kind(spec, pid) not in TIPPED_EARS:
        marks = [z for z in marks if z.get("id") != "ear_tips"]
    share = len(counts(rounds)) / n
    remap_rounds({"parts": [{"id": pid, "colours": marks}]}, pid, lambda r: 1 if r <= 1 else r * share)
    if marks:
        p = _part(spec, pid)
        p["colours"] = p.get("colours", []) + marks


def op_ears(spec, op):
    """New ears, or the same ones in another size or colour. A right ear that is a piece of its own (one ear folded, one
    standing) is made as the left one would be and turned over: with the seat of a left ear both were on the left side.
    Dark tips and spots stay on the new ears."""
    from .rounds import counts
    marked, right = {}, []
    for pid in roles(spec).get("ear", []):
        p, entries = _part(spec, pid), _entries(spec, pid)
        if p.get("rounds"):
            marked[pid] = [z for z in p.get("colours", []) if not z.get("inner") and "runs" not in z], len(counts(p["rounds"]))
        if len(entries) == 1 and not entries[0].get("mirror") and float((entries[0].get("at") or {}).get("az", 0)) < 0:
            right.append(pid)
            _turn_over(p, entries[0])
    _make_ears(spec, op)
    ears = {p["id"]: p for p in spec["parts"]}                # (`none`: they are gone)
    for pid in (pid for pid in right if pid in ears):
        p, e = ears[pid], _entries(spec, pid)[0]
        if "at" not in e or "dir" not in e:                   # (a preset's seat is only known when it is written out)
            part, entry = _written_out(spec, p, e)
            p.clear()
            p.update(part)
            e.clear()
            e.update(entry)
        _turn_over(p, e)
    for pid, (marks, n) in marked.items():
        if pid in ears and marks and all(z.get("inner") for z in ears[pid].get("colours", [])):      # (one made bigger has kept them)
            _put_marks_back(spec, pid, marks, n)


def _make_ears(spec, op):
    from .presets import ear_rounds, EAR_MAX_REL, EAR_PRESS, _head_max
    from .rounds import counts
    if op.get("kind") in wild.EAR_KINDS:
        return wild.op_side_round_ears(spec, op)
    rs = roles(spec)
    if op.get("kind") == "none":                          # a sloth's are lost in its fur
        return _remove_parts(spec, rs.get("inner_ear", []) + rs.get("ear", []))
    if not rs.get("ear"):
        raise ValueError("this toy has no ears")
    # the piece the ears are sewn on: the head, or the body of a one-piece toy (mochi, food, loaf); on a one-piece
    # toy a new ear kind keeps its seam's place (the head's crown shares do not apply to a body worked bottom up)
    heads = rs.get("head") or []
    if heads:
        head, one_piece = heads[0], False
    else:
        hosts = [e.get("on") for e in _entries(spec, rs["ear"][0]) if e.get("on")]
        named = {e.get("name", e["part"]): e["part"] for e in spec.get("assembly", [])}
        head = named.get(hosts[0], hosts[0]) if hosts else _parts(spec, "body")[0]
        one_piece = True
    hp = _part(spec, head)
    hN = len(counts(hp["rounds"])) if "rounds" in hp else 20
    from .presets import BREED_EARS
    if (op.get("kind") == "pendant" and one_piece or op.get("kind") == "floppy" and "floppy" not in {
            ear_kind(spec, pid) for pid in rs["ear"]} and (one_piece or max(counts(hp["rounds"])) < 48)) \
            and str(spec.get("subject", "")).lower() not in LOP_SUBJECTS:
        return _hang_ears(spec, op, head)
    for pid in rs["ear"]:
        kind = op.get("kind")
        same_kind = bool(kind) and kind == ear_kind(spec, pid)
        if same_kind and not op.get("length") and not op.get("fresh"):
            kind = None                       # already that kind: keep the ear, only resize / recolour
        if kind == "folded":
            # a cat's folded ear is the flat cap fold (Scottish Fold); a dog's is the button triangle that flops
            # down to the cheek (pug, terrier). The old pointed ear bent at 150 deg rolled into a tube
            kind = "button" if str(spec.get("subject", "")).lower() in BUTTON_SUBJECTS else "fold"
        if kind == "long" and not op.get("fresh") and str(spec.get("subject", "")).lower() in LOP_SUBJECTS \
                and ear_kind(spec, pid) == "pointed":
            # (a rabbit's own ears, short in this style: made longer, not made anew)
            _grow_ears(spec, pid, max(len(counts(_part(spec, pid)["rounds"])) + 2, int(np.ceil(LONG_EAR * max(counts(hp["rounds"]))))))
            kind = None
        if kind == "floppy" and str(spec.get("subject", "")).lower() in LOP_SUBJECTS:
            kind = "lop"
            if ear_kind(spec, pid) == "lop" and not op.get("length") and not op.get("fresh"):
                kind = None
        lining = lining_off(spec, pid) if kind else None
        p = _part(spec, pid)
        inner = next((z.get("colour") for z in p.get("colours", []) if z.get("inner")), None) or p.get("inner") or lining
        if kind in BREED_EARS or kind in ("button", "lop", "pendant", "upright"):
            shape = "flop_triangle" if kind == "button" else kind
            size = float(op.get("size", 1.0))
            colour = p.get("colour")
            keep = {k: p[k] for k in ("id", "name_en", "name_ru", "layer", "group") if k in p}
            old_max = max(counts(p["rounds"])) if "rounds" in p else p.get("max")
            # (on a one-piece toy the ear keeps the style's size and its seam's place: the head's crown shares do
            #  not apply to a body worked bottom up)
            share = UPRIGHT_SHARE if shape == "upright" else EAR_MAX_REL[shape]
            M = size * float(old_max) if (one_piece and old_max) else size * share * _head_max(spec)
            p.clear()
            p.update(keep, colour=colour, preset="ear", kind=shape, max=max(10, round(M)))
            if shape == "lop" and op.get("length"):
                L = float(op["length"])
                p["length"] = int(round(18 * L)) if L < 3 else int(L)     # (a factor of the default 18 rounds)
            if shape == "pendant" and op.get("length"):
                # (a factor of the default: from the seam to about the jaw, PENDANT_REACH of the head's rounds)
                from .presets import PENDANT_REACH
                L = float(op["length"])
                p["length"] = max(8, int(round(PENDANT_REACH * hN * L))) if L < 3 else int(L)
            if inner and shape != "fold":
                p["inner"] = inner
            for e in _entries(spec, pid):
                for key in list(e):
                    if key not in ("part", "on", "mirror", "name", "name_r") and not (one_piece and key == "at"):
                        e.pop(key)
                if shape == "pendant" and not one_piece:
                    e["at"] = {"round": round(PENDANT_AT[0] * hN * 2) / 2, "az": PENDANT_AT[1]}
                if shape == "upright":                       # (the preset leaves its place to the style)
                    fr, az, dr, _ = EAR_PLACE["upright"]
                    e["dir"] = list(dr)
                    if not one_piece:
                        e["at"] = {"round": round(fr * hN * 2) / 2, "az": az}
                if shape == "lop" and one_piece:
                    beside_the_eyes(spec, e)
            if op.get("colour"):
                p["colour"] = colour_name(spec, op["colour"])
            continue
        if kind:
            kk = "pointed" if kind == "folded" else kind
            if kk not in EAR_PRESS:
                raise ValueError(f"ear kind: pointed, upright, round, floppy, long, folded, pendant, button, rose, curl, "
                                 f"side, petal, none (got {kind!r})")
            size = float(op.get("size", 1.0)) * (1.2 if kind == "folded" else 1.0)
            old_max = max(counts(p["rounds"])) if "rounds" in p else p.get("max")
            if (one_piece or same_kind) and old_max:
                # an ear on a one-piece toy keeps the style's ear size (a body is far wider than a head would be);
                # an ear only made longer keeps its own width
                M = size * float(old_max) * (1.0 if kk != "round" or same_kind else 0.9)
            else:
                M = size * EAR_MAX_REL[kk] * _head_max(spec)
            base_len = (4 if one_piece else 7) if kind == "floppy" else None
            length = op.get("length", base_len)
            if length is not None and float(length) < 3:
                # `length` counts rounds (a floppy / long ear's straight rounds, a lop ear's all); a value under 3
                # is a factor of the default (1.2 = 20 % longer): passed as 1.2 it used to make a one-round ear
                dflt = {"floppy": base_len or 5, "long": 9, "lop": 18}.get(kk)
                own = p.get("rounds")
                if not own and p.get("preset") == "ear" and p.get("kind") == kk and p.get("max"):
                    own = ear_rounds(kk, float(p["max"]), p.get("length"))
                if same_kind and dflt and own:
                    # the ear's own straight run (a lop ear: all its rounds)
                    runs = [int(x.split()[1]) for x in own if re.fullmatch(r"even \d+", str(x))]
                    dflt = len(counts(own)) if kk == "lop" else (max(runs) if runs else dflt)
                length = max(1 if kk in ("floppy", "long") else 3, int(round(dflt * float(length)))) if dflt else None
            p["rounds"] = ear_rounds(kk, M, length)
            if kind == "folded":
                p["rounds"] = p["rounds"][:-1] + ["even 3"]          # a longer flap to fold
            for key in ("flatten", "spoon", "dish", "bend", "squash", "preset", "kind", "max", "length", "hang"):
                p.pop(key, None)   # (a preset's `hang` would re-drape the new ear at the build)
            key, amount = EAR_PRESS[kk]
            p[key] = amount
            p["end"] = "open"; p["stuff"] = "none"
            fr, az, dr, extra = EAR_PLACE[kind]
            n = len(counts(p["rounds"]))
            if kind == "floppy":
                p.pop("spoon", None)
                p["flatten"] = 0.65
                p["bend"] = {"deg": 100, "at": n - 1, "over": 3, "toward": [0.3, -1, 0.1]}
            if kind == "folded":
                p["bend"] = {"deg": 150, "at": round(n * 0.55, 1), "over": 2, "toward": [0, -0.6, 1]}
            for key in ("colours", "inner"):
                p.pop(key, None)
            if inner:                                                # (the inside of the ear, as this shape has it)
                p["colours"] = [{"inner": True, "colour": inner}]
            for e in _entries(spec, pid):
                for key in ("seam", "seam_line", "front", "attach", "face", "sink", "roll", "bend_toward",
                            "pinch", "pinch_rounds", "cup"):
                    e.pop(key, None)
                if not one_piece or not isinstance(e.get("at"), dict):
                    e["at"] = {"round": round(fr * hN * 2) / 2, "az": az}
                e["dir"] = list(dr)
                e.update(copy.deepcopy(extra))
                if kk == "round":
                    c = counts(p["rounds"])
                    R = (c.index(max(c)) + 1) * float(spec.get("yarn", {}).get("round_mm", 3.6))
                    e.update(attach="edge", face=[0.1, 0.25, 1.0], sink=round(0.55 * R, 1))
        elif op.get("size") and abs(float(op["size"]) - 1.0) > 0.02:
            if "rounds" not in p and p.get("preset") == "ear" and p.get("max"):
                # a preset ear (chibi, mochi) has no rounds until the build: its widest round sizes it
                p["max"] = max(6, int(round(float(p["max"]) * float(op["size"]))))
            else:
                hangs, f = ear_kind(spec, pid) == "floppy", float(op["size"])
                for q in [pid] + _linings(spec, pid):
                    change_size(spec, q, f)
                if hangs:
                    # (a poodle's: it grows down more than across, and the longer it is the straighter it hangs; a little one
                    # hangs down as well)
                    change_length(spec, pid, f ** 0.5)
                    bend = _part(spec, pid).get("bend")
                    if bend and bend.get("deg"):
                        bend["deg"] = round(min(100.0, float(bend["deg"]) * max(1.0, f)), 1)
        if op.get("colour"):
            _part(spec, pid)["colour"] = colour_name(spec, op["colour"])
    if op.get("inner"):
        op_marking(spec, {"kind": "inner_ears", "colour": op["inner"]})


def _wrapped(spec, p, e):
    """Whether a tail lies round a sleeping toy: a wide turn along the floor beside a body that lies down. It stays there
    when it is made longer; a curl that rises is straightened out."""
    bend = p.get("bend") or {}
    lies = any(abs((h.get("axis") or [0, 1, 0])[1]) < 0.7 for h in _entries(spec, e.get("on")))
    return lies and bend.get("over", 0) >= 8 and abs((e.get("bend_toward") or bend.get("toward") or [0, 1, 0])[1]) < 0.5


def _off_the_belly(spec, e):
    """A tail that stands up is sewn no lower than the widest round of a body that stands: from under it, it went up into the
    belly."""
    from .rounds import counts
    host = next((q for q in spec["parts"] if q["id"] == e.get("on")), None)
    up = next(((h.get("axis") or [0, 1, 0])[1] for h in _entries(spec, e.get("on")) if "on" not in h), 0.0)
    if host is None or "rounds" not in host or abs(up) < 0.7 or not isinstance(e.get("at", {}).get("round"), (int, float)):
        return
    c = counts(host["rounds"])
    first, last = c.index(max(c)) + 1, len(c) - c[::-1].index(max(c))
    r = e["at"]["round"]
    e["at"] = dict(e["at"], round=max(r, min(first + 1, last)) if up > 0 else min(r, max(last - 1, first)))


def _tail_side(e):
    """The side of the rump a tail comes out at, where it shows from the front: 1 the toy's left, -1 its right, 0 when it is
    sewn in the middle of the back."""
    az = (e.get("at") or {}).get("az")
    return 0 if not isinstance(az, (int, float)) or not 100 <= abs(az) <= 170 else 1 if az > 0 else -1


def _middle_of_the_rump(spec, e):
    """The place of a stub or a bobtail: the middle of the back, whatever side the tail before it came out at."""
    axis = next((h.get("axis") or [0, 1, 0] for h in _entries(spec, e.get("on")) if "on" not in h), None)
    if axis is None or not _tail_side(e):
        return
    e["at"] = dict(e["at"], az=180) if abs(axis[1]) >= 0.7 else {"round": "start"} if axis[2] >= 0.7 else e["at"]


def op_tail(spec, op):
    from .rounds import counts
    pids = roles(spec).get("tail")
    if not pids:
        raise ValueError("this toy has no tail")
    if op.get("kind") == "none":            # Manx / Cymric: no tail piece at all
        return _remove_parts(spec, pids)
    for pid in pids:
        p = _part(spec, pid)
        kind = op.get("kind")
        if "cord" in p and "rounds" not in p:
            # a cord tail (a pig's corkscrew: a chain worked back in sc) has no rounds: its length and curl change
            cord = p["cord"]
            L = float(cord.get("length_mm", 28))
            if kind not in (None, "curled", "straight", "up", "stub", "long"):
                raise ValueError(f"tail kind: curled, straight, up, stub, long (got {kind!r})")
            if kind == "curled":
                cord["curl_deg"] = max(540, float(cord.get("curl_deg", 0)))
            elif kind in ("straight", "up"):
                cord["curl_deg"] = 0 if kind == "straight" else 90
            elif kind == "stub":
                L, cord["curl_deg"] = min(L, 12.0), 0
            elif kind == "long":
                L *= 1.5
            if op.get("length"):
                L *= float(op["length"])
            cord["length_mm"] = round(L, 1)
            if op.get("colour"):
                p["colour"] = colour_name(spec, op["colour"])
            continue
        if kind == "bob":                   # Japanese / American / Kurilian bobtail, Pixie-bob: a round pompom
            p["rounds"] = ["mr 6", "12", "18", "even 2", "12", "6"]
            p["end"] = "closed"
            p["stuff"] = "medium"
            for key in ("bend", "colours", "flatten", "taper"):
                p.pop(key, None)
        elif kind == "plume":               # Maine Coon / Norwegian / Persian: long and full
            change_length(spec, pid, float(op.get("length", 1.25)))
            try:
                change_width(spec, pid, float(op.get("width", 1.45)))
            except ValueError:
                pass
        elif kind == "stub":
            p["rounds"] = ["mr 6", "12", "even 2", "10"]
            p.pop("bend", None)
            p.pop("colours", None)
        elif kind == "long":
            change_length(spec, pid, 1.5)
        if op.get("length") and kind != "plume":
            change_length(spec, pid, float(op["length"]))
        p = _part(spec, pid)
        N = len(counts(p["rounds"]))
        for e in _entries(spec, pid):
            side = _tail_side(e)
            if kind in ("bob", "stub"):
                _middle_of_the_rump(spec, e)
            if kind in ("long", "up", "straight") and _wrapped(spec, p, e):
                p["bend"].update(at=round(0.55 * N, 1), over=N - 4)
            elif kind == "curled":
                # a spitz tail: sewn high on the rump, rising and curling forward over the back
                p["bend"] = {"deg": 200, "at": round(N * 0.6, 1), "over": max(2, round(N * 0.45))}
                on = e.get("on")
                if on and on in {q["id"] for q in spec["parts"]} and "rounds" in _part(spec, on)                         and isinstance(e.get("at", {}).get("round"), (int, float)):
                    bN = len(counts(_part(spec, on)["rounds"]))
                    e["at"] = {"round": round(max(e["at"]["round"], 0.42 * bN) * 2) / 2, "az": 180}
                e["dir"] = [0, 0.75, -1]
                e["bend_toward"] = [0, 1, 0.5]
            elif kind == "up":
                p.pop("bend", None); e.pop("bend_toward", None)
                e["dir"] = [0.7 * side, 1, -0.45] if side else [0, 1, -0.7]
                _off_the_belly(spec, e)
            elif kind == "bob":
                p.pop("bend", None); e.pop("bend_toward", None)
                e["dir"] = [0, 0.2, -1]
            elif kind == "plume":
                pass                        # a long full tail keeps the style's own pose (wrapped round or curved)
            elif kind == "long":                # an easy curve up, not a stick
                p["bend"] = {"deg": 55 if N > 8 else 30, "at": round(0.5 * N, 1), "over": max(3, round(0.6 * N))}
                e["dir"] = [0.95 * side, 0.1, -0.45] if side else [0, 0.15, -1]
                e["bend_toward"] = [0.3 * (side or 1), 1, 0]
            elif kind == "straight":
                p.pop("bend", None); e.pop("bend_toward", None)
                e["dir"] = [0.95 * side, 0.35, -0.5] if side else [0, 0.25, -1]
            elif kind == "stub":
                e["dir"] = [0, 0.3, -1]; e.pop("bend_toward", None)
                _off_the_belly(spec, e)
            elif kind:
                raise ValueError(f"tail kind: curled, straight, up, stub, long, bob, plume, none (got {kind!r})")
        if op.get("colour"):
            p["colour"] = colour_name(spec, op["colour"])


ONE_PIECE_TALL = 1.1       # a toy in one piece that sits up is its own head: a dachshund's long body would make it a post


PAW_STANDS = 5.0        # a front paw no higher over the table than this stands on it (mm)


def _paw_over_table(spec, pid):
    """How far the lowest stitch of a limb is over the lowest one of the rest of the toy (mm; below it: negative)."""
    paw, table = [], []
    for inst in _toy(spec).inst.values():
        (paw if inst.p.id == pid else table).append(float(inst.samples()[0][:, 1].min()))
    return min(paw) - min(table)


def _stand_on_paws(spec, pid):
    """The front legs of a dog that sits, made shorter or longer: sewn on so much lower or higher that the paws stand on the
    table again (a corgi's hung in front of its belly, a greyhound's held it up in the air). A leg too long for its chest
    loses the rounds that are over."""
    from .rounds import counts
    entry = _entries(spec, pid)[0]
    host = _toy(spec).inst.get(entry.get("on"))
    if host is None or not isinstance((entry.get("at") or {}).get("round"), (int, float)):
        return
    gap, at = _paw_over_table(spec, pid) - 2.0, entry["at"]
    rows = np.arange(0.35 * host.p.N, host.p.N - 1.5, 0.25)                     # (from the hips to the neck)
    high = np.array([host.point(float(r), float(at.get("az", 0)))[0][1] for r in rows])
    goal = host.point(float(at["round"]), float(at.get("az", 0)))[0][1] - gap
    k = int(np.argmin(np.abs(high - goal)))
    entry["at"] = dict(at, round=round(float(rows[k]), 1))
    over = int(round((goal - high[k]) / float(spec.get("yarn", {}).get("round_mm", 3.6))))
    if over > 0:
        n = len(counts(_part(spec, pid)["rounds"]))
        change_length(spec, pid, (n - over) / n)


def op_shape(spec, op):
    from .presets import resize_preset
    for pid in _parts(spec, op["target"]):
        p = _part(spec, pid)
        if (role_of(pid) == "muzzle" and str((p.get("rounds") or [""])[0]).startswith(("ch ", "mr "))
                and (op.get("length") or op.get("width")) and not p.get("soft")):
            # a sewn muzzle: shorter / longer / wider by its own rounds (change_length cannot shorten a piece with
            # no straight rounds, change_width does not take a chain oval); a `soft` pillow muzzle (plush styles)
            # goes the general way below, so presets.reshape keeps its pillow form
            L = float(op.get("length") or 1.0)
            # a shorter muzzle holding the same face is a wider one (pug, Persian: length 0.7 -> width ~1.2)
            Wd = float(op.get("width") or (1.0 + 0.6 * (1.0 - L) if L < 1.0 else 1.0))
            regrow_muzzle(spec, pid, _muzzle_cap_length(spec, pid, L, MUZZLE_CAP_ANY), Wd)
            if op.get("size"):
                change_size(spec, pid, float(op["size"]))
            continue
        k = op.get("size") or op.get("width") or op.get("length")
        if k and resize_preset(spec, pid, float(k)):
            continue                 # a toy-sized preset (beanie, bow, dragon_wing): its `size` key
        if op.get("size"):
            change_size(spec, pid, float(op["size"]))
        if op.get("length"):
            length = float(op["length"])
            if role_of(pid) == "body" and not roles(spec).get("head") and not lying(spec):
                length = min(length, ONE_PIECE_TALL)
            stood = role_of(pid) == "front_leg" and not lying(spec) and _paw_over_table(spec, pid) < PAW_STANDS
            change_length(spec, pid, length)
            if stood:
                _stand_on_paws(spec, pid)
        if op.get("width"):
            change_width(spec, pid, float(op["width"]))
        from .presets import reshape
        # (a piece marked `soft` keeps its baby-cheek / pillow / round-tip form)
        reshape(_part(spec, pid), float(op.get("size") or 1.0) * float(op.get("width") or 1.0))


def op_eyes(spec, op):
    eyes = [f for f in _eyes(spec) if f.get("type") in ("safety_eye", "eye")]
    if not eyes:
        raise ValueError("this toy has no safety eyes")
    from . import coats
    d = _eye_d(spec)
    for f in eyes:
        if f.get("white_mm") == coats._auto_rim(f, d):      # (the felt ring of a dark coat is chosen again below)
            f.pop("white_mm")
        if "size_mm" in op:
            f["size_mm"] = float(op["size_mm"])
        elif "size" in op:
            f["size_mm"] = round(float(f.get("size_mm", 9)) * float(op["size"]), 1)
        if "highlight" in op:
            f["highlight"] = bool(op["highlight"])
    if op.get("colour"):
        side = str(op.get("side", "")).upper()[:1]
        if side in ("L", "R"):
            # odd eyes (one blue, one green): the mirrored pair becomes two eyes, the toy's left one at +az
            c = colour_name(spec, op["colour"])
            face = spec.setdefault("face", [])
            for f in list(eyes):
                if f.get("mirror") and "at" in f:
                    f.pop("mirror")
                    twin = copy.deepcopy(f)
                    a = abs(float(f["at"].get("az", 0)))
                    f["at"]["az"], twin["at"]["az"] = a, -a
                    if f.get("id"):
                        f["id"], twin["id"] = f"{f['id']}_L", f"{f['id']}_R"
                    face.insert(face.index(f) + 1, twin)
            for f in _eyes(spec):
                if f.get("type") not in ("safety_eye", "eye") or "at" not in f:
                    continue
                if (float(f["at"].get("az", 0)) >= 0) == (side == "L"):
                    if f.get("type") == "safety_eye":
                        f["iris"] = c
                        f.setdefault("pupil", 0.55)
                    else:
                        f["colour"] = c
        else:
            op_colour(spec, {"target": "eyes", "colour": op["colour"]})
    coats.eye_contrast(spec)


def op_nose(spec, op):
    if op.get("colour"):
        op_colour(spec, {"target": "nose", "colour": op["colour"]})
    if op.get("size"):
        k = float(op["size"])
        for f in spec.get("face", []):
            if f.get("type") == "safety_nose":
                s = f.get("size_mm", 9)
                f["size_mm"] = [round(x * k, 1) for x in s] if isinstance(s, list) else round(s * k, 1)
            elif f.get("type") == "satin" and (f.get("id") == "nose" or str(f.get("id", "")).startswith("nostril")):
                f["width_mm"] = round(f.get("width_mm", 8) * k, 1); f["height_mm"] = round(f.get("height_mm", 5) * k, 1)


OPS = {"colour": op_colour, "spot": _spot, "marking": op_marking, "ears": op_ears, "tail": op_tail,
       "shape": op_shape, "eyes": op_eyes, "nose": op_nose, "muzzle": op_muzzle}
from .birds import OPS as _BIRD_OPS  # noqa: E402 - beak, bird (wings / tail / feet), crest, comb, wattle, tufts
OPS.update(_BIRD_OPS)
from .fish import OPS as _FISH_OPS  # noqa: E402 - fish (fins, round fish body, mouth, gills)
OPS.update(_FISH_OPS)
from .reptiles import OPS as _REPTILE_OPS  # noqa: E402 - shell, spines, frill, horns, snout
OPS.update(_REPTILE_OPS)
from .creatures import OPS as _CREATURE_OPS  # noqa: E402 - smile, eye bumps, gills, tentacles, ghost, spout, dragon wings
OPS.update(_CREATURE_OPS)
from .held import op_hold  # noqa: E402 - what the toy holds in its paws
OPS["hold"] = op_hold


def apply_op(spec, op):
    """Apply one customisation op to spec in place."""
    from . import snack, suits
    if op["op"] == "hold":                             # (in a suit or on toast it holds things in the same paws)
        OPS["hold"](spec, op)
        return
    if suits.worn(spec):
        return suits.apply(spec, op)
    if snack.served(spec):
        return snack.apply(spec, op)
    body = {k: v for k, v in op.items() if k != "op"}
    if op["op"] == "coat":
        from . import coats
        if body.get("kind") in coats.FURS:
            # brushed / boucle / silky: the coat's own fibres (coats.fur); farm.op_coat keeps its strand kinds
            coats.fur(spec, body["kind"], body)
            return
        if "coat" not in OPS:
            raise ValueError(f"coat kind must be one of {', '.join(coats.FURS)}")
    OPS[op["op"]](spec, body)
    from . import coats
    if op["op"] == "colour":
        coats.eye_contrast(spec)        # a dark coat round dark eyes: a white felt rim, pale stitched features
    else:
        coats.thread_contrast(spec)


def describe(spec):
    """What a customiser can address on this toy (for an LLM prompt)."""
    rs = roles(spec)
    lines = ["pieces by role: " + "; ".join(f"{r}={','.join(v)}" for r, v in rs.items())]
    lines.append("colours: " + ", ".join(f"{k}={v}" for k, v in spec.get("colours", {}).items()))
    e = _eyes(spec)
    if e:
        lines.append(f"eyes: {len(e)} item(s), {_eye_d(spec):.0f} mm, on {e[0].get('on')}")
    spots = sorted({z["id"] for p in spec["parts"] for z in p.get("colours", []) if "id" in z})
    if spots:
        lines.append("markings already on the toy: " + ", ".join(spots))
    return "\n".join(lines)


from . import anatomy  # noqa: E402,F401  (registers the body-part ops: hooves, mane, horns, tails, legs ...)
from . import wild  # noqa: E402,F401  (registers the wild animals' marks, ears and tufts)
