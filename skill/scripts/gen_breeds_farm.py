"""Write skill/breeds_farm.json (farm and small-pet breed presets) from the breed catalog.

    python skill/scripts/gen_breeds_farm.py <catalog dir: by-animal/*.json> [--out skill/breeds_farm.json]

The catalog (research thread: per breed traits, default colourway as custom ops, and the engine gaps) is turned
into starter presets: the catalog's colour ops, then the farm op that makes the animal (farm.py), then the breed
features its gaps name (manes, horns, wool, long coats, feathers ...). HAND entries (checked against photos)
override or extend the automatic ops.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from amikit import starter  # noqa: E402

# bare animal words in English and Russian (the starter's species words plus farm extras)
BARE = ({w for ws in starter.SPECIES_WORDS.values() for w in ws} | set(starter.FARM)
        | {w for ws in getattr(starter, "EXTRA_WORDS", {}).values() for w in (ws if not isinstance(ws, str) else [ws])}
        | {"pig", "piggy", "cow", "calf", "bull", "sheep", "lamb", "goat", "kid", "horse", "pony", "foal", "donkey",
           "guinea pig", "cavy", "hamster", "rabbit", "bunny", "свинья", "свинка", "корова", "бычок", "овца",
           "овечка", "барашек", "коза", "козочка", "лошадь", "лошадка", "пони", "ослик", "морская свинка",
           "хомяк", "хомячок", "кролик"})

HERE = Path(__file__).resolve().parents[1]
DARK = ("black", "charcoal", "chocolate")
PIG_PINK = "#f7bbc3"   # the starter's own pig (the palette's "pink" is a deeper one)
# leopard-spotted and dappled coats: how many small dots (the other pied ones have a few big patches; 0 = none at all)
DOTS = {"appaloosa": 26, "knabstrupper": 26, "noriker": 22, "pony_of_the_americas": 24, "falabella": 22, "orlov_trotter": 20,
        "percheron": 20, "english_spot": 18, "rex_dalmatian": 24, "spotted_pig": 18, "juliana_pig": 20, "scottish_blackface": 0}

FILES = {"bunny": "bunny", "hamster": None, "horse": "horse", "cow": "cow", "highland-cow": "cow",
         "lamb": "sheep", "pig": "pig", "goat": "goat"}
# catalog ids that are not farm or pet breeds (wild relatives filed with them)
SKIP = {"aardvark", "common_warthog", "red_river_hog", "babirusa", "collared_peccary", "giant_forest_hog",
        "bearded_pig", "pygmy_hog", "european_hare", "mountain_hare", "snowshoe_hare", "black_tailed_jackrabbit",
        "eastern_cottontail", "arctic_hare", "american_bison", "european_bison", "domestic_yak", "river_buffalo",
        "water_buffalo", "gaur", "banteng"}

COLOURS = ("black", "charcoal", "grey", "silver", "white", "cream", "sand", "fawn", "caramel", "ginger", "rust",
           "tan", "brown", "chocolate", "golden", "apricot", "red")
WORDS = {"flaxen": "cream", "blond": "cream", "dark": "chocolate", "pale": "cream", "chestnut": "rust",
         "bay": "brown", "palomino": "golden"}

# hand-tuned breeds (checked against reference photos); "ops" replace the automatic ones, "add" appends
HAND: dict[str, dict] = {}
HAND_FILE = Path(__file__).with_name("breeds_farm_hand.json")
if HAND_FILE.exists():
    HAND = json.loads(HAND_FILE.read_text(encoding="utf-8"))


def shade(colour: str, k: float) -> str:
    """A darker (k < 1) or lighter (k > 1) hex of a palette colour: a pig's snout a shade off its coat."""
    import sys
    sys.path.insert(0, str(HERE.parents[1]))
    from amikit.custom import PALETTE
    h = colour if colour.startswith("#") else PALETTE.get(colour, ("#c9a06a",))[0]
    rgb = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    rgb = [max(0, min(255, int(round(c * k if k < 1 else c + (255 - c) * (k - 1))))) for c in rgb]
    return "#" + "".join(f"{c:02x}" for c in rgb)


def word_colour(text: str) -> str | None:
    t = text.lower()
    for w, c in WORDS.items():
        if re.search(rf"\b{w}\b", t):
            return c
    for c in COLOURS:
        if re.search(rf"\b{c}\b", t):
            return c
    return None


def marking_colour(entry, key, default=None):
    for cw in entry.get("toy", {}).get("colourways", [])[:1]:
        for m in cw.get("markings", []):
            if key in m.lower():
                c = word_colour(m)
                if c:
                    return c
    return default


def main_colour(entry):
    for o in entry["engine"]["ops"]:
        if o.get("op") == "colour" and o.get("target") == "all":
            return o["colour"]
    cws = entry.get("toy", {}).get("colourways", [])
    return cws[0]["main"] if cws else "brown"


def split_ops(ops):
    first = [o for o in ops if o.get("op") == "colour" and o.get("target") == "all"]
    rest = [o for o in ops if o not in first]
    return first, rest


def drop(ops, *keys):
    """Remove ops matching 'op' or 'op:target/kind'."""
    out = []
    for o in ops:
        tag = o.get("op", "")
        sub = str(o.get("target", o.get("kind", "")))
        if tag in keys or f"{tag}:{sub}" in keys:
            continue
        out.append(o)
    return out


# a Californian's or an English Spot's "smut": a dark nose, so much bigger than the style's (a patch of colour changes a few
# stitches wide was a black blot between the eyes)
SMUT = 1.35

# animal-fancy colour words: a "blue" rabbit or cat is slate grey, a "red" guinea pig or cow is rust
FANCY = {"blue": "#8b939c", "red": "rust", "lilac": "#b7a9ad"}


def recolour(ops):
    for o in ops:
        for key in ("colour", "mane", "wool", "face", "beard"):
            if isinstance(o.get(key), str) and o[key] in FANCY:
                o[key] = FANCY[o[key]]
    return ops


def clean(ops, animal, zebra=False):
    """Catalog ops that the starter toys cannot take well: style proportions stay the style's (no shape ops),
    safety eyes stay black (a coloured iris reads as a doll), a dorsal stripe is not tiger stripes, an ear
    `length` is a count of rounds in custom.op_ears (the catalog meant a factor)."""
    out = []
    for o in ops:
        o = dict(o)
        if o.get("op") == "shape" or o.get("op") == "nose":
            continue
        if o.get("op") == "eyes":
            continue
        if o.get("op") == "spot" and o.get("where") == "front":
            o = {"op": "nose", "colour": o["colour"], "size": SMUT}
        if o.get("op") == "marking" and o.get("kind") == "stripes" and not zebra:
            continue
        if o.get("op") == "ears":
            o.pop("length", None)
            if animal in ("cow", "pig") and o.get("kind") != "floppy":
                continue
            if animal == "pig" and o.get("kind") == "floppy":
                o["size"] = min(float(o.get("size", 1.0)), 0.45)
            if animal == "bunny" and o.get("kind") == "floppy":
                o = {"op": "lop_ears"}
        out.append(o)
    return out


def preset(entry, animal):
    gaps = set(entry["engine"].get("gaps", []))
    ops = recolour(clean([dict(o) for o in entry["engine"]["ops"]], animal, zebra="zebra" in entry["id"]))
    first, rest = split_ops(ops)
    main = main_colour(entry)
    species = animal
    feats = []
    if animal == "horse":
        mane = marking_colour(entry, "mane") or marking_colour(entry, "tail") or (
            {"white": "cream", "cream": "cream", "grey": "silver", "silver": "white", "black": "black",
             "chocolate": "black", "charcoal": "black"}.get(main, "chocolate"))
        for o in rest:
            if o.get("op") == "colour" and o.get("target") == "tail":
                mane = o["colour"]
        rest = drop(rest, "ears", "tail", "shape", "colour:tail", "nose")
        animal_op = {"op": "animal", "kind": "horse", "mane": mane}
        if {"species_donkey"} & gaps or "donkey" in entry["id"] or "mule" in entry["id"]:
            animal_op["ears"] = 1.6
            feats.append({"op": "mane", "colour": mane, "length": 0.55, "forelock": False})
        elif "mane_upright" in gaps:
            feats.append({"op": "mane", "colour": mane, "length": 0.6, "forelock": False})
        elif "mane_long" in gaps:
            feats.append({"op": "mane", "colour": mane, "length": 1.4})
        if "feathers_legs" in gaps:
            feats.append({"op": "hooves", "colour": "charcoal", "feathers": "white"})
    elif animal == "sheep":
        face = None
        for o in rest:
            if o.get("op") == "colour" and o.get("target") in ("head", "muzzle") and not face:
                face = o["colour"]
        rest = drop(rest, "ears", "colour:head", "colour:ears", "shape", "nose")
        animal_op = {"op": "animal", "kind": "sheep", "wool": main, "face": face or ("cream" if main == "white" else main)}
        if gaps & {"horns_curled", "horns_multi", "horns_spiral"}:
            feats.append({"op": "horns", "kind": "ram", "colour": "sand"})
        if "coat_long" in gaps:
            feats.append({"op": "coat", "kind": "long", "colour": main, "length": 0.8, "clear_face": True})
    elif animal == "goat":
        rest = drop(rest, "ears", "tail", "shape", "nose")
        animal_op = {"op": "animal", "kind": "goat", "horn": "sand", "beard": main}
        if any(o.get("op") == "ears" and o.get("kind") == "floppy" for o in ops) or "ears_lop" in gaps:
            feats.append({"op": "side_ears", "long": True})
        if "horns" not in gaps and "horns_spiral" not in gaps:
            feats.append({"op": "horns", "kind": "nubs", "colour": "sand"})
        if gaps & {"horns_spiral", "horns_very_long"}:
            feats.append({"op": "horns", "kind": "longhorn", "colour": "sand", "size": 0.8})
        if "coat_long" in gaps or "coat_curly" in gaps:
            feats.append({"op": "coat", "kind": "teddy" if "coat_curly" in gaps else "long", "colour": main,
                          "length": 0.7, "clear_face": True})
    elif animal == "cow":
        species, animal_op = "cow", None
        rest = drop(rest, "shape:legs", "ears", "tail", "marking:tail_tip")
        # (a dark ring round each eye makes goggles: a white cow has a patch of colour there, the shaded face of a cow of one
        #  colour stays plain)
        rest = [dict(o, kind="eye_patch", amount=0.2) if o.get("kind") == "mask" else o for o in rest
                if o.get("kind") != "mask" or main in ("white", "cream")]
        switch = marking_colour(entry, "tail")
        feats.append({"op": "tail", "kind": "tuft", **({"tuft": switch} if switch else {})})
        feats.append({"op": "side_ears", "size": 1.0, "droop": 0.05})
        if gaps & {"horns", "horns_wide", "horns_lyre", "horns_curled"}:
            kind = "longhorn" if gaps & {"horns_wide", "horns_lyre"} or "longhorn" in entry["id"] else "cow"
            feats.append({"op": "horns", "kind": kind, "colour": "cream"})
            if "topknot" in gaps:
                feats[-1]["size"] = 0.75                     # (they come out of a shock of hair as wide as they are)
        if "coat_long" in gaps or "topknot" in gaps:
            feats.append({"op": "coat", "kind": "long", "colour": main})
            feats.append({"op": "coat", "kind": "topknot", "colour": main})
        feats.append({"op": "hooves", "colour": "charcoal"})
        if main not in DARK and not any(o.get("op") == "colour" and o.get("target") == "muzzle" for o in rest):
            # a bare nose: slate on the grey breeds and those the catalog gives a black one, pink on a white coat, a
            # paler flesh colour on a red or yellow one (in the coat's own colour the face had no middle)
            nose = next((o.get("colour") for o in entry["engine"]["ops"] if o.get("op") == "nose"), None)
            feats.append({"op": "colour", "target": "muzzle", "colour": "#7d7470" if nose in DARK or main in ("grey", "silver")
                          else "#f2b9ae" if main in ("white", "cream") else "#ecc3ad"})
    elif animal == "pig":
        species, animal_op = "pig", None
        rest = drop(rest, "shape:legs")
        feats.append({"op": "pig_snout"})
        if "coat_curly" in gaps or "coat_wool" in gaps:
            feats.append({"op": "coat", "kind": "teddy", "colour": main})
        if "mane" in gaps and "coat_fluffy" in gaps:
            feats.append({"op": "coat", "kind": "angora", "colour": main, "length": 0.6})
    elif animal == "bunny":
        species, animal_op = "bunny", None
        rest = drop(rest, "shape:legs")
        if "mane" in gaps:
            feats.append({"op": "coat", "kind": "lion", "colour": main})
        elif "coat_fluffy" in gaps:
            feats.append({"op": "coat", "kind": "angora", "colour": main})
        if "ears_lop_full" in gaps:
            rest = drop(rest, "ears")
            feats.append({"op": "lop_ears"})   # the engine's lop hangs right; a scaled floppy ear broke the toy
    elif animal in ("guinea", "hamster"):
        species = animal
        rest = drop(rest, "shape:legs", "ears", "tail")
        animal_op = {"op": "animal", "kind": "guinea_pig" if animal == "guinea" else "hamster"}
        if "coat_long" in gaps:
            feats.append({"op": "coat", "kind": "long", "colour": main})
        elif "coat_rosettes" in gaps:
            feats.append({"op": "coat", "kind": "rosettes", "colour": main})
        elif "coat_curly" in gaps:
            feats.append({"op": "coat", "kind": "teddy", "colour": main})
        if "hairless" in gaps:
            first = [{"op": "colour", "target": "all", "colour": "#f2c2b0"}]
    else:
        raise ValueError(animal)
    if animal == "pig" and main not in ("black", "charcoal", "chocolate") and not any(
            o.get("op") == "colour" and o.get("target") == "muzzle" for o in rest):
        # a pink snout on a pink, white or cream pig (or one with a white head), else a shade off the coat
        head = next((o["colour"] for o in rest if o.get("op") == "colour" and o.get("target") == "head"), main)
        feats.append({"op": "colour", "target": "muzzle",
                      "colour": "pink" if {main, head} & {"pink", "white", "cream"} else shade(FANCY.get(main, main), 0.86)})
    if animal in ("cow", "pig", "goat") and main in ("black", "charcoal", "chocolate") and not any(
            o.get("op") == "colour" and o.get("target") == "muzzle" for o in rest):
        feats.append({"op": "colour", "target": "muzzle", "colour": "#6b6461" if main != "chocolate" else "#a07a62"})
    out = recolour(first + ([animal_op] if animal_op else []) + rest + feats)
    if animal == "pig":
        out = [dict(o, colour=PIG_PINK) if o.get("colour") == "pink" else o for o in out]
    if animal in ("horse", "goat", "sheep") and not any(o.get("op") == "hooves" for o in out):
        pass   # the animal op adds plain hooves
    return species, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog")
    ap.add_argument("--out", default=str(HERE / "breeds_farm.json"))
    a = ap.parse_args()
    breeds = {}
    for f, animal in FILES.items():
        p = Path(a.catalog) / f"{f}.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text(encoding="utf-8")):
            if e["id"] in SKIP or e.get("kind") not in (None, "breed", "variety", "colour_morph", "species"):
                continue
            if e.get("kind") in ("species", "subspecies") and "donkey" not in e.get("group", "").lower() \
                    and f != "hamster":
                continue     # wild relatives (antelopes, zebras, wild pigs): other threads' animals
            if "wild" in e.get("group", "").lower() and f in ("pig", "cow"):
                continue
            an = animal
            if f == "hamster":
                an = "guinea" if ("species_guinea_pig" in e["engine"].get("gaps", []) or "cavy" in e["id"]
                                  or "pig" in e["id"]) else "hamster"
            species, ops = preset(e, an)
            if e["id"] in DOTS:
                spots = [o for o in ops if o.get("op") == "marking" and o.get("kind") == "spots"]
                for o in spots:
                    o["count"] = DOTS[e["id"]]
                ops = [o for o in ops if o.get("count") != 0]
            h = HAND.get(e["id"], {})
            if "ops" in h:
                ops = h["ops"]
            ops = ops + h.get("add", [])
            name = e["name"]
            noun = {"horse": "Horse", "sheep": "Sheep", "goat": "Goat", "cow": "Cow", "pig": "Pig", "bunny": "Rabbit",
                    "guinea": "Guinea Pig", "hamster": "Hamster"}[an]
            title = name if noun.lower() in name.lower() or (an == "bunny" and "lop" in name.lower()) else f"{name} {noun}"
            # a bare animal word ("pig", "корова") must stay the plain toy, never turn into this breed
            aliases = sorted({x.lower() for x in [name, title, *e.get("aliases", [])] if x}
                             - (BARE - set(h.get("aliases", []))))
            breeds[e["id"]] = {
                "species": species, "animal": e.get("animal"), "slug": e.get("slug"), "name": title,
                "name_ru": e.get("name_ru"), "aliases": aliases, "tier": e.get("popularity", {}).get("tier"),
                "rank": e.get("popularity", {}).get("rank"), "ops": ops,
            }
    out = {"about": "Farm and small-pet breed presets (rabbits, guinea pigs, hamsters, horses, cows, pigs, sheep, "
                    "goats). Generated by skill/scripts/gen_breeds_farm.py from the breed catalog plus hand-tuned "
                    "entries (breeds_farm_hand.json); farm ops are in farm.py.",
           "breeds": breeds}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(breeds), "breeds ->", a.out)


if __name__ == "__main__":
    main()
