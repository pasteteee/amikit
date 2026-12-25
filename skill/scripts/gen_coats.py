"""Write skill/coats.json: the coats of the dogs, the cats and the rabbits that have more than one (colourways.py).

    python skill/scripts/gen_coats.py <catalog breeds.json> [--report]

The breed catalogue (research thread) lists the coats of a breed in words: a name, a main colour and markings ("tan points",
"black merle patches, white collar"). They become the ops of a card here, on the card's own paint where the two have it in
common: a blue merle collie wears the white collar, blaze, chest and socks of the sable one. --report lists the words no op was
found for.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from amikit import colourways as cw, starter  # noqa: E402
from amikit.colourways import dyed, main_yarn, mark  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "coats.json"
YARN = {**{w: h[0] for w, h in cw.HUES.items()}, "rust": "rust", "orange": "ginger", "pink": "#e9bfb0", "biscuit": "#ead0a4"}
# shades the catalogue has words for in a marking
SHADES = {"dark red": "#7d2f22", "badger grey": "#8b8177", "slate-blue": "#5d6b7b", "steel blue": "#5d6b7b", "red-brown": "rust",
          "light grey": "silver", "pale orange": "apricot", "milk-chocolate": "#6a4630", "grizzle": "#6f6259", "sable": "#6b4a35"}
# what a marking names, the longest words first; a phrase can name several ("liver head and ears")
PLACES = (
    ("points", r"\bpoints\b.*"), ("nose", r"\bnose\b"), ("tail_tip", r"tail tip|top of tail|tail plume|dark tail"),
    ("ear_tips", r"ear (?:tips|rims|backs|fringes)"), ("eyebrows", r"eyebrow(?: dots| spots)?s?"),
    ("forehead", r"forehead spot"), ("eye_patch", r"patch over one eye|(?<!patches )eye patch\b|half-face$"),
    ("head_mask", r"on head sides/eyes|(?:head|eye|half-face) patches|patches on head|head and saddle patches"),
    ("shaded", r"tipped (?:back|saddle)|\btipping\b.*|hair tips|\btips\b|shading|darker back"),
    ("one_spot", r"(?:saddle|rump|body) (?:spot|patch)\b|(?<=black )patch$"), ("saddle", r"saddle(?:/mantle)?|mantle"),
    ("blaze", r"blaze"), ("collar", r"ruff collar|collar|ruff"), ("chest", r"chest|bib"), ("belly", r"belly|underside"),
    ("socks", r"socks|paws|feet|legs(?: inside)?|toes"), ("muzzle", r"muzzle|beard"), ("mask", r"(?:face )?mask"),
    ("cheeks", r"cheeks"), ("urajiro", r"urajiro"), ("merle", r"merle(?: patches)?|dapple"),
    ("brindle", r"brindle(?: stripes| patches)?|brindling|stripes"), ("roan", r"roan|ticked|ticking|flecks|grizzled"),
    ("dots", r"round \w+ spots|(?:liver|chocolate|black) spots"), ("spots", r"patches|spots"), ("head", r"\bhead\b|\bface\b"),
    ("ears", r"\bears?\b"))
# the order they are painted in: the white of the socks goes over a merle or a brindle coat
ORDER = ("colour", "merle", "brindle", "saddle", "mask", "blaze", "collar", "chest", "belly", "socks", "tail_tip", "ear_tips",
         "tan_points", "eyebrows", "eye_patch", "spot", "spots", "roan", "nose", "eyes")
RUSSIAN = {"pepper and salt": "перец с солью", "salt and pepper": "перец с солью", "wild boar": "кабаний", "wolf grey": "волчье-серый",
           "natural": "природный", "grizzle": "седой", "red with urajiro": "рыжий с урадзиро", "fawn (Isabella)": "изабелловый",
           "tan and white": "светло-коричневый с белым", "white with patches": "белый с пятнами", "white with patch": "белый с пятном",
           "japanese": "японский", "magpie": "сорочий", "castor": "кастор", "summer": "летний", "steel grey": "стальной",
           "chinchilla-shaded": "затушёванный шиншилловый", "coloured": "цветной", "dalmatian": "далматиновый",
           "deadgrass": "цвета сухой травы", "frosty": "морозный", "havana (chocolate)": "гавана", "light coffee": "светло-кофейный",
           "king charles (black and tan)": "кинг-чарльз", "prince charles (tricolour)": "принц Чарльз", "pepper": "перечный",
           "mi-ke (calico)": "ми-ке", "pink (white skin)": "розовый", "pink skin": "розовый", "rufous": "огненно-рыжий",
           "snow (seal lynx point)": "снежный", "tort": "черепаховый", "ruby-eyed white": "белый красноглазый",
           "blue-eyed white": "белый голубоглазый", "white with odd eyes": "белый разноглазый", "white (odd-eyed)": "белый разноглазый",
           "seal point and white": "сил-пойнт с белым", "seal point with white gloves": "сил-пойнт в белых перчатках",
           "seal bicolour": "сил-биколор", "seal and white": "сил-пойнт с белым", "blue mitted": "голубой с белыми лапками",
           "grizzle and tan": "седой с подпалом", "white with tan head": "белый с рыжей головой",
           "white with eye patch": "белый с пятном у глаза", "white with black points": "белый с чёрными ушками и лапками",
           "white with badger markings": "белый с барсучьими отметинами", "dun with black mask": "палевый с чёрной маской",
           "black otter": "чёрный оттер", "siamese sable": "сиамский соболиный", "blue leopard (merle)": "голубой леопардовый",
           "red leopard": "рыжий леопардовый", "tricolour belton": "трёхцветный крапчатый"}
# the end of a name that adds something to the coat: its Russian words
ENDS = ((" with black mask", " с чёрной маской"), (" with mask", " с маской"), (" dutch", " голландский"))
# coats the catalogue describes by a word only ("white band"): what the breed looks like in them
HAND = {
    ("dutch-rabbit", "blue dutch"): ["white blaze", "white collar", "white socks", "white muzzle", "white front legs"],
    ("dutch-rabbit", "chocolate dutch"): ["white blaze", "white collar", "white socks", "white muzzle", "white front legs"],
}


def tone(yarn: str, k: float) -> str:
    """A darker (k < 1) or a lighter (k > 1) shade of a yarn."""
    from amikit.custom import PALETTE
    h = PALETTE.get(yarn, (yarn,))[0]
    return "#" + "".join(f"{round(c * k if k < 1 else c + (255 - c) * (k - 1)):02x}" for c in (int(h[i:i + 2], 16) for i in (1, 3, 5)))


def hue(phrase: str, main: str) -> str | None:
    """The yarn of a marking: its colour word, else a shade of the coat."""
    for words, yarn in SHADES.items():
        if words in phrase:
            return yarn
    named = [w for w in re.findall(r"[a-z]+", phrase) if w in YARN or w == "gold"]
    if named:
        return YARN[cw.words(named[0])[0]] if cw.words(named[0]) else YARN[named[0]]
    if re.search(r"\bdark", phrase):
        return "charcoal" if cw.dark(tone(main, 0.75)) or main in ("grey", "silver") else tone(main, 0.55)
    if re.search(r"\b(?:light|pale)", phrase):
        return tone(main, 1.55)
    return None


def places(phrase: str) -> list[str]:
    found, rest = [], re.sub(r"\(.*?\)", "", phrase.lower())
    for place, pattern in PLACES:
        if re.search(pattern, rest):
            found.append(place)
            rest = re.sub(pattern, " ", rest)
    return found


def dog_marks(phrases, main, unknown) -> list[dict]:
    ops: dict[tuple, dict] = {}

    def add(o):
        ops.setdefault((o["op"], o.get("kind") or o.get("target") or o.get("where")), o)

    for phrase in phrases:
        c, found = hue(phrase, main), places(phrase)
        if main == "white" and "patch" in phrase and re.search("brindle|merle", phrase):       # (patches of it on a white dog)
            c, found = ("brown", "charcoal")["merle" in phrase], ["eye_patch" if "eye" in phrase else "spots"]
        if not found:
            unknown.append(phrase)
        for place in found:
            if place == "points":
                add(mark("tan_points", c or "tan"))
            elif place in ("eyebrows", "collar", "belly", "blaze", "socks", "tail_tip", "ear_tips") and c:
                add(mark(place, c))
            elif place == "chest" and c:
                add(mark("chest", c, **({"amount": 0.3} if "small" in phrase else {})))
            elif place in ("muzzle", "ears", "head") and c:
                add({"op": "colour", "target": place, "colour": c})
            elif place == "mask":
                add(mark("mask", c or "charcoal", amount=0.5))
                if c == "white":
                    add({"op": "colour", "target": "muzzle", "colour": "white"})
            elif place == "head_mask" and c:
                add(mark("mask", c, amount=0.7))
            elif place == "eye_patch":
                add(mark("eye_patch", c or "charcoal", side="L"))
            elif place == "urajiro":
                for o in ({"op": "colour", "target": "muzzle", "colour": c or "cream"}, mark("chest", c or "cream"),
                          mark("belly", c or "cream"), mark("socks", c or "cream")):
                    add(o)
            elif place == "saddle" and c:
                add(mark("saddle", c, amount=0.5))
            elif place == "shaded":
                add(mark("saddle", tone(main, 0.6), amount=0.5))
            elif place == "one_spot" and c:
                add({"op": "spot", "where": "top" if "saddle" not in phrase else "back", "colour": c, "size": "medium"})
            elif place == "forehead":
                add({"op": "spot", "where": "forehead", "colour": c or "white", "size": "small"})
            elif place == "merle":
                pale = cw.dark(main)                              # (a black dachshund with silver flecks)
                add(mark("merle", "charcoal" if c == "black" else c or ("silver" if pale else "charcoal")))
                if not pale:
                    add(mark("spots", c or "black", amount=0.4))
            elif place == "brindle":
                add(cw.brindle(main))
            elif place == "roan":
                add(mark("roan", c or tone(main, 1.6 if cw.dark(main) else 0.6), amount=0.35))
            elif place == "dots":
                add(mark("spots", c, count=24, seed=5))
                add({"op": "colour", "target": "ears", "colour": c})
            elif place == "spots" and c:
                add(mark("spots", c, amount=0.35))
            elif place == "nose" and c:
                add({"op": "nose", "colour": c})
    if ("colour", "head") in ops:                                    # (the ears are pieces of their own)
        add({**ops["colour", "head"], "target": "ears"})
    return list(ops.values())


def key(o):
    return o["op"], o.get("kind") or o.get("target") or o.get("where")


def strong(ops) -> set[str]:
    """The colours of the markings but for the white and the cream ones."""
    return {o["colour"] for o in ops if isinstance(o.get("colour"), str) and o.get("target") != "all" and o["op"] != "eyes"
            and o["colour"] not in ("white", "cream", "nose_pink", "black" if o["op"] == "nose" else "")}


# coats named by a shade finer than their main colour in the catalogue: {word: the main colours it stands for}
FINER = {"blue": ("grey", "charcoal"), "isabella": ("fawn",), "wheaten": ("sand", "cream", "fawn"), "cinnamon": ("caramel",),
         "lemon": ("cream", "sand"), "honey": ("caramel",)}


def dog_yarn(card, coat, same) -> str:
    """The yarn of the coat; the card's own where the catalogue has them in one colour (a card's shades are tuned by eye)."""
    name = cw.words(coat["name"])
    finer = next((w for w in name if coat["main"] in FINER.get(w, ())), None)
    if finer and not set(name) & set(cw.PATTERNS):
        return YARN[finer]
    return main_yarn(card["ops"]) if same else YARN[coat["main"]]


def dog_ops(card, coat, phrases, unknown, same) -> list[dict]:
    own, main = [o for o in card["ops"] if cw.paints(o)], dog_yarn(card, coat, same)
    white, own_yarn = main == "white", main_yarn(card["ops"])
    own.remove(dyed(own_yarn))
    new = dog_marks(phrases, main, unknown)
    if white:                                                       # (tan points on a white dog: the dots over its eyes)
        new = [{**o, "kind": "eyebrows"} if o.get("kind") == "tan_points" else o for o in new]
    kinds, before, now = {o.get("kind") for o in new}, strong(own), strong(new)
    if cw.alike(main, own_yarn) and len(before) == len(now) == 1 and kinds & {"spots", "mask", "roan"}:
        # the same patches in another colour: a liver and white Brittany beside the orange and white one
        (was,), (is_,) = before, now
        painted = [{**o, "colour": is_} if o.get("colour") == was else o for o in own]
        new = painted + [o for o in new if key(o) not in set(map(key, painted))]
    elif not white or own_yarn == "white":
        # (a white dog has nothing of a coloured one)
        have, hues = set(map(key, new)), {o.get("colour") for o in new} | ({"white"} if white else set())
        new += [o for o in own if o.get("colour") in hues and key(o) not in have]
    have = set(map(key, new))
    patch = next((o["colour"] for o in new if o.get("kind") in ("spots", "mask") and "count" not in o), None)
    if white and patch and "merle" not in kinds and not have & {("colour", "head"), ("marking", "eye_patch")}:
        # patches on a white dog: its ears and its eyes are in them, a white blaze between
        new += [o for o in ({"op": "colour", "target": "ears", "colour": patch}, mark("mask", patch, amount=0.7),
                            mark("blaze", "white")) if key(o) not in have]
    if "tan_points" in kinds:                                       # (they are the dots, the muzzle and the paws)
        point = next(o["colour"] for o in new if o.get("kind") == "tan_points")
        new = [o for o in new if o.get("colour") != point or key(o) not in {("colour", "muzzle"), ("marking", "muzzle"),
                                                                            ("marking", "socks"), ("marking", "eyebrows")}]
    if ("colour", "head") in map(key, new):
        new = [o for o in new if o.get("kind") != "mask"]
    headed = {key(o) for o in new} & {("colour", "head"), ("marking", "mask")}
    new = [o for o in new if o.get("colour") != main or headed and (o.get("kind") in ("blaze", "muzzle") or o.get("target") == "muzzle")]
    muzzle = next((o["colour"] for o in new if o.get("target") == "muzzle" or o.get("kind") == "mask"), None)
    new = [{**o, "muzzle": False} if o.get("kind") == "blaze" and muzzle and cw.dark(muzzle) and not white else o for o in new]
    details = cw.dog_details([dyed(main)] + new)
    if main in ("white", "cream") and {"liver", "chocolate"} & strong(new):
        details = [{"op": "nose", "colour": "liver"}] + [d for d in details if d["op"] != "nose"]
    if "merle" in {o.get("kind") for o in new} and not cw.dark(main):
        details = [d for d in details if d["op"] != "eyes"] + [{"op": "eyes", "colour": "eye_blue"}]
    eyes = next((o["colour"] for o in card["ops"] if o["op"] == "eyes" and o.get("colour")), cw.IRIS)
    if eyes != cw.IRIS and not any(o.get("kind") == "merle" for o in card["ops"]):         # (a husky's are blue in every coat)
        details = [d for d in details if d["op"] != "eyes"]
    new += [d for d in details if d["op"] not in {o["op"] for o in new}]
    rank = {k: i for i, k in enumerate(ORDER)}
    new.sort(key=lambda o: rank.get(o.get("kind") if o["op"] == "marking" else o["op"], 99))
    return [dyed(main)] + new


# coats of a cat the catalogue names finer than their main colour: {word: (the main colours it stands for, its yarn)}
CAT_FINER = {"lilac": (("silver", "grey"), "#b7a9ad"), "cinnamon": (("caramel",), "#b1703f"), "champagne": (("caramel",), "#d7b08a"),
             "blue": (("grey",), "#8a9099")}


def cat_ops(card, coat, phrases, unknown, same) -> list[dict]:
    own, name, text = [o for o in card["ops"] if cw.paints(o)], coat["name"].lower(), ", ".join(phrases).lower()
    named = cw.words(name)
    yarn = next((y for w, (mains, y) in CAT_FINER.items() if w in named and coat["main"] in mains), None) or {
        "chocolate": "#6a4330", "brown": "#9a7f62" if re.search(r"stripe|spot|tick|tabby|patches", name + text) else "#7a5540"}.get(
        coat["main"], YARN[coat["main"]])
    eyes = [{"op": "eyes", "colour": c} for w, c in (("green eyes", "green"), ("copper eyes", "#cf7a2a"), ("blue eyes", "eye_blue"))
            if w in text + name]
    white = len(re.findall(r"white (?:chest|paws|bib|muzzle|socks|legs|mitts)", text)) or "and white" in name
    if "point" in text or "dark mask" in text or "point" in name or "mask" in text:
        tint = next((cw.POINTS[w] for w in (*named, *cw.words(text)) if w in cw.POINTS and w != "cream"), cw.SEAL)
        gloves = re.search(r"white|mitt", name + text)
        ops = cw.pointed(tint, own if gloves else [mark("points", tint)] * any(o.get("kind") == "points" for o in own))
        if "mink" in name:                                          # (the points are a darker shade of a coloured coat)
            ops = [dyed(yarn)] + [{**o, "colour": tone(yarn, 0.6)} if o.get("kind") == "points" else o for o in ops[1:]]
        if gloves and not any(o.get("colour") == "white" for o in ops[1:]):
            ops += [mark("chest", "white", amount=0.4), mark("socks", "white", amount=0.35)]
        return ops
    if "calico" in name:
        return [dyed("white"), mark("calico", "#d97a32", dark="#2b2626")]
    if "tortie" in name:
        return cw._cat(own, named)
    if re.search(r"\bvan\b", name) or "head patches" in text:
        return [dyed("white"), mark("van", "#e2b27c" if "cream" in name else "#c66a2c")]
    if re.search(r"(?:black|ginger|grey|cream) patches", text):
        c = YARN[re.search(r"(black|ginger|grey|cream) patches", text).group(1)]
        return [dyed(c), mark("bicolor", "white", amount=0.55)]
    drawn = None
    kinds = {o.get("kind") for o in own}
    if re.search(r"rosette|spots", text) and not kinds & {"leopard", "cheetah", "spots"}:
        drawn = [mark("leopard", "black", amount=0.5, seed=5)]
    elif re.search(r"marbled|swirls", text):
        drawn = [mark("marble", "black")]
    elif re.search(r"stripes", text) and not kinds & {"stripes", "marble"}:
        drawn = [mark("stripes", "black")]
    elif re.search(r"tipp|shaded|chinchilla", text + name):
        drawn = [mark("ear_tips", "black", amount=0.3), mark("tail_tip", "black")]
    elif re.search(r"tick", text) and "ticked" not in kinds:
        drawn = [mark("ticked", "black")]
    elif not re.search(r"stripe|spot|rosette|tick|marbl", text):
        drawn = []
    ops = cw.cat_coat(own, yarn, drawn)
    if "smoke" in name:
        ops = [dyed(yarn)] + [o for o in ops[1:] if o.get("kind") in ("leopard", "cheetah")] + [mark("chest", "silver", amount=0.4)]
    ops = [o for o in ops if o.get("kind") not in ("bicolor", "chest", "belly", "blaze", "socks") and o.get("target") != "muzzle"
           or "smoke" in name]
    if white:
        ops.append(mark("bicolor", "white", amount=0.4))
    elif "cream" in text or yarn in ("golden", "ginger", "#9a7f62"):
        ops.append(mark("chest", "cream", amount=0.4))
    if "pink belly" in text:
        ops.append(mark("chest", "#e9c4b4", amount=0.4))
    if "one blue eye" in text:
        eyes = [{"op": "eyes", "colour": "eye_blue", "side": "L"}, {"op": "eyes", "colour": "golden", "side": "R"}]
    return ops + eyes


def bunny_ops(card, coat, phrases, unknown, same) -> list[dict]:
    own = [o for o in card["ops"] if cw.paints(o)]
    main = {"blue": "#8b939c", "red": "#a6552c"}.get(coat["main"], YARN[coat["main"]])
    ops = [dyed(main)]
    for phrase in phrases:
        c = {"#6d7680": "#8b939c"}.get(hue(phrase, main), hue(phrase, main))
        if "points" in phrase and c:
            c = "#6b4f3c" if "dark" in phrase else c
            ops += [{"op": "colour", "target": "ears", "colour": c}, {"op": "nose", "colour": c},
                    {"op": "colour", "target": "paws", "colour": c}, mark("tail_tip", c)]
        elif "patches" in phrase and c:
            ops += [mark("spots", c, amount=0.4), {"op": "colour", "target": "ears", "colour": c}]
        elif "bands" in phrase:                                       # (a magpie: the harlequin's face and ears on white)
            ops += [o for o in own if o != dyed(main_yarn(own))]
        elif "front legs" in phrase:
            ops.append({"op": "colour", "target": "front_legs", "colour": c})
        elif "belly" in phrase and c:
            ops += [mark("belly", c), {"op": "colour", "target": "muzzle", "colour": c}]
        elif "ear tips" in phrase:
            ops.append(mark("ear_tips", c))
        elif "eyes" in phrase:
            ops.append({"op": "eyes", "colour": "eye_blue"})
        elif "ears" in phrase and c:
            ops.append({"op": "colour", "target": "ears", "colour": c})
        elif found := [p for p in places(phrase) if p in ("blaze", "collar", "socks", "muzzle")]:
            ops += [{"op": "colour", "target": "muzzle", "colour": c} if p == "muzzle" else mark(p, c) for p in found]
        else:
            unknown.append(phrase)
    seen: set = set()
    return [o for o in ops if key(o) not in seen and not seen.add(key(o)) and (o.get("colour") != main or o.get("target") == "all")]


def russian_name(name: str) -> str:
    """"fawn with black mask" -> "палевый с чёрной маской"."""
    end, end_ru = next((e for e in ENDS if name.endswith(e[0])), ("", ""))
    return RUSSIAN.get(name) or cw.russian(cw.words(name.removesuffix(end).split(" (")[0])) + end_ru


def own_index(card, coats) -> int | None:
    """Which of the catalogue's coats the card paints: the one with its main colour, else the first if it is not far off."""
    main = main_yarn(card["ops"])
    fits = [i for i, c in enumerate(coats) if cw.alike(YARN[c["main"]], main, 6)]
    named = [i for i, c in enumerate(coats) if any(cw.alike(YARN[w], main, 6) for w in cw.words(c["name"])[:1] if w in cw.HUES)]
    return next(iter(fits + named), 0 if cw.alike(YARN[coats[0]["main"]], main, 30) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    entries = {(e["animal"], e["slug"]): e for e in json.loads(Path(a.catalog).read_text(encoding="utf-8"))["breeds"]}
    make = {"dog": dog_ops, "cat": cat_ops, "bunny": bunny_ops}
    lines, unknown, other, nameless = [], [], [], set()
    for bid, card in starter.breeds().items():
        entry = entries.get((card["species"], card.get("slug") or card.get("site"))) if card["species"] in make else None
        coats = entry["toy"].get("colourways") if entry else None
        if not coats:
            continue
        first = own_index(card, coats)
        if first is None:                                           # (a card in a colour the catalogue does not list)
            shade = min(cw.HUES, key=lambda w: cw.apart(YARN[w], main_yarn(card["ops"])))
            coats, first = [{"name": shade, "main": shade}, *coats], 0
            other.append(f"{bid} ({main_yarn(card['ops'])}): {shade}, not one of {[c['name'] for c in coats[1:]]}")
        elif first:
            other.append(f"{bid} ({main_yarn(card['ops'])}): {coats[first]['name']}, not {coats[0]['name']}")
        out = []
        for i, coat in sorted(enumerate(coats), key=lambda c: c[0] != first):
            item = {"name": coat["name"], "name_ru": russian_name(coat["name"])}
            if not item["name_ru"]:
                nameless.add(coat["name"])
            if i != first:
                missed: list[str] = []
                item["ops"] = make[card["species"]](card, coat, HAND.get((entry["slug"], coat["name"]), coat["markings"]), missed,
                                                    coat["main"] == coats[first]["main"])
                unknown += [f"{bid} / {coat['name']}: {m}" for m in missed]
            out.append("   " + json.dumps(item, ensure_ascii=False))
        lines.append(f"  {json.dumps(bid)}: [\n" + ",\n".join(out) + "]")
    about = ("The coats of the breeds that have several (colourways.py): first the one the breed's card paints, then the others with "
             "the ops that paint them. Written by skill/scripts/gen_coats.py from the breed catalogue.")
    OUT.write_text(f'{{\n "about": {json.dumps(about)},\n "coats": {{\n' + ",\n".join(lines) + "\n }\n}\n", encoding="utf-8")
    print(len(lines), "breeds ->", OUT)
    if a.report:
        print("the card's coat is not the first:", *other, sep="\n    ")
        print("no op for:", *unknown, sep="\n    ")
        print("no Russian name for:", sorted(nameless))


if __name__ == "__main__":
    main()
