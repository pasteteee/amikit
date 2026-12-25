"""The other coats of a breed: a chocolate Labrador, a blue merle collie, a blue point Siamese.

The card of a breed (skill/breeds*.json) paints the coat the breed is best known in. skill/coats.json names that one first, then
the others, each with the ops that paint it (skill/scripts/gen_coats.py writes them from the breed catalogue):

    "labrador": [{"name": "yellow", "name_ru": "песочный"},
                 {"name": "chocolate", "name_ru": "шоколадный", "ops": [{"op": "colour", "target": "all", ...}, ...]}, ...]

    words = said("чёрная такса с красным бантом", ("такса",))    # ("black",): what stands beside its name, not what it wears
    coat = choose("dachshund", card, words)                     # {"name": "black and tan", "name_ru": ..., "ops": [...]}
    ops = dress(card["ops"], coat)                              # the build, the ears and the tail of the breed in that coat

A coat that is not there (a blue dachshund, a black and white Great Dane) is mixed from its words.
"""
from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path

COATS = Path(__file__).resolve().parent / "skill" / "coats.json"

# a colour of a coat: (its yarn, the family of colours it is taken for, other words for it, the Russian ones)
HUES = {
    "black": ("black", "dark", "ebony", "чёрный вороной"),
    "charcoal": ("charcoal", "dark", "graphite", "графитовый угольный"),
    "white": ("white", "white", "snowy", "белый белоснежный"),
    "cream": ("cream", "pale", "ivory buff", "кремовый сливочный"),
    "grey": ("grey", "grey", "gray", "серый"),
    "silver": ("silver", "grey", "platinum", "серебристый серебряный платиновый"),
    "blue": ("#6d7680", "grey", "slate", "голубой"),
    "lilac": ("#b5a7ab", "grey", "lavender", "лиловый лавандовый"),
    "fawn": ("fawn", "yellow", "", "палевый"),
    "sand": ("sand", "yellow", "sandy yellow beige blond", "песочный жёлтый бежевый"),
    "golden": ("golden", "yellow", "gold", "золотистый золотой"),
    "honey": ("#d9a45a", "yellow", "", "медовый"),
    "wheaten": ("#dcbf8e", "yellow", "wheat straw", "пшеничный соломенный"),
    "lemon": ("#e6cb88", "yellow", "", "лимонный"),
    "champagne": ("#e2c6a2", "yellow", "", "шампанский"),
    "isabella": ("#c2a58f", "yellow", "", "изабелловый"),
    "caramel": ("caramel", "yellow", "", "карамельный"),
    "apricot": ("apricot", "apricot", "peach", "абрикосовый персиковый"),
    "ginger": ("ginger", "red", "orange", "рыжий оранжевый"),
    "red": ("rust", "red", "ruby stag flame sorrel", "рыжий красный рубиновый"),
    "copper": ("#a85f32", "red", "", "медный"),
    "chestnut": ("#8f4f2e", "brown", "mahogany", "каштановый махагоновый"),
    "cinnamon": ("#b1703f", "red", "", "коричный"),
    "tan": ("tan", "tan", "", "подпалый"),
    "brown": ("brown", "brown", "", "коричневый бурый"),
    "chocolate": ("chocolate", "brown", "choc choco", "шоколадный"),
    "liver": ("liver", "brown", "", "печёночный"),
    "seal": ("#4a3328", "brown", "сил", ""),
}
# the colours of an animal without a coat, as bright as yarn is: a pink octopus, a blue dragon (on a cat blue is a grey)
SKINS = {
    "pink": ("#f0a3bd", "rose", "розовый"),
    "red": ("#d8564a", "scarlet crimson", "красный алый"),
    "coral": ("#ef8a75", "", "коралловый"),
    "peach": ("#f4bd97", "", "персиковый"),
    "orange": ("#f0923f", "", "оранжевый рыжий"),
    "yellow": ("#f5cf5f", "", "жёлтый"),
    "lemon": ("#f9e38c", "", "лимонный"),
    "lime": ("#a4cf78", "", "салатовый"),
    "green": ("#86c47a", "", "зелёный"),
    "mint": ("#a9dcc3", "", "мятный"),
    "turquoise": ("#58b9b2", "teal aqua", "бирюзовый"),
    "blue": ("#6a9edb", "", "синий"),
    "sky": ("#a5d2f0", "", "голубой"),
    "purple": ("#9a7fd1", "violet", "фиолетовый"),
    "lilac": ("#c3aee6", "lavender", "сиреневый лиловый лавандовый"),
    "sand": ("sand", "sandy beige", "песочный бежевый"),
    **{k: HUES[k][:1] + HUES[k][2:] for k in ("black", "white", "cream", "grey", "brown", "golden")},
}
# what is drawn on a coat: (other words for it, the Russian ones)
PATTERNS = {
    "tricolour": ("tricolor tricoloured tricolored tri триколор", "трёхцветный"),
    "brindle": ("brindled", "тигровый"),
    "merle": ("dapple dappled мерль", "мраморный"),
    "harlequin": ("арлекин", "арлекиновый"),
    "roan": ("ticked ticking tick belton speckled speckle mottled", "чалый крапчатый"),
    "sable": ("", "соболиный"),
    "spotted": ("patches patched spots pied piebald parti broken pinto", "пятнистый пегий"),
    "tabby": ("striped lynx mackerel табби", "полосатый"),
    "point": ("points pointed colourpoint colorpoint пойнт колорпойнт", ""),
    "calico": ("калико", ""),
    "tortie": ("tortoiseshell", "черепаховый"),
    "smoke": ("smoky", "дымчатый"),
    "blenheim": ("бленхейм", ""),
    "agouti": ("агути", ""),
    "sesame": ("сезам", "кунжутный"),
    "chinchilla": ("", "шиншилловый"),
    "biscuit": ("", "бисквитный"),
    "bronze": ("", "бронзовый"),
    "mustard": ("", "горчичный"),
    "ruddy": ("", "дикий"),
    "mink": ("", "норковый"),
}
ENDING = re.compile(r"(?:еньк)?(?:ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ому|ему|ую|юю|ым|им|ом|ем|ых|их|о|е)")
# the words that part an animal from what it wears, holds or sits in ("a pug with a red bow": not a red pug)
APART = frozenset("with in on of at by wearing holding who that named called с со в во на под за у из для который которая".split())


def norm(text: str) -> str:
    return " " + re.sub(r"[^a-zа-я0-9]+", " ", (text or "").lower().replace("ё", "е")).strip() + " "


# ------------------------------------------------------------------------------------------------ the words
@lru_cache(maxsize=2)
def _lexicon(skin: bool = False) -> tuple[dict[str, str], dict[str, str]]:
    exact, stems = {}, {}
    named = {k: v[1:] for k, v in SKINS.items()} if skin else {**{k: v[2:] for k, v in HUES.items()}, **PATTERNS}
    for word, (other, russian) in named.items():
        exact.update({w: word for w in (word, *other.split())})
        for adjective in russian.split():
            stems.setdefault(norm(adjective).strip()[:-2], word)
    return exact, stems


def _word(token: str, skin: bool = False) -> str | None:
    exact, stems = _lexicon(skin)
    return exact.get(token) or next((w for stem, w in stems.items() if token.startswith(stem)
                                     and ENDING.fullmatch(token, len(stem))), None)


def words(text: str, skin: bool = False) -> tuple[str, ...]:
    """The coat words in a text, each once: "чёрно-белый" -> ("black", "white"). `skin`: of an animal without a coat (SKINS)."""
    return tuple(dict.fromkeys(w for w in (_word(token, skin) for token in norm(text).split()) if w))


def said(text: str, names=(), skin: bool = False) -> tuple[str, ...]:
    """The coat words a text gives an animal called by one of the names: those that stand beside its name, before "with",
    "in" and the like. The name itself says nothing of the coat: a golden retriever, a grey wolf."""
    t = norm(text)
    name = max((n for n in map(norm, names) if n in t), key=len, default=None)
    before, _, after = t.partition(name) if name else (t, "", "")
    near: list[str] = []
    for token in before.split():
        near = [] if token in APART else near + [token]
    for token in after.split():
        if token in APART:
            break
        near.append(token)
    return words(" ".join(near), skin)


def _family(word: str) -> str:
    return HUES[word][1] if word in HUES else word


def _names(name: str) -> list[tuple[str, ...]]:
    """The coat words of a coat's name, once for each of its names: "blue (grey)", "golden / red". What it has the colour with
    is left out (a "fawn with black mask" is a fawn one), and the eyes of a "ruby-eyed white"."""
    plain = re.sub(r"\w+-eyed\b", "", name)
    return [w for w in (words(re.split(r"\b(?:with|с)\b", part)[0]) for part in re.split(r"[/()]", plain)) if w]


def english(coat_words) -> str:
    return " ".join([" and ".join(w for w in coat_words if w in HUES)] + [w for w in coat_words if w in PATTERNS]).strip()


def russian(coat_words) -> str:
    """The Russian name of a coat: "чёрно-белый", "голубой мраморный"."""
    def called(word):
        if word == "tan" and coat_words[0] in ("tan", "white"):        # (beside a dark coat it is its tan points)
            return "рыжий" if coat_words[0] == "white" else "светло-коричневый"
        other, adjectives = HUES[word][2:] if word in HUES else PATTERNS[word]
        return next(w for w in (*adjectives.split(), *other.split()) if w[0] > "z")

    def joint(name):
        return (name[:-2] + ("е" if name[-3] in "жшчщц" else "о") if name.endswith("й") else name) + "-"

    hues, drawn = (list(dict.fromkeys(called(w) for w in coat_words if w in group)) for group in (HUES, PATTERNS))
    if {"tabby", "point"} <= set(coat_words):
        drawn = ["табби-пойнт"]
    if hues == ["белый"] and coat_words[0] in PATTERNS:
        return " ".join(drawn) + " с белым"
    return " ".join(["".join(map(joint, hues[:-1])) + h for h in hues[-1:]] + drawn).replace("сил ", "сил-")


# ------------------------------------------------------------------------------------------------ the choice
@lru_cache(maxsize=1)
def _coats() -> dict[str, list[dict]]:
    return json.loads(COATS.read_text(encoding="utf-8"))["coats"]


def of(breed: str) -> list[dict]:
    """The coats of a breed, the one its card paints first (that one has no `ops`)."""
    return _coats().get(breed, [])


def choose(breed: str, card: dict, coat) -> dict | None:
    """The coat of a breed called by its name ("fawn with black mask") or by the words said() of it: one of its own, the one
    they come closest to (a black dachshund is black and tan, a red Border Collie red and white), else a coat mixed from
    them. None if that is the colour its card has."""
    if isinstance(coat, str):
        own = next((c for c in of(breed) if norm(coat) in (norm(c["name"]), norm(c["name_ru"]))), None)
        if own:
            return own
    coat_words = next(iter(_names(coat)), ()) if isinstance(coat, str) else coat
    if not coat_words:
        return None
    named = [(coat, name) for coat in of(breed) for name in _names(coat["name"])]
    if card["species"] == "bunny" and "spotted" not in coat_words:           # (a "broken black" rabbit is a white one with patches)
        named = [n for n in named if "spotted" not in n[1]]
    for view in (str, _family):
        want = {view(w) for w in coat_words}
        for coat, name in named:
            if {view(w) for w in name} == want:
                return coat
    want, lead = {_family(w) for w in coat_words}, next((_family(w) for w in coat_words if w in HUES), None)
    near = [(len(name), i, coat) for i, (coat, name) in enumerate(named) if want <= {_family(w) for w in name}
            and lead in (None, next((_family(w) for w in name if w in HUES), None))]
    if near:
        return min(near, key=lambda n: n[:2])[2]
    has = main_yarn(card["ops"])
    same = has and len(coat_words) == 1 and coat_words[0] in HUES and alike(HUES[coat_words[0]][0], has)
    patched = card["species"] == "bunny" and any(o.get("kind") == "spots" for o in card["ops"])
    return None if same and not patched else mix(card, coat_words)


# ------------------------------------------------------------------------------------------------ the paint
WHITES = ("blaze", "chest", "socks", "tail_tip")            # where a dog has white on a coat of another colour
IRIS = "#7a4a22"                                            # brown eyes, which show on a dark coat
SEAL, POINTS = "#3e2a20", {"blue": "#8e98a6", "grey": "#8e98a6", "chocolate": "#6a4630", "lilac": "#a8979b", "red": "#c8682c",
                           "ginger": "#c8682c", "cream": "#dcae78"}
CAT_YARN = {"blue": "#8a9099", "grey": "grey", "brown": "#9a7f62", "lilac": "#b7a9ad", "red": "ginger", "chocolate": "#6a4330"}
# the stripes and spots of a cat on a coat of this yarn
STRIPES = {"ginger": "rust", "silver": "charcoal", "grey": "charcoal", "#8a9099": "#565d68", "#9a7f62": "#3e3026",
           "cream": "caramel", "golden": "#7a4f26", "#b7a9ad": "#8d7c80", "caramel": "brown", "sand": "brown", "fawn": "brown",
           "apricot": "#b5703f", "white": "silver", "charcoal": "black"}


def paints(op: dict) -> bool:
    """Is it an op that only colours a toy? (A wrinkled brow is a fold.)"""
    return op["op"] in ("colour", "spot") or op["op"] == "marking" and op.get("kind") != "wrinkles"


def dyed(yarn: str) -> dict:
    return {"op": "colour", "target": "all", "colour": yarn}


def mark(kind: str, yarn: str, **more) -> dict:
    return {"op": "marking", "kind": kind, "colour": yarn, **more}


def main_yarn(ops: list[dict]) -> str | None:
    return next((o["colour"] for o in ops if o["op"] == "colour" and o.get("target") == "all"), None)


def _lab(yarn: str):
    from . import custom
    return custom._lab(custom.PALETTE.get(yarn, (yarn,))[0])


def apart(a: str, b: str) -> float:
    return sum((x - y) ** 2 for x, y in zip(_lab(a), _lab(b))) ** 0.5


def alike(a: str, b: str, off: float = 12.0) -> bool:
    return apart(a, b) < off


def dark(yarn: str) -> bool:
    return _lab(yarn)[0] < 38


def brindle(yarn: str) -> dict:
    """The stripes of a brindle dog: dark ones, on a black coat brown ones."""
    return mark("brindle", "#7a5638" if _lab(yarn)[0] < 30 else "charcoal", shade=0.6)


def swap(own: list[dict], yarn: str) -> list[dict]:
    """The paint of a card on a coat of another colour, without the markings that would not show on it. A white one has none:
    a white Shepherd wears no black saddle."""
    rest = [o for o in own if o != dyed(main_yarn(own))] if yarn != "white" else []
    return [dyed(yarn)] + [o for o in rest if not (isinstance(o.get("colour"), str) and alike(o["colour"], yarn))]


def dog_details(ops: list[dict]) -> list[dict]:
    """The nose and the eyes that go with a dog's coat, by the colour round its eyes: a chocolate one has a liver nose and amber
    eyes, one with a black head brown eyes."""
    face = next((o["colour"] for o in ops if o.get("kind") == "mask" and o.get("amount", 0.5) >= 0.7
                 or o["op"] == "colour" and o.get("target") == "head"), main_yarn(ops))
    light, a, _ = _lab(face)
    if light < 38 and a > 6 and not any(o.get("kind") == "brindle" for o in ops):
        return [{"op": "nose", "colour": "liver"}, {"op": "eyes", "colour": "amber"}]
    return [{"op": "nose", "colour": "black"}] + ([{"op": "eyes", "colour": IRIS}] if light < 38 else [])


def _dog(own: list[dict], coat_words) -> list[dict]:
    hues, drawn = [w for w in coat_words if w in HUES], {w for w in coat_words if w in PATTERNS}
    yarn = [HUES[h][0] for h in hues]
    white = [o for o in own if o.get("colour") == "white" and o.get("target") != "all"] or [mark(k, "white") for k in WHITES]
    tan = [mark("tan_points", "tan"), mark("eyebrows", "tan")]
    if "tricolour" in drawn:
        ops = [dyed("black")] + white + tan
    elif "merle" in drawn:
        base, fleck = ("#dcb795", "liver") if {_family(h) for h in hues} & {"red", "brown"} else ("silver", "black")
        ops = [dyed(base), mark("merle", "charcoal" if fleck == "black" else fleck)] + white + [
            mark("spots", fleck, amount=0.4), {"op": "eyes", "colour": "eye_blue"}]
    elif "brindle" in drawn:
        base = next((y for y in yarn if y != "white"), "brown")
        ops = [dyed(base), brindle(base)] + (white if "white" in hues else [])
    elif "sable" in drawn:
        ops = [dyed(next((y for y in yarn if y != "white"), "golden")), mark("saddle", "#6b4a35", amount=0.5)] + (
            white if "white" in hues else [])
    elif drawn & {"spotted", "roan", "harlequin"} or hues[:1] == ["white"] and len(hues) > 1:
        spot = next((y for y in yarn if y != "white"), "black")
        ops = [dyed("white"), {"op": "colour", "target": "ears", "colour": spot}, mark("mask", spot, amount=0.7),
               mark("blaze", "white"), mark("spots", spot, amount=0.35)] + (
            [mark("roan", spot, amount=0.35)] if "roan" in drawn else [])
    elif "tan" in hues[1:]:
        ops = [dyed(yarn[0])] + (white if "white" in hues else []) + tan
    elif "white" in hues[1:]:
        ops = [dyed(yarn[0])] + white
    elif yarn:
        ops = swap(own, yarn[0])
    else:
        return []
    have = {o["op"] for o in ops}
    return ops + [o for o in dog_details(ops) if o["op"] not in have]


def cat_coat(own: list[dict], yarn: str, drawn=None) -> list[dict]:
    """A cat of this yarn with the stripes or spots of its card (or `drawn` ones) in the shade that goes with it."""
    ops = []
    for o in own if drawn is None else [*drawn, *(o for o in own if o.get("kind") in ("chest", "belly") or o.get("target") == "muzzle")]:
        if o.get("kind") in ("stripes", "marble", "ticked", "leopard", "cheetah", "spots", "ear_tips", "tail_tip"):
            if yarn in STRIPES:
                ops.append({**o, "colour": STRIPES[yarn]})
        elif o.get("kind") in ("chest", "belly", "bicolor", "blaze", "socks") or o.get("target") == "muzzle":
            ops.append(o)
    return [dyed(yarn)] + (ops if yarn != "white" else [])


def pointed(yarn: str, own=()) -> list[dict]:
    """A Siamese's coat with its points in this yarn, as the card draws them (a Birman has white gloves); blue eyes with it on a
    breed that is not a pointed one."""
    base = dyed("cream" if dark(yarn) else "white")
    if not any(o.get("kind") == "points" for o in own):
        return [base, mark("points", yarn), {"op": "eyes", "colour": "eye_blue"}]
    return [base] + [{**o, "colour": yarn} if o.get("kind") == "points" else o for o in own
                     if o.get("kind") in ("points", "socks", "blaze", "chest") or o.get("target") == "muzzle"]


def cat_eyes(ops: list[dict]) -> str:
    """The eyes of a cat of no breed: amber ones with a warm coat, green ones with a grey, a black or a white one."""
    if any(o.get("kind") == "points" for o in ops):
        return "eye_blue"
    return "amber" if any(o.get("kind") in ("calico", "tortie") for o in ops) or _lab(main_yarn(ops))[2] > 18 else "green"


def _cat(own: list[dict], coat_words) -> list[dict]:
    hues, drawn = [w for w in coat_words if w in HUES], {w for w in coat_words if w in PATTERNS}
    yarn = [CAT_YARN.get(h, HUES[h][0]) for h in hues]
    main = next((y for y in yarn if y != "white"), None)
    patch = [mark("bicolor", "white", amount=0.45)] if "white" in hues and main else []
    if "point" in drawn:
        return pointed(next((POINTS[h] for h in hues if h in POINTS), SEAL), own)
    pale = bool({"blue", "lilac", "cream", "grey"} & set(hues))                   # (a diluted one: cream and blue)
    if drawn & {"calico", "tricolour"} or "tortie" in drawn and "white" in hues:
        orange, dark_patch = ("#e6c49a", "#9aa1ab") if pale else ("#d97a32", "#2b2626")
        return [dyed("white"), mark("calico", orange, dark=dark_patch)]
    if "tortie" in drawn:
        two = ["#dfc3a0", "#7f8894"] if pale else ["#c4682a", "#2b2626"]
        return [dyed(two[1] if pale else "black"), {"op": "marking", "kind": "tortie", "colours": two, "seed": 4}]
    if "tabby" in drawn:
        main = main or "grey"
        if not any(o.get("kind") in ("stripes", "marble") for o in own):
            return cat_coat(own, main, [mark("stripes", "charcoal")]) + patch
        return cat_coat(own, main) + patch
    if patch:
        return [o for o in cat_coat(own, main) if o.get("kind") not in ("chest", "bicolor") and o.get("target") != "muzzle"] + patch
    if main or "white" in hues:
        return cat_coat(own, main or "white")
    return [dyed("charcoal"), mark("chest", "silver")] if "smoke" in drawn else []


def _bunny(own: list[dict], coat_words) -> list[dict]:
    hues = [w for w in coat_words if w in HUES]
    yarn = [{"blue": "#8b939c", "lilac": "#b7a9ad"}.get(h, HUES[h][0]) for h in hues]
    main = next((y for y in yarn if y != "white"), None)
    if main and ("white" in hues or "spotted" in coat_words):
        return [dyed("white"), {"op": "colour", "target": "ears", "colour": main}, mark("spots", main, amount=0.4)]
    if any(o.get("kind") == "spots" for o in own):                            # (a card with patches in a plain colour)
        own = [o for o in own if o.get("kind") != "spots" and o.get("target") != "ears"]
    return swap(own, main or "white") if hues else []


MIXERS = {"dog": _dog, "cat": _cat, "bunny": _bunny}
# the breed whose coat a farm animal of no breed wears, by the families of the colours it is asked in: a black and white cow
LENT = {
    "horse": {"dark": "friesian_horse", "white": "camargue_horse", "pale": "american_cream_draft", "grey": "percheron",
              "yellow": "palomino_horse", "tan": "mustang", "apricot": "haflinger", "red": "haflinger", "brown": "morgan_horse",
              "dark white": "gypsy_vanner", "brown white": "american_paint_horse", "red white": "american_paint_horse",
              "spotted": "falabella"},
    "cow": {"dark": "aberdeen_angus", "white": "chianina", "pale": "charolais", "grey": "brown_swiss", "yellow": "jersey_cattle",
            "tan": "jersey_cattle", "apricot": "limousin", "red": "limousin", "brown": "corriente", "dark white": "holstein_friesian",
            "red white": "montbeliarde"},
    "sheep": {"dark": "karakul", "grey": "gotland_sheep", "pale": "merino", "brown": "gissar", "chocolate": "edilbaev"},
    "goat": {"dark": "black_bengal", "white": "saanen", "grey": "nigora", "red": "damascus_goat", "dark white": "myotonic_goat",
             "brown white": "nigerian_dwarf"},
    "pig": {"dark": "large_black", "grey": "iberian_pig", "pale": "mangalica", "apricot": "tamworth", "red": "duroc",
            "dark white": "british_saddleback", "spotted": "spotted_pig"},
    "guinea_pig": {"dark": "white_crested_cavy", "dark white": "american_cavy", "red white": "dutch_cavy"},
}


def lent(animal: str | None, coat_words) -> str | None:
    """The breed whose coat a farm animal of no breed is asked in."""
    coats = LENT.get(animal or "", {})
    return next((coats[w] for w in coat_words if w in coats), coats.get(" ".join(sorted({_family(w) for w in coat_words}))))


# the colours that mean the same on every other animal
ANY_ANIMAL = ("black", "charcoal", "white", "cream", "grey", "silver", "brown", "chocolate", "caramel")


def skin(card: dict, colour) -> dict | None:
    """An animal without a coat in another colour, its belly and the rest as on its card (creatures.PLAIN)."""
    hue = next(iter(words(colour, True) if isinstance(colour, str) else colour), None)
    if hue is None:
        return None
    return {"name": hue, "name_ru": SKINS[hue][2].split()[0], "ops": swap([o for o in card["ops"] if paints(o)], SKINS[hue][0])}


def mix(card: dict, coat_words) -> dict | None:
    """A coat painted from its words alone, on the markings of the card where they go with it. For another animal than a dog, a
    cat and a rabbit that is its card in one other colour (a white horse), if the word means the same on every animal: a blue
    whale is no grey one, a red fox no other than it is."""
    if isinstance(coat_words, str):
        coat_words = next(iter(_names(coat_words)), ())
    own = [o for o in card["ops"] if paints(o)]
    if card["species"] in MIXERS:
        ops = MIXERS[card["species"]](own, coat_words)
    else:
        hue = next((w for w in coat_words if w in ANY_ANIMAL), None)
        ops = [] if not hue else swap(own, HUES[hue][0]) if main_yarn(own) else [
            {"op": "colour", "target": "coat", "colour": HUES[hue][0]}]
    return {"name": english(coat_words), "name_ru": russian(coat_words), "ops": ops} if ops else None


def dress(ops: list[dict], coat: dict | None) -> list[dict]:
    """A card's ops in one of its other coats: the build, the ears and the tail of the breed, painted anew."""
    if not (coat and coat.get("ops")):
        return copy.deepcopy(ops)
    paint = copy.deepcopy(coat["ops"])
    main = main_yarn(paint)
    light = next((o["colour"] for o in paint if o.get("kind") in ("chest", "belly") or o.get("target") == "muzzle"), None)
    drawn = next((o["colour"] for o in paint if o.get("kind") in ("stripes", "points", "marble")), None)
    seen = {o["op"] for o in paint if o["op"] in ("eyes", "nose")}
    merle = any(o.get("kind") == "merle" for o in ops)
    build = []
    for own in ops:
        if paints(own):
            continue
        o = copy.deepcopy(own)
        if o["op"] == "eyes" and (merle or o.get("colour") == IRIS):        # (eyes of the old coat, not of the breed)
            o = {k: v for k, v in o.items() if k not in ("colour", "side")}
        if o["op"] == "ears":
            o.pop("colour", None)
            if o.get("inner", "pink") != "pink":           # (a lining in a shade of the old coat)
                o["inner"] = "charcoal" if dark(main) else "pink"
        elif o["op"] == "tail":
            o.pop("colour", None)
            if o.pop("tip", None) and light and light != main:
                o["tip"] = light
        elif o["op"] in seen:
            o = {k: v for k, v in o.items() if k not in ("colour", "side")}
        elif o["op"] == "coat" and "colour" in o:
            o["colour"] = main
        elif o["op"] == "ear_tufts":
            o["colour"] = drawn or ("grey" if dark(main) else main)
        if len(o) > 1 or o == own:
            build.append(o)
    return [o for o in build if o["op"] == "stance"] + paint + [o for o in build if o["op"] != "stance"]


def title(coat: dict, name: str) -> str:
    """"Black and Tan Dachshund"."""
    return " ".join(w if w in ("and", "with") else w[:1].upper() + w[1:] for w in coat["name"].split()) + " " + name
