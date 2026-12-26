"""Starters: a ready toy for every model x style (x breed) the site offers, without a concept or a design loop.

The site lets a visitor pick a model (cat, dog, bunny, ...) and a style (chibi, mochi, loaf, ...). The style classes
(stylegen: styles 01-05, stylekit: 06-21) already write a whole toy for a species in a style; a breed preset
(skill/breeds.json) then turns "a chibi dog" into "a chibi corgi" with the same customisation ops a person or a
vision model would use (custom.py). A starter is that toy, checked to build, ready in well under a second:

    from amikit import starter
    starter.matrix()                                   # {style: [species, ...]} that have a class
    starter.resolve_species("котёнок", "loaf")          # -> ("cat", False)
    starter.find_breed("наш корги Бублик")              # -> "corgi"
    res = starter.make("dog", "chibi", breed="corgi")  # {"spec", "species", "style", "breed", "substitute", ...}
    starter.make("chocolate lab", "loaf")              # a breed in another of its coats (colourways.py)
    spec, applied, skipped = starter.apply_safely(spec, ops)

`make` never fails because one op does not fit a style (a mochi has no legs for socks): such ops are skipped and
listed, so the same breed preset works on every style. A model without its own class in the chosen style starts
from the closest anatomy (a dragon from the dino, an axolotl from the frog) and says so (`substitute`): the traits
step (traits_llm) then changes ears, tail and colours toward the asked animal.

CLI:
    python -m amikit.starter matrix                         # styles x species table
    python -m amikit.starter make dog chibi --breed corgi [--coat tricolour] out.json [--build OUT_DIR]
    python -m amikit.starter bank OUT_DIR [--breeds] [--build]   # write every starter (+ report.json)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from . import colourways, creatures, edit, styles
from .colourways import norm as _norm

HERE = Path(__file__).resolve().parent
BREEDS = HERE / "skill" / "breeds.json"

# animal words (EN + RU) a visitor or a brief may use for a style class's species
SPECIES_WORDS = {
    "cat": ("cat", "kitten", "kitty", "tabby", "кот", "кошка", "котик", "котёнок", "котенок", "кошечка"),
    "dog": ("dog", "puppy", "pup", "doggy", "собака", "собачка", "щенок", "пёс", "пес", "песик", "пёсик"),
    "bunny": ("bunny", "rabbit", "hare", "кролик", "крольчонок", "заяц", "зайка", "зайчик"),
    "bear": ("bear", "teddy", "cub", "медведь", "мишка", "медвежонок"),
    "pig": ("pig", "piglet", "свинка", "поросёнок", "поросенок", "хрюшка"),
    "duck": ("duck", "duckling", "goose", "утка", "утёнок", "утенок", "гусь"),
    "chick": ("chick", "chicken", "hen", "цыплёнок", "цыпленок", "курочка"),
    "mouse": ("mouse", "rat", "мышь", "мышка", "крыса"),
    "frog": ("frog", "toad", "лягушка", "лягушонок", "жаба"),
    "fox": ("fox", "лиса", "лисичка", "лисёнок", "лисенок"),
    "cow": ("cow", "calf", "bull", "корова", "коровка", "бычок", "телёнок"),
    "panda": ("panda", "панда"),
    "penguin": ("penguin", "пингвин", "пингвинёнок"),
    "elephant": ("elephant", "слон", "слонёнок", "слоник"),
    "lion": ("lion", "лев", "львёнок"),
    "octopus": ("octopus", "осьминог", "осьминожка"),
    "ghost": ("ghost", "привидение", "призрак"),
    "bat": ("bat", "летучая мышь"),
    "monster": ("monster", "монстр", "монстрик"),
    "blob": ("blob", "slime", "слайм"),
    "bird": ("bird", "птица", "птичка"),
    "whale": ("whale", "кит", "китёнок"),
    "koala": ("koala", "коала"),
    "capybara": ("capybara", "капибара"),
    "dino": ("dino", "dinosaur", "динозавр", "дино"),
    "sloth": ("sloth", "ленивец"),
    "hedgehog": ("hedgehog", "ёжик", "ежик", "ёж"),
    "axolotl": ("axolotl", "аксолотль"),
    "highland": ("highland cow", "highland cattle", "хайлендская корова", "шотландская корова"),
    "strawberrycow": ("strawberry cow", "клубничная корова"),
}

# a model without a class in a style starts from the closest anatomy, in this order (then cat / bear / bunny / dog)
NEAREST = {
    "dog": ("bear", "cat"),          # (a bear has the snout and the black nose already)
    "dragon": ("dino", "bear"), "dinosaur": ("dino", "bear"), "axolotl": ("frog", "mouse"), "hamster": ("mouse", "bear"),
    "guinea": ("mouse", "bear"), "rat": ("mouse",), "chinchilla": ("mouse", "bunny"), "ferret": ("mouse", "cat"),
    "lion": ("cat",), "tiger": ("cat",), "leopard": ("cat",), "lynx": ("cat",), "wolf": ("dog", "fox"),
    "raccoon": ("fox", "cat"), "red panda": ("fox", "cat"), "otter": ("mouse", "bear"), "sloth": ("koala", "bear"),
    "monkey": ("bear",), "sheep": ("bear",), "lamb": ("bear",), "alpaca": ("bear",), "deer": ("dog",),
    "hedgehog": ("mouse",), "squirrel": ("mouse", "fox"), "koala": ("bear",), "panda": ("bear",),
    "capybara": ("bear", "pig"), "cow": ("pig", "bear"), "pig": ("bear",), "fox": ("cat", "dog"),
    "penguin": ("duck", "chick"), "duck": ("chick", "penguin"), "chick": ("duck",), "bird": ("chick", "duck"),
    "owl": ("chick", "bird"), "parrot": ("chick", "bird"), "elephant": ("bear",), "whale": ("blob",),
    "octopus": ("blob",), "frog": ("bunny",), "unicorn": ("dog",), "horse": ("dog",), "pony": ("dog",),
    "goat": ("dog", "bear"), "giraffe": ("dog",),
    "turtle": ("bear",), "seal": ("blob", "penguin"), "shark": ("blob",), "fish": ("blob",),
    "clownfish": ("blob",), "trex": ("dino", "bear"), "triceratops": ("dino", "bear"), "stegosaurus": ("dino", "bear"),
    "crocodile": ("dino", "bear"), "hippo": ("bear",), "rhino": ("bear",),
    "mouse": ("bear",), "dino": ("bear",), "highland": ("cow",), "strawberrycow": ("cow",),
}
# words for the NEAREST keys that are not species words already
EXTRA_WORDS = {
    "dragon": ("dragon", "дракон", "дракончик"),
    "hamster": ("hamster", "хомяк", "хомячок", "джунгарик"), "guinea": ("guinea pig", "морская свинка"),
    "chinchilla": ("chinchilla", "шиншилла"), "ferret": ("ferret", "хорёк", "хорек"),
    "tiger": ("tiger", "тигр", "тигрёнок"), "leopard": ("leopard", "леопард"), "lynx": ("lynx", "рысь"),
    "wolf": ("wolf", "волк", "волчонок"), "raccoon": ("raccoon", "енот"), "red panda": ("red panda", "малая панда"),
    "otter": ("otter", "выдра"), "monkey": ("monkey", "обезьянка", "обезьяна"),
    "sheep": ("sheep", "овечка", "овца", "барашек", "баран"), "lamb": ("lamb", "ягнёнок", "ягненок"),
    "goat": ("goat", "kid goat", "коза", "козочка", "козлёнок", "козленок", "козёл", "козел"), "alpaca": ("alpaca", "альпака", "лама"),
    "deer": ("deer", "олень", "оленёнок"), "squirrel": ("squirrel", "белка", "бельчонок"),
    "unicorn": ("unicorn", "единорог"),
    "horse": ("horse", "pony", "foal", "лошадка", "лошадь", "пони", "конь", "жеребёнок"),
    "giraffe": ("giraffe", "жираф"), "turtle": ("turtle", "черепаха"), "seal": ("seal", "тюлень"),
    "shark": ("shark", "акула"), "clownfish": ("clownfish", "clown fish", "рыба-клоун", "рыбка-клоун"),
    "fish": ("fish", "goldfish", "рыбка", "рыба"), "owl": ("owl", "сова", "совёнок"),
    "parrot": ("parrot", "попугай"),
    "trex": ("t-rex", "trex", "tyrannosaurus", "ти-рекс", "т-рекс", "тираннозавр"),
    "triceratops": ("triceratops", "трицератопс"), "stegosaurus": ("stegosaurus", "стегозавр"),
    "crocodile": ("crocodile", "croc", "alligator", "крокодил", "крокодильчик", "аллигатор"),
    "hippo": ("hippo", "hippopotamus", "бегемот", "бегемотик", "гиппопотам"), "rhino": ("rhino", "rhinoceros", "носорог"),
}
FALLBACK_ORDER = ("cat", "bear", "bunny", "dog")


def _has(text_n: str, word: str) -> bool:
    return _norm(word) in text_n


# ------------------------------------------------------------------------------------------------ the matrix
@lru_cache(maxsize=1)
def matrix() -> dict[str, tuple[str, ...]]:
    """{style id: species with a class}, styles in the presets' priority order."""
    out: dict[str, tuple[str, ...]] = {}
    try:
        from . import stylegen
        from .stylegen.species import SPECIES
        for s in stylegen.ids():
            out[s] = tuple(SPECIES)
    except ImportError:
        pass
    try:
        from . import stylekit
        for s in stylekit.ids():
            out[s] = tuple(dict.fromkeys(out.get(s, ()) + tuple(stylekit.species(s))))
    except ImportError:
        pass
    order = {s: i for i, s in enumerate(styles.ids())}
    return dict(sorted(out.items(), key=lambda kv: order.get(kv[0], 99)))


def _style_id(style: str | None) -> str | None:
    sid = styles.resolve(style) if style else None
    return sid if sid in matrix() else None


def _build_class(style: str, species: str, opts: dict) -> dict:
    from . import stylegen, stylekit
    if style in stylegen.ids():
        from .stylegen.species import SPECIES
        if species in SPECIES:
            return stylegen.make(style, species, **opts)
    return stylekit.build(style, species, **opts)


def words_species(text: str) -> str | None:
    """The animal a text names (EN / RU), species words first, then the NEAREST models ("дракон" -> dragon). A word that is
    part of a breed's name is no animal: a bull terrier is no bull, a fox terrier no fox, "карликовый баран" a rabbit. Nor is
    the colour of another one: a seal point cat."""
    t = _norm(text)
    found = [(t.index(_norm(w)), sp, _norm(w)) for sp, words in (*SPECIES_WORDS.items(), *EXTRA_WORDS.items())
             for w in (sp, *words) if _has(t, w)]
    if not found:
        return None
    breed = find_breed(text)
    _, animal, word = min(found, key=lambda f: (bool(colourways.words(f[2])), f[0]))
    if breed and NATIVE.get(breed) != animal and (colourways.words(word) or any(
            _has(t, name) and word != _norm(name) and word in _norm(name) for name in _breed_names(breed))):
        return breeds()[breed]["species"]
    return animal


def resolve_species(model: str, style: str) -> tuple[str | None, bool]:
    """(species with a class in `style`, substitute?) for a model name or a text naming it. A model the style has
    no class for gets the nearest anatomy (substitute = True); a text that names no animal gets None."""
    sid = _style_id(style)
    if sid is None:
        return None, False
    have = matrix()[sid]
    m = (model or "").strip().lower()
    want = m if (m in have or m in SPECIES_WORDS or m in NEAREST) else words_species(m)
    if want is None:
        breed = find_breed(m)
        want = breeds()[breed]["species"] if breed else None
    if want is None:
        return None, False
    if want in have:
        return want, False
    if want == "greycat" or want == "blackcat":
        return ("cat", True) if "cat" in have else (None, False)
    seen = set()
    queue = [want]
    while queue:   # breadth-first through NEAREST: dragon -> dino -> frog -> bunny ...
        k = queue.pop(0)
        for n in NEAREST.get(k, ()):
            if n in have:
                return n, True
            if n not in seen:
                seen.add(n); queue.append(n)
    for n in FALLBACK_ORDER:
        if n in have:
            return n, True
    # nothing related in this style (a fox in the reversible octopus): no starter, so the site does not offer
    # an octopus as a fox
    return None, False


# ------------------------------------------------------------------------------------------------ breeds
@lru_cache(maxsize=1)
def breeds() -> dict[str, dict]:
    """Breed presets: skill/breeds.json, then every other skill/breeds*.json (farm, cats, ...); first id wins."""
    out = dict(json.loads(BREEDS.read_text(encoding="utf-8"))["breeds"])
    for f in sorted(BREEDS.parent.glob("breeds*.json")):
        if f != BREEDS:
            for k, v in json.loads(f.read_text(encoding="utf-8")).get("breeds", {}).items():
                out.setdefault(k, v)
    return out


def _breed_names(breed: str) -> tuple[str, ...]:
    return (breed.replace("_", " "), *breeds()[breed].get("aliases", ()))


def _coat_name(name: str, species: str) -> tuple[str, ...]:
    """The coat words of a name that says nothing else of the animal: "black and tan", "white cat"."""
    said = [w for w in _norm(name).split() if w not in ("and", "и", *SPECIES_WORDS.get(species, ()))]
    return colourways.words(name) if all(map(colourways.words, said)) else ()


def find_breed(text: str, species: str | None = None) -> str | None:
    """The breed (or coat) preset a text names, the longest alias wins ("british shorthair" over "british"). Of breeds that
    share the name the one it is the whole name of ("mini lop"), or the plain breed and not one of its varieties: a
    dachshund is the smooth one, not the long-haired miniature. One that is called by its coat comes after the others (a
    "black and tan dachshund" is no coonhound), and only if that is the whole coat (a "grey and white cat" is no white one)."""
    t = _norm(text)
    named: list[tuple[str, str]] = []
    coats: list[tuple[str, str]] = []
    for bid, b in breeds().items():
        if species and b["species"] != species:
            continue
        for a in (a for a in _breed_names(bid) if _has(t, a)):
            coat = _coat_name(a, b["species"])
            if not coat:
                named.append((a, bid))
            elif set(coat) >= set(colourways.said(t, (a,))) or not set(coat) <= set(colourways.HUES):
                coats.append((a, bid))
    named = named or coats
    if not named:
        return None
    longest = max(len(a) for a, _ in named)
    ids = list(dict.fromkeys(bid for a, bid in named if len(a) == longest))
    own = [bid for a, bid in named if len(a) == longest and bid.replace("_", " ") == a.lower()]
    plain = [bid for bid in ids if all(bid in other for other in ids)] + [bid for bid in ids if bid.endswith("_smooth")]
    return (own + plain + ids)[0]


# a breed's `site_ops` are the site engine's extra constructions (engine/service V1: muzzle, fur, coat_pattern,
# yarn, ...): the site applies them after `ops`; amikit alone has no handler for them and leaves them out
CUSTOM_OPS = ("colour", "marking", "spot", "ears", "tail", "shape", "eyes", "nose", "muzzle", "coat", "stance")


def breed_ops(breed: str, site: bool = True, coat: dict | str | None = None) -> list[dict]:
    """The breed's ops; with site (default, what engine/service/pet.make takes) its site_ops follow. `coat`: another of its
    coats, one of colourways.of(breed) or its name ("blue merle")."""
    if breed not in breeds():
        raise KeyError(f"unknown breed {breed!r}; known: {', '.join(breeds())}")
    b = breeds()[breed]
    if isinstance(coat, str):
        coat = colourways.choose(breed, b, coat)
    return copy.deepcopy(_spots_last(colourways.dress(b["ops"], coat)) + (b.get("site_ops", []) if site else []))


def _coat_said(texts, breed: str | None, animal: str | None) -> tuple[str, ...]:
    """The coat words beside the name of the breed or the animal: "a chocolate lab", "чёрная собака", "a pink octopus"."""
    names = (*(_breed_names(breed) if breed else ()), *SPECIES_WORDS.get(animal or "", ()), *EXTRA_WORDS.get(animal or "", ()))
    skin = not breed and animal in creatures.BARE
    return next((w for w in (colourways.said(t, names, skin) for t in texts if t) if w), ())


def _spots_last(ops: list[dict]) -> list[dict]:
    """The spots go on when the ears, the horns, the snout and the tail are where they stay (patches keep clear of them), but
    before a long coat, which works them in."""
    out, held = [], []
    for o in ops:
        if o.get("op") == "marking" and o.get("kind") == "spots":
            held.append(o)
            continue
        if held and o.get("op") == "coat":
            out, held = out + held, []
        out.append(o)
    return out + held


def breeds_for(species: str) -> list[str]:
    return [k for k, b in breeds().items() if b["species"] == species]


# ------------------------------------------------------------------------------------------------ applying ops
def apply_safely(spec: dict, ops: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    """Apply ops; an op this toy cannot take is skipped, not fatal. Returns (spec, applied, skipped) where skipped
    items are {"op", "error"}. The result always builds (else the input comes back with every op skipped).
    Any failure counts, not only EditError: an op can leave the toy so that building it raises (a KeyError when a
    patch is anchored on a piece another op replaced) - that op is skipped, never the whole starter."""
    ops = [o for o in ops or [] if isinstance(o, dict)]
    if not ops:
        return copy.deepcopy(spec), [], []
    try:
        new, _ = edit.apply(spec, ops)
        return new, ops, []
    except Exception:  # noqa: BLE001 - any failure: try the ops one by one
        pass
    cur, applied, skipped = spec, [], []
    for op in ops:
        try:
            cur, _ = edit.apply(cur, [op], validate=False)
            applied.append(op)
        except Exception as ex:  # noqa: BLE001
            skipped.append({"op": op, "error": str(ex)})
    try:
        edit.apply(cur, [])
    except Exception as ex:  # noqa: BLE001
        # one op broke the build without failing on its own: keep the longest prefix that builds
        cur2, ok = spec, []
        for op in applied:
            try:
                cur2, _ = edit.apply(cur2, [op])
                ok.append(op)
            except Exception as ex2:  # noqa: BLE001
                skipped.append({"op": op, "error": str(ex2)})
        if not ok and applied:
            skipped.append({"op": None, "error": f"the edited toy does not build: {ex}"})
        return cur2, ok, skipped
    return cur, applied, skipped


YOUNG = re.compile(r"baby\d*_")         # ids of a baby's pieces beside its parent (the family style)
GROWN_UP = ("mane",)                    # ops a baby does not get: a cub has no mane yet


def _apply_to_each(spec: dict, ops: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    """apply_safely on a parent and on every baby beside it, each as a toy of its own: a baby gets its stripes, mask and
    ears at its own size, not the ones that miss its small face. `applied` and `skipped` are the parent's."""
    roots = [e["part"] for e in spec.get("assembly", []) if "on" not in e]
    young = [m.group(0) for m in map(YOUNG.match, roots) if m]
    if not young or not ops:
        return apply_safely(spec, ops)
    parent, babies = copy.deepcopy(spec), []
    for prefix in young:
        babies.append(_take_out(parent, prefix))
    parent, applied, skipped = apply_safely(parent, ops)
    for prefix, (baby, stand) in zip(young, babies):
        baby, _, _ = apply_safely(baby, [o for o in ops if o.get("op") not in GROWN_UP])
        _put_back(parent, baby, prefix, stand)
    if [e.get("axis") for e in parent["assembly"] if "on" not in e] != [e.get("axis") for e in spec["assembly"] if "on" not in e]:
        _on_one_table(parent, young)
    return parent, applied, skipped


def _on_one_table(spec: dict, young: list[str]) -> None:
    """Set every baby down beside its parent. Toys worked from the table up are level as they are; one that became a single
    piece worked from its crown (a whale, an octopus) hangs from there."""
    from . import custom
    try:
        toy = custom._toy(spec)
    except Exception:       # noqa: BLE001 - a toy that cannot be put together says so when it is built
        return
    low = {}
    for inst in toy.inst.values():
        whose = next((prefix for prefix in young if inst.p.id.startswith(prefix)), "")
        low[whose] = min(low.get(whose, float("inf")), float(inst.box()[0][1]))
    for e in spec["assembly"]:
        whose = next((prefix for prefix in young if e["part"].startswith(prefix)), "")
        if "on" not in e and whose:
            x, y, z = e.get("pos", (0.0, 0.0, 0.0))
            e["pos"] = [x, round(y + low[""] - low[whose], 1), z]


NAMES = ("id", "part", "on", "name", "name_r", "holds", "under")        # keys under which a piece is named, itself or another


def _renamed(item: dict, change) -> dict:
    """The part, entry or face item with every piece it names called change(its name)."""
    def new(v):
        return [new(q) for q in v] if isinstance(v, list) else change(v) if isinstance(v, str) else v
    return {k: new(v) if k in NAMES else v for k, v in item.items()}


def _take_out(spec: dict, prefix: str) -> tuple[dict, dict]:
    """Cut the baby whose ids start with the prefix out of the spec: (a toy of its own at the origin, facing the front;
    where it stood)."""
    def own(name):
        return isinstance(name, str) and name.startswith(prefix)

    def bare(item):
        return _renamed(item, lambda name: name[len(prefix):] if own(name) else name)

    baby = {k: copy.deepcopy(v) for k, v in spec.items() if k not in ("parts", "assembly", "face")}
    baby["parts"] = [bare(p) for p in spec["parts"] if own(p["id"])]
    baby["assembly"] = [bare(e) for e in spec["assembly"] if own(e["part"])]
    baby["face"], seen = [], {}
    for f in (bare(f) for f in spec.get("face", []) if own(f.get("on"))):
        if f.get("id"):                                      # (its second eyes are "eye2" there: its own first ones here)
            name = f["id"].rstrip("0123456789")
            seen[name] = seen.get(name, 0) + 1
            f["id"] = name if seen[name] == 1 else f"{name}{seen[name]}"
        baby["face"].append(f)
    spec["parts"] = [p for p in spec["parts"] if not own(p["id"])]
    spec["assembly"] = [e for e in spec["assembly"] if not own(e["part"])]
    spec["face"] = [f for f in spec.get("face", []) if not own(f.get("on"))]
    root = next(e for e in baby["assembly"] if "on" not in e)
    return baby, {k: root.pop(k) for k in ("pos", "front") if k in root}


def _put_back(spec: dict, baby: dict, prefix: str, stand: dict) -> None:
    """Stand the baby beside its parent again, its pieces named by the prefix."""
    other = {name: prefix + name for name, value in baby["colours"].items() if spec["colours"].get(name, value) != value}
    spec["colours"].update({other.get(name, name): value for name, value in baby["colours"].items()})

    def dyed(value):
        if isinstance(value, dict):
            return {k: dyed(v) for k, v in value.items()}
        if isinstance(value, list):
            return [dyed(v) for v in value]
        return other.get(value, value) if isinstance(value, str) else value

    next(e for e in baby["assembly"] if "on" not in e).update(stand)
    for p in baby["parts"]:
        if p.get("name_en"):
            p["name_en"] = f"Baby's {p['name_en'][0].lower()}{p['name_en'][1:]}"
        if p.get("name_ru"):
            p["name_ru"] = f"{p['name_ru']} малыша"
    for key in ("parts", "assembly", "face"):
        for item in baby.get(key, []):
            item = dyed(item) if other else item
            spec[key].append(_renamed(item, lambda name: prefix + name))


def capabilities(spec: dict) -> dict:
    """What customisation this toy can take: its pieces by role and the op targets that have a piece."""
    from . import custom
    rs = custom.roles(spec)
    has = set(rs)
    eyes = bool(custom._eyes(spec)) if hasattr(custom, "_eyes") else True
    return {
        "roles": {r: list(v) for r, v in rs.items()},
        "has_legs": bool(has & {"front_leg", "hind_leg", "haunch"}),
        "has_ears": "ear" in has, "has_tail": "tail" in has, "has_muzzle": "muzzle" in has,
        "separate_head": "head" in has, "has_eyes": eyes,
    }


def capability_text(spec: dict) -> str:
    c = capabilities(spec)
    no = [w for w, k in (("legs/paws (no socks, no leg shape)", "has_legs"), ("ears", "has_ears"),
                         ("a tail", "has_tail"), ("a separate muzzle (use a muzzle marking)", "has_muzzle"),
                         ("a separate head (head and body are one piece)", "separate_head")) if not c[k]]
    return "This toy has no " + "; no ".join(no) + "." if no else "This toy has every usual piece."


# ------------------------------------------------------------------------------------------------ starters
def make(model: str, style: str, *, breed: str | None = None, coat: str | None = None, cm: float | None = None,
         options: dict | None = None, ops: list[dict] | None = None, pose: str = "style") -> dict:
    """The starter toy for a model in a style, with a breed preset and extra ops on top.

    coat: its colours in words ("chocolate", "чёрно-подпалый"), without it those the model or the breed is asked in ("a black
    pug"). pose: "style" (default: the style's own designer pose, as on its card - most styles sit, legs forward on the
    floor) or "stand" (legs re-seated under the body to carry it, posture.py). "sit" = "style".
    Returns {"spec", "species", "style", "breed", "coat", "substitute", "applied", "skipped", "ms"}. Raises KeyError for a
    style without classes and ValueError when the model names no animal."""
    t0 = time.perf_counter()
    sid = _style_id(style)
    if sid is None:
        raise KeyError(f"no style classes for {style!r}; have: {', '.join(matrix())}")
    texts = (model, breed if breed not in breeds() else None)
    if breed and breed not in breeds():
        breed = find_breed(breed)
    if not breed:
        named = words_species(model or "")
        breed = find_breed(model or "") or (find_breed(_animal_names(named)[0]) if named else None)       # ("слоник")
    sp, sub = resolve_species(model or (breeds()[breed]["species"] if breed else ""), sid)
    if sp is None and breed:
        sp, sub = resolve_species(breeds()[breed]["species"], sid)
    if sp is None:
        raise ValueError(f"{model!r} names no animal the {sid} style can make")
    opts = dict(options or {})
    asked = _base_species(model) or (breeds()[breed]["species"] if breed else None)
    dressed = sid == "costume" and sub and asked in costumes()
    if dressed:
        sp, opts = "cat", {"costume": asked, **opts}         # (a whale, a dragon: the animal is the suit, on a ginger kitten)
    elif sid == "costume" and sub and not breed and not (opts.get("costume") or opts.get("palette")):
        opts["costume"] = _suit_that_shows(sp, PLAIN.get(asked, []))
    try:
        spec = _build_class(sid, sp, opts)
    except Exception:  # noqa: BLE001 - a sub-style option the class does not take: the plain class
        if not opts:
            raise
        spec = _build_class(sid, sp, {})
    if cm:
        spec = set_height(spec, cm)
    if pose == "stand":
        # asked to stand: legs under the body carry it (dangly legs, lying and one-piece toys stay as made)
        from . import posture
        spec, _ = posture.stand(spec)
    if breed and FARM.get(breeds()[breed]["species"], breeds()[breed]["species"]) not in (
            sp, asked, FARM.get(asked or "", asked)):
        breed = None    # a cat breed asked on a dog: ignored
    said = coat or _coat_said(texts, breed, asked)
    if breed and not coat:                                       # (a coat with a name of its own: a "pepper and salt" schnauzer)
        said = next((c["name"] for t in texts if t for c in colourways.of(breed) if _has(_norm(t), c["name"]) and not any(
            _has(_norm(a), c["name"]) for a in _breed_names(breed))), said)
    if said and not breed and asked == "cat":
        breed = find_breed(f"{coat or colourways.english(said)} cat", "cat")        # (a black kitten: the card of the black cat)
        said = () if breed else said
    worn = colourways.choose(breed, breeds()[breed], said) if breed and said else None
    # a class that draws this animal itself needs no preset (its ops turn a koala into a sloth, a mouse into a hedgehog)
    if not breed and asked == "fox" and sp != "fox":
        breed = "red_fox"      # a plain "fox" in a style that only has a cat: the cat must turn into a fox
    farm_kind = _farm_animal(asked)
    twin = colourways.lent(farm_kind, said) if said and not breed else None
    preset = twin or (breed if breed and NATIVE.get(breed) != sp else None)
    plain = PLAIN.get(asked, PLAIN.get("guinea" if farm_kind == "guinea_pig" else farm_kind)) if sub and not breed else None
    if twin:                                                                # (a black horse in the coat of a Friesian one)
        worn = {"name": colourways.english(said), "name_ru": colourways.russian(said)}
    elif said and not breed:                                                # (a black dog of no breed, a white elephant)
        repaint = colourways.skin if asked in creatures.BARE else colourways.mix
        worn = repaint({"species": asked, "ops": plain or PLAIN.get(asked, [])}, said)
        plain = colourways.dress(plain or [], worn)
        if worn and asked == "cat":
            plain.append({"op": "eyes", "colour": colourways.cat_eyes(plain)})
    if dressed:
        plain = None
        _dye_costume(spec, asked, worn)
    want = _for_this_toy(spec, sid, breed_ops(preset, site=False, coat=worn)) if preset else copy.deepcopy(plain or [])
    if twin and farm_kind in ("sheep", "horse"):                            # (a ram's horns are the breed's own)
        want = [o for o in want if o["op"] != "horns"]
    want += list(ops or [])
    if (preset or plain) and sp == "dog" and any(f.get("iris") for f in spec.get("face", [])) and not any(
            o.get("op") == "eyes" and o.get("colour") for o in want):
        want.append({"op": "eyes", "colour": DOG_EYES})     # (the realistic dog's own eyes are a husky's: icy blue)
    from . import custom, farm  # noqa: F401  (farm registers its ops: animal, mane, horns, wool, coat, emotion, accessory ...)
    if asked and sub and not dressed:
        spec["subject"] = asked     # (the ops shape its ears and tail as this animal's: a pug made from a cat folds
                                    #  its ears the way a dog does)
    if farm_kind and sp not in (farm_kind, NATIVE.get(breed or "")):
        # an animal without a style class (horse, sheep, goat, guinea pig, hamster): farm.py turns the nearest base
        # into it before the breed preset
        if not any(o.get("op") == "animal" for o in want):
            want = [{"op": "animal", "kind": farm_kind}] + want
    spec, applied, skipped = _apply_to_each(spec, want)
    # (a toy without a tail has none to take off, nor one to put a tassel on: no news, if only the recipe wanted it)
    skipped = [s for s in skipped if s["op"] in (ops or []) or not (
        (s["op"] or {}).get("kind") == "none" or plain and any(said in str(s["error"]) for said in NO_PLACE_FOR_IT))]
    if breed and preset:
        _name_animal(spec, sp, *_called(worn, breeds()[preset]["name"], breeds()[preset]["name_ru"]))
    elif asked and (worn or sub) and not dressed:
        _name_animal(spec, sp, *_called(worn, *_animal_names(asked)))
    if preset or plain:
        if asked in creatures.PLAIN:
            _suit_skin(spec, asked, own_eyes=any(o.get("op") == "eyes" for o in want))
        _suit_accent(spec)
        _suit_pads(spec)
        if sp == "dog" and not any(o.get("inner") or o.get("target") == "inner_ears" or o.get("kind") == "inner_ears" for o in want):
            _suit_lining(spec)
        _suit_eyes(spec)
        if not any(o.get("target") == "muzzle" for o in ops or ()):
            _suit_nose(spec)
    _suit_bow(spec)
    custom.settle_curls(spec)
    worn = worn["name"] if worn and (preset or plain or dressed) else None
    spec.setdefault("starter", {}).update({"style": sid, "species": sp, "breed": breed, "substitute": sub,
                                           **({"coat": worn} if worn else {})})
    return {"spec": spec, "species": sp, "style": sid, "breed": breed, "coat": worn, "substitute": sub, "applied": applied,
            "skipped": skipped, "ms": round((time.perf_counter() - t0) * 1000)}


SUIT_APART = 35.0         # how far the yarn of a hood is from that of the face in it (CIE Lab)


def costumes() -> tuple[str, ...]:
    """The animals there is a costume of (style 11)."""
    from .stylekit.s11_costume import COSTUMES
    return tuple(COSTUMES)


def _suit_that_shows(wearer: str, ops: list) -> str:
    """The costume of an animal made from `wearer` by a recipe: the one that animal wears, unless a face in the recipe's colour
    would be lost in its hood (a green crocodile in a green frog): then the first of the others that is far enough from it."""
    from .stylekit.s11_costume import COSTUMES, WORN_BY
    skin = next((o["colour"] for o in ops if o.get("op") == "colour" and o.get("target") == "all"), None)
    ways = (WORN_BY[wearer], "shark", "bunny", "bear", "frog")
    return next((w for w in ways if not skin or colourways.apart(skin, COSTUMES[w]["main"]) >= SUIT_APART), ways[0])


def _dye_costume(spec: dict, animal: str, coat: dict | None) -> None:
    """The colour an animal was asked in, on the costume of it: "Cat in a pink octopus costume"."""
    main = coat and colourways.main_yarn(coat["ops"])
    if not main:
        return
    from . import custom
    from .stylekit.s11_costume import kitten
    suit = custom.PALETTE.get(main, (main,))[0]
    spec["colours"].update(kitten(suit), costume=suit)
    spec["title"] = re.sub(rf"\ban? {animal} costume", f"{'an' if coat['name'][0] in 'aeiou' else 'a'} {coat['name']} {animal} costume",
                           spec["title"])
    spec["title_ru"] = f"{spec['title_ru']} (окрас: {coat['name_ru']})"


# what an op answers where a style leaves the place for it out: a cat on a blanket has no body, a flat face neither belly nor tail
NO_PLACE_FOR_IT = ("this toy has no ", "a flat face has no ", "no piece for ", "that is no part of the animal")

# what a style calls its animal, with the coat it wears there: "Realistic husky dog", "Tabby cat asleep"
COAT_OF_TITLE = r"(?:(?:husky|tabby|tuxedo|calico|ginger|grey|white|black|brown|cream|tan|beige|caramel|honey|pink)\s+)?"
CALLED = {"dog": "dog|puppy", "cat": "cat|kitty", "bunny": "bunny|rabbit", "bear": "bear|teddy", "duck": "duckling|duck",
          "dino": "dinosaur|dino", "pig": "piglet|pig", "cow": "cow|calf", "chick": "chick|chicken"}


def _animal_names(species: str) -> tuple[str, str | None]:
    """What an animal of no breed is called in English and in Russian."""
    words = SPECIES_WORDS.get(species) or EXTRA_WORDS.get(species) or (species.replace("_", " "),)
    russian = next((w for w in words if not w.isascii()), None)
    return words[0].title(), russian and russian.capitalize()


def _called(worn, name, name_ru):
    """The names of an animal, with the coat it was asked in."""
    if not worn:
        return name, name_ru
    return colourways.title(worn, name), name_ru and f"{name_ru} (окрас: {worn['name_ru']})"


def _name_animal(spec, drawn, name, name_ru=None):
    """What the toy was made into, in its title, instead of the animal the style drew ("Realistic husky dog" was a poodle and
    a fox too)."""
    title, n = re.subn(rf"\b{COAT_OF_TITLE}(?:{CALLED.get(drawn, re.escape(drawn))})\b", name, str(spec.get("title") or ""),
                       count=1, flags=re.I)
    if n:
        spec["title"] = title
        spec["name"] = re.sub(rf"(?<=realistic_){drawn}_\w+", re.sub(r"\W+", "_", name.lower()), str(spec.get("name") or drawn))
        suit = re.search(r" в костюме .*", str(spec.pop("title_ru", None) or ""))
        if name_ru:
            spec["title_ru"] = name_ru + (suit.group(0) if suit else "")


def _for_this_toy(spec, style, ops):
    """A breed's ops as this toy takes them. The long body of a corgi or a basset is for one that lies or stands on four
    legs: one that sits up grew tall by it. The long ears of a rabbit are its own where the style lets them hang. A slice
    of toast keeps the nose and the smile stitched on its crumb: a long snout sewn there hid the smile."""
    from .anatomy import STANCE_STYLES
    from .custom import LOP_SUBJECTS, ear_kind, lying, roles
    from .snack import served
    if served(spec):
        ops = [o for o in ops if not (o.get("op") == "muzzle" and o.get("length") in ("long", "very_long"))]
    if not (lying(spec) or style in STANCE_STYLES and any(o.get("op") == "stance" for o in ops)):
        ops = [o for o in ops if not (o.get("op") == "shape" and o.get("target") == "body" and float(o.get("length", 1)) > 1)]
    if spec.get("subject") in LOP_SUBJECTS and "floppy" in {ear_kind(spec, pid) for pid in roles(spec).get("ear", [])}:
        ops = [{k: v for k, v in o.items() if k != "kind"} if o.get("op") == "ears" and o.get("kind") == "long" else o for o in ops]
    return ops


def _suit_skin(spec, animal, own_eyes=False):
    """The soles of a style and the green eyes of its cat on a creature: soles in the colour of its belly, plain dark eyes
    (`own_eyes`: its card names their colour, an owl's yellow), and no brows where it has no fur."""
    from .coats import _blend, eye_items, lightness
    from .custom import _is_pad, is_worn, role_of
    belly = next((z["colour"] for p in spec["parts"] for z in p.get("colours", []) if str(z.get("id", "")).startswith("belly")), None)
    for limb in spec["parts"]:
        if is_worn(limb) or role_of(limb["id"]) not in ("front_leg", "hind_leg"):
            continue
        for zone in filter(_is_pad, limb.get("colours", [])):
            coat = limb.get("colour", "main")
            zone["colour"] = belly if belly and lightness(spec, belly) > lightness(spec, coat) else _blend(spec, coat, "#fff8ee", 0.5)
    for eye in [] if own_eyes else eye_items(spec):
        for key in ("iris", "pupil"):
            eye.pop(key, None)
    if animal in creatures.SMOOTH:
        creatures._smooth(spec)


def _suit_accent(spec):
    """The sage soles and ear linings of the soft rabbit on a breed: dusky pink ones, as a rabbit has."""
    from .custom import _lab
    for name in ("pad", "inner"):
        if name in spec["colours"] and _lab(spec["colours"][name])[1] < -5:
            spec["colours"][name] = DUSKY


def _suit_pads(spec):
    """The cream soles and paw tips of a style (classic, jumbo, family) on a breed: in the colour of its muzzle where that
    is paler than the coat, as the style has it, else in a soft shade of the coat. A golden retriever wore white socks."""
    from .coats import _blend, _hex, lightness
    from .custom import _is_pad, _lab, is_worn, role_of
    for limb in spec["parts"]:
        if is_worn(limb) or role_of(limb["id"]) not in ("front_leg", "hind_leg"):
            continue
        prefix = YOUNG.match(limb["id"])                     # (a baby's by its own muzzle)
        own = f"{prefix.group(0) if prefix else ''}muzzle"
        muzzle = next((p.get("colour") for p in spec["parts"] if p["id"] == own), None)
        coat = limb.get("colour", "main")
        for zone in limb.get("colours", []):
            light, a, b = _lab(_hex(spec, zone["colour"])) if _is_pad(zone) else (0, 0, 0)
            if light > 80 and a * a + b * b < 25.0 ** 2:     # (pink and grey ones stay)
                pale = muzzle and lightness(spec, muzzle) > lightness(spec, coat) + 8
                zone["colour"] = muzzle if pale else _blend(spec, coat, zone["colour"], 0.4)


def _suit_lining(spec):
    """The white inside of a husky's ears (the realistic dog's own) on another breed: a dusky pink shade of its coat."""
    from .coats import _blend, _hex, lightness
    from .custom import _lab, role_of
    for ear in (p for p in spec["parts"] if role_of(p["id"]) == "ear"):
        coat = ear.get("colour", "main")
        for zone in (z for z in ear.get("colours", []) if z.get("inner")):
            light, a, b = _lab(_hex(spec, zone["colour"]))
            if light > 85 and a * a + b * b < 15.0 ** 2 and lightness(spec, coat) < 75:
                zone["colour"] = _blend(spec, coat, DUSKY, 0.35)


def _suit_eyes(spec):
    """Brown eyes on a face that is dark all over (amber ones on a brown coat): black ones are seen there by a white ring of felt
    round each, and stare."""
    from . import coats, custom
    coats.eye_contrast(spec)
    for f in coats.eye_items(spec):
        if f.get("type") != "safety_eye" or f.get("iris") or f.get("white_mm") != coats._auto_rim(f, custom._eye_d(spec)):
            continue
        r, az = coats._at(f)
        found = [coats._zone_colour_at(spec, coats._host_id(spec, f["on"]), r, a) for a in ((az, -az) if f.get("mirror") else (az,))]
        light, a, _ = custom._lab(coats._hex(spec, max((c for c in found if c), key=lambda c: coats.lightness(spec, c))))
        if light < DARK_FACE:
            return custom.apply_op(spec, {"op": "eyes", "colour": colourways.IRIS if a < 6 else "#9a6a3a"})


def _suit_nose(spec):
    """A nose that is lost on a dark face: the muzzle under it is worked in a lighter shade of the coat (a black Labrador, a
    chocolate one); on a face without one the nose itself is."""
    from .coats import _between, _hex, _host_id, lightness
    from .custom import _lab, colour_name, role_of
    parts = {p["id"]: p for p in spec["parts"]}
    for f in spec.get("face", []):
        host = parts.get(_host_id(spec, f.get("on")))
        if host is None or f.get("type") not in ("satin", "safety_nose") or not str(f.get("role") or f.get("id")).startswith("nose"):
            continue
        coat, nose = host.get("colour", "main"), f.get("colour", "black")
        if lightness(spec, coat) < DARK_FACE and abs(lightness(spec, coat) - lightness(spec, nose)) < NOSE_SHOWS:
            pale = PALE if _lab(_hex(spec, coat))[1] < 6 else PALE_BROWN
            shades = [_between(spec, coat, pale, k) for k in (0.2, 0.3, 0.4)]
            if role_of(host["id"]) == "muzzle":
                seen = (c for c in shades if abs(lightness(spec, c) - lightness(spec, nose)) > 0.7 * NOSE_SHOWS)
                host["colour"] = colour_name(spec, next(seen, shades[-1]))
            else:
                f["colour"] = colour_name(spec, shades[-1])


DARK_FACE, NOSE_SHOWS, PALE, PALE_BROWN = 36.0, 14.0, "#c9b9a8", "#d6a878"
DUSKY = "#eab6a8"                       # the pink of a sole and of the inside of an ear
PINK_BOW, SKY_BOW = "#f5a9ba", "#8fc7d9"


def _suit_bow(spec):
    """The pink bow a style ties by itself is lost on a pink coat: there it is sky blue."""
    from .custom import _lab
    from .coats import _hex
    coat = next((p.get("colour", "main") for p in spec["parts"] if p["id"] == "body"), None)
    if coat and spec.get("colours", {}).get("bow") == PINK_BOW:
        if sum((a - b) ** 2 for a, b in zip(_lab(_hex(spec, coat)), _lab(PINK_BOW))) < 20.0 ** 2:
            spec["colours"]["bow"] = SKY_BOW


# what a plain animal looks like where its style has no class for it and a bear, a cat or a dog stands in (its breeds have
# cards of their own): the ops that turn the stand-in into it
PLAIN = {
    **creatures.PLAIN,
    "cow": [{"op": "animal", "kind": "cow", "horn": "cream"}, {"op": "colour", "target": "all", "colour": "#f8f3ea"},
            {"op": "colour", "target": "muzzle", "colour": "#f2b9ae"},
            {"op": "marking", "kind": "half_face", "colour": "#4a3b36", "side": "L"},
            {"op": "marking", "kind": "spots", "colour": "#4a3b36", "count": 4},
            {"op": "colour", "target": "ears", "colour": "#4a3b36"}, {"op": "tail", "kind": "tuft", "tuft": "#4a3b36"},
            {"op": "hooves", "colour": "charcoal"}],
    "pig": [{"op": "colour", "target": "all", "colour": "#f7bbc3"}, {"op": "animal", "kind": "pig"},
            {"op": "colour", "target": "ears", "colour": "#f7bbc3"}],
    "sheep": [{"op": "animal", "kind": "sheep", "wool": "#f8f4ec", "face": "#e6cdb0"}],
    "horse": [{"op": "colour", "target": "all", "colour": "#b0764b"},
              {"op": "animal", "kind": "horse", "mane": "#57382a", "muzzle": "#ecd6ba"}],
    "goat": [{"op": "colour", "target": "all", "colour": "#f3ebdd"},
             {"op": "animal", "kind": "goat", "horn": "sand", "beard": "#f3ebdd"},
             {"op": "colour", "target": "ears", "colour": "#c8a683"}],
    "guinea": [{"op": "colour", "target": "all", "colour": "#c58c58"}, {"op": "animal", "kind": "guinea_pig"},
               {"op": "marking", "kind": "blaze", "colour": "#f6eee0"}, {"op": "colour", "target": "muzzle", "colour": "#f6eee0"},
               {"op": "marking", "kind": "belly", "colour": "#f6eee0"}],
    "hamster": [{"op": "colour", "target": "all", "colour": "#dba56c"},
                {"op": "animal", "kind": "hamster", "cheeks": "#f8ecd9"}, {"op": "marking", "kind": "belly", "colour": "#f8ecd9"},
                {"op": "colour", "target": "muzzle", "colour": "#f8ecd9"},
                {"op": "marking", "kind": "inner_ears", "colour": "pink"}],
    "dog": [{"op": "colour", "target": "all", "colour": "#d5b494"}, {"op": "colour", "target": "muzzle", "colour": "#faf7f2"},
            {"op": "marking", "kind": "belly", "colour": "#faf7f2"}, {"op": "ears", "kind": "floppy", "colour": "#8a5a3a"},
            {"op": "tail", "kind": "up"}],
    "bear": [{"op": "colour", "target": "all", "colour": "#ae7b56"}, {"op": "ears", "kind": "round", "inner": "#f1e3cf"},
             {"op": "colour", "target": "muzzle", "colour": "#f1e3cf"}, {"op": "nose", "colour": "#3a2a24"},
             {"op": "tail", "kind": "stub"}],
    "bunny": [{"op": "colour", "target": "all", "colour": "#f4ebe0"}, {"op": "ears", "kind": "long", "inner": "#f9b9c1"},
              {"op": "tail", "kind": "stub"}],
    "mouse": [{"op": "colour", "target": "all", "colour": "#b7b9be"}, {"op": "ears", "kind": "round", "size": 1.25, "inner": "#f4a6b4"},
              {"op": "colour", "target": "muzzle", "colour": "#f6f6f6"}, {"op": "nose", "colour": "#ee8698"},
              {"op": "tail", "kind": "long", "colour": "#e9b1ad"}],
}
DOG_EYES = "#7a4a22"         # the brown of a dog's eyes, for a breed card that names no eye colour
NATIVE = {"capybara": "capybara", "sloth": "sloth", "hedgehog": "hedgehog", "red_fox": "fox", "koala": "koala",
          "giant_panda": "panda", "elephant": "elephant",
          "highland_cattle": "highland"}                    # preset -> the class that draws this animal itself
FARM = {"horse": "horse", "pony": "horse", "sheep": "sheep", "lamb": "sheep", "goat": "goat", "cow": "cow", "highland": "cow",
        "pig": "pig", "guinea": "guinea_pig", "guinea_pig": "guinea_pig", "hamster": "hamster"}


def _farm_animal(asked: str | None) -> str | None:
    return FARM.get(asked or "")


def _base_species(model: str | None) -> str | None:
    m = (model or "").strip().lower()
    return m if m in SPECIES_WORDS else words_species(m)


# the yarn for a finished height (the site's yarnForSize)
def yarn_for_cm(cm: float) -> str:
    return "Fingering" if cm <= 7 else "DK" if cm <= 18 else "Worsted" if cm <= 28 else "Bulky"


def set_height(spec: dict, cm: float) -> dict:
    """A thicker / thinner yarn for a visitor's height far from the style's own (the rounds stay the pattern)."""
    try:
        from .stylekit._s0610_common import set_yarn
    except ImportError:
        return spec
    want = yarn_for_cm(float(cm))
    cur = (spec.get("yarn") or {}).get("weight", "")
    if cur and cur.lower() != want.lower():
        set_yarn(spec, want)
    return spec


# ------------------------------------------------------------------------------------------------ CLI
def bank(out: Path, with_breeds: bool = False, build: bool = False) -> dict:
    """Write every starter (style x species, and with --breeds every breed on its species' styles) and a report:
    which build, which breed ops a style skips, how long each took."""
    out.mkdir(parents=True, exist_ok=True)
    report = {"starters": {}, "breeds": {}}
    for sid, have in matrix().items():
        for sp in have:
            key = f"{sid}/{sp}"
            try:
                r = make(sp, sid)
                from .toy import Toy
                Toy(r["spec"])
                (out / sid).mkdir(exist_ok=True)
                (out / sid / f"{sp}.json").write_text(json.dumps(r["spec"], ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
                report["starters"][key] = {"ok": True, "ms": r["ms"]}
                if build:
                    from .build import build as _build
                    _build(str(out / sid / f"{sp}.json"), str(out / sid / sp), None, True)
            except Exception as ex:  # noqa: BLE001 - the report lists it
                report["starters"][key] = {"ok": False, "error": f"{type(ex).__name__}: {ex}"[:300]}
            print(key, report["starters"][key], flush=True)
    if with_breeds:
        for bid, b in breeds().items():
            for sid, have in matrix().items():
                if b["species"] not in have:
                    continue
                key = f"{bid}/{sid}"
                try:
                    r = make(b["species"], sid, breed=bid)
                    report["breeds"][key] = {"ok": True, "ms": r["ms"], "applied": len(r["applied"]),
                                             "skipped": [s["error"][:120] for s in r["skipped"]]}
                except Exception as ex:  # noqa: BLE001
                    report["breeds"][key] = {"ok": False, "error": f"{type(ex).__name__}: {ex}"[:300]}
                print(key, report["breeds"][key], flush=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="ready toys for every model x style (x breed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("matrix")
    m = sub.add_parser("make")
    m.add_argument("model"); m.add_argument("style"); m.add_argument("out")
    m.add_argument("--breed"); m.add_argument("--coat"); m.add_argument("--cm", type=float); m.add_argument("--build")
    b = sub.add_parser("bank")
    b.add_argument("out"); b.add_argument("--breeds", action="store_true"); b.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "matrix":
        for sid, have in matrix().items():
            print(f"{sid:11s} {', '.join(have)}")
        return 0
    if a.cmd == "make":
        r = make(a.model, a.style, breed=a.breed, coat=a.coat, cm=a.cm)
        Path(a.out).write_text(json.dumps(r["spec"], ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in r.items() if k != "spec"}, ensure_ascii=False, indent=1))
        if a.build:
            from .build import build as _build
            _build(a.out, a.build, None, True)
        return 0
    rep = bank(Path(a.out), a.breeds, a.build)
    bad = [k for k, v in {**rep["starters"], **rep["breeds"]}.items() if not v["ok"]]
    print(f"{len(rep['starters'])} starters, {len(rep['breeds'])} breed starters, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
