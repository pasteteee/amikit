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
    spec, applied, skipped = starter.apply_safely(spec, ops)

`make` never fails because one op does not fit a style (a mochi has no legs for socks): such ops are skipped and
listed, so the same breed preset works on every style. A model without its own class in the chosen style starts
from the closest anatomy (a dragon from the dino, an axolotl from the frog) and says so (`substitute`): the traits
step (traits_llm) then changes ears, tail and colours toward the asked animal.

CLI:
    python -m amikit.starter matrix                         # styles x species table
    python -m amikit.starter make dog chibi --breed corgi out.json [--build OUT_DIR]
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

from . import edit, styles

HERE = Path(__file__).resolve().parent
BREEDS = HERE / "skill" / "breeds.json"

# animal words (EN + RU) a visitor or a brief may use for a style class's species
SPECIES_WORDS = {
    "cat": ("cat", "kitten", "kitty", "tabby", "кот", "кошка", "котик", "котёнок", "котенок", "кошечка"),
    "dog": ("dog", "puppy", "pup", "doggy", "собака", "собачка", "щенок", "пёс", "пес", "песик", "пёсик"),
    "bunny": ("bunny", "rabbit", "hare", "заяц", "зайка", "зайчик", "кролик", "крольчонок"),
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
    "bird": ("bird", "owl", "parrot", "птица", "птичка", "сова", "попугай"),
    "whale": ("whale", "кит", "китёнок"),
    "koala": ("koala", "коала"),
    "capybara": ("capybara", "капибара"),
    "dino": ("dino", "dinosaur", "trex", "динозавр", "дино"),
    "sloth": ("sloth", "ленивец"),
    "hedgehog": ("hedgehog", "ёжик", "ежик", "ёж"),
    "axolotl": ("axolotl", "аксолотль"),
    "highland": ("highland cow", "highland cattle", "хайлендская корова", "шотландская корова"),
    "strawberrycow": ("strawberry cow", "клубничная корова"),
}

# a model without a class in a style starts from the closest anatomy, in this order (then cat / bear / bunny / dog)
NEAREST = {
    "dragon": ("dino", "frog"), "dinosaur": ("dino",), "axolotl": ("frog", "mouse"), "hamster": ("mouse", "bear"),
    "guinea": ("mouse", "bear"), "rat": ("mouse",), "chinchilla": ("mouse", "bunny"), "ferret": ("mouse", "cat"),
    "lion": ("cat",), "tiger": ("cat",), "leopard": ("cat",), "lynx": ("cat",), "wolf": ("dog", "fox"),
    "raccoon": ("fox", "cat"), "red panda": ("fox", "cat"), "otter": ("mouse", "bear"), "sloth": ("koala", "bear"),
    "monkey": ("bear",), "sheep": ("bear",), "lamb": ("bear",), "alpaca": ("bear",), "deer": ("dog",),
    "hedgehog": ("mouse",), "squirrel": ("mouse", "fox"), "koala": ("bear",), "panda": ("bear",),
    "capybara": ("bear", "pig"), "cow": ("pig", "bear"), "pig": ("bear",), "fox": ("cat", "dog"),
    "penguin": ("duck", "chick"), "duck": ("chick", "penguin"), "chick": ("duck",), "bird": ("chick", "duck"),
    "owl": ("chick", "bird"), "parrot": ("chick", "bird"), "elephant": ("bear",), "whale": ("blob",),
    "octopus": ("blob",), "frog": ("bunny",), "unicorn": ("bunny",), "horse": ("dog",), "pony": ("dog",), "goat": ("dog", "bear"), "giraffe": ("dog",),
    "turtle": ("frog",), "seal": ("blob", "penguin"), "shark": ("blob",), "fish": ("blob",),
    "mouse": ("bear",), "dino": ("frog",), "highland": ("cow",), "strawberrycow": ("cow",),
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
    "deer": ("deer", "олень", "оленёнок"), 
    "squirrel": ("squirrel", "белка", "бельчонок"), "unicorn": ("unicorn", "единорог"), "horse": ("horse", "pony",
    "лошадка", "пони"), "giraffe": ("giraffe", "жираф"), "turtle": ("turtle", "черепаха"), "seal": ("seal",
    "тюлень"), "shark": ("shark", "акула"), "fish": ("fish", "рыбка"), "owl": ("owl", "сова", "совёнок"),
    "parrot": ("parrot", "попугай"),
}
FALLBACK_ORDER = ("cat", "bear", "bunny", "dog")


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-zа-яё0-9]+", " ", (text or "").lower().replace("-", " ")).strip() + " "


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
    """The animal a text names (EN / RU), species words first, then the NEAREST models ("дракон" -> dragon)."""
    t = _norm(text)
    best = None
    for sp, words in list(SPECIES_WORDS.items()) + list(EXTRA_WORDS.items()):
        for w in (sp, *words):
            if _has(t, w):
                pos = t.index(_norm(w))
                if best is None or pos < best[0]:
                    best = (pos, sp)
    return best[1] if best else None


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


def find_breed(text: str, species: str | None = None) -> str | None:
    """The breed (or coat) preset a text names, the longest alias wins ("british shorthair" over "british")."""
    t = _norm(text)
    best = None
    for bid, b in breeds().items():
        if species and b["species"] != species:
            continue
        for a in (bid.replace("_", " "), *b.get("aliases", ())):
            if _has(t, a) and (best is None or len(a) > best[0]):
                best = (len(a), bid)
    return best[1] if best else None


# a breed's `site_ops` are the site engine's extra constructions (engine/service V1: muzzle, fur, coat_pattern,
# yarn, ...): the site applies them after `ops`; amikit alone has no handler for them and leaves them out
CUSTOM_OPS = ("colour", "marking", "spot", "ears", "tail", "shape", "eyes", "nose", "muzzle", "coat", "stance")


def breed_ops(breed: str, site: bool = True) -> list[dict]:
    """The breed's ops; with site (default, what engine/service/pet.make takes) its site_ops follow."""
    if breed not in breeds():
        raise KeyError(f"unknown breed {breed!r}; known: {', '.join(breeds())}")
    b = breeds()[breed]
    return copy.deepcopy(b["ops"] + (b.get("site_ops", []) if site else []))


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
def make(model: str, style: str, *, breed: str | None = None, cm: float | None = None, options: dict | None = None,
         ops: list[dict] | None = None, pose: str = "style") -> dict:
    """The starter toy for a model in a style, with a breed preset and extra ops on top.

    pose: "style" (default: the style's own designer pose, as on its card - most styles sit, legs forward on the
    floor) or "stand" (legs re-seated under the body to carry it, posture.py). "sit" = "style".
    Returns {"spec", "species", "style", "breed", "substitute", "applied", "skipped", "ms"}. Raises KeyError for a
    style without classes and ValueError when the model names no animal."""
    t0 = time.perf_counter()
    sid = _style_id(style)
    if sid is None:
        raise KeyError(f"no style classes for {style!r}; have: {', '.join(matrix())}")
    if breed and breed not in breeds():
        breed = find_breed(breed)
    if not breed:
        breed = find_breed(model or "")
    sp, sub = resolve_species(model or (breeds()[breed]["species"] if breed else ""), sid)
    if sp is None and breed:
        sp, sub = resolve_species(breeds()[breed]["species"], sid)
    if sp is None:
        raise ValueError(f"{model!r} names no animal the {sid} style can make")
    opts = dict(options or {})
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
    asked = _base_species(model) or (breeds()[breed]["species"] if breed else None)
    if breed and FARM.get(breeds()[breed]["species"], breeds()[breed]["species"]) not in (
            sp, asked, FARM.get(asked or "", asked)):
        breed = None    # a cat breed asked on a dog: ignored
    # a class that draws this animal itself needs no preset (its ops turn a koala into a sloth, a mouse into a hedgehog)
    if not breed and asked == "fox" and sp != "fox":
        breed = "red_fox"      # a plain "fox" in a style that only has a cat: the cat must turn into a fox
    preset = breed if breed and NATIVE.get(breed) != sp else None
    want = (breed_ops(preset, site=False) if preset else []) + list(ops or [])
    from . import farm  # noqa: F401  (registers the farm ops: animal, mane, horns, wool, coat, emotion, accessory ...)
    farm_kind = _farm_animal(asked)
    if farm_kind and sp != farm_kind:
        # an animal without a style class (horse, sheep, goat, guinea pig, hamster): farm.py turns the nearest base
        # into it before the breed preset
        if not any(o.get("op") == "animal" for o in want):
            want = [{"op": "animal", "kind": farm_kind}] + want
    spec, applied, skipped = apply_safely(spec, want)
    spec.setdefault("starter", {}).update({"style": sid, "species": sp, "breed": breed, "substitute": sub})
    return {"spec": spec, "species": sp, "style": sid, "breed": breed, "substitute": sub, "applied": applied,
            "skipped": skipped, "ms": round((time.perf_counter() - t0) * 1000)}


NATIVE = {"capybara": "capybara", "sloth": "sloth", "hedgehog": "hedgehog", "red_fox": "fox"}   # preset -> class
FARM = {"horse": "horse", "pony": "horse", "sheep": "sheep", "lamb": "sheep", "goat": "goat",
        "guinea": "guinea_pig", "guinea_pig": "guinea_pig", "hamster": "hamster"}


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
    m.add_argument("--breed"); m.add_argument("--cm", type=float); m.add_argument("--build")
    b = sub.add_parser("bank")
    b.add_argument("out"); b.add_argument("--breeds", action="store_true"); b.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "matrix":
        for sid, have in matrix().items():
            print(f"{sid:11s} {', '.join(have)}")
        return 0
    if a.cmd == "make":
        r = make(a.model, a.style, breed=a.breed, cm=a.cm)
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
