"""Toy -> a written crochet pattern a maker can follow (PATTERN_RU.md, PATTERN_EN.md, pattern.json).

Everything is derived from the Toy: round operations from the spec's round steps (rounds.expand), colours from
Toy.chart in the order the stitches are actually worked, placements from where the engine seated each piece
(seam footprints located on the parent's rounds and stitches). First a language-neutral model is built
(`pattern_model`), then it is rendered in each language (`render_markdown`); pattern.json is the model.

Conventions written into the pattern:
- spiral rounds, no joins; the round start (marker) sits on the piece's centre reference line (the centre front
  of a body/head, the centre top of a forward-pointing muzzle); multi-colour rounds are listed from the marker in
  the working direction of a right-handed crocheter (right to left on the outside of a tube).
- left / right are the TOY's left / right (the toy's left is on your right when it faces you).
"""
from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import cloth, yarns
from .coats import closed_eye
from .panel import check_rows as check_panel, half_colours, row_text as panel_row_text
from .piece import LEAN, SPOON_CURL_DEG, brim_round
from .rounds import HEIGHTS, TALL, compress, check
from .toy import BAND_ROUNDS, LOOP_MM, METAL, TASSEL_STRANDS, WOOD, default_seat

# ---------------------------------------------------------------------------------------------------------------
# small helpers

class _OpTable(dict):
    """Stitches made (or used) by a round operation; edging operations (skip, sl, shell<k><st>) from rounds.op_cp."""

    def __init__(self, d, idx):
        super().__init__(d)
        self.idx = idx

    def __missing__(self, op):
        from .rounds import op_cp
        return op_cp(op)[self.idx]


PRODUCE = _OpTable({"sc": 1, "inc": 2, "inc3": 3, "dec": 1, "same": 1}, 1)
CONSUME = _OpTable({"sc": 1, "inc": 1, "inc3": 1, "dec": 2, "same": 0}, 0)
WORLD = {"left": np.array([1.0, 0, 0]), "right": np.array([-1.0, 0, 0]), "up": np.array([0, 1.0, 0]),
         "down": np.array([0, -1.0, 0]), "front": np.array([0, 0, 1.0]), "back": np.array([0, 0, -1.0])}
OPP = {"left": "right", "right": "left", "up": "down", "down": "up", "front": "back", "back": "front"}

# yarn weight -> typical metres per 100 g (for the materials list; approximate)
YARN_M100 = {"lace": 600, "fingering": 400, "sport": 330, "dk": 250, "worsted": 200, "aran": 180,
             "chunky": 120, "bulky": 110}

RU_COLOUR = {
    "brown": "коричневый", "tan": "бежевый", "beige": "бежевый", "red": "красный", "black": "чёрный",
    "white": "белый", "pink": "розовый", "rose": "розовый", "grey": "серый", "gray": "серый",
    "cream": "кремовый", "ivory": "молочный", "yellow": "жёлтый", "orange": "оранжевый", "green": "зелёный",
    "blue": "синий", "navy": "тёмно-синий", "lightblue": "голубой", "sky": "голубой", "purple": "фиолетовый",
    "lilac": "сиреневый", "mint": "мятный", "peach": "персиковый", "gold": "золотистый", "rust": "рыжий",
    "ginger": "рыжий", "pale": "бледно-розовый", "eartan": "тёмно-рыжий", "darksage": "тёмно-шалфейный", "stripe": "тёмный (полоски)", "caramel": "карамельный", "wood": "древесный", "metal": "стальной", "sage": "шалфейный", "coral": "коралловый",
    "olive": "оливковый", "charcoal": "графитовый", "chocolate": "шоколадный", "sand": "песочный",
    "fawn": "песочный", "mustard": "горчичный", "teal": "бирюзовый", "turquoise": "бирюзовый",
    "silver": "серебристый", "khaki": "хаки", "lavender": "лавандовый", "salmon": "лососевый",
    "main": "основной", "dark": "тёмный", "light": "светлый", "blush": "розовый", "lime": "салатовый",
    "lemon": "лимонный", "lilac": "сиреневый", "straw": "соломенный",
}
RU_PREFIX = {"dark": "тёмно-", "light": "светло-", "pale": "бледно-", "deep": "тёмно-", "bright": "ярко-"}
STUFF_RU = {"firm": "плотно", "medium": "умеренно", "light": "слегка", "none": ""}
STUFF_EN = {"firm": "firmly", "medium": "moderately", "light": "lightly", "none": ""}


def _plural_ru(n, one, few, many):
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _num(x, lang, d=1):
    s = f"{x:.{d}f}".rstrip("0").rstrip(".") if d else str(int(round(x)))
    return s.replace(".", ",") if lang == "ru" else s


COLOUR_OVERRIDE = {}    # colour name -> Russian name from the spec's "colour_names_ru", set per toy


def colour_ru(name):
    """Russian nominative (masculine, 'цвет') of a colour name; unknown names stay quoted."""
    if name in COLOUR_OVERRIDE:
        return COLOUR_OVERRIDE[name]
    words = name.lower().replace("-", "_").replace(" ", "_").split("_")
    pre = ""
    while len(words) > 1 and words[0] in RU_PREFIX:
        pre += RU_PREFIX[words.pop(0)]
    key = "".join(words)
    if key in RU_COLOUR:
        return pre + RU_COLOUR[key]
    if len(words) == 1 and words[0] in RU_COLOUR:
        return pre + RU_COLOUR[words[0]]
    return None


def _colour_adj(w, case):
    """Inflect one colour adjective (masculine nominative) for 'ins' / 'ins_f' / 'acc_f'."""
    if w.endswith(("ая", "яя", "ое", "ее")) and len(w) > 3:      # 'мятная' -> 'мятный' first
        w = w[:-2] + ("ий" if w.endswith(("яя", "ее")) or w[-3] in "кгхжшчщ" else "ый")
    if not w.endswith(("ый", "ой", "ий")):
        return w
    stem = w[:-2]
    if w.endswith("ий"):
        if stem.endswith(("к", "г", "х")):            # мягкий-type: -им, -ой, -ую
            return stem + {"ins": "им", "ins_f": "ой", "acc_f": "ую"}[case]
        if stem.endswith(("ж", "ш", "ч", "щ")):       # рыжий: рыжим, рыжей, рыжую
            return stem + {"ins": "им", "ins_f": "ей", "acc_f": "ую"}[case]
        return stem + {"ins": "им", "ins_f": "ей", "acc_f": "юю"}[case]   # синий: синим, синей, синюю
    return stem + {"ins": "ым", "ins_f": "ой", "acc_f": "ую"}[case]


def colour_word(name, lang, case="nom"):
    """case: 'nom' (коричневый), 'ins' (коричневым — '[коричневым] ...', '5 сбн коричневым'), 'ins_f'
    (коричневой — '... нитью'), 'acc_f' (коричневую — 'смените нить на ...'). English ignores the case.
    A name that is not just adjectives ('тёмная охра', 'какао', 'светлый шалфей') is declined as a noun phrase
    ('тёмной охрой', 'какао', 'светлым шалфеем'; 'тёмную охру'); one that cannot be declined safely is quoted
    ('цветом «кофе с молоком»'). A parenthesised note ('тёмно-коричневый (нос)') stays as it is."""
    if lang == "en":
        return name.replace("_", " ")
    ru = colour_ru(name)
    if ru is None:
        ru = _derive_colour_ru(name)
    if case == "nom":
        return ru
    head, note = _split_note(ru)
    kind, words = _colour_parse(head)
    if kind == "adj":
        out = " ".join(_colour_adj(w, case) for w in words)
    elif kind == "np":
        out = _colour_np(words, {"ins": "ins", "ins_f": "ins", "acc_f": "acc"}[case])
    else:
        out = (f"цвета «{head}»" if case == "ins_f" else f"цветом «{head}»" if case == "ins" else f"«{head}»")
    return out + note


# colour nouns that do not decline (цвета какао, нитью цвета хаки)
_INVARIANT_RU = {"какао", "кофе", "хаки", "беж", "бордо", "индиго", "мокко", "капучино", "латте", "экрю", "тауп",
                 "нюд", "айвори", "шампань", "марсала", "фуксия-неон", "крем-брюле", "электрик", "маренго"}
_SOFT_F_RU = {"сирень", "лазурь", "медь", "синь", "зелень", "морковь", "сталь"}
_SOFT_M_RU = {"янтарь", "миндаль", "имбирь", "кобальт"}


def _split_note(s):
    head, sep, rest = s.partition(" (")
    return head, (sep + rest if sep else "")


def _colour_adj_like(w):
    a = w.rsplit("-", 1)[-1]
    return len(a) > 3 and a.endswith(("ый", "ий", "ой", "ая", "яя", "ое", "ее"))


def _colour_parse(head):
    """('adj', words) for adjectives only ('тёмно-коричневый', 'травяной зелёный'); ('np', words) for
    adjectives + one declinable noun ('тёмная охра', 'светлый шалфей', 'какао'); ('raw', None) otherwise."""
    words = head.split()
    if not words:
        return "raw", None
    if all(_colour_adj_like(w) for w in words):
        return "adj", words
    if all(_colour_adj_like(w) for w in words[:-1]) and _colour_noun(words[-1], "gen") is not None:
        return "np", words
    return "raw", None


def _colour_noun(w, case):
    """A colour noun in 'gen' / 'ins' / 'acc'; None when its declension is not certain (fallback to quotes)."""
    lw = w.lower()
    if lw in _INVARIANT_RU:
        return w
    if lw in _SOFT_F_RU:
        return w if case == "acc" else w[:-1] + {"gen": "и", "ins": "ью"}[case]
    if lw in _SOFT_M_RU:
        if lw.endswith("ь"):
            return w if case == "acc" else w[:-1] + {"gen": "я", "ins": "ём"}[case]
        return w if case == "acc" else w + {"gen": "а", "ins": "ом"}[case]
    if not lw.isalpha() or len(lw) < 3:
        return None
    if lw.endswith("ия"):
        return w[:-1] + {"gen": "и", "ins": "ей", "acc": "ю"}[case]
    if lw.endswith("я"):
        return w[:-1] + {"gen": "и", "ins": "ей", "acc": "ю"}[case]
    if lw.endswith("а"):
        s = w[:-1]
        if s[-1:] in "жшчщц":                    # -ей / -ой depends on stress: not certain
            return None
        return s + {"gen": "и" if s[-1:] in "гкх" else "ы", "ins": "ой", "acc": "у"}[case]
    if lw.endswith("й") and lw[-2:-1] in "еэа":   # шалфей, чай: шалфея, шалфеем
        return w if case == "acc" else w[:-1] + {"gen": "я", "ins": "ем"}[case]
    if lw[-1] in "бвдзлмнпрстф" and not lw.endswith(("ок", "ек", "ёк", "ец")):   # изумруд, графит, асфальт
        return w if case == "acc" else w + {"gen": "а", "ins": "ом"}[case]
    return None


def _colour_adj_case(w, case):
    """One colour adjective in its own gender (from its ending): 'gen' / 'ins' / 'acc'."""
    pre, _, a = w.rpartition("-")
    pre = pre + "-" if pre else ""
    stem, end = a[:-2], a[-2:]
    g = {"ая": "f", "яя": "f", "ое": "n", "ее": "n"}.get(end, "m")
    velar = stem[-1:] in "кгх"
    hush = stem[-1:] in "жшчщ"
    soft = end in ("ий", "яя", "ее") and not velar and not hush
    if case == "acc":
        if g == "f":
            return pre + stem + ("юю" if soft else "ую")
        return w
    if g == "f":
        return pre + stem + ("ей" if soft or hush else "ой")
    if case == "gen":
        return pre + stem + ("его" if soft or (hush and end != "ой") else "ого")
    return pre + stem + ("им" if soft or velar or hush else "ым")


def _colour_np(words, case):
    """Adjectives + a noun ('тёмная охра') in 'gen' / 'ins' / 'acc' (each word keeps the gender it is given in)."""
    return " ".join([_colour_adj_case(w, case) for w in words[:-1]] + [_colour_noun(words[-1], case)])


def yarn_ru(name, cap=False):
    """'медово-бежевой нитью', 'нитью цвета тёмной охры', 'нитью цвета «кофе с молоком»' (+ the name's note)."""
    ru = colour_ru(name) or _derive_colour_ru(name)
    head, note = _split_note(ru)
    kind, words = _colour_parse(head)
    if kind == "adj":
        s = " ".join(_colour_adj(w, "ins_f") for w in words) + " нитью" + note
    elif kind == "np":
        s = "нитью цвета " + _colour_np(words, "gen") + note
    else:
        s = f"нитью цвета «{head}»" + note
    return s[:1].upper() + s[1:] if cap else s


def change_ru(name):
    """'Смените нить на оранжевую' / 'Смените нить на тёмную охру' / 'Смените нить: дальше — нитью цвета «…»'."""
    ru = colour_ru(name) or _derive_colour_ru(name)
    head, note = _split_note(ru)
    kind, _ = _colour_parse(head)
    if kind == "raw":
        return f"Смените нить: дальше — {yarn_ru(name)}"
    return f"Смените нить на {colour_word(name, 'ru', 'acc_f')}"


def _derive_colour_ru(name):
    """A colour name the dictionaries do not know: 'цвет <name>' would leave Latin in the Russian text, so
    describe it by its parts where possible, else as 'основной/дополнительный' plus the id."""
    words = name.lower().replace("-", "_").split("_")
    known = [RU_COLOUR[w] for w in words if w in RU_COLOUR]
    if known:
        return known[-1]
    hx = COLOUR_HEX.get(name, "")
    if isinstance(hx, str) and len(hx) == 7 and hx.startswith("#"):
        return _basic_ru(hx.lower())
    return "дополнительный"


COLOUR_HEX = {}          # colour name -> hex from the spec, set per toy
BASIC_HEX = {
    "чёрный": "#151313", "белый": "#f4f1ea", "серый": "#9a9a9a", "тёмно-серый": "#505050",
    "коричневый": "#7a4a2a", "тёмно-коричневый": "#3e2620", "светло-коричневый": "#b5855a",
    "золотисто-коричневый": "#cf9247", "бежевый": "#dcb488", "кремовый": "#efe3cc",
    "красный": "#c0302a", "бордовый": "#8a3048", "коралловый": "#e8636b", "розовый": "#f2a0a8",
    "светло-розовый": "#fbc2cf", "персиковый": "#f7b88c", "оранжевый": "#e8892b", "жёлтый": "#f2c94c",
    "зелёный": "#4a8a3a", "тёмно-зелёный": "#3f6b4a", "светло-зелёный": "#86bf74", "салатовый": "#a8d060",
    "мятный": "#8ccbb0", "шалфейный": "#a3b096", "бирюзовый": "#3aa8a0", "голубой": "#8cc4e8",
    "светло-голубой": "#c2e0ea", "серо-голубой": "#7f93a8", "синий": "#2a4a9a", "фиолетовый": "#7a4a9a",
    "сиреневый": "#c4a8e0"}


@functools.lru_cache(maxsize=None)
def _basic_ru(hx):
    """The basic colour a yarn is nearest to as the eye sees it (CIELAB, lightness counting a little less than hue; by
    plain RGB numbers mint was grey and coral a golden brown)."""
    from .custom import _lab
    return min(BASIC_HEX, key=lambda k: float((((_lab(BASIC_HEX[k]) - _lab(hx)) * (0.7, 1.0, 1.0)) ** 2).sum()))


def _dominant(v):
    v = np.asarray(v, float)
    return max(WORLD, key=lambda k: float(WORLD[k] @ v))


# ---------------------------------------------------------------------------------------------------------------
# round text

TOK = {
    "ru": {"sc": "сбн", "inc": "пр", "dec": "уб", "inc3": "3 сбн в 1 п.", "same": "1 сбн в ту же п.",
           "pop": "попкорн",
           # (a joined run that starts or ends inside an increase: no-sew, amikit/nosew.py)
           "inc_a": "1-я п. прибавки", "inc_b": "2-я п. прибавки", "inc3_a": "1-я из 3 сбн в 1 п.",
           "inc3_b": "2-я из 3 сбн в 1 п.", "inc3_c": "3-я из 3 сбн в 1 п."},
    "en": {"sc": "sc", "inc": "inc", "dec": "dec", "inc3": "3 sc in next st", "same": "1 sc in same st",
           "pop": "popcorn",
           "inc_a": "1st sc of an inc", "inc_b": "2nd sc of an inc", "inc3_a": "1st of 3 sc in next st",
           "inc3_b": "2nd of 3 sc in next st", "inc3_c": "3rd of 3 sc in next st"},
}


def _runs(tokens):
    out = []
    for t in tokens:
        if out and out[-1][0] == t:
            out[-1][1] += 1
        else:
            out.append([t, 1])
    return out


def _fmt_run(tok, k, lang):
    w = TOK[lang][tok]
    if tok == "sc":
        return f"{k} {w}"
    if tok in ("inc", "dec"):
        if k == 1:
            return w
        return f"{k} {w}" if lang == "ru" else f"{w} ×{k}"
    return w if k == 1 else f"({w}) ×{k}"


def _fmt_seq(tokens, lang):
    return ", ".join(_fmt_run(t, k, lang) for t, k in _runs(tokens))


def group_ops(tokens):
    """Designer grouping of a round: [(unit, reps)], staggered rounds rotated to 'a sc, (inc, b sc) xR, inc, c sc'."""
    if not tokens:
        return []
    groups = compress(list(tokens))
    if len(groups) == 1:
        unit, reps = groups[0]
        special = [i for i, t in enumerate(unit) if t != "sc"]
        if reps >= 2 and len(special) == 1 and 0 < special[0] < len(unit) - 1:
            i = special[0]; op = unit[i]
            lead, tail = i, len(unit) - 1 - i
            return [(["sc"] * lead, 1), ([op] + ["sc"] * (lead + tail), reps - 1), ([op] + ["sc"] * tail, 1)]
    return [(list(u), r) for u, r in groups]


def fmt_tokens(tokens, lang):
    parts = []
    for unit, reps in group_ops(tokens):
        if reps == 1:
            parts.append(_fmt_seq(unit, lang))
        elif len(set(unit)) == 1:
            parts.append(_fmt_seq(unit * reps, lang))
        else:
            parts.append(f"({_fmt_seq(unit, lang)}) ×{reps}")
    return ", ".join(p for p in parts if p)


def colour_segments(ops, colours):
    """Split a round's operations by the colour of the stitches they make.

    ops: worked operations in working order; colours: colour of every output stitch in the same order.
    An increase whose two stitches differ in colour is split into 'sc' + 'same' (a 2nd sc in the same stitch)."""
    segs = []
    j = 0

    def put(c, t):
        if segs and segs[-1][0] == c:
            segs[-1][1].append(t)
        else:
            segs.append([c, [t]])

    for op in ops:
        k = PRODUCE[op]
        cs = colours[j:j + k]
        j += k
        if k == 0:                         # a skipped stitch makes nothing: it goes with the current colour
            if segs:
                segs[-1][1].append(op)
            else:
                put(colours[min(j, len(colours) - 1)], op)
            continue
        if len(set(cs)) == 1:
            put(cs[0], op)
        else:
            put(cs[0], "sc")
            for c in cs[1:]:
                put(c, "same")
    if j != len(colours):
        raise ValueError(f"ops make {j} stitches, chart has {len(colours)}")
    return segs


def round_body(ops, colours, lang):
    """The instruction for one round (without the 'R5:' label and the total)."""
    segs = colour_segments(ops, colours)
    if len(segs) == 1:
        return fmt_tokens(ops, lang)
    if all(t == "sc" for _, toks in segs for t in toks):
        if lang == "ru":
            return ", ".join(f"{len(t)} сбн {colour_word(c, 'ru', 'ins')}" for c, t in segs)
        return ", ".join(f"{len(t)} sc in {colour_word(c, 'en')}" for c, t in segs)
    out = []
    for c, toks in segs:
        tag = colour_word(c, lang, "ins") if lang == "ru" else colour_word(c, "en")
        out.append(f"[{tag}] {fmt_tokens(toks, lang)}")
    return " ".join(out)


# rounds of tall stitches: the word that stands for "sc" in their text
TALL_WORD = {"ru": {"hdc": "пссн", "dc": "ссн", "tr": "сс2н"}, "en": {"hdc": "hdc", "dc": "dc", "tr": "tr"}}


def tall_text(text, loop, lang):
    """The text of a round, written for sc, in the tall stitch it is worked in."""
    word = TALL_WORD[lang].get(loop)
    if not word:
        return text
    return re.sub(r"\bсбн\b" if lang == "ru" else r"\bsc\b", word, text)


def special_round_text(r, lang):
    """Ribbing and shell-edging rounds (amikit.rounds 'rib N', 'shells K every E')."""
    if r.loop == "seed":
        return (f"(сбн, ссн) ×{r.n // 2}" if lang == "ru" else f"(sc, dc) ×{r.n // 2}")
    if r.loop == "rib":
        return (f"(РЛСН, РИСН) ×{r.n // 2}" if lang == "ru" else f"(fpdc, bpdc) ×{r.n // 2}")
    import re as _re
    from .motif import ops_text
    ops = []
    for o in r.ops:
        m = _re.fullmatch(r"shell(\d+)(sc|hdc|dc|tr)", o)
        ops.append(f"inc:{m.group(2)}:{m.group(1)}" if m else o)
    return ops_text(ops, lang)


def parse_count(text):
    """(consumed, produced) of a round body written by round_body (used by tests and the self-check)."""
    import re
    s = re.sub(r"\[[^\]]*\]", ",", text)
    s = re.sub(r"\b(?:hdc|dc|tr)\b", "sc", re.sub(r"\b(?:пссн|ссн|сс2н)\b", "сбн", s))      # (tall rounds)
    cons = prod = 0

    def item(it):
        it = it.strip()
        if not it:
            return 0, 0
        m = re.fullmatch(r"\((.*)\)\s*×(\d+)", it)
        if m:
            c, p = seq(m.group(1)); r = int(m.group(2))
            return c * r, p * r
        if re.match(r"1 (сбн в ту же п\.|sc in same st)", it):
            return 0, 1
        if re.match(r"3 (сбн в 1 п\.|sc in next st)", it):
            return 1, 3
        m = re.match(r"(\d+)\s+(сбн|sc)\b", it)
        if m:
            return int(m.group(1)), int(m.group(1))
        m = re.match(r"(?:(\d+)\s+)?(попкорн|popcorn)(?:\s*×(\d+))?$", it)
        if m:
            k = int(m.group(1) or m.group(3) or 1)
            return k, k
        m = re.match(r"(?:(\d+)\s+)?(пр|уб|inc|dec)(?:\s*×(\d+))?", it)
        if m:
            k = int(m.group(1) or m.group(3) or 1)
            if m.group(2) in ("пр", "inc"):
                return k, 2 * k
            return 2 * k, k
        raise ValueError(f"cannot read {it!r}")

    def seq(s):
        c = p = 0
        depth = 0; cur = ""
        for ch in s + ",":
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                a, b = item(cur); c += a; p += b; cur = ""
            else:
                cur += ch
        return c, p

    cons, prod = seq(s)
    return cons, prod


# ---------------------------------------------------------------------------------------------------------------
# geometry helpers (read-only use of Toy / Instance)

class _Locator:
    """Find (round, az) on a placed piece for world points."""

    def __init__(self):
        self.cache = {}

    def locate(self, inst, X):
        if inst.name not in self.cache:
            p = inst.p
            ts = np.linspace(0.02, p.M - 0.02, max(12, int(p.M * 6)))
            ths = np.linspace(0, 2 * np.pi, max(64, max(p.counts) * 4), endpoint=False)
            T, TH = np.meshgrid(ts, ths, indexing="ij")
            P = inst.base(T, TH).reshape(-1, 3)
            self.cache[inst.name] = (cKDTree(P), T.reshape(-1), TH.reshape(-1))
        tree, T, TH = self.cache[inst.name]
        d, i = tree.query(np.atleast_2d(X))
        az = (inst.az_of_theta(TH[i]) + 180) % 360 - 180
        return T[i], az, d


def _footprint(inst, t, az, child_n=None):
    """Rounds and azimuth extent of a set of located points on a piece."""
    N = inst.p.N
    rounds = np.clip(np.floor(t).astype(int) + 1, 1, N)
    a = np.radians(az)
    c = math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean()))
    # span = 360 minus the largest empty gap between the located azimuths (robust where the points straddle
    # +-180, e.g. a seam on the centre back)
    s = np.sort(np.mod(np.asarray(az, float), 360.0))
    if len(s) > 1:
        gaps = np.diff(np.concatenate([s, [s[0] + 360.0]]))
        k = int(np.argmax(gaps))
        span = float(360.0 - gaps[k])
        lo = s[(k + 1) % len(s)]
        c = float((lo + span / 2 + 180) % 360 - 180)
    else:
        span = 0.0
    r_lo, r_hi = int(rounds.min()), int(rounds.max())
    rmid = int(round((r_lo + r_hi) / 2))
    n = inst.p.counts[rmid - 1]
    around = span > 300 and (child_n is None or child_n >= 0.7 * n)
    motif = getattr(inst.p, "motif", None) is not None
    # a small seam close to a pole spans every azimuth without going round the piece
    near_pole = None
    if motif and span > 300:
        around, near_pole = False, "start"              # (a flat motif has one middle: its magic ring)
    elif span > 300 and not around:
        near_pole = "end" if r_hi >= N - 1 else ("start" if r_lo <= 2 else None)
        if near_pole is None:
            around = True
    return {"rounds": [r_lo, r_hi], "az_centre": round(c, 1), "az_span": round(span, 1),
            "around": around, "near_pole": near_pole, "stitches_across": int(round(span / 360 * n)),
            "count_at_mid": n, **({"in_rows": True} if motif and inst.p.rows[0]["label"] == "row" else {})}


def _ref_dirs(inst):
    """World names of a piece's reference line (az 0) and of its +az side."""
    e1 = inst.R[:, 0]; e2 = inst.R[:, 1]
    return _dominant(e1), _dominant(inst.az_sign * e2)


def _slant(parent, inst, loc):
    """A band sewn round a piece at a slant (low under the face, high on the nape): [(where, round), ...] of its ring on
    the piece's reference line and on the opposite one; None when it follows one round."""
    ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    t, az, _ = loc.locate(parent, inst.base(np.zeros_like(ths), ths))
    front, out = _ref_dirs(parent)[0], []
    for where, a in ((front, 0.0), (OPP[front], 180.0)):
        near = np.abs((az - a + 180) % 360 - 180) <= 12.0
        if not near.any():                          # (its opening is there)
            return None
        out.append((where, int(round(_round_of_t(np.median(t[near]))))))
    return out if abs(out[0][1] - out[1][1]) >= 2 else None


def _side_pose(parent, inst, at):
    """How a piece sewn on by its side is held: "lies" on top of the parent, or, against its side, "upright" (its
    magic ring down), "upside_down" (the ring up) or "level"."""
    _, n = parent.point(at.get("round", "end"), float(at.get("az", 0.0)))
    if abs(float(n[1])) > 0.6:
        return "lies"
    up = float(inst.R[1, 2])
    return "upright" if up > 0.7 else "upside_down" if up < -0.7 else "level"


SIDE_POSE_EN = {"upright": "Stand the piece upright against this point by the middle of its side, its magic ring down",
                "upside_down": "Stand the piece upright against this point by the middle of its side, its magic ring up",
                "level": "Hold the piece level against this point by the middle of its side"}
SIDE_POSE_RU = {"upright": "Приставьте деталь к этой точке стоя, серединой боковой стороны, кольцом амигуруми вниз",
                "upside_down": "Приставьте деталь к этой точке стоя, серединой боковой стороны, кольцом амигуруми вверх",
                "level": "Приложите деталь к этой точке горизонтально, серединой боковой стороны"}


def position(inst, rnd, az):
    """Maker's position on a piece: which round(s) and how many stitches from the centre line, which side."""
    N = inst.p.N
    pos = {"piece": inst.p.id}
    if rnd in ("end", "start"):
        pos["pole"] = rnd
        return pos
    r = float(rnd)
    fr = r - math.floor(r)
    a = int(math.floor(r))
    if 0.3 <= fr <= 0.7 and a >= 1 and a + 1 <= N:
        pos["between"] = [a, a + 1]
        ref_round = a
    else:
        ref_round = int(min(max(round(r), 1), N))
        pos["round"] = ref_round
    n = inst.p.counts[min(ref_round, N) - 1]
    pos["count_round"] = ref_round
    pos["n"] = n
    ref, plus = _ref_dirs(inst)
    az = (float(az) + 180) % 360 - 180
    if abs(az) <= 120:
        k = round(abs(az) / 360 * n, 2)
        pos["from"] = ref
    else:
        k = round((180 - abs(az)) / 360 * n, 2)
        pos["from"] = OPP[ref]
    pos["stitches"] = k
    pos["side"] = None if k < 0.05 else (plus if az > 0 else OPP[plus])
    pos["exact_round"] = r                  # the round as the engine has it (e.g. 23.2), kept in a comment
    return pos


def _axis_word(v):
    """'x' (side to side), 'y' (up-down) or 'z' (front to back): the world axis a direction mostly runs along."""
    v = np.abs(np.asarray(v, float))
    return "xyz"[int(np.argmax(v))]


def _round_of_t(t):
    return float(t) + 0.5


def _seam_info(inst, parent, entry):
    """Line of a flattened opening sewn as a straight seam, as the engine lays it: the press direction is
    `squash_phi` in the piece's frame (set from `seam_line` or the default cross(parent normal, piece direction),
    falling back to side-to-side), the line is perpendicular to it and to the piece's axis."""
    phi = float(inst.lp.get("squash_phi", 0.0))
    e3 = inst.R[:, 2]
    press = inst.R @ np.array([math.cos(phi), math.sin(phi), 0.0])
    sl = np.cross(press, e3)
    if np.linalg.norm(sl) < 1e-6:
        sl = np.array([1.0, 0, 0])
    sl = sl / np.linalg.norm(sl)
    info = {"line": _axis_word(sl), "line_vec": [round(float(x), 3) for x in sl], "along_round": None}
    at = entry.get("at", {"round": "end"})
    r = at.get("round", "end")
    if r not in ("end", "start"):
        r = float(min(max(float(r), 1.0), parent.p.N))
        az = at.get("az", 0.0)
        P0, n = parent.point(max(r - 0.5, 0.6), az)
        P1, _ = parent.point(min(r + 0.5, parent.p.N - 0.1), az)
        m = P1 - P0
        m = m - (m @ n) * n
        if np.linalg.norm(m) > 1e-6:
            m = m / np.linalg.norm(m)
            around = np.cross(n, m)
            info["along_round"] = bool(abs(sl @ around) >= abs(sl @ m))
    return info


def _press_dims(pdef):
    """Measures a maker can check on a spoon- or dish-pressed piece (mm, rounded): depth of the hollow in front,
    thickness of the two layers / of the rim, width; for a dish also the rounds that form the rim."""
    if getattr(pdef, "dish", 0) > 0:
        tr = pdef.dish_rim_t()
        return {"depth": round(float(pdef.dish_depth), 1), "rim": round(float(2 * pdef.dish_rim), 1),
                "width": round(float(2 * (pdef.dish_R + pdef.dish_rim)), 0),
                "front_rounds": int(round(pdef.dish_tw)), "rim_round": min(int(np.ceil(tr)), pdef.N)}
    if getattr(pdef, "spoon", 0) > 0:
        W, g, D = pdef.spoon_dims_from_r(pdef.rb)
        i = int(np.argmax(W))
        out = {"depth": round(float(D[i]), 1), "layers": round(float(g[i]), 1), "width": round(float(2 * W[i]), 0)}
        cu = float(getattr(pdef, "curl", 0.0) or 0.0)
        if cu > 0:
            # a curled ear: its hollow is the U's depth (the arc of the section's own width), its width across the U
            ph = math.radians(SPOON_CURL_DEG) * cu
            Rr = float(W[i]) / ph
            out["curl_depth"] = round(Rr * (1.0 - math.cos(ph)), 1)
            out["width"] = round(2 * Rr * math.sin(ph), 0)
        return out
    return None


def _bend_info(inst):
    """Where and how much a bent piece must be tacked: the inner side of the bend (on the piece and on the toy)
    and how many rounds the fold takes up (bend angle x the piece's radius there / round height)."""
    p = inst.p
    b = p.bend
    deg = float(b.get("deg", 0.0)); at = float(b.get("at", p.N / 2)); over = float(b.get("over", 2.0))
    phi = float(inst.lp.get("bend_phi", 0.0))
    inner_world = inst.R @ np.array([math.cos(phi), math.sin(phi), 0.0])
    if deg < 0:
        inner_world = -inner_world; phi += math.pi
    az = float((inst.az_of_theta(phi) + 180) % 360 - 180)
    ra = int(min(max(round(at), 1), p.N))
    r_mm = float(p.r_t(max(at - 0.5, 0.01)))
    if p.flatten > 0:
        r_mm *= max(1 - p.flatten, 0.3)
    take = math.radians(abs(deg)) * r_mm / p.h
    k = int(round(take))
    a0 = max(1, int(round(at - k / 2)))
    a1 = min(p.N, a0 + max(k, 1))
    n_at = p.counts[ra - 1]
    coil = b.get("coil")
    if coil:
        coil = 4.0 if isinstance(coil, bool) else float(coil)
    drape = None
    if b.get("drape"):
        drape = {k: b[k] for k in ("relax_mm", "min_radius_mm", "clear_mm", "lean_deg") if k in b and (k != "lean_deg" or b[k])}
        if b.get("snug"):
            drape["snug"] = 1.0                    # (a lop ear / scarf end hugs what it hangs over)
        tw = inst.lp.get("drape_twist")
        if tw:
            drape["twist"] = float(tw[1])          # as built (its default follows the inner colour): always stated
        drape["_twist"] = float(tw[1]) if tw else None
    return {"deg": deg, "at": at, "over": over, "rounds": [a0, a1], "take_rounds": round(take, 1),
            "then": [{"deg": float(t["deg"]), "at": float(t.get("at", p.N / 2)), "over": float(t.get("over", 2.0)),
                      "twist": float(t.get("twist", 0.0))} for t in b.get("then") or []],
            "coil": coil, "drape": drape, "pitch_mm": b.get("pitch_mm"),
            # which end is free (piece.py): sewn by its opening -> the part before `at` bends (toward round 1);
            # a root or a piece sewn by its start -> the part after `at` bends (toward the last round)
            "free_start": bool(inst.lp.get("bend_free_start", False)), "n_rounds": int(p.N),
            "inner": _dominant(inner_world), "inner_pos": position(inst, ra, az),
            "width_st": max(2, int(round(n_at / 4)))}


def _oval_dims(pdef):
    """(length, width) in mm of a chain-oval piece at its widest (3D pieces), or of a flat applique."""
    w = 2 * float(pdef.rb.max())
    return w + float(pdef.oval), w


def _flat_extent(pdef):
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    x, y = pdef.flat_points(np.full_like(th, float(pdef.M)), th)
    return float(np.ptp(x)), float(np.ptp(y))


def _chain_lie(inst):
    """World axis the starting chain of a chain-oval piece lies along on the finished toy, and where the start
    (round 1) of the piece is."""
    p = inst.p
    e = inst.R[:, 0] if getattr(p, "oval_axis", "side") == "front" else inst.R[:, 1]
    return _axis_word(e)


def _surface_walk(parent, loc, P, d, dist, step=1.0):
    """Follow the parent's surface from P along d for `dist` mm (a strip laid along the curve)."""
    P = np.array(P, float); d = np.array(d, float)
    n_steps = max(1, int(dist / step))
    for _ in range(n_steps):
        X = P + d * (dist / n_steps)
        t, az, _ = loc.locate(parent, X)
        Q, n = parent.point(_round_of_t(t[0]), float(az[0]))
        nd = Q - P
        if np.linalg.norm(nd) > 1e-6:
            d = nd / np.linalg.norm(nd)
        d = d - (d @ n) * n
        if np.linalg.norm(d) > 1e-6:
            d = d / np.linalg.norm(d)
        P = Q
    return P


def _path_length(inst, pts):
    """Length (mm) of a path through (round, az) points on a piece, the short way round, as the engine draws
    embroidery and straps."""
    tt = np.array([inst.t_of_round(r) for r, a in pts]); aa = np.array([a for r, a in pts], float)
    L = 0.0
    for k in range(len(pts) - 1):
        a0 = aa[k]; a1 = a0 + ((aa[k + 1] - a0 + 180) % 360 - 180)
        s = np.linspace(0, 1, 24)
        P = inst.base(tt[k] + (tt[k + 1] - tt[k]) * s, inst.theta(a0 + (a1 - a0) * s))
        L += float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    return L


# ---------------------------------------------------------------------------------------------------------------
# the model

def _pairs(toy):
    """Mirrored entries: entry name (or part id) -> (left, right) instance names (Toy.pairs; older engines: _L/_R)."""
    if hasattr(toy, "pairs"):
        return dict(toy.pairs)
    pr = {}
    for nm in toy.inst:
        if nm.endswith("_L") and nm[:-2] + "_R" in toy.inst:
            pr.setdefault(nm[:-2], (nm, nm[:-2] + "_R"))
    return pr


def side_of(toy, name):
    """'L' / 'R' when the instance is one copy of a mirrored pair, else None."""
    for l_, r_ in _pairs(toy).values():
        if name == l_:
            return "L"
        if name == r_:
            return "R"
    return None


def _inst_on(toy, on, side="L"):
    """The parent instance for an entry's `on` (a pair's left copy unless side='R')."""
    if hasattr(toy, "_side"):
        try:
            return toy.inst[toy._side(on, side)]
        except KeyError:
            pass
    if on in toy.inst:
        return toy.inst[on]
    pr = _pairs(toy)
    if on in pr:
        return toy.inst[pr[on][0 if side != "R" else 1]]
    raise KeyError(on)


def _is_pair_name(toy, on):
    return on in _pairs(toy)


def _on_pair(e, toy):
    """A mirrored entry sewn onto a mirrored parent (one copy on each of the pair: inner ears, toe beans)."""
    on = e.get("on") or ""
    if not on:
        return False
    if _is_pair_name(toy, on):
        return True
    return bool(e.get("mirror")) and side_of(toy, on) == "L"


def _physical(inst, chart):
    """Colours in working order from the marker at az 0: a tube is worked toward decreasing theta (right-handed,
    right to left on the outside); a flat applique is seen from its right side, i.e. toward increasing theta."""
    if inst.app is not None:
        return [list(r) for r in chart]
    return [list(r[::-1]) for r in chart]


def _toy_size(toy):
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for inst in toy.inst.values():
        P, _, _ = inst.samples(per_round=2, per_stitch=1.0)
        lo = np.minimum(lo, P.min(0)); hi = np.maximum(hi, P.max(0))
    t = float(toy.yarn.get("thickness_mm", 1.9))
    ext = hi - lo + t
    return {"height_cm": round(ext[1] / 10, 1), "width_cm": round(ext[0] / 10, 1), "depth_cm": round(ext[2] / 10, 1)}


def _face_items(toy):
    items = []
    for f in toy.spec.get("face", []):
        if f.get("mirror") and _is_pair_name(toy, f["on"]):
            items.append((f, [_inst_on(toy, f["on"], "L"), _inst_on(toy, f["on"], "R")], [f, f]))
        elif f.get("mirror"):
            b = json.loads(json.dumps(f))
            if "at" in b:
                b["at"]["az"] = -f["at"].get("az", 0)
            if "points" in b:
                b["points"] = [[r, -a] for r, a in f["points"]]
            inst = toy.inst[f["on"]]
            items.append((f, [inst, inst], [f, b]))
        else:
            inst = _inst_on(toy, f["on"])
            items.append((f, [inst], [f]))
    return items


def _direction(inst, entry):
    attach = entry.get("attach", "end")
    if attach == "edge":
        v = inst.R[:, 0]          # a piece sewn by its edge stands out along local x (its face looks along -z)
    else:
        v = -inst.R[:, 2] if attach == "end" else inst.R[:, 2]
    side = np.sign(inst.origin[0]) if abs(inst.origin[0]) > 1.0 else 0.0
    comps = []
    for k, u in WORLD.items():
        c = float(v @ u)
        if c > 0.3:
            name = k
            if k in ("left", "right") and side != 0:
                name = "out" if (k == "left") == (side > 0) else "in"
            comps.append([name, round(c, 2)])
    comps.sort(key=lambda x: -x[1])
    return comps


def _norm3(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _fine(inst, e, attach, applique=False):
    """What fixes a piece's placement exactly, beyond the seam position: the axis direction, which way its
    round-start (centre front) line faces, the bend and seam-line directions, depths and paddings. Written as
    angles and millimetres a maker can check with a ruler; the reverse reader rebuilds the same placement."""
    f = {}
    if e.get("attach") == "edge":
        f["face"] = [float(x) for x in -inst.R[:, 2]]
        f["dir"] = [float(x) for x in inst.R[:, 0]]
        if getattr(inst, "laid_dir", None) is not None:
            f["dir"] = [float(x) for x in inst.laid_dir]      # a laid tie end: its run along the surface
        for k in ("cup", "sink"):
            if k in e:
                f[k] = float(e[k])
        if getattr(inst, "along", None) is not None:
            # its edge bends with the round it is sewn to (a brim, a peak) or with the line over the piece (a neck frill)
            f["along"] = "over" if e.get("along") == "over" else True
            f.update({k: float(e[k]) for k in ("droop", "curl") if e.get(k)})
        elif e.get("along") is False:
            f["along"] = False
        if e.get("lay") is False:
            f["free"] = True                    # a short stiff tip (a kerchief's corner): not laid on the body
        return f
    if applique:
        f["front"] = [float(x) for x in inst.R[:, 0]]
        for k in ("lift", "pad", "inset"):
            if k in e:
                f[k] = float(e[k])
        return f
    v = -inst.R[:, 2] if attach == "end" else inst.R[:, 2]
    f["dir"] = [float(x) for x in v]
    f["front"] = [float(x) for x in inst.R[:, 0]]
    for k in ("sink", "conform_span", "pinch", "pinch_rounds"):
        if k in e:
            f[k] = float(e[k])
    if getattr(inst, "sink_vec", None) is not None:
        f["sink_dir"] = [float(x) for x in inst.sink_vec]
    if "pinch" in f and "pinch_rounds" not in f:
        from .toy import seam_pinch_rounds
        f["pinch_rounds"] = seam_pinch_rounds(inst.p, e)
    if e.get("conform") is False:
        f["conform"] = False
    if e.get("conform_parent") is False:
        f["conform_parent"] = False
    if "squash_phi" in inst.lp and e.get("seam") == "flat":
        phi = float(inst.lp["squash_phi"])
        press = inst.R @ np.array([math.cos(phi), math.sin(phi), 0.0])
        sl = np.cross(press, inst.R[:, 2])
        f["seam_line"] = [float(x) for x in _norm3(sl)]
    if inst.p.bend and (inst.lp.get("bend_free_start") is not None or "bend_phi" in inst.lp):
        phi = float(inst.lp.get("bend_phi", 0.0))           # (0 = toward the piece's front reference)
        f["bend"] = [float(x) for x in inst.R @ np.array([math.cos(phi), math.sin(phi), 0.0])]
    return f


# ---------------------------------------------------------------------------------------------------------------
# viewer layers: which pieces are the character itself, which are clothing, which are accessories
#
# A spec part may say "layer": "character" | "clothing" | "accessory" (and "group": the id of the thing it is a
# piece of, e.g. a pinafore's bodice -> "dress"). Without it (every toy made before the key) the layer is read
# from the part's id and how it is put on; the site's viewer has the same reading for packages it cannot rebuild
# (amigurumi lib/models/contract.ts) - keep the two word lists in step.

LAYERS = ("character", "clothing", "accessory")
CLOTHING_WORDS = frozenset(
    "dress skirt pinafore bodice sweater jumper shirt tshirt coat jacket cardigan vest hood hoodie hat beanie beret "
    "bonnet scarf snood bandana kerchief neckband collar pants trousers shorts overalls jumpsuit romper cape cloak "
    "poncho apron tutu sock shoe boot slipper mitten glove sleeve cuff bib diaper pyjama pajama kimono".split())
ACCESSORY_WORDS = frozenset(
    "bow bowtie bag backpack purse basket flower daisy prop mug cup heart star crown tiara glasses goggle goggles "
    "ribbon tie button strap pocket necklace pendant medal badge bell balloon book umbrella wand lollipop candy "
    "headband hairclip clip buckle leash lantern flag".split())
CHARACTER_WORDS = frozenset(
    "head body ear arm leg paw hand foot tail muzzle snout beak bill horn antler fin flipper wing cheek belly tummy "
    "nose eye eyelid brow mouth chin neck haunch hoof claw toe thumb trunk tusk mane hair fur tuft crest comb "
    "wattle shell spike spine spines plate scale gill tentacle antenna stinger whisker beard mustache".split())
# face items that are part of a garment even when sewn on the body ("dress_strap", "dress_button")
GARMENT_ITEM_WORDS = frozenset("strap button pocket buckle zipper lace hem ruffle".split())
FACE_FEATURE_TYPES = ("safety_eye", "eye", "safety_nose")
# the GLB node of a face item is "<kind>@<host instance>" (toy.py), "#2", "#3" ... for the next ones (export.py)
FACE_MESH = {"safety_eye": "eye", "eye": "eye", "safety_nose": "nose", "stitch": "thread", "embroidery": "thread",
             "line": "thread", "strap": "strap", "satin": "satin", "fringe": "fringe", "felt": "felt",
             "pompom": "pompom", "button": "button"}


def _id_words(pid):
    words = []
    for w in re.split(r"[^a-z]+", str(pid or "").lower()):
        if w:
            words += [w, w[:-1]] if len(w) > 3 and w.endswith("s") else [w]
    return words


def layer_by_id(pid, garment_items=False):
    """The layer an id reads as ('dress_bodice' -> clothing, 'bow' -> accessory, 'ear' -> character), None when
    no word of it is known. Clothing wins over accessory wins over character: 'hat_flower' goes with the hat."""
    words = set(_id_words(pid))
    if words & CLOTHING_WORDS or (garment_items and words & GARMENT_ITEM_WORDS):
        return "clothing"
    if words & ACCESSORY_WORDS:
        return "accessory"
    if words & CHARACTER_WORDS:
        return "character"
    return None


def part_layers(spec, entries=None):
    """{part id: layer} for every part of a spec. In order: the part's own "layer"; the root piece and a piece
    that carries the eyes or the nose are the character (a mug with a face is the toy, not a prop); the layer of
    the part it is a piece of ("bandana" says accessory -> "bandana_bib" too); the id's words; a piece that is
    worn or goes around its parent (`wear`, `around`) is clothing; anything else is the character."""
    parts = [p for p in spec.get("parts", []) if isinstance(p, dict) and "id" in p]
    entries = list(spec.get("assembly", []) if entries is None else entries)
    own = {p["id"]: p["layer"] for p in parts if p.get("layer") in LAYERS}
    roots = {e.get("part") for e in entries if not e.get("on")}
    for f in spec.get("face", []):
        if f.get("type") in FACE_FEATURE_TYPES and f.get("layer") not in ("clothing", "accessory"):
            roots.add(f.get("on"))
    put_on = {e.get("part") for e in entries if e.get("wear") or e.get("around")}
    out = {}
    for p in parts:
        pid = p["id"]
        owner = max((g for g in own if pid.startswith(g + "_")), key=len, default=None)
        if pid in own:
            out[pid] = own[pid]
        elif pid in roots or re.sub(r"_[LR]$", "", pid) in roots:
            out[pid] = "character"
        elif owner:
            out[pid] = own[owner]
        else:
            out[pid] = layer_by_id(pid) or ("clothing" if pid in put_on else "character")
    return out


def face_layer(f, host_layer):
    """The layer of a face item: its own "layer"; an item on a garment or an accessory goes with it (a hat's
    pompom); on the character a garment's strap or button ("dress_strap", "dress_button") is clothing, an
    accessory's detail an accessory, and eyes, nose, mouth, brows, blush, spots are the character."""
    if f.get("layer") in LAYERS:
        return f["layer"]
    if host_layer != "character":
        return host_layer
    by_id = layer_by_id(f.get("id"), garment_items=True)
    return by_id if by_id in ("clothing", "accessory") else "character"


def _group_of(pid, layers, explicit):
    """The thing a part is a piece of: its "group", else the shortest id of the same layer it extends
    ('bandana_bib' -> 'bandana'), else itself."""
    if explicit.get(pid):
        return explicit[pid]
    lay = layers.get(pid)
    roots = [g for g in layers if g != pid and pid.startswith(g + "_") and layers[g] == lay]
    return min(roots, key=len) if roots else pid


# Russian names of whole garments and accessories (a group of pieces is called by its id: "bandana")
GROUP_RU = {"dress": "платье", "pinafore": "сарафан", "skirt": "юбочка", "bandana": "бандана", "scarf": "шарфик",
            "hat": "шапочка", "beanie": "шапочка", "sweater": "свитер", "jumper": "свитер", "shirt": "рубашка",
            "coat": "пальто", "jacket": "курточка", "hood": "капюшон", "collar": "воротничок", "pants": "штанишки",
            "shorts": "шортики", "overalls": "комбинезон", "jumpsuit": "комбинезон", "cape": "плащ",
            "apron": "фартук", "bow": "бантик", "bag": "сумочка", "backpack": "рюкзачок", "crown": "корона",
            "glasses": "очки", "flower": "цветок", "tutu": "пачка", "vest": "жилетка", "kerchief": "косынка"}


def _spec_name(spec_parts, pid, lang):
    nm = _given_name(spec_parts, pid, lang)
    if nm:
        return nm
    if lang == "ru" and pid not in PART_RU and not _derive_ru(pid) and pid in GROUP_RU:
        return GROUP_RU[pid]
    return part_name(pid, lang)


def _group_name(spec_parts, g, lang):
    """One piece: its own name. Several (neckband + triangle + tie): the name of the whole thing, from its id."""
    if len(g["parts"]) <= 1:
        return _spec_name(spec_parts, g["parts"][0] if g["parts"] else g["id"], lang)
    if lang == "en":
        return g["id"].replace("_", " ")
    return GROUP_RU.get(g["id"]) or (PART_RU[g["id"]][0] if g["id"] in PART_RU else None) or _derive_ru(g["id"])         or _spec_name(spec_parts, g["id"], lang)


def _viewer_layers(toy, parts, face_steps, face):
    """Fills "layer", "group", "name_en", "name_ru" on every written part and "layer", "group", "instances" on
    every face step, and returns the groups the viewer switches: [{"id", "layer", "name_en", "name_ru", "parts",
    "instances"}] - `instances` are GLB node names (a face item's node repeats as "name#2", "name#3")."""
    spec = toy.spec
    spec_parts = {p["id"]: p for p in spec.get("parts", []) if isinstance(p, dict) and "id" in p}
    layers = part_layers(spec, toy.entries)
    explicit = {pid: p.get("group") for pid, p in spec_parts.items()}
    group = {pid: _group_of(pid, layers, explicit) for pid in layers}
    nodes = {}                                  # part id -> GLB nodes (placed pieces, cords, flat pieces)
    for name, inst in toy.inst.items():
        nodes.setdefault(inst.p.id, []).append(name)
    for e in toy.entries:
        if e["part"] in getattr(toy, "cords", {}) or e["part"] in getattr(toy, "flats", {}):
            nodes.setdefault(e["part"], []).append(e.get("name", e["part"]))
            if (toy.cords.get(e["part"]) or {}).get("cord", {}).get("beads"):
                nodes[e["part"]].append(f"bead@{e.get('name', e['part'])}")
            if (toy.cords.get(e["part"]) or {}).get("cord", {}).get("tassel"):
                nodes[e["part"]].append(f"tassel@{e.get('name', e['part'])}")
            if (toy.flats.get(e["part"]) or {}).get("pinch"):
                nodes[e["part"]].append(f"wrap@{e.get('name', e['part'])}")
    for name, inst in toy.inst.items():         # the yarn wrapped round a bow's knot goes with its bow (toy._knot_wraps)
        if getattr(inst, "knot_t", None) is not None:
            nodes.setdefault(inst.p.id, []).append(f"wrap@{name}")
    groups = {}

    def into(gid, layer, pid=None, names=()):
        g = groups.setdefault(gid, {"id": gid, "layer": layer, "name_en": "", "name_ru": "", "parts": [],
                                    "instances": []})
        if pid and pid not in g["parts"]:
            g["parts"].append(pid)
        g["instances"] += [n for n in names if n not in g["instances"]]

    for part in parts:
        pid = part["id"]
        part.update({"layer": layers.get(pid, "character"), "group": group.get(pid, pid),
                     "name_en": _spec_name(spec_parts, pid, "en"), "name_ru": _spec_name(spec_parts, pid, "ru")})
    for pid in spec_parts:                      # spec order = the order the toy is described in
        if nodes.get(pid):
            into(group[pid], layers[pid], pid, sorted(set(nodes[pid])))
    for (f, hosts, _), step in zip(face, face_steps):
        host_pid = hosts[0].p.id
        layer = face_layer(f, layers.get(host_pid, "character"))
        kind = FACE_MESH.get(f.get("type"))
        names = sorted({f"{kind}@{h.name}" for h in hosts}) if kind else []
        if f.get("group"):
            gid = f["group"]
        elif layer == layers.get(host_pid, "character"):
            gid = group.get(host_pid, host_pid)          # eyes with the head, a pompom with its hat
        else:
            # a garment's item sewn on the character: with the garment its id extends ('dress_strap' -> 'dress')
            fid = str(f.get("id") or f.get("type"))
            owner = [g for g in layers if fid.startswith(g + "_") and layers[g] == layer]
            gid = group[max(owner, key=len)] if owner else fid
        step.update({"layer": layer, "group": gid, "instances": names})
        into(gid, layer, None, names)
    for g in groups.values():
        g["name_en"], g["name_ru"] = _group_name(spec_parts, g, "en"), _group_name(spec_parts, g, "ru")
    return [g for g in groups.values() if g["instances"]]


def pattern_model(toy):
    spec = toy.spec
    yarn = toy.yarn
    loc = _Locator()
    insts = toy.inst
    by_part = {}
    for name, inst in insts.items():
        by_part.setdefault(inst.p.id, []).append(inst)
    entry_of = {e.get("name", e["part"]): e for e in toy.entries}
    order = []
    for e in toy.entries:
        if e["part"] not in order:
            order.append(e["part"])
    for pid in toy.defs:
        if pid not in order:
            order.append(pid)
    # no-sew: a piece crocheted into its parent's round is made before the parent
    joins_on = {}                 # parent part id -> {round: [join, ...]}
    joined_of = {}                # child part id -> [{"parent", "round"}], and how many of its entries are joined
    for e in toy.entries:
        jn = e.get("_join")
        if not jn or e["name"] not in insts:
            continue
        ppid = insts[jn["parent"]].p.id
        joins_on.setdefault(ppid, {}).setdefault(jn["round"], []).append(
            {"name": e["name"], "part": e["part"], "side": side_of(toy, e["name"]), "st_start": jn["st_start"],
             "k": jn["k"], "pairs": jn["pairs"], "opening": jn.get("opening"), "ops": list(jn["ops"]),
             "ops_next": list(jn.get("ops_next") or []), "n": jn["n"], "wrap": jn["wrap"],
             "dir": _dominant(-insts[e["name"]].R[:, 2])})
        lst = joined_of.setdefault(e["part"], [])
        if {"parent": ppid, "round": jn["round"]} not in lst:
            lst.append({"parent": ppid, "round": jn["round"]})
    for cp in joined_of:
        pps = [j["parent"] for j in joined_of[cp]]
        if cp in order and all(pp in order for pp in pps):
            order.remove(cp)
            order.insert(min(order.index(pp) for pp in pps), cp)
    n_inst = {}
    for nm, inst_ in insts.items():
        n_inst[inst_.p.id] = n_inst.get(inst_.p.id, 0) + 1
    n_joined = {}
    for e in toy.entries:
        if e.get("_join") and e["name"] in insts:
            n_joined[e["part"]] = n_joined.get(e["part"], 0) + 1

    # face items per host part (to say when to insert them)
    face = _face_items(toy)
    safety_on = {}
    safety_round = {}          # the last round that must exist before the eyes/nose go in
    for f, hosts, _ in face:
        if f["type"] in ("safety_eye", "eye", "safety_nose"):
            safety_on.setdefault(hosts[0].p.id, []).append(f["type"])
            r = f.get("at", {}).get("round")
            if isinstance(r, (int, float)):
                pid_ = hosts[0].p.id
                safety_round[pid_] = max(safety_round.get(pid_, 0), int(math.ceil(float(r))))
    under_eyes = {}            # part id -> the patches under its safety eyes: sewn on (their part id) or "embroidered"
    for inst_ in insts.values():
        if inst_.app is not None and safety_on.get(inst_.app[0].p.id):
            patch = inst_.samples()[0]
            if any(np.linalg.norm(patch - P, axis=1).min() < 0.75 * inst_.p.w for P in _eye_points(face, inst_.app[0])):
                under_eyes.setdefault(inst_.app[0].p.id, []).append(inst_.p.id)
    for f, hosts, _ in face:
        if f["type"] == "satin" and _covers_eye(face, f, hosts[0]):
            under_eyes.setdefault(hosts[0].p.id, []).append("embroidered")

    # parts ------------------------------------------------------------------------------------------------
    parts = []
    stitches_by_colour = {}
    longer = {}              # colour -> stitches' worth of yarn that tall stitches and long loops take on top
    for pid in order:
        if pid not in toy.defs:      # chain cords have no rounds: described in the assembly
            continue
        pdef = toy.defs[pid]
        ins = by_part.get(pid, [])
        if not ins:
            continue
        charts = [_physical(i, toy.chart(i)) for i in ins]
        op = getattr(pdef, "opening", None)
        double = getattr(pdef, "motif", None) is not None and _second_layer(pdef.kind, pdef.m)
        for inst_, ch in zip(ins, charts):
            if double:                                             # (its second layer and the round that joins the two)
                for c in (c for row in ch + ch[-1:] for c in row):
                    stitches_by_colour[c] = stitches_by_colour.get(c, 0) + 1
            for ri, row in enumerate(ch):
                if op is not None and ri >= op["from"]:
                    row = row[op["left"]:len(row) - op["right"]]      # the unworked front window
                worked = pdef.rounds[ri].loop if ri < len(pdef.rounds) else "both"
                more = HEIGHTS.get(worked, 1.0) - 1.0 if worked != "rib" else 0.0
                if worked == "loops":
                    more = 2.0 * pdef.loop_mm / (6.0 * pdef.w)
                for c in row:
                    stitches_by_colour[c] = stitches_by_colour.get(c, 0) + 1
                    if more:
                        longer[c] = longer.get(c, 0.0) + more
            if (entry_of.get(inst_.name, {}).get("attach") == "edge" and not pdef.dish > 0
                    and getattr(pdef, "motif", None) is None):                               # the plain back circle
                stitches_by_colour[pdef.colour] = stitches_by_colour.get(pdef.colour, 0) + sum(pdef.counts)
        rounds = []
        cur = charts[0][0][0]
        for i, (r, cols) in enumerate(zip(pdef.rounds, charts[0]), 1):
            ops = list(r.ops)
            turned = op is not None and i > op["from"]
            if turned:
                # a turned row of a front opening: only the stitches that exist are worked (the window is plain sc)
                ops = ops[op["left"]:len(ops) - op["right"]]
                cols = cols[op["left"]:len(cols) - op["right"]]
            segs = colour_segments(ops, cols)
            change = None
            if len(segs) == 1 and segs[0][0] != cur and i > 1:
                change = segs[0][0]
            rd = {"round": i, "n": r.n - (op["stitches"] if turned else 0), "loop": r.loop, "ops": ops,
                  **({"turned": True, "n_full": r.n} if turned else {}),
                  "groups": [[u, k] for u, k in group_ops(ops)],
                  "colour_runs": [[c, sum(PRODUCE[t] for t in toks)] for c, toks in segs],
                  "segments": [[c, toks] for c, toks in segs], "change_to": change}
            if i in joins_on.get(pid, {}):
                rd["joins"] = sorted(joins_on[pid][i], key=lambda x: x["st_start"])
            if i == 1:
                rd["start"] = r.start
                rd["chain"] = r.chain
            if pdef.start == "panel":
                half = ops[:len(ops) // 2]
                rd["text_ru"], rd["text_en"] = panel_row_text(half, "ru"), panel_row_text(half, "en")
            elif r.loop in ("rib", "shell", "seed"):
                rd["text_ru"] = special_round_text(r, "ru"); rd["text_en"] = special_round_text(r, "en")
            else:
                rd["text_ru"] = tall_text(round_body(ops, cols, "ru"), r.loop, "ru")
                rd["text_en"] = tall_text(round_body(ops, cols, "en"), r.loop, "en")
            rounds.append(rd)
            cur = segs[-1][0]
        # instances whose colour chart differs (asymmetric zones on a mirrored pair)
        variants = []
        for inst, ch in zip(ins[1:], charts[1:]):
            diff = []
            for i, (r, cols) in enumerate(zip(pdef.rounds, ch), 1):
                if cols != charts[0][i - 1]:
                    diff.append({"round": i, "n": r.n,
                                 "text_ru": tall_text(round_body(list(r.ops), cols, "ru"), r.loop, "ru"),
                                 "text_en": tall_text(round_body(list(r.ops), cols, "en"), r.loop, "en"),
                                 "colour_runs": [[c, sum(PRODUCE[t] for t in toks)]
                                                 for c, toks in colour_segments(list(r.ops), cols)]})
            if diff:
                variants.append({"instance": inst.name, "side": side_of(toy, inst.name), "rounds": diff})
        symmetric = all(ch[i] == ch[i][::-1] or len(set(ch[i])) == 1 for ch in charts for i in range(len(ch)))
        counts = pdef.counts
        mx = max(counts)
        imax = counts.index(mx)
        stuff_after = None
        if pdef.closed:
            stuff_after = pdef.N - 1
            for i in range(imax + 1, pdef.N):
                if counts[i] <= 0.6 * mx:
                    stuff_after = i + 1
                    break
            # safety eyes go in before stuffing: never before the round that holds them exists
            stuff_after = max(stuff_after, safety_round.get(pid, 0))
            stuff_after = max(1, min(stuff_after, pdef.N - 1))
        first = ins[0]
        side_names = sorted({i.name for i in ins})
        # how the copies are used: one assembly entry may make 2 (mirrored), a part may be in several entries
        uses = []
        for e in toy.entries:
            if e["part"] == pid and not e.get("_mirror"):
                on = e.get("on")
                on_pair = _on_pair(e, toy)
                on_part = _inst_on(toy, on).p.id if on else None
                uses.append({"name": e["name"], "mirror": bool(e.get("mirror")), "on": on, "on_pair": on_pair,
                             "side": side_of(toy, e["name"]),
                             "on_part": on_part})
        edge_n = sum(1 for e in toy.entries if e["part"] == pid and e.get("attach") == "edge")
        motif = None
        if getattr(pdef, "motif", None) is not None:
            # a shaped flat piece: its written rows come from amikit/motif.py (the same rows make its geometry)
            from .motif import row_text
            for rd, mr in zip(rounds, pdef.rows):
                rd["text_ru"] = row_text(mr, "ru"); rd["text_en"] = row_text(mr, "en")
                rd["motif_label"] = mr["label"]
            a_, b_ = pdef.size_mm()
            motif = {"kind": pdef.kind, "params": dict(pdef.m), "size": [round(a_, 0), round(b_, 0)],
                     "rows_turned": any(k == "turn" for r in pdef.rows for k, _ in r["pre"]),
                     "sew": pdef.sew}
            rb_ = next((q.get("ribs") for q in toy.spec.get("parts", []) if q.get("id") == pid), None)
            if rb_:
                motif["ribs"] = dict(rb_)
            edge_n = 0
        size = {"diameter": round(2 * pdef.max_radius(), 0),
                "length": round(float(pdef.zb.max() - pdef.zb.min()), 0)}
        if pdef.start == "ch":
            L_, W_ = (_flat_extent(pdef) if first.app is not None else _oval_dims(pdef))
            size["oval"] = [round(max(L_, W_), 0), round(min(L_, W_), 0)]
            size["chain_lies"] = _chain_lie(first)
            size["start_at"] = _dominant(-first.R[:, 2]) if first.app is None else None
        elif first.app is not None:
            size["flat"] = round(max(_flat_extent(pdef)), 0)
        parts.append({
            "id": pid, "make": len(ins), "instances": side_names, "colour": charts[0][0][0],
            "pair": len(ins) == 2 and {side_of(toy, i.name) for i in ins} == {"L", "R"},
            "main_colour": pdef.colour, "uses": uses, "edge": edge_n > 0 and not pdef.dish > 0,
            "spoon": pdef.spoon, "dish": pdef.dish, "press_dims": _press_dims(pdef),
            **({"cup": getattr(pdef, "cup", 0.0)} if getattr(pdef, "cup", 0.0) > 0 else {}),
            **({"curl": getattr(pdef, "curl", 0.0)} if getattr(pdef, "curl", 0.0) > 0 else {}),
            **({"fluff": pdef.d["fluff"]} if (getattr(pdef, "d", None) or {}).get("fluff") else {}),
            **({"fibre": toy.yarn_of(pdef)} if toy.yarn_of(pdef) != yarns.toy_yarn(yarn) else {}),
            **({"sculpt": pdef.sculpt} if getattr(pdef, "sculpt", None) else {}),
            **({"cleft": pdef.cleft} if getattr(pdef, "cleft", 0.0) > 0 else {}),
            "oval_axis": getattr(pdef, "oval_axis", "side"),
            "start": pdef.start, "chain": pdef.rounds[0].chain,
            **({"gusset": [int(pdef.d["gusset"]), pdef.panel.around]} if pdef.d.get("gusset") and pdef.panel else {}),
            **({"seam_front": True} if pdef.d.get("seam_front") and pdef.start == "panel" else {}),
            **({"halves": half_colours(charts[0])} if pdef.start == "panel" else {}), "closed": pdef.closed, "stuff": pdef.stuff,
            **({"split": True} if getattr(pdef, "split", False) else {}),
            **({"fold": int(_fold_of(toy, pid))} if _fold_of(toy, pid) else {}),
            **({"loop_mm": pdef.loop_mm} if any(r.loop == "loops" for r in pdef.rounds) else {}),
            **({"brim": "western"} if getattr(pdef, "western", None) else {}),
            **({"opening": {"from": op["from"], "stitches": op["stitches"], "left": op["left"],
                            "right": op["right"]}} if op is not None else {}),
            "flatten": pdef.flatten, "squash": pdef.squash, "bend": pdef.bend, "applique": first.app is not None,
            "bend_info": _bend_info(first) if pdef.bend else None,
            "stuff_after": stuff_after, "safety_items": safety_on.get(pid, []),
            "under_eyes": sorted(set(under_eyes.get(pid, []))),
            "multicolour": any(len(r["colour_runs"]) > 1 for r in rounds),
            "symmetric_colours": symmetric, "rounds": rounds, "variants": variants,
            "ref": _ref_dirs(first)[0],
            "size_mm": size,
            "check": check(pdef.rounds) if motif is None else pdef.check(),
            **({"motif": motif} if motif else {}),
            **({"stiff": True} if motif and first.board else {}),
            **({"joined_into": joined_of[pid]} if n_joined.get(pid) and n_joined[pid] == n_inst.get(pid) else {}),
        })

    # assembly -----------------------------------------------------------------------------------------------
    steps = []
    extra_m = {}             # colour -> metres for pieces outside the round charts (cords, strips, straps, fringe)
    w_st = float(yarn["stitch_mm"])
    per_st_m = 6.0 * w_st / 1000.0
    n_entries = {}
    for e in toy.entries:
        if not e.get("_mirror"):
            n_entries[e["part"]] = n_entries.get(e["part"], 0) + 1
    seen, copy_no = {}, _copy_numbers(toy)
    for e in toy.entries:
        if e.get("_mirror"):
            continue
        seen[e["part"]] = seen.get(e["part"], 0) + 1
        common = {"part": e["part"], "name": e.get("name", e["part"]), "mirror": bool(e.get("mirror")),
                  "on_name": e.get("on"), "on_no": copy_no.get(e.get("on")), "entry_no": seen[e["part"]], "entries": n_entries[e["part"]],
                  "side": side_of(toy, e.get("name", e["part"])),
                  "on_side": side_of(toy, e["on"]) if e.get("on") else None}
        if e.get("on"):
            common["on_pair"] = _on_pair(e, toy)
        if e["part"] in getattr(toy, "flats", {}):
            fd = toy.flats[e["part"]]
            parent = _inst_on(toy, e["on"])
            at = e.get("at", {"round": "end"})
            W, R_ = int(fd["flat"]["width_st"]), int(fd["flat"]["rows"])
            P, n = parent.point(at.get("round", "end"), at.get("az", 0.0))
            up = np.array([0, 1.0, 0]) - n[1] * n if abs(n[1]) < 0.95 else np.array([0, 0, 1.0]) - n[2] * n
            up = up / np.linalg.norm(up)
            side = np.cross(up, n)
            rot = math.radians(float(e.get("roll", 0.0)))
            ex = math.cos(rot) * side + math.sin(rot) * up
            half = W * w_st / 2
            if e.get("conform"):
                ends = [_surface_walk(parent, loc, P, s_ * ex, half) for s_ in (1, -1)]
            else:
                ends = [P + ex * half, P - ex * half]
            end_pos = []
            for X in ends:
                t, az, _ = loc.locate(parent, X)
                end_pos.append(position(parent, _round_of_t(t[0]), float(az[0])))
            k = 2 if e.get("mirror") else 1
            c = fd.get("colour", "black")
            extra_m[c] = extra_m.get(c, 0) + k * (per_st_m * (W * R_ + W + 1) + 0.35)
            steps.append({**common, "kind": "flat", "on": parent.p.id,
                          "fine": {k_: e[k_] for k_ in ("roll", "lift") if k_ in e},
                          "at": position(parent, at.get("round", "end"), at.get("az", 0.0)),
                          "width": W, "rows": R_, "length_mm": round(W * w_st, 0),
                          "pinch": float(fd.get("pinch", 0)), "conform": bool(e.get("conform")),
                          "runs": _axis_word(ex), "ends": end_pos, "colour": c})
            continue
        if e["part"] in getattr(toy, "cords", {}):
            cd = toy.cords[e["part"]]
            parent = _inst_on(toy, e["on"])
            at = e.get("at", {"round": "end"})
            L_mm = float(cd["cord"].get("length_mm", 40))
            chains = max(3, int(round(L_mm / (0.75 * w_st))))
            slip = bool(cd["cord"].get("slip_back", True))
            c = cd.get("colour", "black")
            k = 2 if e.get("mirror") else 1
            metal = bool(cd["cord"].get("metal")) or cd["cord"].get("material") == "metal"
            wood = cd["cord"].get("material") == "wood" and not metal
            if cd["cord"].get("across_mm"):
                L_mm = math.pi * (float(cd["cord"]["across_mm"]) - float(cd["cord"].get("thickness_mm", 2.2)))
                chains = max(3, int(round(L_mm / (0.75 * w_st))))
            if not metal and not wood:
                extra_m[c] = extra_m.get(c, 0) + k * (per_st_m * chains * (1.6 if slip else 0.6) + 0.35)
            if cd["cord"].get("tassel"):
                extra_m[c] = extra_m.get(c, 0) + k * (sum(TASSEL_STRANDS) * float(cd["cord"]["tassel"]) + 150) / 1000.0
            fine = {"dir": [float(x) for x in _norm3(e.get("dir", parent.point(at.get("round", "end"),
                                                                                at.get("az", 0.0))[1]))]}
            for k_ in ("thickness_mm", "curl_deg", "link_mm"):
                if k_ in cd["cord"]:
                    fine[k_] = cd["cord"][k_]
            if e.get("lift"):
                fine["lift"] = float(e["lift"])
            tw_ = e.get("toward", cd["cord"].get("toward"))
            if tw_ is not None:
                fine["toward"] = [float(x) for x in tw_]
            to = {}
            if e.get("to"):
                q = e["to"]
                to = {"to": position(parent, q.get("round", "end"), q.get("az", 0.0)),
                      "rise_mm": float(cd["cord"].get("rise_mm", 0)), "loop_mm": float(cd["cord"].get("loop_mm", 0))}
            steps.append({**common, **to, "kind": "cord", "on": parent.p.id, "fine": fine,
                          "at": position(parent, at.get("round", "end"), at.get("az", 0.0)),
                          "chains": chains, "length_mm": L_mm, "colour": c, "slip_back": slip,
                          "ring": bool(cd["cord"].get("ring")), "metal": metal, "wood": wood,
                          "beads": [dict(b) for b in cd["cord"].get("beads") or []],
                          **({"tassel": float(cd["cord"]["tassel"])} if cd["cord"].get("tassel") else {}),
                          **({"over_board": True} if parent.board else {}),
                          "raw": {**cd["cord"], "colour": c}})
            continue
        inst = insts[e["name"]]
        pdef = inst.p
        st = {**common, "closed": pdef.closed,
              "seam_flat": e.get("seam") == "flat" and e.get("attach", "end") == "end",
              "squash": pdef.squash or (float(e.get("pinch", 0.8)) if e.get("seam") == "flat" else 0.0),
              "flatten": pdef.flatten, "stuff": pdef.stuff}
        if pdef.spoon > 0:
            st["spoon"] = True
        if "on" not in e:
            st["kind"] = "root"
            st["fine"] = {k: e[k] for k in ("axis", "pos", "front") if k in e}
            st["start_at"] = _dominant(-inst.R[:, 2])
            if inst.along is not None:                       # a blanket held by its middle: it falls in folds
                st["fine"].pop("axis", None)
                st["fine"]["drop"] = float(e.get("drop_mm", cloth.DROP_MM))
                turned = math.degrees(math.atan2(inst.R[0, 0], inst.R[2, 0])) % 90
                st["falls"] = "round" if pdef.kind != "square" else "corner" if 22.5 < turned < 67.5 else "side"
            steps.append(st); continue
        parent = _inst_on(toy, e["on"])
        st["on"] = parent.p.id
        at = e.get("at", {"round": "end"})
        attach = e.get("attach", "end")
        ths = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        if attach == "edge":
            st["kind"] = "by_edge"
            t_rim = pdef.dish_rim_t() if pdef.dish > 0 else float(pdef.N)
            r_rim = min(int(np.ceil(t_rim)), pdef.N) if pdef.dish > 0 else pdef.N
            rim = inst.base(np.full_like(ths, t_rim), ths)
            sd, _, _ = parent.signed_distance(rim)
            m = sd <= sd.min() + 0.5 * w_st
            if pdef.dish > 0:            # a dish pressed into the head: the rim stitches touching it are sewn
                m = sd <= max(sd.min() + 0.5 * w_st, 0.6 * w_st)
            st["edge_stitches"] = max(2, int(round(m.mean() * pdef.counts[r_rim - 1])))
            st["edge_round"] = pdef.counts[r_rim - 1]
            st["dish"] = pdef.dish > 0
            if pdef.dish > 0 and "face" in e and not isinstance(at.get("round", "end"), str):
                # (a petal round a bud: its hollow holds what it is sewn to; an ear's looks forward)
                nrm = parent.base_normal(np.array([float(at["round"])]), np.radians([float(at.get("az", 0.0))]))[0]
                st["hugs"] = bool(_norm3(e["face"]) @ nrm < -0.5)
            st["rim_round"] = r_rim
            if getattr(pdef, "motif", None) is not None:
                st["motif"] = pdef.kind; st["sew"] = pdef.sew
                st["hangs"] = float(inst.R[:, 0] @ [0.0, -1.0, 0.0]) > 0.75
            P, _, T = inst.samples(per_round=3, per_stitch=1.0)
            sd, _, _ = parent.signed_distance(P)
            m = sd <= np.quantile(sd, 0.04)
            if getattr(pdef, "motif", None) is not None and getattr(inst, "along", None) is None:
                # (its sewn edge, as far as that touches: a wing that rises comes nearer to the body above its seam)
                seam = (P - inst.origin) @ inst.R[:, 0] <= 0.6 * w_st
                touch = seam & (sd <= max(sd[seam].min(initial=np.inf) + 0.5 * w_st, 0.6 * w_st))
                m = touch if touch.sum() >= 3 else m
            t, az, _ = loc.locate(parent, P[m])
            st["footprint"] = _footprint(parent, t, az)
        elif e.get("around"):
            st["kind"] = "around"
            r_ = at.get("round", "end")
            st["ring_round"] = parent.p.N if r_ == "end" else float(r_)
            st["ring_n"] = pdef.counts[0]
            st["split"] = bool(getattr(pdef, "split", False))
            st["at"] = position(parent, at.get("round", "end"), 0.0)
            st["dir"] = _direction(inst, {"attach": "start"})
            st["fine"] = {}
            if e.get("hoop"):
                st["hoop"] = True
            if "dir" in e:              # (default: straight down along the parent's own axis — nothing to state)
                st["fine"]["dir"] = [float(x) for x in inst.R[:, 1 if e.get("hoop") else 2]]
            if "front" in e or e.get("roll"):
                st["fine"]["front"] = [float(x) for x in inst.R[:, 0]]
            if "shift" in e:
                st["fine"]["shift"] = float(e["shift"])
            st["fall"] = bool(e.get("fall"))
            if e.get("under"):
                # pieces sewn on over the garment (a muzzle over a ball toy's bandana band)
                st["under"], st["band"] = [str(x) for x in e["under"]], pdef.N <= BAND_ROUNDS
            st["ring_end"] = r_ == "end"
            st["slant"] = None if e.get("hoop") or st["ring_end"] else _slant(parent, inst, loc)
            st["start_at"] = _dominant(-inst.R[:, 2])
            steps.append(st)
            continue
        elif e.get("across"):
            # a puffy bow: sewn on by its knot (the narrowest middle round), its loops lying across the parent
            st["kind"] = "across"
            st["lies"] = e["across"] == "body"
            if st["lies"]:
                st["pose"] = _side_pose(parent, inst, at)
                st["lies_round"] = e.get("across_round")
            st["knot_round"] = int(getattr(inst, "knot_round", max(1, pdef.N // 2)))
            P_, _, T_ = inst.samples(per_round=3, per_stitch=1.0)
            sd, _, _ = parent.signed_distance(P_)
            m = sd <= max(float(np.quantile(sd, 0.05)), 0.6)
            t, az, _ = loc.locate(parent, P_[m])
            st["footprint"] = _footprint(parent, t, az)
            st["at"] = position(parent, at.get("round", "end"), at.get("az", 0.0))
            st["dir"] = ""
            st["fine"] = {"dir": [float(x) for x in inst.R[:, 2]], "face": [float(x) for x in inst.R[:, 0]]}
            if "sink" in e:
                st["fine"]["sink"] = float(e["sink"])
            steps.append(st)
            continue
        elif e.get("wear"):
            # put on like a hat: which of its rounds rest on the parent (sewn there), the stuffing under it, and
            # how far its lower edge stands off the parent (tacked with loose stitches of that length)
            st["kind"] = "worn"
            pad = float(e.get("pad", 1.0))
            P_, _, T_ = inst.samples(per_round=3, per_stitch=1.0)
            sd, _, _ = parent.signed_distance(P_)
            near = sd <= pad + float(pdef.thick) + 1.0
            if not near.any():
                near = sd <= np.quantile(sd, 0.03)
            rr = np.clip(np.floor(T_[near]).astype(int) + 1, 1, pdef.N)
            st["rest_rounds"] = [int(rr.min()), int(rr.max())]
            st["rest_gap_mm"] = max(1, int(round(float(sd.min()) - 0.5 * float(pdef.thick))))
            t, az, _ = loc.locate(parent, P_[near])
            st["footprint"] = _footprint(parent, t, az)
            ths_ = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            # (the edge of a hat with a brim is where that grows from; a frill grows from the ribbing of a bonnet)
            loops = [r.loop for r in pdef.rounds]
            brim = brim_round(pdef.counts, loops)
            if brim and loops[brim - 1] == "rib":
                st["frill"] = True
                st["rest_rounds"] = [next(i for i in range(brim, 0, -1) if i == 1 or loops[i - 2] != "rib"), brim]
            tr_ = np.full_like(ths_, float(brim or pdef.N))
            keep = ~pdef.in_opening(tr_ - 0.5, ths_)
            rim = inst.base(tr_[keep], ths_[keep])
            st["edge_gap_mm"] = max(0, int(round(float(np.median(parent.signed_distance(rim)[0])))))
            top = inst.base(np.array([0.0]), np.array([0.0]))
            st["top_gap_mm"] = max(0, int(round(float(parent.signed_distance(top)[0][0]))))
            if toy.soft_tip(inst):
                st["floppy"] = True
            st["opening"] = (pdef.opening or {}).get("stitches")
            # a hat worn at a lean (pushed back, to one side): how far its axis leans off straight down onto its
            # seat, and which way its top goes
            try:
                d_ = np.asarray(e.get("dir"), float) if e.get("dir") is not None else None
                n_ = e.get("_nP")
                if n_ is None:                                    # (the parent's normal at the seat)
                    at_ = e.get("at") or {}
                    n_ = parent.point(at_.get("round", 1), float(at_.get("az", 0.0)))[1]
                n_ = np.asarray(n_, float)
                if d_ is not None and n_ is not None:
                    d_, n_ = d_ / np.linalg.norm(d_), -n_ / np.linalg.norm(n_)
                    lean = float(np.degrees(np.arccos(np.clip(d_ @ n_, -1.0, 1.0))))
                    hz = -(d_ - (d_ @ n_) * n_)                   # (where the hat's top goes)
                    if lean >= 5.0:
                        way = ("back" if hz[2] < 0 else "front") if abs(hz[2]) >= abs(hz[0]) else \
                            ("left" if hz[0] > 0 else "right")
                        st["lean"] = (int(round(lean)), way)
            except Exception:  # noqa: BLE001 - no lean said
                pass
            st["pad"] = pad
            ew = dict(e, attach="start")
            st["at"] = position(parent, at.get("round", "end"), at.get("az", 0.0))
            st["dir"] = _direction(inst, ew)
            st["fine"] = _fine(inst, ew, "start")
            st["fine"]["pad"] = pad
            if e.get("loft") is not None:
                st["fine"]["loft"] = float(e["loft"])
            st["start_at"] = _dominant(-inst.R[:, 2])
            steps.append(st)
            continue
        elif e.get("applique"):
            st["kind"] = "applique"
            if getattr(pdef, "motif", None) is not None:
                st["motif"] = pdef.kind
            if inst.board:
                st["stiff"] = True
            if e.get("drape"):
                st["drape"] = True
                if e.get("drape_over"):
                    st["drape_over"] = True
                if e.get("thick"):
                    st["thick"] = float(e["thick"]) if e["thick"] is not True else 1.0
                if e.get("hang"):
                    st["hang"] = e["hang"]
                    st["hang_pid"] = toy.inst[e["hang"]].p.id
            if e.get("anchor") in ("eyes", "eye"):
                st["anchor"] = e["anchor"]
            st["under_eye"] = e["part"] in under_eyes.get(parent.p.id, [])
            at = e.get("_at", at)
            rim = inst.base(np.full_like(ths, float(pdef.N)), ths)
            if getattr(pdef, "motif", None) is not None and pdef.rows[0]["label"] == "row" and not e.get("hang"):
                rim = inst.samples(per_round=1, per_stitch=1.0)[0]      # (its last row is one side of it only)
            t, az, _ = loc.locate(parent, rim)
            st["footprint"] = _footprint(parent, t, az, child_n=pdef.counts[-1])
            if e.get("offset_mm") and "_at" not in e:
                tc, azc, _ = loc.locate(parent, inst.origin)
                at = {"round": _round_of_t(tc[0]), "az": float(azc[0])}
        elif at.get("round") == "end" and not parent.p.closed and attach == "end" and pdef.closed:
            st["kind"] = "onto_opening"
            rim = parent.base(np.full_like(ths, float(parent.p.N)), ths)
            t, az, _ = loc.locate(inst, rim)
            st["child_footprint"] = _footprint(inst, t, az)
            st["parent_round"] = parent.p.N
        elif not pdef.closed and attach == "end":
            st["kind"] = "by_opening"
            rim = inst.base(np.full_like(ths, float(pdef.N)), ths)
            t, az, _ = loc.locate(parent, rim)
            st["footprint"] = _footprint(parent, t, az, child_n=pdef.counts[-1])
            st["opening"] = pdef.counts[-1]
            if inst.seat in ("curve", "mid") and inst.seat != default_seat(pdef):
                st["seat"] = inst.seat          # (how deep the rim sits: not what its rounds alone would give)
            if e.get("rim_arc"):
                # sewn by part of its rim only: how many stitches, and which way that part faces on the toy
                a0, a1 = (float(x) for x in e["rim_arc"])
                n_ = pdef.counts[-1]
                k_ = np.arange(n_)
                th_ = 2 * np.pi * (k_ + 0.5 - LEAN * (pdef.N - 0.5)) / n_
                az_ = (np.asarray(inst.az_of_theta(th_)) + 180) % 360 - 180
                mid, half = (a0 + a1) / 2, ((a1 - a0) % 360) / 2
                inside = np.abs((az_ - mid + 180) % 360 - 180) <= half
                P_ = inst.base(np.full(int(inside.sum()), float(pdef.N)), th_[inside])
                c_ = P_.mean(0) - inst.base(np.full(n_, float(pdef.N)), th_).mean(0)
                st["rim_arc"] = {"az": [a0, a1], "stitches": int(inside.sum()), "faces": _dominant(c_)}
            if st["seam_flat"] or st["squash"] > 0 or st["flatten"] >= 0.5:
                st["seam"] = _seam_info(inst, parent, e)
            if e.get("_join"):
                jn = e["_join"]
                st["join"] = {"round": jn["round"], "st_start": jn["st_start"], "k": jn["k"], "n": jn["n"]}
        else:
            st["kind"] = "closed_end" if attach == "end" else "by_start"
            P, _, T = inst.samples(per_round=3, per_stitch=1.0)
            sd, _, _ = parent.signed_distance(P)
            m = sd < 0.5
            if m.sum() < 5:
                m = sd <= np.quantile(sd, 0.05)
            t, az, _ = loc.locate(parent, P[m])
            st["footprint"] = _footprint(parent, t, az)
        st["at"] = position(parent, at.get("round", "end"), at.get("az", 0.0))
        st["dir"] = _direction(inst, e)
        st["fine"] = _fine(inst, e, attach, applique=bool(e.get("applique")))
        st["start_at"] = _dominant(-inst.R[:, 2])
        held = next((q for q in toy.inst.values() if e.get("holds") in (q.name, q.p.id)), None)
        if held is not None:
            st["holds"] = held.p.id
        steps.append(st)
    spots = {e["name"]: e["_spot"] for e in toy.entries if e.get("_spot")}
    for st in steps:                             # (a place on a blanket the spec gives in words stays in words)
        if st["name"] in spots:
            st["at"]["spot"] = spots[st["name"]]

    # face ---------------------------------------------------------------------------------------------------
    face_steps = []
    toy_copies = _copy_numbers(toy)
    for f, hosts, variants in face:
        host = hosts[0]
        it = {"type": f["type"], "on": host.p.id, "pair": len(hosts) == 2, "colour": f.get("colour", "black"),
              "on_side": side_of(toy, host.name) if len(hosts) == 1 else None,
              "on_pair": len(hosts) == 2 and hosts[0] is not hosts[1]}
        if not it["on_pair"] and not it["on_side"] and host.name in toy_copies:
            it["on_no"] = toy_copies[host.name]
        if (len(hosts) == 1 or "on_no" in it) and not it["on_side"] and                 sum(1 for o in toy.inst.values() if o.p.id == host.p.id) > 1:
            it["on_inst"] = host.name        # one of several copies (three honeycomb cells): say which one
        if "at" in f:
            it["at"] = position(host, f["at"]["round"], f["at"].get("az", 0.0))
            if len(hosts) == 2:
                n = it["at"]["n"]
                it["apart"] = int(round(2 * abs(float(f["at"].get("az", 0.0))) / 360 * n))
        if "points" in f:
            it["points"] = [position(host, r, a) for r, a in f["points"]]
            azs = [((float(a) + 180) % 360 - 180) for r, a in f["points"]]
            it["region"] = ("front" if all(abs(a) <= 90 for a in azs) else
                            "back" if all(abs(a) >= 90 for a in azs) else "mixed")
        for k in ("size_mm", "shape", "width_st", "height_rounds", "width_mm", "height_mm", "thickness_mm", "rotate",
                  "count", "length_mm", "colours", "curl", "droop", "offset_mm", "lift_mm", "highlight", "role",
                  "aspect", "sink", "sculpt_mm", "iris", "pupil", "strands", "strength", "spread", "seed", "doubled", "link_mm",
                  "white_mm", "white_at", "glints",
                  "edge", "brushed", "ringlet", "fall", "thread"):
            if k in f:
                it[k] = f[k]
        if f["type"] in ("felt", "satin") and "at" in f:
            it["under_eye"] = _covers_eye(face, f, host)
        if closed_eye(f):
            it["role"] = "closed_eye"
        if f["type"] == "button":
            it.update(_button_facts(f))
        if f["type"] == "satin" and "nose" in (str(f.get("role") or "") + str(f.get("id") or "")).lower():
            # an embroidered nose is built as a padded cushion in its soft form (toy._satin): the pattern says so
            it["role"] = "nose"
            it["shape"] = {"oval": "soft_oval", "triangle": "rounded_triangle"}.get(f.get("shape", "triangle"),
                                                                                    f.get("shape", "triangle"))
        k_ = len(hosts)
        if f["type"] == "strap":
            it["name_en"], it["name_ru"] = f.get("name_en"), f.get("name_ru")
            L_mm = _path_length(host, f["points"])
            it["length_mm"] = round(L_mm, 0)
            it["chains"] = max(3, int(math.ceil(L_mm / (0.75 * w_st))))
            c = f.get("colour", "black")
            rows_ = 0
            if float(f.get("width_mm", 0)) > float(f.get("thickness_mm", 0) or 0):
                rows_ = max(1, int(round(float(f["width_mm"]) / float(toy.yarn.get("round_mm", 3.6)))))
                it["rows"] = rows_
                it["width_mm"] = float(f["width_mm"])
            extra_m[c] = extra_m.get(c, 0) + k_ * (per_st_m * it["chains"] * (1.6 + rows_) + 0.35)
        if f["type"] == "pompom":
            c = f.get("colour", "black")
            D_ = float(f.get("size_mm", 35))
            it["wraps"] = int(round(2.2 * D_))           # winds round a pompom maker of that diameter
            extra_m[c] = extra_m.get(c, 0) + k_ * (it["wraps"] * 2.4 * D_ + 300) / 1000.0
        if f["type"] == "fringe":
            cols = f.get("colours") or [f.get("colour", "black")]
            n_ = int(f.get("count", 12)); L_ = float(f.get("length_mm", 20))
            one = (2 * L_ + 20) / 1000.0
            if f.get("ringlet"):                      # (a curl: its chain, two stitches in each loop of it, a tail)
                it["chains"] = max(6, int(round(L_ / (0.42 * w_st))))
                one = per_st_m * it["chains"] * 2.6 + 0.2
            for i in range(n_):
                c = cols[i % len(cols)]
                extra_m[c] = extra_m.get(c, 0) + k_ * one
        face_steps.append(it)

    # materials ----------------------------------------------------------------------------------------------
    per_st = 6.0 * float(yarn["stitch_mm"]) / 1000.0          # metres of yarn per single crochet (estimate)
    tails = {}
    for inst in insts.values():
        c = toy.chart(inst)[-1][0]
        tails[c] = tails.get(c, 0) + (0.15 if inst.p.closed else 0.35)    # closing tail / sewing tail
        if (entry_of.get(inst.name, {}).get("attach") == "edge" and not inst.p.dish > 0
                and getattr(inst.p, "motif", None) is None):
            tails[inst.p.colour] = tails.get(inst.p.colour, 0) + 0.15      # tail of the back circle
    colours = []
    hexes = dict(spec.get("colours", {}))
    hexes.setdefault("black", "#151313"); hexes.setdefault("white", "#f4f1ea")
    hexes.setdefault("wood", WOOD); hexes.setdefault("metal", METAL)
    for c in set(extra_m) | set(stitches_by_colour):
        stitches_by_colour.setdefault(c, 0)
    for c, n in sorted(stitches_by_colour.items(), key=lambda kv: -(kv[1] + 100 * extra_m.get(kv[0], 0))):
        m = ((n + longer.get(c, 0.0)) * per_st + tails.get(c, 0) + extra_m.get(c, 0)) * 1.15
        colours.append({"name": c, "hex": hexes.get(c, ""), "stitches": n,
                        "extra_m": round(extra_m.get(c, 0), 2),
                        "metres": int(math.ceil(m / 5.0) * 5)})
    hardware = []
    for f, hosts, _ in face:
        if f["type"] in ("safety_eye", "eye", "safety_nose", "felt", "blush", "stitch", "embroidery", "line",
                         "satin", "button"):
            hardware.append({"type": f["type"], "count": len(hosts), "size_mm": f.get("size_mm"),
                             "shape": f.get("shape"), "colour": f.get("colour", "black"),
                             "highlight": bool(f.get("highlight")),
                             "white_mm": f.get("white_mm") if f["type"] in ("safety_eye", "eye") else None,
                             **(_button_facts(f) if f["type"] == "button" else {})})
    beads = {}
    for st in steps:
        if st["kind"] != "cord":
            continue
        k = 2 if st.get("mirror") else 1
        if st["metal"] or st["wood"]:
            thick = float(st["raw"].get("thickness_mm", 2.2))
            hardware.append({"type": "key_ring" if st["metal"] else "wooden_ring" if st["ring"] else "wooden_stick",
                             "count": k, "shape": None, "colour": st["colour"], "highlight": False, "thickness_mm": thick,
                             "size_mm": round(st["length_mm"] / math.pi + (thick if st["wood"] else 0.0)) if st["ring"]
                             else round(st["length_mm"])})
        for b in st["beads"]:
            key = (float(b.get("across_mm", 12.0)), b.get("colour", "wood"), b.get("material", "wood"))
            beads[key] = beads.get(key, 0) + k
    for part in parts:
        if part.get("stiff") and _second_layer(part["motif"]["kind"], part["motif"]["params"]):
            hardware.append({"type": "board", "count": part["make"], "shape": None, "colour": part["colour"],
                             "highlight": False, "size_mm": _board_mm(part), "part": part["id"]})
    for (size, c, stuff), n in sorted(beads.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        hardware.append({"type": "bead", "count": n, "size_mm": size, "shape": None, "colour": c, "highlight": False,
                         "material": stuff})

    return {
        "name": spec.get("name", ""), "title": spec.get("title", spec.get("name", "Toy")),
        "title_ru": spec.get("title_ru"),
        "size": _toy_size(toy), "yarn": dict(yarn), "colours": colours, "hardware": hardware,
        "yarn_per_stitch_m": round(per_st, 4), "parts": parts, "assembly": steps, "face": face_steps,
        "groups": _viewer_layers(toy, parts, face_steps, face),
        "hex": hexes, **({"faceless": True} if spec.get("faceless") else {}),
        "flags": list(toy.flags),
    }


# ---------------------------------------------------------------------------------------------------------------
# rendering

DIR_RU = {"up": "вверх", "down": "вниз", "front": "вперёд", "back": "назад", "left": "к левому боку игрушки",
          "right": "к правому боку игрушки", "out": "наружу", "in": "внутрь"}
DIR_EN = {"up": "up", "down": "down", "front": "forward", "back": "backward", "left": "toward the toy's left",
          "right": "toward the toy's right", "out": "outward", "in": "inward"}
LINE_RU = {"front": "центральной линии спереди", "back": "центральной линии сзади", "up": "центральной линии сверху",
           "down": "центральной линии снизу", "left": "линии на левом боку", "right": "линии на правом боку"}
LINE_EN = {"front": "centre front line", "back": "centre back line", "up": "centre top line",
           "down": "centre bottom line", "left": "line on the toy's left side", "right": "line on the toy's right side"}
SIDE_RU = {"left": "к левому боку игрушки", "right": "к правому боку игрушки", "up": "вверх", "down": "вниз",
           "front": "вперёд", "back": "назад"}
SIDE_EN = {"left": "toward the toy's left", "right": "toward the toy's right", "up": "upward", "down": "downward",
           "front": "toward the front", "back": "toward the back"}
WHERE_RU = {"up": "сверху", "down": "снизу", "front": "спереди", "back": "сзади", "left": "на левом боку",
            "right": "на правом боку"}
WHERE_EN = {"up": "at the top", "down": "at the bottom", "front": "at the front", "back": "at the back",
            "left": "on the toy's left side", "right": "on the toy's right side"}
# Russian part names: nominative, accusative, genitive, dative, prepositional
PART_RU = {
    "head": ("голова", "голову", "головы", "голове", "голове"),
    "body": ("тело", "тело", "тела", "телу", "теле"),
    "muzzle": ("мордочка", "мордочку", "мордочки", "мордочке", "мордочке"),
    "snout": ("мордочка", "мордочку", "мордочки", "мордочке", "мордочке"),
    "trunk": ("хобот", "хобот", "хобота", "хоботу", "хоботе"),
    "ear": ("ушко", "ушко", "ушка", "ушку", "ушке"),
    "outer_ear": ("ушко", "ушко", "ушка", "ушку", "ушке"),
    "inner_ear": ("внутренняя часть ушка", "внутреннюю часть ушка", "внутренней части ушка",
                  "внутренней части ушка", "внутренней части ушка"),
    "arm": ("ручка", "ручку", "ручки", "ручке", "ручке"),
    "hand": ("ладошка", "ладошку", "ладошки", "ладошке", "ладошке"),
    "leg": ("ножка", "ножку", "ножки", "ножке", "ножке"),
    "foot": ("стопа", "стопу", "стопы", "стопе", "стопе"),
    "paw": ("лапка", "лапку", "лапки", "лапке", "лапке"),
    "tail": ("хвостик", "хвостик", "хвостика", "хвостику", "хвостике"),
    "nose": ("носик", "носик", "носика", "носику", "носике"),
    "beak": ("клюв", "клюв", "клюва", "клюву", "клюве"),
    "bill": ("клюв", "клюв", "клюва", "клюву", "клюве"),
    "wing": ("крылышко", "крылышко", "крылышка", "крылышку", "крылышке"),
    "belly": ("животик", "животик", "животика", "животику", "животике"),
    "cheek": ("щёчка", "щёчку", "щёчки", "щёчке", "щёчке"),
    "hat": ("шапочка", "шапочку", "шапочки", "шапочке", "шапочке"),
    "mane": ("грива", "гриву", "гривы", "гриве", "гриве"),
    "horn": ("рожок", "рожок", "рожка", "рожку", "рожке"),
    "fin": ("плавник", "плавник", "плавника", "плавнику", "плавнике"),
    "eye_patch": ("пятно вокруг глаза", "пятно вокруг глаза", "пятна вокруг глаза", "пятну вокруг глаза",
                  "пятне вокруг глаза"),
    "patch": ("пятно", "пятно", "пятна", "пятну", "пятне"),
    "spot": ("пятнышко", "пятнышко", "пятнышка", "пятнышку", "пятнышке"),
    "bow": ("бантик", "бантик", "бантика", "бантику", "бантике"),
    "scarf": ("шарфик", "шарфик", "шарфика", "шарфику", "шарфике"),
    "flipper": ("ласт", "ласт", "ласта", "ласту", "ласте"),
    "thigh": ("бедро", "бедро", "бедра", "бедру", "бедре"),
    "haunch": ("бедро", "бедро", "бедра", "бедру", "бедре"),
    "toe": ("пальчик", "пальчик", "пальчика", "пальчику", "пальчике"),
    "sole": ("подошва", "подошву", "подошвы", "подошве", "подошве"),
    "front_leg": ("передняя лапка", "переднюю лапку", "передней лапки", "передней лапке", "передней лапке"),
    "hind_leg": ("задняя лапка", "заднюю лапку", "задней лапки", "задней лапке", "задней лапке"),
    "back_leg": ("задняя лапка", "заднюю лапку", "задней лапки", "задней лапке", "задней лапке"),
    "eyebrow": ("бровка", "бровку", "бровки", "бровке", "бровке"),
    "hind_foot": ("задняя лапка", "заднюю лапку", "задней лапки", "задней лапке", "задней лапке"),
    "bean": ("подушечка лапки", "подушечку лапки", "подушечки лапки", "подушечке лапки", "подушечке лапки"),
    "toe_bean": ("подушечка лапки", "подушечку лапки", "подушечки лапки", "подушечке лапки", "подушечке лапки"),
    "feather": ("пёрышко", "пёрышко", "пёрышка", "пёрышку", "пёрышке"),
    "shell": ("панцирь", "панцирь", "панциря", "панцирю", "панцире"),
    "dorsal": ("спинной плавник", "спинной плавник", "спинного плавника", "спинному плавнику", "спинном плавнике"),
    "earcup": ("наушник", "наушник", "наушника", "наушнику", "наушнике"),
    "band": ("ободок", "ободок", "ободка", "ободку", "ободке"),
    "headband": ("ободок", "ободок", "ободка", "ободку", "ободке"),
    "strap": ("лямка", "лямку", "лямки", "лямке", "лямке"),
    "collar": ("воротничок", "воротничок", "воротничка", "воротничку", "воротничке"),
    "neck": ("шея", "шею", "шеи", "шее", "шее"),
    "torso": ("тело", "тело", "тела", "телу", "теле"),
    "face": ("личико", "личико", "личика", "личику", "личике"),
    "mouth": ("ротик", "ротик", "ротика", "ротику", "ротике"),
    "pad": ("подушечка", "подушечку", "подушечки", "подушечке", "подушечке"),
    "claw": ("коготок", "коготок", "коготка", "коготку", "коготке"),
    "lobe": ("лопасть", "лопасть", "лопасти", "лопасти", "лопасти"),
    "fluke": ("лопасть хвоста", "лопасть хвоста", "лопасти хвоста", "лопасти хвоста", "лопасти хвоста"),
    "hoof": ("копытце", "копытце", "копытца", "копытцу", "копытце"),
    "antenna": ("усик", "усик", "усика", "усику", "усике"),
    "leaf": ("листик", "листик", "листика", "листику", "листике"),
    "stem": ("стебелёк", "стебелёк", "стебелька", "стебельку", "стебельке"),
    "button": ("пуговка", "пуговку", "пуговки", "пуговке", "пуговке"),
    "ring": ("кольцо", "кольцо", "кольца", "кольцу", "кольце"),
    "key_ring": ("кольцо для ключей", "кольцо для ключей", "кольца для ключей", "кольцу для ключей", "кольце для ключей"),
    "loop": ("петелька", "петельку", "петельки", "петельке", "петельке"),
    "beads": ("нитка с бусинами", "нитку с бусинами", "нитки с бусинами", "нитке с бусинами", "нитке с бусинами"),
    "heart": ("сердечко", "сердечко", "сердечка", "сердечку", "сердечке"),
    "star": ("звёздочка", "звёздочку", "звёздочки", "звёздочке", "звёздочке"),
    "petal": ("лепесток", "лепесток", "лепестка", "лепестку", "лепестке"),
    "clover": ("клевер", "клевер", "клевера", "клеверу", "клевере"),
    "flower": ("цветочек", "цветочек", "цветочка", "цветочку", "цветочке"),
    "cloud": ("облачко", "облачко", "облачка", "облачку", "облачке"),
    "crest": ("хохолок", "хохолок", "хохолка", "хохолку", "хохолке"),
    "comb": ("гребешок", "гребешок", "гребешка", "гребешку", "гребешке"),
    "hair": ("причёска", "причёску", "причёски", "причёске", "причёске"),
    "fringe": ("чёлка", "чёлку", "чёлки", "чёлке", "чёлке"),
    "pompom": ("помпон", "помпон", "помпона", "помпону", "помпоне"),
    "blanket": ("одеяльце", "одеяльце", "одеяльца", "одеяльцу", "одеяльце"),
    "bib": ("нагрудник", "нагрудник", "нагрудника", "нагруднику", "нагруднике"),
    "skirt": ("юбочка", "юбочку", "юбочки", "юбочке", "юбочке"),
    "backpack": ("рюкзачок", "рюкзачок", "рюкзачка", "рюкзачку", "рюкзачке"),
    "chest": ("грудка", "грудку", "грудки", "грудке", "грудке"),
    "mask": ("маска", "маску", "маски", "маске", "маске"),
    "stripe": ("полоска", "полоску", "полоски", "полоске", "полоске"),
    "whisker": ("усик", "усик", "усика", "усику", "усике"),
    "eyeball": ("глазик", "глазик", "глазика", "глазику", "глазике"),
    "bump": ("бугорок для глаза", "бугорок для глаза", "бугорка для глаза", "бугорку для глаза", "бугорке для глаза"),
    "bump_white": ("белый кружок под глазок", "белый кружок под глазок", "белого кружка под глазок",
                   "белому кружку под глазок", "белом кружке под глазок"),
    "gill": ("жабра", "жабру", "жабры", "жабре", "жабре"),
    "spike": ("шипик", "шипик", "шипика", "шипику", "шипике"),
    "tooth": ("зубик", "зубик", "зубика", "зубику", "зубике"),
    "tailfin": ("хвостовой плавник", "хвостовой плавник", "хвостового плавника", "хвостовому плавнику",
                "хвостовом плавнике"),
    "jumper": ("свитер", "свитер", "свитера", "свитеру", "свитере"),
    "butter": ("кусочек масла", "кусочек масла", "кусочка масла", "кусочку масла", "кусочке масла"),
    "topping": ("ломтик сверху", "ломтик сверху", "ломтика сверху", "ломтику сверху", "ломтике сверху"),
    "calyx": ("зелёный венчик", "зелёный венчик", "зелёного венчика", "зелёному венчику", "зелёном венчике"),
}
# qualifiers in part / instance ids: id word -> (masc, fem, neut) nominative adjective
QUAL_RU = {
    "front": ("передний", "передняя", "переднее"), "back": ("задний", "задняя", "заднее"),
    "hind": ("задний", "задняя", "заднее"), "rear": ("задний", "задняя", "заднее"),
    "top": ("верхний", "верхняя", "верхнее"), "upper": ("верхний", "верхняя", "верхнее"),
    "low": ("нижний", "нижняя", "нижнее"), "lower": ("нижний", "нижняя", "нижнее"),
    "bottom": ("нижний", "нижняя", "нижнее"), "inner": ("внутренний", "внутренняя", "внутреннее"),
    "outer": ("внешний", "внешняя", "внешнее"), "side": ("боковой", "боковая", "боковое"),
    "small": ("маленький", "маленькая", "маленькое"), "big": ("большой", "большая", "большое"),
    "mid": ("средний", "средняя", "среднее"), "middle": ("средний", "средняя", "среднее"),
    "left": ("левый", "левая", "левое"), "right": ("правый", "правая", "правое"),
}
PART_OVERRIDE = {}      # part id -> name from the spec ("name_ru" / "name_en"), set per toy in write_patterns
_CASES = {"nom": 0, "acc": 1, "gen": 2, "dat": 3, "prep": 4}
_ADJ_END = ("ый", "ий", "ой", "ая", "яя", "ое", "ее")


def _is_adj(w):
    return w.split("-")[-1].endswith(_ADJ_END) and len(w) > 3


def ru_gender(phrase):
    """'m' / 'f' / 'n' of a Russian noun phrase in the nominative (from its first adjective or head noun)."""
    for w in phrase.split(" "):
        w = w.strip("()").split("-")[-1]
        if not w:
            continue
        if _is_adj(w):
            return {"ая": "f", "яя": "f", "ое": "n", "ее": "n"}.get(w[-2:], "m")
        if w in ("деталь", "лопасть", "часть", "кисть", "бровь", "морковь"):
            return "f"
        if w.endswith(("а", "я")):
            return "f"
        if w.endswith(("о", "е", "ё")):
            return "n"
        return "m"
    return "f"


def _decl_adj(w, g, case):
    if case == "nom" or (g == "m" and case == "acc"):
        return w
    pre, _, a = w.rpartition("-")
    pre = pre + "-" if pre else ""
    stem, end = a[:-2], a[-2:]
    soft = end in ("ий", "яя", "ее") and not stem.endswith(("к", "г", "х"))
    hush = stem.endswith(("ж", "ш", "ч", "щ"))
    if g == "f":
        forms = {"acc": "юю" if end == "яя" else "ую", "gen": "ей" if (end == "яя" or (soft and end != "ая")) else "ой"}
        forms["dat"] = forms["prep"] = forms["gen"]
    else:
        # after ж/ш/ч/щ a stressed ending stays 'о' ('большое' -> 'большого'), an unstressed one is 'е' ('свежее')
        o = "е" if (soft or (hush and end in ("ий", "ее"))) else "о"
        forms = {"acc": a[-2:] if g == "n" else end, "gen": o + "го", "dat": o + "му", "prep": o + "м"}
        if g == "m" and end == "ой":
            forms.update(gen="ого", dat="ому", prep="ом")
    return pre + stem + forms[case]


def _decl_noun(w, case):
    if case == "nom":
        return w
    if w in ("деталь", "лопасть", "часть", "кисть"):
        return w if case == "acc" else w[:-1] + "и"
    if w.endswith("а"):
        s = w[:-1]
        return s + {"acc": "у", "gen": "и" if s.endswith(tuple("гкхжшчщ")) else "ы", "dat": "е", "prep": "е"}[case]
    if w.endswith("ия"):
        return w[:-1] + {"acc": "ю", "gen": "и", "dat": "и", "prep": "и"}[case]
    if w.endswith("я"):
        return w[:-1] + {"acc": "ю", "gen": "и", "dat": "е", "prep": "е"}[case]
    if w.endswith("о"):
        return w[:-1] + {"acc": "о", "gen": "а", "dat": "у", "prep": "е"}[case]
    if w.endswith("е") and w[-2:-1] in "жшщчц":
        # туловище, сердце: after a hissing consonant or ц the neuter endings are -а / -у (туловища, сердца)
        return w[:-1] + {"acc": "е", "gen": "а", "dat": "у", "prep": "е"}[case]
    if w.endswith("е"):
        return w[:-1] + {"acc": "е", "gen": "я", "dat": "ю", "prep": "и" if w.endswith("ие") else "е"}[case]
    if w.endswith(("ь", "й")):
        return w if case == "acc" else w[:-1] + {"gen": "я", "dat": "ю", "prep": "е"}[case]
    if w[-1:] in "ыиуюэ" or not w[-1:].isalpha():
        return w
    if case == "acc":
        return w
    return _fleeting_stem(w) + {"gen": "а", "dat": "у", "prep": "е"}[case]


_NOT_FLEETING = {"урок", "восток", "поток", "игрок", "порок", "чеснок", "пророк", "челнок", "курок", "человек",
                 "намёк", "намек", "упрёк", "упрек"}


def _fleeting_stem(w):
    """The oblique-case stem of a masculine noun with a fleeting vowel: бугорок -> бугорк(а), белок -> белк(а),
    огонёк -> огоньк(а), палец -> пальц(а); other nouns are returned unchanged."""
    lw = w.lower()
    if lw in _NOT_FLEETING or sum(ch in "аеёиоуыэюя" for ch in lw) < 2:
        return w
    if lw.endswith("ок"):
        return w[:-2] + "к"
    if lw.endswith(("ёк", "ек")):
        p = lw[-3]
        return w[:-2] + ("йк" if p in "аеёиоуыэюя" else "к" if p in "жшчщ" else "ьк")
    if lw.endswith("ец"):
        p = lw[-3]
        return w[:-2] + ("йц" if p in "аеёиоуыэюя" else "ьц" if p == "л" else "ц")
    return w


def _starts_genitive(words):
    """True when adjectives lead to another noun: they belong to it ('академической шапочки'), not to the noun before."""
    for w in words:
        if not w or w.startswith("("):
            return False
        if not _is_adj(w):
            return True
    return False


def ru_decline(phrase, case):
    """Decline a Russian noun phrase given in the nominative: leading adjectives and the head noun (a hyphenated
    'голова-тело' declines both halves); whatever follows the head noun (a genitive, a note in brackets) stays."""
    if case == "nom":
        return phrase
    head, note = _split_note(phrase)
    if " и " in head:                     # 'голова и тело (одной деталью)' -> 'головы и тела (одной деталью)'
        return " и ".join(ru_decline(x, case) for x in head.split(" и ")) + note
    g = ru_gender(phrase)
    out = []
    done = False
    post = False              # adjectives right after the head noun agree with it: 'сегмент жёлтый' -> 'сегмента жёлтого'
    words = phrase.split(" ")
    for i, w in enumerate(words):
        if done and post and w and not w.startswith("(") and _is_adj(w):
            if _starts_genitive(words[i:]):              # ('верх академической шапочки' -> 'верха академической шапочки')
                out += words[i:]
                break
            out.append(_decl_adj(w, g, case)); continue
        post = False
        if done or w.startswith("(") or not w:
            out.append(w); done = done or bool(w); continue
        if _is_adj(w):
            out.append(_decl_adj(w, g, case)); continue
        if "-" in w and not _is_adj(w):
            out.append("-".join(_decl_noun(x, case) for x in w.split("-")))
        else:
            out.append(_decl_noun(w, case))
        done = True
        post = True
    return " ".join(out)


YOUNG = re.compile(r"baby(\d*)_(.+)")        # the pieces of a little one beside its mother (the family style)


def _little_ones(pid, name, lang):
    """The name of a baby's piece, told from its mother's: 'baby sign', 'табличка малыша'; 'baby2 sign' of several."""
    no = YOUNG.fullmatch(pid)[1]
    if lang == "en":
        return f"baby{no} {name[:1].lower()}{name[1:]}"
    return f"{name} малыша" + (f" № {no}" if no else "")


def _given_name(spec_parts, pid, lang):
    """The name the spec gives a piece. A baby's piece that goes by the same name as its mother's says whose it is."""
    name = (spec_parts.get(pid) or {}).get(f"name_{lang}")
    young = YOUNG.fullmatch(pid)
    if name and young and (spec_parts.get(young[2]) or {}).get(f"name_{lang}") == name:
        return _little_ones(pid, name, lang)
    return name


def _derive_ru(pid):
    """A Russian name for an id the dictionary does not know: 'hind_foot' -> 'задняя стопа', 'toe_a' -> toe,
    't_leg' -> leg, 'baby_leg' -> 'ножка малыша'; None when nothing is recognisable."""
    young = YOUNG.fullmatch(pid)
    if young:
        name = PART_RU[young[2]][0] if young[2] in PART_RU else _derive_ru(young[2])
        return name and _little_ones(pid, name, "ru")
    words = [w for w in pid.lower().split("_") if w]
    while words and (len(words[-1]) == 1 or words[-1].isdigit() or words[-1] in ("l", "r")):
        words.pop()
    words = [w.rstrip("0123456789") for w in words]
    if not words:
        return None
    if "_".join(words) in PART_RU:
        return PART_RU["_".join(words)][0]
    base = None
    for i in range(len(words)):
        k = "_".join(words[i:])
        if k in PART_RU:
            base = PART_RU[k][0]; quals = words[:i]
            break
    else:
        return None
    g = ru_gender(base)
    adj = [QUAL_RU[q][{"m": 0, "f": 1, "n": 2}[g]] for q in quals if q in QUAL_RU]
    return " ".join(adj + [base])


def part_name(pid, lang, case="nom", cap=False):
    ov = PART_OVERRIDE.get((pid, lang))
    if ov:
        w = ru_decline(ov, case) if lang == "ru" else ov
    elif lang == "en":
        w = pid.replace("_", " ")
    elif pid in PART_RU:
        w = PART_RU[pid][_CASES[case]]
    else:
        d = _derive_ru(pid)
        w = ru_decline(d, case) if d else ru_decline("деталь", case) + f" {pid.replace('_', ' ')}"
    return w[:1].upper() + w[1:] if cap else w


def qualifier(name, pid, lang, side_ok=True, side=None):
    """What tells this instance from the other copies of its part, as an adjective agreeing with the part's name
    ('левая', 'передняя', '№ 2'), from the instance name (arm_L, front_leg_R, tail_top, toe_b, bean1) and its side
    in a mirrored pair ('L' / 'R', from Toy.pairs; else read from an _L / _R suffix)."""
    base = name
    if base.endswith(("_L", "_R")):
        if side is None:
            side = base[-1]
        base = base[:-2]
    side = ({"L": "left", "R": "right"}.get(side) if side_ok else None)
    words = [w for w in base.lower().split("_") if w]
    if len(words) > 1 and words[-1] in ("l", "r"):          # 'honeycomb_l': a side, not the 12th letter
        words[-1] = "left" if words[-1] == "l" else "right"
    pw = pid.lower().split("_")
    quals = [w for w in words if w in QUAL_RU and w not in pw and (side_ok or w not in ("left", "right"))]
    num = None
    rest = [w for w in words if w not in pw and w not in QUAL_RU]
    for w in rest:
        if len(w) == 1 and w.isalpha():
            num = ord(w) - ord("a") + 1
        elif w.isdigit():
            num = int(w) + 1
    if words and words[-1].rstrip("0123456789") != words[-1] and words[-1].rstrip("0123456789") in pw:
        num = int(words[-1][len(words[-1].rstrip("0123456789")):]) + 1
    if lang == "en":
        bits = quals[:]
        if side:
            bits.append(side)
        if num:
            bits.append(f"no. {num}")
        return ", ".join(bits)
    g = {"m": 0, "f": 1, "n": 2}[ru_gender(part_name(pid, "ru"))]
    bits = [QUAL_RU[q][g] for q in quals]
    if side:
        bits.append(QUAL_RU[side][g])
    if num:
        bits.append(f"№ {num}")
    return ", ".join(bits)


def _rounds_ru(n):
    return f"{n} {_plural_ru(n, 'ряд', 'ряда', 'рядов')}"


CORNER_RU = {"front": ("переднего", "переднему"), "back": ("заднего", "заднему"), "left": ("левого", "левому"),
             "right": ("правого", "правому")}


def _spot_text(pos, lang):
    """A place on a blanket in words: 'at the front left corner of the blanket, 6 mm in from the edge'."""
    spot, name = pos["spot"], part_name(pos["piece"], lang, "gen")
    way = (spot.get("corner") or spot.get("edge") or "").split("_")
    if spot.get("middle"):
        return f"в середине {name}" if lang == "ru" else f"in the middle of the {name}"
    if spot.get("out_mm"):
        mm = _mm(spot["out_mm"], lang)
        if lang == "ru":
            w = " ".join(CORNER_RU[x][1] for x in way)
            return f"в {mm} от середины {name}, по направлению к {w} {'уголку' if spot.get('corner') else 'краю'}"
        return f"{mm} from the middle of the {name} toward its {' '.join(way)} {'corner' if spot.get('corner') else 'edge'}"
    if lang == "ru":
        w = " ".join(CORNER_RU[x][0] for x in way)
        s = f"у {w} уголка {name}" if spot.get("corner") else f"у середины {w} края {name}"
    else:
        s = f"at the {' '.join(way)} corner of the {name}" if spot.get("corner") else \
            f"at the middle of the {' '.join(way)} edge of the {name}"
    if spot.get("in_mm"):
        s += f", в {_mm(spot['in_mm'], lang)} от края" if lang == "ru" else f", {_mm(spot['in_mm'], lang)} in from the edge"
    return s


def pos_text(pos, lang):
    """'between rounds 13 and 14, 3 st to the toy's left of the centre front line' (counted on round 13)."""
    if pos.get("spot"):
        return _spot_text(pos, lang)
    if "pole" in pos:
        if lang == "ru":
            return "в центре последнего ряда" if pos["pole"] == "end" else "в центре кольца амигуруми (ряд 1)"
        return "at the centre of the last round" if pos["pole"] == "end" else "at the centre of the magic ring"
    if "between" in pos:
        a, b = pos["between"]
        rr = f"между {a} и {b} рядами" if lang == "ru" else f"between rounds {a} and {b}"
    else:
        rr = f"в {pos['round']}-м ряду" if lang == "ru" else f"in round {pos['round']}"
    k = pos["stitches"]
    line = (LINE_RU if lang == "ru" else LINE_EN)[pos["from"]]
    k1 = round(k, 2)                # the exact offset (hundredths: the reverse reader rebuilds the same seam)
    kh = round(k * 2) / 2           # what a crocheter counts: whole or half stitches
    bits = []
    if abs(k1 - kh) > 0.005 and pos.get("side"):
        bits.append(f"st {_num(k1, 'en', 2)} {pos.get('side')}")
    # the exact round (23.2 is written "in round 23", 13.4 "between rounds 13 and 14")
    shown = (pos["between"][0] + 0.5) if "between" in pos else float(pos.get("round", 0))
    er = pos.get("exact_round")
    if er is not None and abs(float(er) - shown) > 0.005:
        bits.append(f"rnd {_num(float(er), 'en', 3)}")
    hidden = f" <!-- {' '.join(bits)} -->" if bits else ""
    if kh < 0.25:
        st = f"на {line}" if lang == "ru" else f"on the {line}"
    else:
        ks = _num(kh, lang) if kh != int(kh) else str(int(kh))
        side = (SIDE_RU if lang == "ru" else SIDE_EN)[pos["side"]]
        st = (f"в {ks} п. от {line} {side}" if lang == "ru" else f"{ks} st from the {line}, {side}")
    return f"{rr}, {st}{hidden}"


def _dir_text(comps, lang):
    if not comps:
        return ""
    W = DIR_RU if lang == "ru" else DIR_EN
    first = comps[0]
    words = [W[first[0]]]
    for name, c in comps[1:]:
        slight = c < 0.6 * first[1]
        if lang == "ru":
            words.append(("немного " if slight else "") + W[name])
        else:
            words.append(("slightly " if slight else "") + W[name])
    if lang == "ru":                       # 'наружу, вниз и немного вперёд'
        return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " и " + words[-1]
    return " and ".join(words)


def ang_text(v, lang):
    """A direction a maker can set with a protractor: '25° down, turned 40° to the toy's left' (heading measured
    from straight ahead, i.e. from the toy's front)."""
    v = _norm3(v)
    el = math.degrees(math.asin(float(np.clip(v[1], -1, 1))))
    ru = lang == "ru"
    if el >= 89.95:
        return "прямо вверх" if ru else "straight up"
    if el <= -89.95:
        return "прямо вниз" if ru else "straight down"
    hd = math.degrees(math.atan2(float(v[0]), float(v[2])))
    # tenths of a degree: these words only appear in the hidden "Exact placement" comments, which the reverse
    # reader turns back into vectors (whole degrees moved a hanging ear's tip by millimetres)
    e_ = round(abs(el), 1)
    h_ = round(abs(hd), 1)
    es, hs = _num(e_, lang), _num(h_, lang)
    if ru:
        et = "горизонтально" if e_ == 0 else f"{es}° {'вверх' if el > 0 else 'вниз'}"
        ht = ("прямо вперёд" if h_ == 0 else "прямо назад" if h_ == 180 else
              f"с поворотом на {hs}° к {'левому' if hd > 0 else 'правому'} боку игрушки")
        return f"{et}, {ht}"
    et = "level" if e_ == 0 else f"{es}° {'up' if el > 0 else 'down'}"
    ht = ("straight ahead" if h_ == 0 else "straight back" if h_ == 180 else
          f"turned {hs}° to the toy's {'left' if hd > 0 else 'right'}")
    return f"{et}, {ht}"


# safety eyes are sold in these sizes (mm); a size between two is written as both, so the maker can buy it
EYE_SIZES = (5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 24, 30)


def _eye_size_text(mm, lang):
    """'12' / '12–13' (with the exact size kept for the reader: '12,5' is not a size a shop sells)."""
    mm = float(mm)
    if any(abs(mm - x) < 0.05 for x in EYE_SIZES):
        return str(int(round(mm)))
    lo = max([x for x in EYE_SIZES if x < mm], default=EYE_SIZES[0])
    hi = min([x for x in EYE_SIZES if x > mm], default=EYE_SIZES[-1])
    return f"{lo}–{hi}<!-- {_num(mm, 'en')} mm -->"


def _mm(x, lang):
    return f"{_num(round(float(x), 1), lang)} мм" if lang == "ru" else f"{_num(round(float(x), 1), lang)} mm"


def _exact(bits, lang, en_label="Exact placement"):
    """The machine-exact values (angles, mm, %) as an HTML comment: a person reading the pattern does not see them
    (the site and the PDF drop comments), the reverse reader still rebuilds the identical toy from them."""
    if not bits:
        return ""
    return " <!-- " + ("Точно: " if lang == "ru" else f"{en_label}: ") + "; ".join(bits) + ". -->"


def _sink_hint(mm, lang, what="deep"):
    """A depth a crocheter can act on: only from 3 mm, in whole mm (or cm)."""
    mm = float(mm)
    if mm < 3:
        return ""
    v = f"{_num(round(mm / 10, 1), lang)} см" if mm >= 15 and lang == "ru" else (
        f"{_num(round(mm / 10, 1), lang)} cm" if mm >= 15 else f"{int(round(mm))} {'мм' if lang == 'ru' else 'mm'}")
    if what == "pad":
        return (f" Подложите под деталь немного набивки (слой ≈ {v})." if lang == "ru"
                else f" Put a little stuffing under it (≈ {v} thick).")
    return (f" Вдавите деталь в основу примерно на {v}." if lang == "ru"
            else f" Press it into the base by about {v}.")


def fine_text(st, lang):
    """' Exact placement: axis 25° down, ...; round-start line ...; pressed in 8 mm.' (empty if nothing to add)."""
    f = st.get("fine") or {}
    ru = lang == "ru"
    bits = []
    kind = st.get("kind")
    if kind == "root":
        if "axis" in f and [float(x) for x in f["axis"]] != [0.0, 1.0, 0.0]:
            bits.append(("ось (от кольца амигуруми к последнему ряду) " if ru else
                         "axis (from the magic ring to the last round) ") + ang_text(f["axis"], lang))
        if "front" in f:
            # (which way the piece's az 0 faces: a sitting pet's body set up with az 0 on its back, by the pose)
            bits.append(("линия начала ряда смотрит " if ru else "round-start line faces ") + ang_text(f["front"], lang))
        if "drop" in f:
            bits.append(f"середина на высоте {_mm(f['drop'], lang)}" if ru else f"held {_mm(f['drop'], lang)} over the table")
        if "pos" in f:
            bits.append(("смещение " if ru else "offset ") + ", ".join(_num(round(float(x), 1), lang) for x in f["pos"])
                        + (" мм" if ru else " mm"))
    elif kind == "across":
        bits.append(("ось " if ru else "axis ") + ang_text(f["dir"], lang))
        bits.append(("лицевая сторона смотрит " if ru else "front face looks ") + ang_text(f["face"], lang))
        if "sink" in f:
            bits.append((f"утоплена на {_mm(f['sink'], lang)}" if ru else f"pressed in {_mm(f['sink'], lang)}"))
    elif kind == "by_edge":
        bits.append(("лицевая сторона смотрит " if ru else "front face looks ") + ang_text(f["face"], lang))
        bits.append(("деталь отходит " if ru else "it stands out ") + ang_text(f["dir"], lang))
        if f.get("free"):
            bits.append("торчит свободно, к телу не прижата" if ru else "stands free, not laid on the body")
        if "along" in f:
            bits.append({"over": "край идёт поперёк детали", True: "край идёт по ряду", False: "край пришит по прямой"}[f["along"]]
                        if ru else {"over": "its edge runs across the piece", True: "its edge follows the round",
                                    False: "its edge is sewn on straight"}[f["along"]])
        for k, w_ru, w_en in (("droop", "край опущен", "droops"), ("curl", "бока подогнуты", "sides curl")):
            if k in f:
                bits.append(f"{w_ru} {_num(f[k], lang, 3)}" if ru else f"{w_en} {_num(f[k], lang, 3)}")
        if "cup" in f:
            bits.append((f"край выгнут вперёд на {_mm(f['cup'], lang)}" if ru else
                         f"rim brought forward {_mm(f['cup'], lang)}"))
        if "sink" in f:
            bits.append((f"утоплена на {_mm(f['sink'], lang)}" if ru else f"pressed in {_mm(f['sink'], lang)}"))
    elif kind == "applique":
        bits.append(("верх детали (линия начала ряда) смотрит " if ru else "its top (round-start line) faces ")
                    + ang_text(f["front"], lang))
        if "pad" in f:
            bits.append((f"подложите набивку слоем ≈ {_mm(f['pad'], lang)}" if ru else
                         f"padded with stuffing {_mm(f['pad'], lang)} thick"))
        if "inset" in f:
            bits.append((f"утоплена в полотно на {_mm(f['inset'], lang)}" if ru else
                         f"sewn in {_mm(f['inset'], lang)} deep"))
        if "lift" in f:
            bits.append((f"приподнята на {_mm(f['lift'], lang)}" if ru else f"raised {_mm(f['lift'], lang)}"))
    elif kind == "flat":
        if "roll" in f:
            bits.append((f"повёрнута на {_num(f['roll'], lang)}°" if ru else f"turned {_num(f['roll'], lang)}°"))
        if "lift" in f:
            bits.append((f"приподнята на {_mm(f['lift'], lang)}" if ru else f"raised {_mm(f['lift'], lang)}"))
    elif kind == "cord":
        bits.append(("цепочка отходит " if ru else "the cord leaves ") + ang_text(f["dir"], lang))
        if "toward" in f:
            bits.append(("загибается " if ru else "curling toward ") + ang_text(f["toward"], lang))
        if "curl_deg" in f:
            bits.append((f"изгиб {_num(f['curl_deg'], lang)}°" if ru else f"curls {_num(f['curl_deg'], lang)}°"))
        if "thickness_mm" in f:
            bits.append((f"толщина {_mm(f['thickness_mm'], lang)}" if ru else
                         f"cord {_mm(f['thickness_mm'], lang)} thick"))
        if "link_mm" in f:
            bits.append((f"звено {_mm(f['link_mm'], lang)}" if ru else f"links {_mm(f['link_mm'], lang)}"))
        if "lift" in f:
            bits.append((f"приподнята на {_mm(f['lift'], lang)}" if ru else f"raised {_mm(f['lift'], lang)}"))
    else:
        if "dir" in f:
            bits.append(("ось " if ru else "axis ") + ang_text(f["dir"], lang))
        if "front" in f:
            bits.append(("линия начала ряда смотрит " if ru else "round-start line faces ") + ang_text(f["front"], lang))
        if "seam_line" in f:
            bits.append(("линия шва " if ru else "seam line ") + ang_text(f["seam_line"], lang))
        if "pinch" in f or "pinch_rounds" in f:
            pc = int(round(100 * float(f.get("pinch", 0.8))))
            pr = float(f.get("pinch_rounds", 1.3))
            bits.append((f"сплющено на {pc} % на последних {_num(pr, lang)} рядах" if ru else
                         f"pinched {pc} % over the last {_num(pr, lang)} rounds"))
        if "bend" in f:
            bits.append(("внутренняя сторона изгиба смотрит " if ru else "inner side of the bend faces ")
                        + ang_text(f["bend"], lang))
        if "sink" in f:
            bits.append((f"вдавлена на {_mm(f['sink'], lang)}" if ru else f"pressed in {_mm(f['sink'], lang)}"))
        if "sink_dir" in f:
            bits.append(("вдавлена в направлении " if ru else "pressed toward ") + ang_text(f["sink_dir"], lang))
        if "conform_span" in f:
            bits.append((f"шов разглаживается на {_num(f['conform_span'], lang)} ряда" if ru else
                         f"seam blends over {_num(f['conform_span'], lang)} rounds"))
        if f.get("conform") is False:
            bits.append("край не прилегает к основе" if ru else "rim not pressed to the base")
        if f.get("conform_parent") is False:
            bits.append("край основы не подтягивается" if ru else "base rim not pulled in")
        if kind == "worn" and "pad" in f:
            bits.append((f"подложите набивку слоем ≈ {_mm(f['pad'], lang)}" if ru else
                         f"padded with stuffing {_mm(f['pad'], lang)} thick"))
        if kind == "worn" and "loft" in f:
            bits.append((f"макушка на {_mm(f['loft'], lang)} выше основы" if ru else
                         f"its top {_mm(f['loft'], lang)} above the base"))
    hint = ""
    if kind in ("by_edge",) or kind not in ("root", "applique", "flat", "cord"):
        if "sink" in f:
            hint = _sink_hint(f["sink"], lang)
    if kind == "applique" and "pad" in f:
        hint = _sink_hint(f["pad"], lang, "pad")
    return hint + _exact(bits, lang)


def _label(lang, a, b=None):
    p = "Р" if lang == "ru" else "R"
    return f"{p}{a}" if b is None or b == a else f"{p}{a}–{b}"


def _fold_of(toy, pid):
    """Rounds of a part's folded cuff (part key `fold`), 0 without one."""
    return int(next((q.get("fold", 0) for q in toy.spec.get("parts", []) if q.get("id") == pid), 0) or 0)


def _panel_lines(part, lang):
    """The rows of a stuffed panel (amikit/panel.py): made twice, sewn together."""
    ru = lang == "ru"
    rows, key = part["rounds"], "text_" + lang
    n1 = rows[0]["n"] // 2
    c0 = yarn_ru(part["colour"]) if ru else colour_word(part["colour"], "en")
    two = 2 * part["make"]
    L = [f"Вяжется плоско, поворотными рядами: свяжите {two} {_plural_ru(two, 'одинаковую половинку', 'одинаковые половинки', 'одинаковых половинок')}"
         + (f" (по 2 на каждую из {part['make']} деталей)" if part["make"] > 1 else "")
         + ". В конце каждого ряда 1 цеп. п. (в счёт не входит), поверните работу. В сборке «ряд» этой детали — ряд с "
           "тем же номером, а петли считаются по обеим половинкам вместе." if ru else
         f"Worked flat in turned rows: make {two} equal halves"
         + (f" (2 for each of the {part['make']} pieces)" if part["make"] > 1 else "")
         + ". At the end of every row ch 1 (not counted) and turn. In the assembly a round of this piece is the row of "
           "that number, and its stitches are counted through both halves.", ""]
    if part.get("seam_front"):
        L[0] += (" На готовой детали швы проходят посередине спереди и сзади." if ru else
                 " The seams run down the middle of its front and its back.")
    if any(r["loop"] == "popcorn" for r in rows):
        L[0] += (" Попкорны выталкивайте на лицевую сторону: у второй половинки она другая, чем у первой." if ru else
                 " Push the popcorns out to the right side: on the second half it is the other side than on the first.")
    halves = part["halves"]
    two_ways = halves["front"] != halves["back"]
    if two_ways:
        for side, who in (("front", "Передняя половинка" if ru else "Front half"),
                          ("back", "Задняя половинка" if ru else "Back half")):
            L.append(f"{who}: " + ", ".join(
                (f"Р{a}{'' if a == b else f'–{b}'} {yarn_ru(c)}" if ru else
                 f"{f'row {a}' if a == b else f'rows {a}-{b}'} in {colour_word(c, 'en')}") for c, a, b in halves[side])
                + ".")
        L.append("")
    w0 = "" if two_ways else f"{c0} " if ru else f"with {c0}: "
    L.append(f"{_label(lang, 1)}: {w0}наберите {n1 + 1} цеп. п.; начиная со 2-й петли от крючка: {n1} сбн ({n1})" if ru
             else f"{_label(lang, 1)}: {w0}ch {n1 + 1}; starting in the 2nd ch from hook: {n1} sc ({n1})")
    k = 1
    while k < len(rows):
        j = k
        while j + 1 < len(rows) and rows[j + 1][key] == rows[k][key] and rows[j + 1]["change_to"] is None:
            j += 1
        r = rows[k]
        a, b = r["round"], rows[j]["round"]
        if r["change_to"] and not two_ways:
            L.append(f"{change_ru(r['change_to'])}; последний протяг Р{a - 1} сделайте уже новой нитью." if ru else
                     f"Change to {colour_word(r['change_to'], 'en')} (pull it through on the last yarn-over of R{a - 1}).")
        tail = "" if a == b else (f" — {_rounds_ru(b - a + 1)}" if ru else f" — {b - a + 1} rows")
        L.append(f"{_label(lang, a, b)}: {r[key]}{tail}")
        k = j + 1
    way = STUFF_RU if ru else STUFF_EN
    if part.get("gusset"):
        g, n = part["gusset"]
        L.append(f"Вставка: наберите {g + 1} цеп. п. и вяжите полоску, по {g} сбн в каждом ряду, ≈ {n} рядов: она должна "
                 "обойти край половинки по всему контуру. Вшейте её между половинками." if ru else
                 f"Gusset: ch {g + 1} and work a strip, {g} sc in every row, about {n} rows: it has to reach all the way "
                 "round the edge of a half. Sew it in between the halves.")
    if part["closed"]:
        L.append("Сложите половинки изнанкой внутрь (вторую переверните) и сшейте по краю"
                 + (f"; когда останется отверстие 4–5 см, набейте деталь ({way[part['stuff']]}) и зашейте его."
                    if part["stuff"] != "none" else " по всему контуру. Деталь не набивается.") if ru else
                 "Lay the halves wrong sides together (turn the second one over) and sew them together round the edge"
                 + (f"; when a gap of 4–5 cm is left, stuff the piece ({way[part['stuff']]}) and sew the gap up."
                    if part["stuff"] != "none" else ", all the way round. This piece is not stuffed."))
    else:
        L.append("Сложите половинки изнанкой внутрь (вторую переверните) и сшейте по краю, последний ряд оставьте открытым."
                 if ru else "Lay the halves wrong sides together (turn the second one over) and sew them together round "
                            "the edge, but leave the last row open.")
    return L


def _round_lines(part, lang, breaks=()):
    """Round lines with identical consecutive rounds merged (never across a round in `breaks`)."""
    if part["start"] == "panel":
        return _panel_lines(part, lang)
    key = "text_" + lang
    rows = part["rounds"]
    lines = []
    # round 1
    r1 = rows[0]
    c0 = yarn_ru(part["colour"]) if lang == "ru" else colour_word(part["colour"], "en")
    if part["start"] == "ch":
        c = r1["chain"]
        if lang == "ru":
            lines.append(f"{c0[:1].upper() + c0[1:]} наберите цепочку из {c} цеп. п.")
            a1 = f"{c - 2} сбн, " if c - 2 > 0 else ""
            a2 = f"{c - 3} сбн, " if c - 3 > 0 else ""
            lines.append(f"{_label(lang, 1)}: начиная со 2-й петли от крючка: {a1}3 сбн в последнюю петлю "
                         f"цепочки; не переворачивая работу, продолжайте по другой стороне цепочки: {a2}"
                         f"2 сбн в последнюю петлю (ту, в которую вязали первый сбн) ({r1['n']})")
        else:
            lines.append(f"With {c0}: ch {c}.")
            lines.append(f"{_label(lang, 1)}: starting in the 2nd ch from hook: sc {c - 2}, 3 sc in the last ch; "
                         f"continue along the other side of the chain: sc {c - 3}, 2 sc in the last ch (the one you "
                         f"made the first sc in) ({r1['n']})")
        if len(r1["colour_runs"]) > 1:
            lines.append(("   цвета ряда 1 по порядку: " if lang == "ru" else "   colours of round 1 in order: ")
                         + r1[key])
    elif part["start"] == "ring" and part.get("split"):
        c = r1["n"]
        if lang == "ru":
            lines.append("Вяжется поворотными рядами, ряды не замыкаются: каждый ряд начинайте с 1 цеп. п. подъёма и "
                         "поворачивайте работу (в счёт не входит).")
            lines.append(f"{_label(lang, 1)}: {c0} наберите {c + 1} цеп. п. (не замыкая в кольцо); начиная со "
                         f"2-й петли от крючка: {c} сбн ({c})")
        else:
            lines.append("Worked in turned rows, not joined: start every row with ch 1 and turn (not counted).")
            lines.append(f"{_label(lang, 1)}: with {c0}: ch {c + 1} (do not join); starting in the 2nd ch from hook: "
                         f"{c} sc ({c})")
    elif part["start"] == "ring":
        c = r1["n"]
        if lang == "ru":
            lines.append(f"{_label(lang, 1)}: {c0} наберите {c} цеп. п. и замкните в кольцо сс в первую петлю "
                         f"(не перекручивая); {c} сбн — по одному в каждую петлю цепочки ({c})")
        else:
            lines.append(f"{_label(lang, 1)}: with {c0}: ch {c} and join into a ring with a sl st in the first ch (do "
                         f"not twist); {c} sc, one in each ch of the ring ({c})")
        if len(r1["colour_runs"]) > 1:
            lines.append(("   цвета ряда 1 по порядку: " if lang == "ru" else "   colours of round 1 in order: ")
                         + r1[key])
    else:
        if lang == "ru":
            tall = f" ({TALL_WORD['ru'][r1['loop']]})" if r1["loop"] in TALL else ""
            lines.append(f"{_label(lang, 1)}{tall}: {c0}: "
                         + tall_text(f"{r1['n']} сбн в КА ({r1['n']})", r1["loop"], "ru"))
        else:
            tall = f" ({r1['loop']})" if r1["loop"] in TALL else ""
            lines.append(f"{_label(lang, 1)}{tall}: with {c0}: "
                         + tall_text(f"{r1['n']} sc in MR ({r1['n']})", r1["loop"], "en"))
        if len(r1["colour_runs"]) > 1:
            lines.append(("   цвета ряда 1 по порядку: " if lang == "ru" else "   colours of round 1 in order: ")
                         + r1[key])
    k = 1
    while k < len(rows):
        r = rows[k]
        j = k
        while (j + 1 < len(rows) and rows[j + 1][key] == r[key] and rows[j + 1]["loop"] == r["loop"]
               and rows[j + 1]["change_to"] is None and rows[j + 1]["n"] == r["n"]
               and rows[j + 1].get("turned") == r.get("turned") and rows[j]["round"] not in breaks
               and not r.get("joins") and not rows[j + 1].get("joins")):
            j += 1
        a, b = r["round"], rows[j]["round"]
        op = part.get("opening")
        if op and r.get("turned") and a == op["from"] + 1:
            g, lft, rgt = op["stitches"], op["left"], op["right"]
            # (what the window is for: a garment worn round the body - `layer` clothing - opens down the front)
            worn_ = part.get("layer") == "clothing"
            for_ru, for_en = ("(распашной перёд: полочки расходятся)", "(the open front: the two fronts stand apart)") \
                if worn_ else ("(для мордочки)", "(for the face)")
            lines.append(
                f"Вырез спереди: дальше, с {a}-го ряда, вяжите поворотными рядами. {g} п. по центру спереди "
                f"(по {lft} и {rgt} п. по обе стороны от маркера начала ряда) не провязывайте — это вырез "
                f"{for_ru}. Провяжите сс по {lft} п. до края выреза (в счёт не входят) и вяжите первый ряд; "
                f"в конце каждого ряда — 1 цеп. п. подъёма (в счёт не входит), поверните работу." if lang == "ru" else
                f"Opening: from round {a} on, work in turned rows: leave the {g} st at the centre front ({lft} and "
                f"{rgt} st on either side of the round-start marker) unworked - the opening {for_en}. Sl st "
                f"across {lft} st to the edge of the opening (not counted) and work the first row; at the end of "
                f"every row ch 1 (not counted) and turn.")
        lab = _label(lang, a, b)
        if r.get("turned"):
            lab += " (поворотные ряды)" if lang == "ru" else " (turned rows)"
        if r["loop"] in ("blo", "flo"):
            lab += f" ({'ЗПС' if r['loop'] == 'blo' else 'ППС'})" if lang == "ru" else f" ({r['loop'].upper()})"
        elif r["loop"] == "rib":
            lab += " (резинка)" if lang == "ru" else " (ribbing)"
        elif r["loop"] == "shell":
            lab += " (ракушки)" if lang == "ru" else " (shells)"
        elif r["loop"] == "popcorn":
            lab += " (попкорны)" if lang == "ru" else " (popcorns)"
        elif r["loop"] in TALL:
            lab += f" ({TALL_WORD[lang][r['loop']]})"
        elif r["loop"] == "seed":
            lab += " (через один)" if lang == "ru" else " (seed)"
        elif r["loop"] == "loops":
            lab += " (вытянутые петли)" if lang == "ru" else " (loops)"
        pre = ""
        if r["change_to"]:
            lines.append(f"{change_ru(r['change_to'])}; последний протяг "
                         f"Р{a - 1} сделайте уже новой нитью." if lang == "ru" else
                         f"Change to {colour_word(r['change_to'], 'en')} (pull it through on the last yarn-over "
                         f"of R{a - 1}).")
        tail = ""
        if b != a:
            tail = (f" — {_rounds_ru(b - a + 1)}" if lang == "ru" else
                    f" — {b - a + 1} {'rows' if r.get('turned') else 'rounds'}")
        lines.append(f"{lab}: {pre}{r[key]} ({r['n']}){tail}")
        if r.get("joins"):
            lines += _join_lines(r, part, lang)
        k = j + 1
    if part.get("loop_mm"):
        lines.append(f"Длина вытянутых петель: {part['loop_mm']:g} мм." if lang == "ru" else
                     f"Loop length: {part['loop_mm']:g} mm.")
    if int(part.get("fold", 0) or 0) > 0:
        # (preset beanie: its ribbing is worked twice as long and the lower half turned up)
        n_f = int(part["fold"])
        lines.append(f"Отворот: отверните последние {n_f} ряда(ов) резинки наружу и вверх." if lang == "ru" else
                     f"Folded cuff: turn the last {n_f} rounds of the ribbing up to the outside.")
    if part.get("brim") == "western":
        lines.append("Придайте форму ковбойской шляпы: продавите складку вдоль макушки, от лба к затылку, сожмите "
                     "макушку спереди с двух сторон и отогните поля вверх слева и справа. Закрепите складку и поля "
                     "парой потайных стежков." if lang == "ru" else
                     "Shape it like a cowboy hat: press a crease along the crown from front to back, pinch the crown in "
                     "front from both sides, and turn the brim up on the left and the right. Hold the crease and the "
                     "brim with a few hidden stitches.")
    return lines


def _join_lines(r, part, lang):
    """No-sew: the pieces crocheted into this round - after how many stitches, how many stitches go through both
    layers of the piece's flattened edge, and the round's own ops there (they stay as written). The exact data rides
    in a comment for the reverse reader."""
    ru = lang == "ru"
    out = []
    host_ru = part_name(part["id"], "ru", "gen")
    host_en = part_name(part["id"], "en")
    for jn in r["joins"]:
        q = qualifier(jn["name"], jn["part"], lang, side=jn["side"])
        nm_ru = ru_decline((q + " " if q else "") + part_name(jn["part"], "ru"), "acc")
        nm_en = (q + " " if q else "") + part_name(jn["part"], "en")
        s, k, n = jn["st_start"], jn["k"], jn["n"]
        c = jn.get("opening", 2 * jn["pairs"])
        pairs, back = c // 2, c - c // 2
        ops = fmt_tokens(jn["ops"], lang)
        b = int(jn.get("wrap") or 0)
        nx = fmt_tokens(jn.get("ops_next") or [], lang)
        wrap_ru = (f" Провязывание переходит через маркер: в этом ряду через край идут последние {k - b} п., а "
                   f"остальные {b} п. — первые петли следующего ряда ({nx}).") if b else ""
        wrap_en = (f" The run passes the round-start marker: the last {k - b} st of this round go through the edge and "
                   f"the other {b} st are the first stitches of the next round ({nx}).") if b else ""
        hid = f"<!-- join {jn['name']} R{r['round']} st {s} k {k} -->"
        first_ru = "в самом начале ряда" if s == 0 else f"провяжите ряд по схеме, пока не получится {s} п.;"
        first_en = ("at the very start of the round" if s == 0 else
                    f"work the round as written until {s} st {'is' if s == 1 else 'are'} made;")
        if ru:
            out.append(f"   Привяжите {nm_ru} в этом ряду (без шитья): {first_ru} приложите сплющенный край детали к работе ({pairs} п. передней стенки против "
                       f"{back} п. задней; деталь смотрит {DIR_RU[jn['dir']]}) и следующие петли ряда ({ops} = {k - b} п.) "
                       f"вяжите, захватывая обе стенки края детали вместе с петлёй {host_ru}: каждая новая петля — "
                       f"через одну пару петель края. Дальше по схеме.{wrap_ru}{hid}")
        else:
            out.append(f"   Join the {nm_en} in this round (no sewing): {first_en} "
                       f"hold the piece's edge, folded into two layers, against the work ({pairs} st of its front "
                       f"layer against "
                       f"{back} of its back layer, the piece pointing {DIR_EN[jn['dir']]}) and work the next stitches "
                       f"of the round ({ops} = {k - b} st) through both layers of its edge and the {host_en} stitch "
                       f"together: each new stitch goes through one pair of edge stitches. Finish the round as "
                       f"written.{wrap_en}{hid}")
    return out


AXIS_RU = {"x": "поперёк, из стороны в сторону", "y": "вертикально, сверху вниз", "z": "спереди назад"}
AXIS_EN = {"x": "side to side", "y": "vertically, top to bottom", "z": "front to back"}
_G = {"m": 0, "f": 1, "n": 2}


def _g(pid):
    return ru_gender(part_name(pid, "ru"))


def _each_ru(pid):
    """'каждую ножку' / 'каждое ушко' / 'каждый ласт' (accusative)."""
    return ("каждый", "каждую", "каждое")[_G[_g(pid)]] + " " + part_name(pid, "ru", "acc")


def _one_ru(pid):
    """'по одной' / 'по одному' agreeing with the part."""
    return "по одной" if _g(pid) == "f" else "по одному"


def _pieces_ru(n):
    return f"{n} {_plural_ru(n, 'деталь', 'детали', 'деталей')}"


def _usage_text(part, lang):
    """How the copies of a part are used, for the part's heading / first line."""
    ru = lang == "ru"
    uses = part.get("uses", [])
    make = part["make"]
    if make <= 1:
        return "", ""
    if len(uses) == 1:
        u = uses[0]
        if u["mirror"] and u.get("on_pair"):
            return ((f"{_one_ru(part['id'])} на {_each_ru(u['on_part'])}"
                     + ("" if not part["variants"] else "; ряды ниже — для левой")) if ru else
                    f"one on each {part_name(u['on_part'], 'en')}"), ""
        if u["mirror"]:
            return (("левая и правая, одинаковые" if not part["variants"] else "левая и правая; ряды ниже — для левой")
                    if ru else ("left and right, identical" if not part["variants"]
                                else "left and right; rounds below are for the left one")), ""
        return "", ""
    labels = [qualifier(u["name"], part["id"], lang, side_ok=not u["mirror"], side=u.get("side")) for u in uses]
    sides = {"левый", "левая", "левое", "правый", "правая", "правое", "left", "right"}
    if all(not u["mirror"] for u in uses) and set(labels) <= sides and len(set(labels)) == len(labels):
        return (("левая и правая, одинаковые" if ru else "left and right, identical")
                if not part["variants"] else ("левая и правая; ряды ниже — для левой" if ru
                                              else "left and right; rounds below are for the left one")), ""
    plain = all(l == "" or l.startswith(("№", "no.")) for l in labels)
    if all(u["mirror"] for u in uses) and plain:
        k = len(uses)
        if all(u.get("on_pair") for u in uses):
            return ((f"по {k} на {_each_ru(uses[0]['on_part'])}" if ru else
                     f"{k} on each {part_name(uses[0]['on_part'], 'en')}"), "")
        return ((f"по {k} с каждой стороны — слева и справа" if ru else f"{k} on each side, left and right"), "")
    if all(l == "" or l.startswith(("№", "no.")) for l in labels):
        # copies told apart only by a number: say where they go (grouped by the piece they are sewn on)
        return "", _usage_groups(part, uses, lang)
    # copies without a qualifier among named ones: the number the assembly gives them ('№ 2')
    labels = [l or (f"№ {i}" if ru else f"no. {i}") for i, l in enumerate(labels, 1)]
    items = []
    for u, l in zip(uses, labels):
        cnt = 2 if u["mirror"] else 1
        if ru:
            items.append(f"{l or 'деталь'} — {cnt} шт." + (" (левая и правая)" if u["mirror"] and not u.get("on_pair")
                                                           else f" ({_one_ru(part['id'])} на {_each_ru(u['on_part'])})"
                                                           if u.get("on_pair") else ""))
        else:
            items.append(f"{l or 'piece'} — {cnt}" + (" (left and right)" if u["mirror"] else ""))
    s = ("Из них: " if ru else "Of these: ") + "; ".join(items)
    return "", s if s.endswith(".") else s + "."


def _usage_groups(part, uses, lang):
    """'Из них: на тело — 10 шт. (4 пары, слева и справа, и 2 одиночных); на голову — 12 шт. (...)' for copies
    that have no names of their own; '' when they all go to one place and are all alike."""
    ru = lang == "ru"
    groups = {}
    for u in uses:
        g = groups.setdefault((u.get("on_part"), bool(u.get("on_pair"))), {"single": 0, "pair": 0})
        g["pair" if u["mirror"] else "single"] += 1
    if len(groups) == 1 and not all(v["pair"] and v["single"] for v in groups.values()):
        return ""
    gi = _G[_g(part["id"])]
    items = []
    for (on, on_pair), v in groups.items():
        p, s = v["pair"], v["single"]
        total = 2 * p + s
        if ru:
            if on_pair and not s:
                items.append(f"{('по одной' if gi == 1 else 'по одному') if p == 1 else f'по {p}'} на "
                             f"{_each_ru(on)} — {total} шт.")
                continue
            where = f"на {part_name(on, 'ru', 'acc')}" if on else "основа"
            det = []
            if p:
                det.append("слева и справа" if p == 1 and not s else
                           f"{p} {_plural_ru(p, 'пара', 'пары', 'пар')}, слева и справа")
            if p and s:
                det.append(f"{s} " + _plural_ru(s, *(("одиночный", "одиночных", "одиночных"),
                                                     ("одиночная", "одиночные", "одиночных"),
                                                     ("одиночное", "одиночные", "одиночных"))[gi]))
            items.append(f"{where} — {total} шт." + (f" ({', и '.join(det)})" if det else ""))
        else:
            if on_pair and not s:
                items.append(f"{p} on each {part_name(on, 'en')} — {total}")
                continue
            where = f"on the {part_name(on, 'en')}" if on else "base"
            det = []
            if p:
                det.append("left and right" if p == 1 and not s else
                           f"{p} pair{'s' if p > 1 else ''}, left and right")
            if p and s:
                det.append(f"{s} single")
            items.append(f"{where} — {total}" + (f" ({', and '.join(det)})" if det else ""))
    s = ("Из них: " if ru else "Of these: ") + "; ".join(items)
    return s if s.endswith(".") else s + "."


def _oval_marker_text(part, lang):
    """Where the round start of a chain-oval piece is: the engine counts a side-axis oval's rounds from the centre
    front = the middle of a long side (its increases sit on the turns a quarter round away), a front-axis oval's
    from a turn (the centre front is the turn)."""
    ru = lang == "ru"
    c = int(part.get("chain") or 0)
    if part.get("oval_axis") == "front":
        return ("Маркер начала ряда — на закруглении овала, на центральной линии детали; Р1 начинается там же, "
                "сдвигать начало не нужно. Прибавки приходятся на закругления." if ru else
                "The round-start marker is at a turn of the oval, on the piece's centre line; R1 starts there, so no "
                "shift is needed. The increases fall on the turns.")
    k = max(1, int(round((c - 2) / 2)))
    return (f"Маркер начала ряда — посередине длинной стороны (центральная линия детали), а Р1 начинается у "
            f"закругления: после Р1 сдвиньте начало ряда — провяжите ещё {k} сбн (в счёт рядов они не входят) и "
            "только тогда поставьте маркер. Прибавки приходятся на закругления." if ru else
            f"The round-start marker is in the middle of a long side (the piece's centre line), while R1 starts at a "
            f"turn: after R1 shift the round start — sc {k} more (not counted in any round) and place the marker "
            "there. The increases fall on the turns.")


MOTIF_SEW_EN = {("triangle", "base"): "its foundation chain (the longest straight edge)",
                ("triangle", "side"): "its straight side (the row ends that have no decreases)",
                ("leaf", "base"): "its base (the end with 3 sc in one chain)",
                ("half_circle", "base"): "its straight edge (the row ends)",
                ("half_circle", "corner"): "one end of its straight edge (that edge on top, the curved one hanging down)",
                ("peak", "base"): "its foundation chain (the longest edge)",
                ("fan", "base"): "its foundation chain (the shorter one of the two long edges)",
                ("crescent", "base"): "the middle of its inner (chain) edge",
                ("petal", "base"): "its narrow base (where the round starts and is joined)",
                ("folded_leaf", "base"): "its pinched base (the folded end with 3 sc in one chain)",
                ("bat_wing", "base"): "its inner straight edge (the row ends next to the 'sl st' end of the last row)",
                ("heart", "notch"): "its notch (the dip between the two lobes), point outward",
                ("heart", "base"): "its point"}
MOTIF_SEW_RU = {("triangle", "base"): "начальной цепочкой (самым длинным прямым краем)",
                ("triangle", "side"): "прямой стороной (краями рядов без убавок)",
                ("leaf", "base"): "основанием (концом, где 3 сбн в одну петлю)",
                ("half_circle", "base"): "прямым краем (краями рядов)",
                ("half_circle", "corner"): "одним концом прямого края (прямой край сверху, дуга свисает вниз)",
                ("peak", "base"): "начальной цепочкой (самым длинным краем)",
                ("fan", "base"): "начальной цепочкой (более коротким из двух длинных краёв)",
                ("crescent", "base"): "серединой внутреннего края (по цепочке)",
                ("petal", "base"): "узким основанием (там, где ряд начинается и замыкается)",
                ("folded_leaf", "base"): "прищипнутым основанием (сложенным концом, где 3 сбн в одну петлю)",
                ("bat_wing", "base"): "внутренним прямым краем (краями рядов у конца последнего ряда, где сс)",
                ("heart", "notch"): "выемкой (ложбинкой между двумя долями), остриём наружу",
                ("heart", "base"): "остриём"}


def _second_layer(kind, params):
    """A flat piece made twice and joined round the edge (`layers: 2`); a folded leaf says it in its own words."""
    return int(params.get("layers", 1) or 1) == 2 and kind != "folded_leaf"


def _board_mm(part):
    """The card inside a stiff motif: a stitch smaller than it all round."""
    return [int(round(q - 6.0)) for q in part["motif"]["size"]]


def _motif_extra(part, model, lang):
    """What a shaped flat piece needs besides its rows: the second layer of a double leaf and its fold (a folded
    leaf ear), the ribs of a wing. The exact values ride in HTML comments (read back by amikit/reverse.py)."""
    ru = lang == "ru"
    mo = part["motif"]
    m = mo["params"]
    L = []
    rows = part["rounds"]
    if mo["kind"] == "folded_leaf":
        nb = sum(1 for r in rows if r["round"] > 1)
        back = ([r["change_to"] for r in rows if r["change_to"]] or [part["colour"]])[-1]   # the border's colour
        c_back = yarn_ru(back) if ru else colour_word(back, "en")
        if int(m.get("layers", 1) or 1) == 2:
            L.append("")
            if ru:
                L.append(f"Второй слой (изнанка листика): {c_back} свяжите ещё один такой же круг 1 и не обрывайте "
                         f"нить. Сложите два листика изнаночными сторонами друг к другу (цветной — к себе) и "
                         + (f"круги 2–{nb + 1}" if nb > 1 else "круг 2")
                         + " вяжите сразу через оба слоя, вводя крючок под петли обоих листиков: получится пухлый "
                           "двойной ободок по краю.")
            else:
                L.append(f"Second layer (the back of the leaf): with {c_back} make one more round 1 exactly like it "
                         f"and do not cut the yarn. Hold the two leaves wrong sides together (the coloured one "
                         f"facing you) and work "
                         + (f"rounds 2–{nb + 1}" if nb > 1 else "round 2")
                         + " through both layers at once, inserting the hook under the loops of both leaves: this "
                           "makes the plump double rim.")
        fold = float(m.get("fold", 0.78)); cup = float(m.get("cup", 0.5))
        hid = (f"<!-- fold {fold:g} cup {cup:g} layers {int(m.get('layers', 1) or 1)} -->")
        pct = int(round(fold * 100))
        L.append("")
        if ru:
            L.append(f"Складка: сложите нижние края листа внутрь навстречу друг другу (кульком, цветной стороной "
                     f"внутрь), так чтобы у основания они почти сошлись — примерно на {pct} % пути до смыкания; "
                     f"кончик оставьте раскрытым и острым. Прищипните основание и закрепите складку 2–3 стежками; "
                     f"этим основанием ушко пришивается к голове.{hid}")
        else:
            L.append(f"Fold: fold the lower side edges of the leaf inward toward each other (like a cone, coloured "
                     f"side inside) until they almost meet at the base — about {pct}% of the way to closing; leave "
                     f"the tip open and pointed. Pinch the base and fix the fold with 2–3 stitches; the ear is sewn "
                     f"to the head by this pinched base.{hid}")
    if _second_layer(mo["kind"], m):
        c_ = [r["change_to"] for r in rows if r["change_to"]] or [part["colour"]]
        mm = " × ".join(_num(q / 10, lang) for q in _board_mm(part))
        L.append("")
        if ru:
            L.append("Второй слой: свяжите ещё одну такую же деталь. Сложите их изнанками друг к другу и соедините по краю "
                     f"кругом сбн через оба слоя, {yarn_ru(c_[-1])}, в углах по 3 сбн в одну петлю.<!-- layers 2 -->"
                     + (f" Перед последней стороной вложите между слоями кусок пластиковой канвы или плотного картона "
                        f"≈ {mm} см: деталь останется ровной и не согнётся." if part.get("stiff") else ""))
        else:
            L.append("Second layer: make the same piece once more. Hold the two wrong sides together and join them with a "
                     f"round of sc through both layers in {colour_word(c_[-1], 'en')}, 3 sc in each corner.<!-- layers 2 -->"
                     + (f" Before the last side slip a piece of plastic canvas or stiff card, about {mm} cm, between them: it "
                        "keeps the piece flat." if part.get("stiff") else ""))
    elif part.get("stiff"):
        L.append("")
        L.append("Сделайте деталь жёсткой: пропитайте её закрепителем для вязания или крахмалом и высушите, разложив ровно."
                 if ru else "Make it stiff: brush it with fabric stiffener or starch and let it dry lying flat.")
    rb = mo.get("ribs")
    if rb:
        col = rb.get("colour", "main")
        c_ru = yarn_ru(col) if ru else None
        c_en = colour_word(col, "en")
        nf = int(m.get("fingers", 3) or 3)
        arm = bool(rb.get("arm")); edge = rb.get("edge", True)
        hid = (f"<!-- ribs colour {str(col).replace(' ', '_')} edge {int(bool(edge))} arm {int(arm)} "
               f"thick {float(rb.get('thickness_mm', 2.6)):g} -->")
        L.append("")
        if ru:
            where = ("вдоль обоих прямых краёв веера (плечо — от тела к суставу, и передняя кромка — от сустава к "
                     "первому пальцу)" if arm else "вдоль верхнего прямого края (передней кромки)")
            L.append(f"Рёбра (по готовому мотиву, {c_ru}): проложите рельефные шнуры поверхностными соединительными "
                     f"столбиками (или пришейте цепочку из в.п.) от кольца амигуруми — это «сустав» — к каждому "
                     f"острому кончику края ({nf} "
                     f"{_plural_ru(nf, 'ребро', 'ребра', 'рёбер')})"
                     + (f", и такой же шнур, чуть толще, — {where}" if edge else "")
                     + f". Рёбра видны с обеих сторон перепонки.{hid}")
        else:
            where = ("along both straight edges of the fan (the arm, from the body to the joint, and the leading "
                     "edge, from the joint to the first finger)" if arm else
                     "along the upper straight edge (the leading edge)")
            L.append(f"Ribs (on the finished motif, with {c_en}): work raised cords of surface slip stitch (or sew "
                     f"on a chain) from the magic ring — the joint — out to every pointed tip of the edge "
                     f"({nf} rib{'' if nf == 1 else 's'})"
                     + (f", and one more, a little thicker, {where}" if edge else "")
                     + f". The ribs show on both sides of the membrane.{hid}")
    return L


def _motif_section(part, model, lang, head, usage_line):
    """A shaped flat piece: kind, size, the rows exactly as amikit/motif.py makes them, finishing."""
    from .motif import KIND_EN, KIND_RU
    ru = lang == "ru"
    mo = part["motif"]
    L = [head, ""]
    if usage_line:
        L.append(usage_line)
    if part.get("fibre"):
        L.append(_fibre_note(part["fibre"], lang))
    a, b = mo["size"]
    nr = len(part["rounds"])
    turned = mo["rows_turned"]
    two = int(mo["params"].get("layers", 1) or 1) == 2
    lay_ru = "два слоя полотна, соединённые обвязкой" if two else "один слой полотна"
    lay_en = "two layers of fabric joined by the border" if two else "one layer of fabric"
    if ru:
        how = "поворотными рядами" if turned else "по кругу"
        L.append(f"Плоский мотив — {KIND_RU[mo['kind']]} (вяжется {how}, {lay_ru}), ≈ "
                 f"{_num(a / 10, lang)} × {_num(b / 10, lang)} см; {nr} {_plural_ru(nr, 'ряд', 'ряда', 'рядов')}.")
    else:
        how = "in turned rows" if turned else "in rounds"
        nm = mo["kind"].replace("_", " ")
        extra = "" if KIND_EN[mo["kind"]] == nm else KIND_EN[mo["kind"]] + ", "
        L.append(f"Flat motif — {nm} ({extra}worked {how}, {lay_en}), about {_num(a / 10, lang)} × "
                 f"{_num(b / 10, lang)} cm; {nr} row{'' if nr == 1 else 's'}.")
    if mo["params"].get("point_up"):
        L[-1] += (" Пришивается углом вверх." if ru else " It is sewn on with a corner at the top.")
    if part.get("pair") and mo["params"].get("ends") == "one":
        L.append("Правую деталь вяжите зеркально: убавки — у другого края." if ru else
                 "Work the right piece as a mirror image: the decreases along the other edge.")
    L.append("")
    c0 = yarn_ru(part["colour"]) if ru else colour_word(part["colour"], "en")
    for r in part["rounds"]:
        if r["change_to"]:
            L.append(f"{change_ru(r['change_to'])}." if ru else
                     f"Change to {colour_word(r['change_to'], 'en')}.")
        lab = (("Ряд" if r["motif_label"] == "row" else "Круг") if ru else
               ("Row" if r["motif_label"] == "row" else "Round"))
        pre = ((f"{c0} " if ru else f"with {c0}: ") if r["round"] == 1 else "")
        L.append(f"{lab} {r['round']}: {pre}{r['text_' + lang]} ({r['n']})")
    L += _motif_extra(part, model, lang)
    L.append("")
    if ru:
        L.append("Закрепите нить, оставив длинный конец (~30 см) для пришивания. Не набивайте. Спрячьте начальный "
                 "хвостик, приколите мотив булавками к мягкой поверхности по форме и слегка отпарьте.")
    else:
        L.append("Fasten off leaving a long tail (~30 cm) for sewing. Do not stuff. Weave in the starting tail, pin "
                 "the motif out to shape on a soft surface and steam it lightly.")
    L.append("")
    return L


def _part_section(part, model, lang):
    ru = lang == "ru"
    L = []
    name = part_name(part["id"], lang, cap=True)
    make = part["make"]
    paren, usage_line = _usage_text(part, lang)
    if ru:
        head = f"### {name}" + (f" — сделайте {_pieces_ru(make)}" if make > 1 else "")
    else:
        head = f"### {name}" + (f" — make {make}" if make > 1 else "")
    if paren:
        head += f" ({paren})"
    if part.get("motif"):
        return _motif_section(part, model, lang, head, usage_line)
    L.append(head)
    L.append("")
    if usage_line:
        L.append(usage_line)
    if part.get("fibre"):
        L.append(_fibre_note(part["fibre"], lang))
    sz = part["size_mm"]
    nr = len(part["rounds"])
    if part["applique"]:
        if "oval" in sz:
            a, b = sz["oval"]
            L.append(f"Плоский овал ≈ {_num(a / 10, lang)} × {_num(b / 10, lang)} см; {_rounds_ru(nr)}." if ru else
                     f"A flat oval about {_num(a / 10, lang)} × {_num(b / 10, lang)} cm; {nr} rounds.")
        else:
            d = sz.get("flat", part["rounds"][-1]["n"] * model["yarn"]["stitch_mm"] / math.pi)
            L.append(f"Плоский кружок ≈ {_num(d / 10, lang)} см в диаметре; {_rounds_ru(nr)}." if ru else
                     f"A flat circle about {_num(d / 10, lang)} cm across; {nr} rounds.")
    elif "oval" in sz:
        a, b = sz["oval"]
        L.append(f"Размер детали до сборки: овал ≈ {_num(a / 10, lang)} × {_num(b / 10, lang)} см в самом широком "
                 f"месте, ≈ {_num(sz['length'] / 10, lang)} см в длину; всего {_rounds_ru(nr)}." if ru else
                 f"Size before assembly: an oval about {_num(a / 10, lang)} × {_num(b / 10, lang)} cm at the widest, "
                 f"{_num(sz['length'] / 10, lang)} cm long; {nr} rounds.")
    elif sz["length"] < 6:
        # a piece that lies flat (a chain-ring collar, a disc): a length of a few mm means nothing to a crocheter
        L.append(f"Размер детали до сборки: ≈ {_num(sz['diameter'] / 10, lang)} см в самом широком месте "
                 f"(лежит плоско); всего {_rounds_ru(nr)}." if ru else
                 f"Size before assembly: about {_num(sz['diameter'] / 10, lang)} cm at the widest (lies flat); "
                 f"{nr} rounds.")
    elif ru:
        L.append(f"Размер детали до сборки: ≈ {_num(sz['diameter'] / 10, lang)} см в самом широком месте, "
                 f"≈ {_num(sz['length'] / 10, lang)} см в длину; всего {_rounds_ru(nr)}.")
    else:
        L.append(f"Size before assembly: about {_num(sz['diameter'] / 10, lang)} cm at the widest, "
                 f"{_num(sz['length'] / 10, lang)} cm long; {nr} {'rows' if part['start'] == 'panel' else 'rounds'}.")
    if part["start"] == "ch" and sz.get("chain_lies"):
        ax = sz["chain_lies"]
        if part["applique"]:
            L.append(f"Вяжется по кругу вокруг цепочки, поэтому получается овал: пришивайте его так, чтобы длинная "
                     f"сторона (вдоль цепочки) шла {AXIS_RU[ax]}." if ru else
                     f"Worked around a chain, so it is an oval: sew it on with its long side (along the chain) running "
                     f"{AXIS_EN[ax]}.")
            L[-1] += " " + _oval_marker_text(part, lang)
        else:
            start = sz.get("start_at")
            where = (f"; начальная цепочка — {WHERE2_RU[start]} детали (на готовой игрушке)" if ru and start else
                     f"; the starting chain is {WHERE_EN[start]} of the piece (on the finished toy)" if start else "")
            L.append((f"Деталь овальная: ряды идут вокруг цепочки, и на готовой игрушке цепочка (длинная сторона "
                      f"овала) лежит {AXIS_RU[ax]}{where}." if ru else
                      f"The piece is oval: the rounds go around the chain, and on the finished toy the chain (the long "
                      f"side of the oval) runs {AXIS_EN[ax]}{where}.")
                     + " " + _oval_marker_text(part, lang))
    if part.get("edge"):
        mc = part.get("main_colour", part["colour"])
        n2 = 2 * make
        if ru:
            L.append(f"Каждая деталь — из двух кружков (лицевой и изнаночный): свяжите {n2} "
                     f"{_plural_ru(n2, 'кружок', 'кружка', 'кружков')} — {make} по схеме ниже"
                     + (" (с цветами)" if part["multicolour"] or any(r["change_to"] for r in part["rounds"]) else "")
                     + f" и {make} однотонных {yarn_ru(mc)} (те же ряды, без смены цвета).")
        else:
            L.append(f"Each piece is two circles (front and back): make {n2} circles — {make} as below"
                     + (" (with the colours)" if part["multicolour"] or any(r["change_to"] for r in part["rounds"]) else "")
                     + f" and {make} plain in {colour_word(mc, 'en')} (same rounds, no colour changes).")
    if part["multicolour"] and part["start"] != "panel":
        if ru:
            s = ("Разноцветные ряды расписаны по петлям от маркера начала ряда; держите начало ряда на "
                 f"{LINE_RU[part['ref']]} детали (в готовой игрушке).")
            if not part["symmetric_colours"]:
                s += (" Порядок дан для вязания правой рукой (справа налево по лицевой стороне); "
                      "левшам — в обратном порядке.")
        else:
            s = ("Multi-colour rounds are listed stitch by stitch from the round-start marker; keep the round start "
                 f"on the piece's {LINE_EN[part['ref']]} (as it sits on the finished toy).")
            if not part["symmetric_colours"]:
                s += (" The order is for right-handed crocheting (right to left on the outside); "
                      "left-handed: reverse it.")
        L.append(s)
    L.append("")
    stuff_after = part["stuff_after"]
    lines = _round_lines(part, lang, breaks=(stuff_after,) if stuff_after else ())
    for ln in lines:
        L.append(ln)
        if stuff_after and part["start"] != "panel" and _range_ends_at(ln, stuff_after, lang):
            L.append("")
            L.append(_stuff_note(part, lang))
            L.append("")
    for v in part["variants"]:
        L.append("")
        nm = v["instance"]
        vs = v.get("side") or (nm[-1] if nm.endswith(("_L", "_R")) else None)
        if vs == "R":
            who = "правой детали (на правом боку игрушки)" if ru else "the right piece (on the toy's right)"
        elif vs == "L":
            who = "левой детали (на левом боку игрушки)" if ru else "the left piece (on the toy's left)"
        else:
            q = qualifier(nm, part["id"], lang)
            who = (f"детали «{q}»" if q else "второй детали") if ru else f"the piece “{q or nm}”"
        L.append((f"Для {who} цвета в этих рядах другие (остальные ряды — как выше):" if ru
                  else f"For {who} these rounds differ in colour (all other rounds as above):"))
        rows = v["rounds"]
        k = 0
        while k < len(rows):
            j = k
            while (j + 1 < len(rows) and rows[j + 1]["round"] == rows[j]["round"] + 1
                   and rows[j + 1]["text_" + lang] == rows[k]["text_" + lang]):
                j += 1
            a, b = rows[k]["round"], rows[j]["round"]
            tail = "" if a == b else (f" — {_rounds_ru(b - a + 1)}" if ru else f" — {b - a + 1} rounds")
            L.append(f"{_label(lang, a, b)}: {rows[k]['text_' + lang]} ({rows[k]['n']}){tail}")
            k = j + 1
    L.append("")
    L.extend(_finish_notes(part, lang))
    L.append("")
    return L


def _range_ends_at(line, r, lang):
    p = "Р" if lang == "ru" else "R"
    import re
    m = re.match(rf"{p}(\d+)(?:–(\d+))?[ :]", line)
    return bool(m and int(m.group(2) or m.group(1)) == r)


def _eyes_through(part, lang):
    """What has to be ready before the safety eyes go in: the patches they sit on."""
    ru, s = lang == "ru", ""
    for pid in part.get("under_eyes", []):
        if pid == "embroidered":
            s += ("Сначала вышейте пятна, на которых сидят глазки (см. «Лицо»). " if ru else
                  "First embroider the patches the eyes sit on (see “Face”). ")
        else:
            s += (f"Деталь «{part_name(pid, 'ru')}» свяжите заранее и проденьте ножки глазков сначала сквозь неё: она "
                  "ложится под глазки. " if ru else
                  f"Make the {part_name(pid, 'en').lower()} pieces beforehand and push the eyes through them first: they lie under "
                  "the eyes. ")
    return s


def _stuff_note(part, lang):
    ru = lang == "ru"
    items = part["safety_items"]
    s = ""
    if items:
        eyes = any(t in ("safety_eye", "eye") for t in items)
        nose = "safety_nose" in items
        what_ru = " и ".join(x for x in (["глазки"] if eyes else []) + (["носик"] if nose else []))
        what_en = " and ".join(x for x in (["the safety eyes"] if eyes else []) + (["the safety nose"] if nose else []))
        s = _eyes_through(part, lang)
        s += (f"Вставьте {what_ru} (места — в разделе «Лицо») и закрепите заглушки. " if ru
              else f"Insert {what_en} now (positions: see “Face”) and fix the backs. ")
    if part["stuff"] == "none":
        return "→ " + s + ("Деталь не набивается." if ru else "This piece is not stuffed.")
    w = STUFF_RU[part["stuff"]] if ru else STUFF_EN[part["stuff"]]
    if ru:
        return "→ " + s + f"Начните набивать деталь ({w}) и добавляйте набивку по мере убавок."
    return "→ " + s + f"Start stuffing ({w}) and keep adding as you decrease."


def _coil_text(part, lang):
    """A spiral (a seahorse tail, a coiled snake): rolled up from its free end and tacked - the way designers make
    it. The free end is the one piece.py curls: round 1 for a piece sewn on by its opening, the last round for the
    base piece or a piece sewn on by its start."""
    ru = lang == "ru"
    bi = part["bend_info"]
    turns = round(abs(bi["deg"]) / 360.0, 1)
    a0 = int(round(bi["at"]))          # the spiral runs from where the bend starts to the free end
    n = int(bi.get("n_rounds") or len(part["rounds"]))
    tip = bool(bi.get("free_start", True))
    hid = f"<!-- coil {_num(bi['coil'], 'en')}" + (f" pitch {_num(bi['pitch_mm'], 'en')}" if bi.get("pitch_mm") else "") + " -->"
    if ru:
        tw = (f"{_num(turns, lang)} " + (_plural_ru(int(turns), "оборот", "оборота", "оборотов")
                                          if turns == int(turns) else "оборота"))
        if tip:
            span = f"от {a0}-го ряда до кончика"
            start = "с кончика (ряд 1)"
            tack = f"От кончика до {a0}-го ряда"
        else:
            span = f"от {a0}-го ряда до конца"
            start = f"с последнего ряда (ряд {n})"
            tack = f"От последнего ряда до {a0}-го"
        return (f"Изгиб ≈ {_num(abs(bi['deg']), lang, 0)}° около {_num(bi['at'], lang)}-го ряда"
                f"<!-- изгиб занимает {_num(bi['over'], lang)} р. -->{hid}. "
                f"Деталь закручивается спиралью (≈ {tw}) {span}: после набивки сверните её, начиная {start}, "
                f"внутрь — к стороне, которая на готовой игрушке смотрит {DIR_RU[bi['inner']]}; витки ложатся "
                f"плотно, каждый следующий шире. {tack} прихватите соседние витки друг к другу "
                "2–3 стежками нитью цвета детали через каждые 3–4 ряда и спрячьте нить внутри.")
    tw = f"{_num(turns, lang)} turn" + ("" if turns == 1 else "s")
    if tip:
        span = f"from round {a0} to its tip"
        start = "from the tip (round 1)"
        tack = f"From the tip to round {a0}"
    else:
        span = f"from round {a0} to its end"
        start = f"from the last round (round {n})"
        tack = f"From the last round back to round {a0}"
    return (f"Bend ≈ {_num(abs(bi['deg']), lang, 0)}° around round {_num(bi['at'], lang)}"
            f"<!-- the bend spreads over {_num(bi['over'], lang)} rounds -->{hid}. "
            f"The piece rolls up into a spiral (about {tw}) {span}: after stuffing, roll it up starting {start} "
            f"toward the side that faces {DIR_EN[bi['inner']]} on the finished toy; the turns lie close, each wider "
            f"than the last. {tack} tack neighbouring turns together with 2–3 stitches of matching yarn every 3–4 "
            "rounds and hide the yarn inside.")


def _bend_text(part, lang):
    ru = lang == "ru"
    bi = part["bend_info"]
    if bi.get("coil"):
        return _coil_text(part, lang)
    deg = abs(bi["deg"]); a0, a1 = bi["rounds"]; wst = bi["width_st"]
    if abs(deg - 360.0) <= 1.0 and bi.get("drape") is None:
        # a tube closed into a ring (a swim ring): nothing is gathered, its two open ends are sewn to each other
        if ru:
            return (f"Изгиб ≈ 360° около {_num(bi['at'], lang)}-го ряда"
                    f"<!-- изгиб занимает {_num(bi['over'], lang)} р. -->. Согните "
                    + ("набитую " if part["stuff"] != "none" else "") + "трубочку в кольцо и сшейте её концы — последний "
                    "ряд с первым, петля в петлю" + (", доложив набивку в шов" if part["stuff"] != "none" else "") + ".")
        return (f"Bend ≈ 360° around round {_num(bi['at'], lang)}"
                f"<!-- the bend spreads over {_num(bi['over'], lang)} rounds -->. Curve the "
                + ("stuffed " if part["stuff"] != "none" else "") + "tube into a ring and sew its two ends together, the last "
                "round to the first, stitch to stitch" + (", topping up the stuffing at the join"
                                                           if part["stuff"] != "none" else "") + ".")
    where = pos_text(bi["inner_pos"], lang)
    mirror = bool(part.get("pair"))
    if bi.get("drape") is not None:
        dr = bi["drape"]
        hid = "<!-- drape" + "".join(f" {k} {_num(dr[k], 'en', 2)}" for k in ("relax_mm", "min_radius_mm", "clear_mm",
                                                                             "twist", "snug", "lean_deg") if k in dr) + " -->"
        tw = dr.get("_twist")
        turned = tw is not None and tw < 0.75
        # the ear keeps facing where it was sewn (its inside shows: a pinched seam) or lies flat on the head
        end_ru = ("Пусть ушко висит развёрнутым так, как оно пришито (у шва его можно чуть защипнуть): внутренняя "
                  "сторона остаётся видна, к голове плашмя ушко не прижимайте." if turned else
                  "Если деталь торчит, разгладьте её рукой вниз по основе.")
        end_en = ("Let it hang still turned the way it is sewn on (pinch it a little at the seam): its inside stays "
                  "visible, it does not lie against the head." if turned else
                  "If it sticks out, smooth it down along the piece under it by hand.")
        if dr.get("lean_deg"):
            # a lightly stuffed ear keeps a lean: said in words, the number in the hidden note above
            end_ru += (f" Ушко не висит отвесно: расправьте его так, чтобы свободный конец отходил от игрушки в "
                       f"сторону примерно на {_num(dr['lean_deg'], lang, 0)}° от вертикали.")
            end_en += (f" It does not hang plumb: set it so that its free end stands about "
                       f"{_num(dr['lean_deg'], lang, 0)}° out from straight down, away from the toy.")
        if ru:
            return (f"Изгиб ≈ {_num(deg, lang, 0)}° около {_num(bi['at'], lang)}-го ряда"
                    f"<!-- изгиб занимает {_num(bi['over'], lang)} р. -->{hid}. Деталь мягкая, без набивки: "
                    f"складку не подшивайте. Пришитая так, как сказано в сборке, она сама перегибается через "
                    f"основу и свисает вниз; внутренняя сторона изгиба на готовой игрушке смотрит "
                    f"{DIR_RU[bi['inner']]} (на детали это {where}). {end_ru}")
        return (f"Bend ≈ {_num(deg, lang, 0)}° around round {_num(bi['at'], lang)}"
                f"<!-- the bend spreads over {_num(bi['over'], lang)} rounds -->{hid}. The piece is soft and "
                f"unstuffed: do not tack a fold. Sewn on as the assembly says, it bends over the piece it is sewn on by itself "
                f"and hangs down; the inner side of the bend faces {DIR_EN[bi['inner']]} on the finished toy "
                f"(on the piece: {where}). {end_en}")
    stuffed = part["stuff"] != "none"
    if ru:
        # one statement of where the bend is: the rounds the crocheter gathers (a0..a1) below
        s = (f"Изгиб ≈ {_num(deg, lang, 0)}° около {_num(bi['at'], lang)}-го ряда"
             f"<!-- изгиб занимает {_num(bi['over'], lang)} р. -->. "
             + ("После набивки с" if stuffed else "С") + f"огните деталь так, чтобы внутренняя сторона сгиба на "
             f"готовой игрушке смотрела {DIR_RU[bi['inner']]} (на детали это {where}). ")
        if bi["take_rounds"] < 0.75:
            s += (f"Изгиб небольшой: его достаточно задать наклоном при пришивании; при желании прихватите "
                  f"внутреннюю сторону 1–2 стежками, стянув ряды {a0} и {a0 + 1}.")
        elif a1 - a0 > 3:
            s += (f"Изгиб плавный: иглой с нитью цвета детали проложите шов по внутренней стороне от {a0}-го до "
                  f"{a1}-го ряда по одной линии петель, захватывая по петле в каждом ряду, затем потяните нить, "
                  f"пока деталь не согнётся на нужный угол (внутренняя сторона сожмётся гармошкой ≈ на "
                  f"{_rounds_ru(a1 - a0)}), и закрепите нить внутри.")
        else:
            s += (f"На внутренней стороне стяните вместе {a0}-й и {a1}-й ряды (в складку уйдёт "
                  f"{_rounds_ru(a1 - a0)}): иглой с нитью цвета детали сделайте 3–4 стежка через петли этих двух "
                  f"рядов на ширину ≈ {wst} п., затяните до нужного угла и спрячьте нить внутри.")
        s += _then_text(bi, lang)
        if mirror:
            s += " Вторую деталь сгибайте зеркально."
        return s
    s = (f"Bend ≈ {_num(deg, lang, 0)}° around round {_num(bi['at'], lang)}"
         f"<!-- the bend spreads over {_num(bi['over'], lang)} rounds -->. "
         + ("After stuffing, b" if stuffed else "B") + f"end the piece so the inner side of the bend faces "
         f"{DIR_EN[bi['inner']]} on the finished toy (on the piece: {where}). ")
    if bi["take_rounds"] < 0.75:
        s += (f"It is a slight bend: tilt the piece as you sew it on; optionally tack the inner side with 1–2 stitches "
              f"drawing rounds {a0} and {a0 + 1} together.")
    elif a1 - a0 > 3:
        s += (f"It is a gradual bend: with the needle and matching yarn run a line of stitches along the inner side "
              f"from round {a0} to round {a1}, one stitch in every round along one column, then pull the yarn until "
              f"the piece bends to the angle (the inner side gathers by about {a1 - a0} rounds) and fasten off inside.")
    else:
        s += (f"On the inner side draw rounds {a0} and {a1} together ({a1 - a0} rounds go into the fold): with the "
              f"needle and matching yarn make 3–4 stitches through the loops of both rounds over about {wst} st, "
              "pull to the angle and hide the end inside.")
    s += _then_text(bi, lang)
    if mirror:
        s += " Bend the second piece as a mirror image."
    return s


def _then_text(bi, lang):
    """The further bends of a chain (`bend.then`): each one's angle, round and which way it goes from the first."""
    s = ""
    for t in bi.get("then") or []:
        tw = (t["twist"] + 180.0) % 360.0 - 180.0
        a = abs(round(tw))
        way_ru = ("в ту же сторону" if a == 0 else "в противоположную сторону" if a == 180
                  else f"повернув на {a}° {'по' if tw > 0 else 'против'} часовой стрелки от первого сгиба")
        way_en = ("the same way" if a == 0 else "the opposite way" if a == 180
                  else f"turned {a}° {'clockwise' if tw > 0 else 'anticlockwise'} from the first bend")
        note = f"<!-- then {_num(t['deg'], 'en', 1)} {_num(t['at'], 'en', 2)} {_num(t['over'], 'en', 2)} {_num(t['twist'], 'en', 1)} -->"
        s += (f" Затем так же согните на ≈ {_num(t['deg'], lang, 0)}° около {_num(t['at'], lang)}-го ряда {way_ru}{note}."
              if lang == "ru" else
              f" Then bend it in the same manner by about {_num(t['deg'], lang, 0)}° around round {_num(t['at'], lang)}, {way_en}{note}.")
    return s


def _press_text(part, lang):
    """How to press an unstuffed cup into an ear: a spoon (side to side, partly) or a dish (along its axis)."""
    ru = lang == "ru"
    d = part.get("press_dims") or {}
    n = len(part["rounds"])
    if part.get("dish", 0) > 0:
        pct = int(round(100 * float(part["dish"])))
        k = d.get("front_rounds", 1)
        if ru:
            what = "ушка" if any(w.startswith("ear") for w in part["id"].lower().split("_")) else "детали"
            return (f"Не набивайте. Сформируйте «тарелочку»: ряды 1–{k} — лицевая сторона {what}, кольцо амигуруми — "
                    f"её центр. Вдавите центр внутрь, чтобы лицевая сторона стала вогнутой (≈ {_mm(d.get('depth', 0), lang)} "
                    f"в центре), а ряды {min(k + 1, n)}–{n} подверните назад: они образуют толстый округлый бортик "
                    f"(≈ {_mm(d.get('rim', 0), lang)} толщиной) и ложатся сзади вторым слоем; ширина {what} "
                    f"≈ {_mm(d.get('width', 0), lang)}.<!-- (dish {pct} %) -->")
        return (f"Do not stuff. Shape it into a dish: rounds 1–{k} are the front of the piece, the magic ring its "
                f"centre. Push the centre in so the front is concave (about {_mm(d.get('depth', 0), lang)} at the "
                f"centre) and turn rounds {min(k + 1, n)}–{n} to the back: they make a thick rounded rim (about "
                f"{_mm(d.get('rim', 0), lang)} thick) and lie behind as a second layer; the piece is about "
                f"{_mm(d.get('width', 0), lang)} across.<!-- (dish {pct} %) -->")
    pct = int(round(100 * float(part["spoon"])))
    cup_pct = int(round(100 * float(part.get("cup") or 0)))
    cup_ru = (f" Заверните нижние уголки основания слегка навстречу друг другу — «чашечка», "
              f"чтобы края ушка были толстыми и объёмными.<!-- (cup {cup_pct} %) -->") if cup_pct > 0 else ""
    cup_en = (f" Pinch and curve the lower corners of the base slightly forward into a 3D cup so the "
              f"outer rim stays plump and curled.<!-- (cup {cup_pct} %) -->") if cup_pct > 0 else ""
    curl_pct = int(round(100 * float(part.get("curl") or 0)))
    if curl_pct > 0:
        deg = int(round(SPOON_CURL_DEG * curl_pct / 100.0 / 5.0)) * 5
        cr = _mm(d.get("curl_depth", 0), lang)
        cup_ru += (f" Затем сверните оба боковых края ушка вперёд по всей длине (от основания почти до кончика): "
                   f"сечение ушка — буква U, а не плоская ложечка; каждый край повёрнут вперёд примерно на {deg}°, "
                   f"глубина ямки ≈ {cr}, край — толстый скруглённый валик. Основание пришивайте подковой (U), "
                   f"а не прямой линией, и прихватите каждый свёрнутый край изнутри 2–3 потайными стежками, чтобы "
                   f"он держался.<!-- (curl {curl_pct} %) -->")
        cup_en += (f" Then roll both side edges of the ear forward along its whole length (from the base almost to "
                   f"the tip): its section is a U, not a flat spoon; each edge turns forward about {deg}°, the hollow "
                   f"about {cr} deep, the edge a thick rounded roll. Sew the base on in a U (a horseshoe), not a "
                   f"straight line, and catch each rolled edge from the inside with 2-3 hidden stitches so it stays."
                   f"<!-- (curl {curl_pct} %) -->")
    if part.get("stuff", "none") != "none":
        # a plump spoon: a thin layer of stuffing between the walls, the front still pressed into a hollow
        draped = bool((part.get("bend") or {}).get("drape"))
        if ru:
            seam_tip = (" Набивку распределите в нижней части, оставляя последние 3 ряда у края тонкими, "
                        "чтобы ушко мягко сгибалось у шва.") if draped else ""
            return (f"Набейте {STUFF_RU[part['stuff']]} — тонким слоем, только чтобы стенки разошлись: ушко ≈ "
                    f"{_mm(d.get('layers', 0), lang)} толщиной, с толстыми круглыми краями.{seam_tip} Затем сформируйте «ложечку»: "
                    f"вдавите переднюю стенку к задней — спереди вогнутая ложечка глубиной ≈ "
                    f"{_mm(d.get('depth', 0), lang)}, сзади выпуклая спинка; ширина ≈ {_mm(d.get('width', 0), lang)}. "
                    f"Край отверстия не складывайте в прямую линию: он остаётся дугой, вогнутой вперёд."
                    f"<!-- (spoon {pct} %) -->{cup_ru}")
        seam_tip = (" Keep the stuffing in the lower part so the last 3 rounds near the edge stay thin and "
                    "fold smoothly at the seam.") if draped else ""
        return (f"Stuff it {STUFF_EN[part['stuff']]} — a thin layer, just enough to hold the walls apart: the ear about "
                f"{_mm(d.get('layers', 0), lang)} thick, with thick rounded edges.{seam_tip} Then shape it into a spoon: push the "
                f"front wall toward the back wall — a concave spoon about {_mm(d.get('depth', 0), lang)} deep in front, "
                f"a rounded back; about {_mm(d.get('width', 0), lang)} wide. Keep the opening a curve, hollow side "
                f"forward, not a straight line.<!-- (spoon {pct} %) -->{cup_en}")
    if ru:
        return (f"Не набивайте. Сформируйте «ложечку»: вдавите переднюю стенку внутрь задней (не расплющивая "
                f"до плоской пластинки) — спереди получится вогнутая ложечка глубиной ≈ {_mm(d.get('depth', 0), lang)}, "
                f"сзади выпуклая спинка, а по бокам — округлые сгибы в два слоя (≈ {_mm(d.get('layers', 0), lang)} "
                f"толщиной); ширина ≈ {_mm(d.get('width', 0), lang)}. Край отверстия не складывайте в прямую линию: "
                f"он остаётся дугой, вогнутой вперёд.<!-- (spoon {pct} %) -->{cup_ru}")
    return (f"Do not stuff. Shape it into a spoon: push the front wall into the back wall (not down to a thin plate) "
            f"— a concave spoon about {_mm(d.get('depth', 0), lang)} deep in front, a rounded back, and rounded folds "
            f"of two layers at the sides (about {_mm(d.get('layers', 0), lang)} thick); about "
            f"{_mm(d.get('width', 0), lang)} wide. Keep the opening a curve, hollow side forward, not a straight "
            f"line.<!-- (spoon {pct} %) -->{cup_en}")


def _fibre_note(kind, lang):
    """A piece worked in another yarn than the rest of the toy (part key `fibre`)."""
    if lang == "ru":
        return (f"Пряжа для этой детали — {yarns.NAMES_RU[kind]}, той же толщины."
                + (" Петли в ней почти не видны: считайте на ощупь и отмечайте начало каждого ряда."
                   if kind in yarns.BLIND else "") + f"<!-- fibre {kind} -->")
    return (f"Work this piece in another yarn of the same weight: {yarns.NAMES_EN[kind]}."
            + (" Its stitches can hardly be seen: count by feel and mark the start of every round."
               if kind in yarns.BLIND else "") + f"<!-- fibre {kind} -->")


def _fur_yarn_note(d, raw, lang):
    """Hair of a strand of fur yarn worked into some stitches of a piece: which stitches, how long, how to comb it."""
    only, tips, comb, locks = d.get("only"), d.get("tips"), d.get("comb", "back"), float(d.get("locks") or 0.0)
    r0, r1 = d.get("rounds") or (0, 0)
    long = float(d.get("length_mm") or 0.0)
    long = round(long) if long >= 10 else round(2 * long) / 2            # (hair is trimmed by eye)
    if lang == "ru":
        rows = f"в {r0}-м ряду" if r0 == r1 else f"в рядах {r0}–{r1}"
        where = ("на петлях, связанных " + " и ".join(yarn_ru(c) for c in only) + "," if only else "") + (
            (" " if only else "") + rows if r1 else "")
        if d.get("curl"):
            return (f"Шерсть-кудряшки: {where.rstrip(',')} возьмите пряжу букле (с мелкими петельками) той же толщины и того "
                    f"же цвета, остальное вяжите основной нитью — петельки и дают кудрявую шёрстку.<!-- fluff {raw} -->")
        out = (f"Мех: {where or 'на всех петлях'} добавьте к основной нити пряжу-травку (искусственный мех) того же цвета. "
               "Готовый ворс вытяните крючком на лицевую сторону")
        if long:
            out += f" и подстригите до ≈ {_mm(long, lang)}"
        out += {"back": ", расчешите назад, от мордочки.", "down": ", расчешите вниз.", "tip": ", расчешите к кончику.",
                "point": ". Влажными пальцами скрутите его в один острый кончик.",
                "crown": ", расчешите от макушки вниз во все стороны и подровняйте чёлку, чтобы глаза были открыты."}[comb]
        if locks:
            out += " Разберите ворс пальцами на мягкие прядки и чуть скрутите кончик каждой."
        if d.get("spiky"):
            out += " Влажными пальцами скрутите ворс маленькими пучками в острые иголочки."
        if tips:
            out += f" Кончики подкрасьте маркером для ткани (цвет: {colour_word(tips, lang)}{_hx(tips, COLOUR_HEX)})."
        return f"{out}<!-- fluff {raw} -->"
    rows = f"in round {r0}" if r0 == r1 else f"in rounds {r0}–{r1}"
    where = ("on the " + " and ".join(colour_word(c, lang) for c in only) + " stitches" if only else "") + (
        (" " if only else "") + rows if r1 else "")
    if d.get("curl"):
        return (f"Curly coat: work {where} in a bouclé yarn (one with little loops) of the same weight and colour, the rest in "
                f"the main yarn; the loops make the curls.<!-- fluff {raw} -->")
    out = (f"Fur: hold a strand of eyelash (faux fur) yarn of the same colour together with the main yarn "
           f"{where or 'on every stitch'}. Then pull the hairs out to the right side with the hook")
    if long:
        out += f", trim them to about {_mm(long, lang)}"
    out += {"back": " and brush them back, away from the face.", "down": " and brush them down.",
            "tip": " and brush them toward the tip.",
            "point": ". Twist them between damp fingers into one sharp point.",
            "crown": " and brush them down from the crown all round; trim the fringe so the eyes stay clear."}[comb]
    if locks:
        out += " Part the hair into soft locks with your fingers and twist the tip of each a little."
    if d.get("spiky"):
        out += " Roll small tufts between damp fingers into sharp little spines."
    if tips:
        out += f" Colour their tips with a fabric marker ({colour_word(tips, lang)}{_hx(tips, COLOUR_HEX)})."
    return f"{out}<!-- fluff {raw} -->"


def _fur_yarn(fl):
    """True for hair worked from a strand of fur yarn (toy._fluff), not brushed out of the yarn itself."""
    return isinstance(fl, dict) and (any(fl.get(k) for k in ("only", "rounds", "tips", "spiky", "locks"))
                                     or fl.get("comb") in ("tip", "point", "crown"))


def _fluff_note(fl, lang):
    """How to brush a piece (part key `fluff`, toy._fluff); the exact values ride in a comment for the reader."""
    d = fl if isinstance(fl, dict) else {"amount": float(fl)}
    # (the reader knows a colour by its English word)
    named = {k: [colour_word(c, "en").replace(" ", "_") for c in d[k]] if isinstance(d[k], list)
             else colour_word(d[k], "en").replace(" ", "_") for k in ("only", "tips") if d.get(k)}
    raw = json.dumps({**fl, **named} if named else fl, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if _fur_yarn(d):
        return _fur_yarn_note(d, raw, lang)
    a = float(d.get("amount", 0.7))
    if lang == "ru":
        if d.get("curl"):
            return ("Шерсть-кудряшки: свяжите эту деталь пряжей букле (с мелкими петельками) той же толщины — "
                    f"петельки и дают кудрявую шёрстку.<!-- fluff {raw} -->")
        how = ("Расчешите деталь щёткой-пуходёркой (для животных) короткими движениями от носа назад и вниз"
               if d.get("comb", "back") == "back" else
               "Расчешите деталь щёткой-пуходёркой, затем мелкой расчёской прочешите волоски строго вниз и пригладьте "
               "влажной ладонью — длинная гладкая шёрстка")
        strength = "" if d.get("comb", "back") != "back" else (
            ", слегка" if a < 0.45 else (", до мягкого ореола" if a < 0.8 else ", до густого пушистого ореола"))
        return (f"{how}{strength}, пока волоски не скроют петли; у глаз и носа — коротко. Расчёсывается акрил "
                f"или шерсть, хлопок — нет.<!-- fluff {raw} -->")
    if d.get("curl"):
        return ("Curly coat: crochet this piece in a bouclé yarn (one with little loops) of the same weight; the loops "
                f"make the curls.<!-- fluff {raw} -->")
    how = ("Brush the piece with a slicker (pet) brush in short strokes, back from the nose and down"
           if d.get("comb", "back") == "back" else
           "Brush the piece with a slicker (pet) brush, then comb the fibres straight down with a fine comb and smooth "
           "them with a damp hand for a long silky coat")
    strength = "" if d.get("comb", "back") != "back" else (
        ", lightly" if a < 0.45 else (", into a soft halo" if a < 0.8 else ", into a thick fluffy halo"))
    return (f"{how}{strength}, until the fibres hide the stitches; keep it short round the eyes and nose. Acrylic "
            f"or wool brushes out, cotton does not.<!-- fluff {raw} -->")


GATHERED = 12          # so many stitches of the last round of an oval piece are still pulled together, more are sewn wall to wall


def _finish_notes(part, lang):
    ru = lang == "ru"
    out = []
    if part.get("fluff"):
        out.append(_fluff_note(part["fluff"], lang))
    n_last = part["rounds"][-1]["n"]
    pct = int(round(100 * float(part["flatten"] or 0)))
    # a thickness the crocheter can check instead of a percentage (the exact amount stays in a comment)
    dia = float((part.get("size_mm") or {}).get("diameter") or 0)
    thick = max(3.0, dia * (1 - float(part["flatten"] or 0))) if dia else 0
    th_ru = f" до толщины ≈ {_num(round(thick / 10, 1), lang)} см" if thick >= 10 else (
        f" до толщины ≈ {int(round(thick))} мм" if thick else "")
    th_en = f" to about {_num(round(thick / 10, 1), lang)} cm thick" if thick >= 10 else (
        f" to about {int(round(thick))} mm thick" if thick else "")
    if part.get("sculpt"):
        sc_raw = json.dumps(part["sculpt"], ensure_ascii=False, separators=(",", ":"))
        kinds_ru = {"cheek": "пухлые щёки", "cheeks": "пухлые щёки", "jowl": "мягкие брыли", "snout": "мягкий объём мордочки",
                    "muzzle": "мягкий объём мордочки", "instep": "подъём стопы", "belly": "округлый животик", "indent": "утяжка"}
        kinds_en = {"cheek": "full cheeks", "cheeks": "full cheeks", "jowl": "soft jowls", "snout": "soft muzzle volume",
                    "muzzle": "soft muzzle volume", "instep": "foot instep", "belly": "rounded belly",
                    "indent": "needle-sculpted indent"}
        labels = []
        for s in part["sculpt"]:
            k = str(s.get("kind") or ("indent" if float(s.get("mm", 0)) < 0 else "cheek"))
            labels.append((kinds_ru if ru else kinds_en).get(k, k))
        desc = ", ".join(dict.fromkeys(labels))
        if ru:
            out.append(f"Формовка набивкой и утяжкой ({desc}): распределите набивку плотнее в области "
                       f"выпуклых зон, придав детали мягкий скульптурный объём.<!-- sculpt {sc_raw} -->")
        else:
            out.append(f"Shaping ({desc}): pack stuffing firmly into the sculpted zones and shape gently with "
                       f"fingers/needle sculpting for soft 3D volume.<!-- sculpt {sc_raw} -->")
    if part["closed"] and part["flatten"] > 0:
        out.append(f"Сплющите деталь{th_ru} (в сечении — овал).<!-- press the piece flat by {pct} % -->" if ru else
                   f"Press the piece flat{th_en} (oval cross-section).<!-- press the piece flat by {pct} % -->")
    if part["closed"] and part["start"] == "panel":
        pass                                            # (its halves are sewn together: said with its rows)
    elif part["closed"]:
        more = ("Добейте набивку, если нужно. " if ru else "Top up the stuffing if needed. ") if part["stuff"] != "none" else ""
        if part["start"] == "ch" and n_last > GATHERED:
            # (the top of a slice of toast is as long as its chain: with all its stitches pulled together it would be a point)
            a, b = n_last // 2, n_last - n_last // 2
            out.append(f"{more}Закрепите нить, оставив хвостик ~30 см. Закройте отверстие ровным швом вдоль длинной стороны "
                       f"овала: сложите переднюю и заднюю стенки и сшейте их петля к петле ({a} п. к {b} п.). Спрячьте нить "
                       "внутри детали." if ru else
                       f"{more}Fasten off leaving a 30 cm tail. Close the opening with a straight seam along the long side of "
                       f"the oval: lay the front and the back wall together and join them stitch to stitch ({a} st against "
                       f"{b} st). Hide the end inside.")
        else:
            out.append(f"{more}Закрепите нить, оставив хвостик ~15 см; иглой пропустите его через передние полупетли всех "
                       f"{n_last} петель последнего ряда, стяните отверстие и спрячьте нить внутри детали." if ru else
                       f"{more}Fasten off leaving a 15 cm tail; with the needle weave it through the front loops of all "
                       f"{n_last} stitches of the last round, pull tight and hide the end inside.")
        if part.get("dish", 0) > 0 or part.get("spoon", 0) > 0:
            # a closed cup pressed into a dish (a round ear with its back closed): how to press it
            out.append(_press_text(part, lang))
        if part.get("cleft"):
            mm, raw = max(1, int(round(part["cleft"]))), f"<!-- cleft {_num(part['cleft'], 'en', 2)} -->"
            out.append("Сделайте ложбинку между двумя половинками сердечка: куском той же пряжи войдите иглой в середину "
                       "закрытого верха, выйдите сзади пониже, рядом снова войдите и вернитесь наверх. Подтяните, пока середина "
                       f"не опустится примерно на {mm} мм, завяжите узелок и спрячьте концы.{raw}" if ru else
                       "Shape the two lobes of the heart: with a piece of the same yarn go in at the middle of the closed top, "
                       "come out lower down on the back, go in again next to it and come back up. Pull until the middle sits "
                       f"about {mm} mm lower, make a knot and hide the ends.{raw}")
    elif part.get("edge"):
        out.append(f"Закрепите нить. Сложите лицевой и однотонный кружки изнанками друг к другу и обвяжите по краю, "
                   f"провязывая обе стенки сразу: {n_last} сбн. Не набивайте. Оставьте длинный конец (~30 см) для "
                   "пришивания." if ru else
                   f"Fasten off. Hold a front and a plain circle wrong sides together and sc around through both "
                   f"layers: {n_last} sc. Do not stuff. Leave a long tail (~30 cm) for sewing.")
    elif part.get("joined_into"):
        # no-sew: the piece is crocheted into its parent's round, nothing to sew
        ji = part["joined_into"]
        where_ru = "; ".join(f"в {j['round']}-м ряду детали «{part_name(j['parent'], 'ru')}»" for j in ji)
        where_en = "; ".join(f"round {j['round']} of the {part_name(j['parent'], 'en')}" for j in ji)
        out.append(f"Закрепите нить и обрежьте коротко, отверстие оставьте: деталь не пришивается — её край "
                   f"провязывается вместе с петлями основы ({where_ru}), поэтому свяжите её заранее." if ru else
                   f"Fasten off and cut the yarn short; leave it open: this piece is not sewn - its edge is crocheted "
                   f"in ({where_en}), so make it before that round.")
        # (the reverse reader takes "flat" / "close the opening" words as constructions: the edge is "laid in two
        # layers" here, the pressing is said exactly as for a sewn piece)
        if part["stuff"] != "none" and not part["applique"]:
            out.append(f"Набейте {STUFF_RU[part['stuff']]} до ≈ 1 см от края — край должен лечь в две стенки." if ru
                       else f"Stuff {STUFF_EN[part['stuff']]} to about 1 cm below the edge - the edge must still lie "
                       "in two layers.")
        else:
            out.append("Не набивайте." if ru else "Do not stuff.")
        if part.get("spoon", 0) > 0 or part.get("dish", 0) > 0:
            out.append(_press_text(part, lang))
        elif part["flatten"] >= 0.5:
            out.append(f"Сплющите деталь{th_ru}.<!-- flattened {pct} % -->" if ru else
                       f"Press the piece flat{th_en}.<!-- flattened {pct} % -->")
        elif part["flatten"] > 0:
            out.append(f"Слегка сплющите деталь (в сечении — овал; сплющена на {pct} %)." if ru else
                       f"Press the piece slightly flat (oval cross-section; flattened {pct} %).")
        out.append(f"Край отверстия сложите в две стенки: {n_last // 2} п. передней против {n_last - n_last // 2} п. "
                   "задней." if ru else
                   f"Lay the edge of the opening in two layers: {n_last // 2} st of the front layer against "
                   f"{n_last - n_last // 2} st of the back layer.")
    else:
        if ru:
            out.append("Закрепите нить, оставив длинный конец (~30–40 см) для пришивания.")
        else:
            out.append("Fasten off leaving a long tail (30–40 cm) for sewing.")
        items = part["safety_items"]
        if items:
            out.append(_eyes_through(part, lang) + (
                "Вставьте носик/глазки сейчас, пока деталь открыта (места — в разделе «Лицо»)." if ru else
                "Insert the safety nose/eyes now, while the piece is open (positions: see “Face”)."))
        if part.get("spoon", 0) > 0 or part.get("dish", 0) > 0:
            out.append(_press_text(part, lang))
        elif part["flatten"] >= 0.5:
            if part["stuff"] == "none":
                out.append("Не набивайте. Сложите деталь плоско (отверстие — в прямую линию), передней и задней "
                           f"стенками друг к другу.<!-- flattened {pct} % -->" if ru else
                           "Do not stuff. Press the piece flat (the opening becomes a straight line), front and back "
                           f"walls together.<!-- flattened {pct} % -->")
            else:
                out.append(f"Набейте совсем {STUFF_RU[part['stuff']]} и сплющите деталь{th_ru}.<!-- flattened {pct} % -->"
                           if ru else
                           f"Stuff {STUFF_EN[part['stuff']]} only and press it flat{th_en}.<!-- flattened {pct} % -->")
        elif part["flatten"] > 0:
            if part["stuff"] == "none" or part["applique"]:
                st_ru, st_en = "Не набивайте. ", "Do not stuff. "
            else:
                st_ru = f"Набейте {STUFF_RU[part['stuff']]}, затем с"
                st_en = f"Stuff {STUFF_EN[part['stuff']]}, then p"
            out.append((st_ru if st_ru.endswith("с") else st_ru + "С")
                       + f"легка сплющите деталь (в сечении — овал; сплющена на {pct} %)." if ru else
                       (st_en if st_en.endswith("p") else st_en + "P")
                       + f"ress the piece slightly flat (oval cross-section; flattened {pct} %).")
        elif part["applique"] or part["stuff"] == "none":
            out.append("Не набивайте." if ru else "Do not stuff.")
        else:
            out.append(f"Набейте {STUFF_RU[part['stuff']]} перед пришиванием; у самого края набивайте чуть меньше "
                       "и добавьте немного, когда шов почти закончен." if ru else
                       f"Stuff {STUFF_EN[part['stuff']]} just before sewing it on; a little less near the edge, "
                       "then add a pinch when the seam is nearly done.")
        if part["squash"] > 0:
            out.append(f"Перед пришиванием сплющите отверстие в щель: сложите край пополам ({n_last // 2} п. на "
                       f"{n_last - n_last // 2} п.) и пришивайте по этому плоскому краю (сжато на "
                       f"{int(round(100 * part['squash']))} %)." if ru else
                       f"Before sewing, flatten the opening into a slit: fold the edge in half "
                       f"({n_last // 2} st against {n_last - n_last // 2} st) and sew along that flat edge "
                       f"(pinched {int(round(100 * part['squash']))} %).")
    if part.get("bend_info"):
        out.append(_bend_text(part, lang))
    return out


def _foot_text(fp, lang, of=""):
    r0, r1 = fp["rounds"]
    row_en = "row" if fp.get("in_rows") else "round"
    if lang == "ru":
        rr = (f"{r0}-му ряду" if r0 == r1 else f"рядам {r0}–{r1}") if of.startswith("@") else (
            f"{r0}-й ряд" if r0 == r1 else f"ряды {r0}–{r1}")
        rr += of.lstrip("@")
        if fp.get("near_pole"):
            return rr + (" (вокруг центра последнего ряда)" if fp["near_pole"] == "end" else " (вокруг кольца амигуруми)")
        return rr + (" (по всей окружности)" if fp["around"] else f", ≈ {max(1, fp['stitches_across'])} п. в ширину")
    rr = (f"{row_en} {r0}" if r0 == r1 else f"{row_en}s {r0}–{r1}") + of
    if fp.get("near_pole"):
        return rr + (" (around the centre of the last round)" if fp["near_pole"] == "end" else " (around the magic ring)")
    return rr + (" (all the way round)" if fp["around"] else f", about {max(1, fp['stitches_across'])} st wide")


WHERE2_RU = {"up": "вверху", "down": "внизу", "front": "спереди", "back": "сзади", "left": "на левом боку",
             "right": "на правом боку"}
SEAMLINE_RU = {"x": "из стороны в сторону (поперёк игрушки)", "y": "сверху вниз (вдоль {gen})",
               "z": "спереди назад"}
SEAMLINE_EN = {"x": "side to side (across the toy)", "y": "top to bottom (along the {gen})", "z": "front to back"}


def _ends_ru(st):
    return " и ".join(pos_text(p, "ru") for p in st["ends"])


def _copy_numbers(toy):
    """entry name -> its number among the entries of one part ('no. 2'): what a step, a parent or a face item calls
    a copy whose name says nothing else. Only parts used by several entries have numbers."""
    n, order = {}, {}
    for e in toy.entries:
        if not e.get("_mirror"):
            n[e["part"]] = n.get(e["part"], 0) + 1
            order[e.get("name", e["part"])] = (e["part"], n[e["part"]])
    return {name: k for name, (part, k) in order.items() if n[part] > 1}


def _copy_label(q, no, lang):
    """What a copy of a part is called: its own words ('front'), else its number `no` among the copies. A number read out
    of its name counts from 0 in one toy and from 1 in another ('bean1', 'tie2'), so the assembly's own one is used."""
    if no and (not q or re.fullmatch(r"(?:№|no\.) \d+", q)):
        return f"№ {no}" if lang == "ru" else f"no. {no}"
    return q


def _step_title(st, lang, pn):
    """'Ножка (передняя)' / 'Подушечка (№ 2)' / 'Внутренняя часть ушка → левое ушко'."""
    part = st["part"]
    q = _copy_label(qualifier(st["name"], part, lang, side_ok=not st["mirror"], side=st.get("side")),
                    st["entry_no"] if st.get("entries", 1) > 1 else None, lang)
    t = pn(part, cap=True) + (f" ({q})" if q else "")
    return t


def _parent_text(st, lang, pn, case="nom"):
    """The parent's name; for a piece sewn onto one side of a pair ('on': 'ear_L') say which one, and for a part
    used by several entries (front_leg / back_leg of one 'leg' part) which entry ('front leg')."""
    parent = st["on"]
    on = st.get("on_name") or ""
    os_ = st.get("on_side") or (on[-1] if on.endswith(("_L", "_R")) else None)
    base = on[:-2] if on.endswith(("_L", "_R")) else on
    q = _copy_label(qualifier(base, parent, lang, side_ok=False) if base and base != parent else "",
                    None if os_ else st.get("on_no"), lang)
    if os_ and not st["mirror"]:
        side = "left" if os_ == "L" else "right"
        if lang == "ru":
            adj = QUAL_RU[side][_G[_g(parent)]]
            return ru_decline(adj + " " + part_name(parent, "ru"), case) + (f" ({q})" if q else "")
        return f"{side} {q + ' ' if q else ''}{part_name(parent, 'en')}"
    if q:
        return (pn(parent, case) + f" ({q})") if lang == "ru" else f"{q} {pn(parent, case)}"
    return pn(parent, case)


def _pad_words(st, lang):
    """How thick the stuffing under a worn piece is: at its top and where it rests."""
    top, pad = st.get("top_gap_mm", 0), max(1, int(round(st.get("pad", 1))), st.get("rest_gap_mm", 1))
    if top > pad + 2:
        return (f"≈ {top} мм на макушке, к месту, где деталь лежит на основе, слой сходит до ≈ {pad} мм" if lang == "ru"
                else f"about {top} mm on top, thinning to about {pad} mm where it rests on the base")
    return f"тонким слоем ≈ {pad} мм" if lang == "ru" else f"a thin layer about {pad} mm thick"


def _cord_raw(st):
    """The cord exactly as the spec has it, in a comment for the reverse reader: a ring, wood, beads."""
    return f"<!-- cord {json.dumps(st['raw'], ensure_ascii=False, separators=(',', ':'), sort_keys=True)} -->"


def _tassel_text(st, lang):
    """How the tassel at the end of a cord is made: its strands are the turns wound round a card (toy.py, _tassel)."""
    mm, turns = _num(st["tassel"] + 2.0, lang, 0), sum(TASSEL_STRANDS) // 2
    fold = _num(max(0.25 * st["tassel"], 3.0), lang, 0)
    if lang == "ru":
        return (f" Кисточка на конце: намотайте ту же пряжу {turns} раз на картонку шириной {mm} мм, с одного края стяните "
                f"петли концом цепочки, с другого разрежьте. В {fold} мм от сгиба обмотайте пучок ниткой 2–3 раза, закрепите "
                "и подровняйте концы.")
    return (f" The tassel at its end: wind the same yarn {turns} times round a card {mm} mm wide, tie the loops together at "
            f"one edge with the end of the chain and cut them at the other. {fold} mm below the fold wind yarn round the bunch "
            "2–3 times, fasten it and trim the ends.")


def _beads_and_wood(st, lang, n, title, count, parent, at):
    """The step of a bought wooden ring or stick, or of a crocheted cord with beads on it or a tassel at its end."""
    ru = lang == "ru"
    col = colour_word(st["colour"], lang)
    thick = float(st["raw"].get("thickness_mm", 2.2))
    mm = f"{st['length_mm']:.0f}"
    if st["wood"]:
        across = _num(st["length_mm"] / math.pi + thick, lang, 0)
        if ru:
            what = (f"гладкое деревянное кольцо Ø {across} мм, толщиной {_num(thick, lang)} мм" if st["ring"] else
                    f"гладкая деревянная палочка длиной {mm} мм и толщиной {_num(thick, lang)} мм")
            s = (f"{n}. **{title}**{count}: {what}, цвет: {col} (готовое, см. материалы). Обмотайте его пряжей в месте "
                 f"крепления и пришейте этими же витками к {parent}: {at}.")
        else:
            what = (f"a smooth wooden ring, {across} mm across and {_num(thick, lang)} mm thick" if st["ring"] else
                    f"a smooth wooden stick, {mm} mm long and {_num(thick, lang)} mm thick")
            s = (f"{n}. **{title}**{count}: {what}, colour {col} (ready-made, see the materials). Wind yarn round it where "
                 f"it is joined and sew it on by those turns to the {parent}: {at}.")
    elif ru:
        s = (f"{n}. **{title}**{count}: {yarn_ru(st['colour'])} провяжите цепочку из {st['chains']} цеп. п. (≈ {mm} мм)"
             + (" и замкните её в кольцо сс" if st["ring"] else "")
             + (", затем вернитесь по ней сс" if st["slip_back"] and not st["ring"] else "")
             + f". Пришейте её начало к {parent}: {at}.")
    else:
        s = (f"{n}. **{title}**{count}: with {col}, ch {st['chains']} (≈ {mm} mm)"
             + (" and join with a sl st into a ring" if st["ring"] else "")
             + (", then sl st back along the chain" if st["slip_back"] and not st["ring"] else "")
             + f". Sew its start to the {parent}: {at}.")
    if st["beads"]:
        order = sorted(st["beads"], key=lambda b: float(b.get("at", 0.5)))

        def one(b):
            c = b.get("colour", "wood")
            stuff = b.get("material", "wood")
            size = _num(b.get("across_mm", 12), lang)
            if ru:
                own = "деревянная" if c == "wood" else colour_word(c, lang) + ("" if stuff == "wood" else ", пластик")
                return f"{size} мм ({own})"
            own = "wood" if c == "wood" else colour_word(c, lang) + ("" if stuff == "wood" else ", plastic")
            return f"{size} mm ({own})"
        run = [int(round(float(b.get("at", 0.5)) * st["length_mm"])) for b in order]
        if ru:
            s += (f" До того как закрепить концы, нанижите бусины по порядку: {', '.join(map(one, order))}. Их места от "
                  f"начала цепочки: {', '.join(map(str, run))} мм.")
        else:
            s += (f" Before you fasten the ends, thread the beads on in this order: {', '.join(map(one, order))}. Their "
                  f"places from the start of the chain: {', '.join(map(str, run))} mm.")
    if st.get("over_board"):
        s += (" Дальше не пришивайте: шнурок лежит на детали и свисает через её край." if ru else
              " Do not sew it any further: it lies on the piece and hangs down over its edge.")
    return s + (_tassel_text(st, lang) if st.get("tassel") else "")


def _assembly(model, lang):
    ru = lang == "ru"
    L = []

    def pn(p, c="nom", cap=False):
        return part_name(p, lang, c, cap)

    for n, st in enumerate(model["assembly"], 1):
        part = st["part"]
        title = _step_title(st, lang, pn)
        if st.get("falls"):
            if ru:
                L.append(f"{n}. **{title}** — основа сборки. Разложите деталь на столе лицом вверх"
                         + {"round": "", "side": ", стороной к себе: это перёд игрушки",
                            "corner": ", углом к себе: это перёд игрушки"}[st["falls"]]
                         + ". Набивать её не нужно: пришитые детали держат середину, а края сами ложатся складками.")
            else:
                L.append(f"{n}. **{title}** is the base. Lay it out on the table, right side up"
                         + {"round": "", "side": ", with a side toward you: that is the toy's front",
                            "corner": ", with a corner toward you: that is the toy's front"}[st["falls"]]
                         + ". It is not stuffed: the pieces sewn on it hold up its middle and the rest falls in folds.")
            L[-1] += fine_text(st, lang)
            continue
        if st["kind"] == "root":
            rows_ = any(p["id"] == part and p["start"] == "panel" for p in model["parts"])      # (it has no ring)
            L.append(f"{n}. **{title}** — основа сборки; {'первый ряд' if rows_ else 'кольцо амигуруми'} "
                     f"{pn(part, 'gen')} — {WHERE2_RU[st['start_at']]}." if ru else
                     f"{n}. **{title}** is the base; its {'first row' if rows_ else 'magic ring'} is "
                     f"{WHERE_EN[st['start_at']]}.")
            L[-1] += fine_text(st, lang)
            continue
        parent = st["on"]
        at = pos_text(st["at"], lang)
        two = st["mirror"]
        pair_on = st.get("on_pair")
        _on = st.get("on_name") or ""
        _on = _on[:-2] if _on.endswith(("_L", "_R")) else _on
        _q = qualifier(_on, parent, "ru", side_ok=False) if _on and _on != parent else ""
        cnt_ru = ((f" (2 шт. — {_one_ru(part)} на {_each_ru(parent)}{f' ({_q})' if _q else ''})" if pair_on
                   else " (2 шт.)") if two else "")
        cnt_en = ((f" (2 — one on each {_parent_text({**st, 'on_side': None, 'mirror': True}, lang, pn)})"
                   if pair_on else " (make 2)") if two else "")
        if st["kind"] == "flat":
            col = yarn_ru(st["colour"]) if ru else colour_word(st["colour"], "en")
            W, R = st["width"], st["rows"]
            if ru:
                rows = ("" if R == 1 else f" Ряд 2: {W} сбн ({W})." if R == 2 else
                        f" Ряды 2–{R}: {W} сбн, 1 цеп. п., поверните ({W}).")
                txt = (f"{n}. **{title}**{cnt_ru} (вяжется поворотными рядами): {col} наберите {W + 1} цеп. п.; "
                       f"Ряд 1: начиная со 2-й петли от крючка, {W} сбн"
                       + (", 1 цеп. п. подъёма, поверните работу" if R > 1 else "") + f" ({W}).{rows} Закрепите нить.")
                if st["pinch"]:
                    txt += " Плотно обмотайте середину детали той же нитью несколько раз — получится бантик."
                if st["conform"]:
                    txt += (f" Получится полоска ≈ {_num(st['length_mm'] / 10, lang)} см. Положите её по изгибу "
                            f"{_parent_text(st, lang, pn, 'gen')} {AXIS_RU[st['runs']]}: середина — {at}; концы — "
                            f"{_ends_ru(st)}. Приколите булавками и пришейте по обоим длинным краям.")
                else:
                    txt += f" Пришейте к {_parent_text(st, lang, pn, 'dat')}: {at}."
            else:
                rows = ("" if R == 1 else f" Row 2: {W} sc ({W})." if R == 2 else
                        f" Rows 2–{R}: {W} sc, ch 1, turn ({W}).")
                txt = (f"{n}. **{title}**{cnt_en} (worked flat in turned rows): with {col}, ch {W + 1}; Row 1: "
                       f"starting in the 2nd ch from hook, {W} sc" + (", ch 1, turn" if R > 1 else "")
                       + f" ({W}).{rows} Fasten off.")
                if st["pinch"]:
                    txt += " Wrap the middle tightly several times with the same yarn to make a bow."
                if st["conform"]:
                    txt += (f" The strip is about {_num(st['length_mm'] / 10, lang)} cm long. Lay it along the curve "
                            f"of the {_parent_text(st, lang, pn)}, running {AXIS_EN[st['runs']]}: its middle "
                            f"{at}; its ends " + " and ".join(pos_text(p, 'en') for p in st["ends"])
                            + ". Pin, then sew along both long edges.")
                else:
                    txt += f" Sew it to the {_parent_text(st, lang, pn)}: {at}."
            L.append(txt)
            L[-1] += fine_text(st, lang)
            continue
        if st["kind"] == "cord" and (st.get("wood") or st.get("beads") or st.get("tassel")) and not st.get("metal"):
            L.append(_beads_and_wood(st, lang, n, title, cnt_ru if ru else cnt_en, _parent_text(st, lang, pn, "dat"), at))
            L[-1] += _cord_raw(st) + fine_text(st, lang)
            continue
        if st["kind"] == "cord" and st.get("metal"):
            dia = st["length_mm"] / 3.14159
            if ru:
                L.append(f"{n}. **{title}**{cnt_ru}: металлическое кольцо для ключей Ø ≈ {dia:.0f} мм (фурнитура, "
                         f"в материалах). Проденьте его в {_parent_text(st, lang, pn, 'acc')}: {at}.")
            else:
                L.append(f"{n}. **{title}**{cnt_en}: a metal split key ring, ≈ {dia:.0f} mm across (hardware, see "
                         f"the materials). Thread it through the {_parent_text(st, lang, pn)}: {at}.")
            L[-1] += _cord_raw(st) + fine_text(st, lang)
            continue
        if st["kind"] == "cord" and st.get("ring"):
            col = yarn_ru(st["colour"]) if ru else colour_word(st["colour"], "en")
            if ru:
                L.append(f"{n}. **{title}**{cnt_ru}: {col} провяжите цепочку из {st['chains']} цеп. п. "
                         f"(≈ {st['length_mm']:.0f} мм) и замкните её в кольцо сс. Пришейте кольцо к "
                         f"{_parent_text(st, lang, pn, 'dat')}: {at}.")
            else:
                L.append(f"{n}. **{title}**{cnt_en}: with {col}, ch {st['chains']} (≈ {st['length_mm']:.0f} mm) and "
                         f"join with a sl st into a ring. Sew the ring to the {_parent_text(st, lang, pn)}: {at}.")
            L[-1] += _cord_raw(st) + fine_text(st, lang)
            continue
        if st["kind"] == "cord":
            col = yarn_ru(st["colour"]) if ru else colour_word(st["colour"], "en")
            if ru:
                L.append(f"{n}. **{title}**{cnt_ru}: {col} провяжите цепочку из {st['chains']} цеп. п. "
                         f"(≈ {st['length_mm']:.0f} мм)"
                         + (", затем вернитесь по ней сс, начиная со 2-й петли от крючка" if st["slip_back"] else "")
                         + f". Пришейте начало к {_parent_text(st, lang, pn, 'dat')}: {at}."
                         + (f" Второй конец пришейте к той же детали: {pos_text(st['to'], lang)}. Верёвка "
                            f"поднимается по бокам игрушки, наверху сложите её середину и завяжите узлом петельку ≈ "
                            f"{st['loop_mm']:.0f} мм для подвешивания; следите, чтобы обе стороны были одной длины."
                            f"<!-- верёвка: прямо {st['rise_mm']:.0f} мм -->" if st.get("to") else ""))
            else:
                L.append(f"{n}. **{title}**{cnt_en}: with {col}, ch {st['chains']} (≈ {st['length_mm']:.0f} mm)"
                         + (", then sl st back along the chain starting in the 2nd ch from hook" if st["slip_back"] else "")
                         + f". Sew its start to the {_parent_text(st, lang, pn)}: {at}."
                         + (f" Sew its other end to the same piece: {pos_text(st['to'], lang)}. The rope goes up past "
                            f"both sides of the toy; at the top fold its middle and tie it into a hanging loop of ≈ "
                            f"{st['loop_mm']:.0f} mm, both sides the same length."
                            f"<!-- rope: straight up {st['rise_mm']:.0f} mm, loop {st['loop_mm']:.0f} mm -->"
                            if st.get("to") else ""))
            L[-1] += fine_text(st, lang)
            continue
        dirt = _dir_text(st["dir"], lang)
        par_nom = _parent_text(st, lang, pn)
        if st["kind"] == "onto_opening":
            cf = st["child_footprint"]
            if ru:
                L.append(f"{n}. **{title} → {par_nom}.** Плотно набейте {pn(parent, 'acc')}. "
                         f"Приложите {pn(part, 'acc')} точкой стягивания (последним рядом) к центру отверстия "
                         f"{pn(parent, 'gen')} (Р{st['parent_round']}) и пришейте край отверстия к {pn(part, 'dat')} "
                         f"по кругу — шов проходит по {_foot_text(cf, lang, '@ ' + pn(part, 'gen'))}. "
                         "Перед тем как замкнуть шов, добейте шею набивкой, чтобы голова не болталась.")
            else:
                L.append(f"{n}. **{title} onto the {par_nom}.** Stuff the {pn(parent)} firmly. "
                         f"Hold the {pn(part)}'s closing point (last round) at the centre of the {pn(parent)}'s "
                         f"opening (R{st['parent_round']}) and sew the edge of the opening all round to the "
                         f"{pn(part)}: the seam runs along {_foot_text(cf, lang, ' of the ' + pn(part))}. Top up the "
                         "neck with stuffing before closing the seam so the head does not wobble.")
            L[-1] += fine_text(st, lang)
            continue
        if st["kind"] == "around" and st.get("hoop"):
            rr = _num(st["ring_round"], lang)
            if ru:
                s = (f"{n}. **{title} → {par_nom}**{cnt_ru}. Наденьте {pn(part, 'acc')} на {pn(parent, 'acc')} целым "
                     f"кольцом: оно сидит на уровне {rr}-го ряда {pn(parent, 'gen')}, шов кольца — сзади. Пришейте его к "
                     f"{pn(parent, 'dat')} несколькими стежками спереди, сзади и по бокам изнутри кольца, чтобы не "
                     "сползало (или оставьте съёмным).")
            else:
                s = (f"{n}. **{title} → {par_nom}**{cnt_en}. Slide the {pn(part)} over the {pn(parent)} as a closed "
                     f"hoop: it sits level with round {rr} of the {pn(parent)}, the hoop's seam at the back. Tack it to "
                     f"the {pn(parent)} with a few stitches at the front, back and sides from inside the hoop so it does "
                     "not slip (or leave it removable).")
            f = st["fine"]
            bits = []
            if "dir" in f:
                bits.append(("ось кольца смотрит " if ru else "hoop axis ") + ang_text(f["dir"], lang))
            if "front" in f:
                bits.append(("начало ряда смотрит " if ru else "round-start line faces ") + ang_text(f["front"], lang))
            if "shift" in f:
                bits.append((f"сдвиг вдоль детали {_mm(f['shift'], lang)}" if ru else
                             f"ring moved {_mm(f['shift'], lang)} along the piece"))
            L.append(s + _exact(bits, lang))
            continue
        if st["kind"] == "around":
            rr = _num(st["ring_round"], lang)
            if ru:
                s = (f"{n}. **{title} → {par_nom}**{cnt_ru}. Наденьте {pn(part, 'acc')} на {pn(parent, 'acc')}: кольцо из "
                     f"цепочки ({st['ring_n']} п.) ложится " + (f"по краю последнего ряда {pn(parent, 'gen')}" if st.get("ring_end")
                                                  else f"по {rr}-му ряду {pn(parent, 'gen')}") + ", ряды расходятся "
                     f"{dirt or 'вниз'}; пришейте кольцо к {pn(parent, 'dat')} по кругу, остальное полотно свободно "
                     "лежит на детали" + (" (разрез — спереди)" if st.get("split") else "") + "."
                     + (" Кольцо сидит с наклоном: {} идёт по {}-му ряду, {} — по {}-му.".format(
                         *(x for w, r in st["slant"] for x in (WHERE_RU[w], r))) if st.get("slant") else "")
                     + (f" Полотно свисает с кольца и ложится на {pn(parent, 'acc')} ниже него." if st.get("fall")
                        else "")
                     + (f" Наденьте {'её' if _g(part) == 'f' else 'его'} до того, как пришить "
                        + " и ".join(pn(u, 'acc') for u in st["under"]) + ": "
                        + ("её" if len(st["under"]) == 1 and _g(st["under"][0]) == "f" else
                           "его" if len(st["under"]) == 1 else "их") + " пришивают поверх "
                        + ("ободка." if st.get("band", True) else f"{pn(part, 'gen')}.")
                        if st.get("under") else ""))
            else:
                s = (f"{n}. **{title} → {par_nom}**{cnt_en}. Put the {pn(part)} around the {pn(parent)}: the chain ring "
                     f"({st['ring_n']} st) lies along " + (f"the edge of the last round of the {pn(parent)}" if st.get("ring_end")
                                                    else f"round {rr} of the {pn(parent)}") + ", the rounds spreading "
                     f"{dirt or 'down'}; sew the ring to the {pn(parent)} all round and let the rest lie free on it"
                     + (" (the opening at the front)" if st.get("split") else "") + "."
                     + (" The ring sits at a slant: along round {1} {0}, along round {3} {2}.".format(
                         *(x for w, r in st["slant"] for x in (WHERE_EN[w], r))) if st.get("slant") else "")
                     + (f" The fabric hangs from the ring and lies along the {pn(parent)} below it." if st.get("fall")
                        else "")
                     + (" Put it on before you sew on the " + " and the ".join(pn(u) for u in st["under"])
                        + ": sew " + ("it" if len(st["under"]) == 1 else "them") + " on over the "
                        + ("band." if st.get("band", True) else f"{pn(part)}.")
                        if st.get("under") else ""))
            f = st["fine"]
            bits = []
            if "dir" in f:
                bits.append(("ряды расходятся " if ru else "rounds grow ") + ang_text(f["dir"], lang))
            if "front" in f:
                bits.append(("начало ряда смотрит " if ru else "round-start line faces ") + ang_text(f["front"], lang))
            if "shift" in f:
                bits.append((f"сдвиг вдоль детали {_mm(f['shift'], lang)}" if ru else
                             f"ring moved {_mm(f['shift'], lang)} along the piece"))
            s += _exact(bits, lang)
            L.append(s)
            continue
        fp = st["footprint"]
        of_ru = " " + _parent_text(st, lang, pn, "gen")
        of_en = " of the " + par_nom
        if ru:
            s = f"{n}. **{title} → {par_nom}**{cnt_ru}. Центр — {at}"
            if two and pair_on:
                s += (f" (описано для {pn(parent, 'gen')} на левом боку игрушки; на {pn(parent, 'acc')} справа "
                      "пришейте зеркально)")
            elif two and st.get("join"):
                s += " (описана деталь на левом боку игрушки, вторая привязана зеркально)"
            elif two:
                s += " (описана деталь на левом боку игрушки, вторую пришейте зеркально)"
            s += ". "
        else:
            s = f"{n}. **{title} → {par_nom}**{cnt_en}. Centre: {at}"
            if two and st.get("join"):
                s += " (the one on the toy's left is described; the other is joined as its mirror image)"
            elif two:
                s += " (the one on the toy's left is described; sew the other as its mirror image)"
            s += ". "
        if st["kind"] == "by_edge" and st.get("dish"):
            k = st.get("edge_stitches", 4)
            rr = st.get("rim_round", "")
            way_ru = f"к детали «{par_nom}»" if st.get("hugs") else "вперёд"
            way_en = f"toward the {par_nom}" if st.get("hugs") else "forward"
            s += (f"Поставьте «тарелочку» на бортик вогнутой стороной {way_ru} и пришейте нижней дугой бортика — "
                  f"≈ {k} п. ряда {rr}, захватывая и задний слой; шов — {_foot_text(fp, lang, of_ru)}." if ru else
                  f"Stand the dish on its rim, hollow side {way_en}, and sew it on by the lower arc of the rim — about "
                  f"{k} st of round {rr}, catching the back layer too; the seam covers {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "by_edge" and st.get("motif"):
            key, hangs = (st["motif"], st.get("sew", "base")), st.get("hangs")
            w_ru = MOTIF_SEW_RU.get(key, "верхним краем" if hangs else "нижним краем")
            w_en = MOTIF_SEW_EN.get(key, "the top of its edge" if hangs else "its lowest edge")
            s += (f"{'Подвесьте мотив к этому месту' if hangs else 'Поставьте мотив ребром'} и пришейте его {w_ru}; "
                  f"шов — {_foot_text(fp, lang, of_ru)}." if ru else
                  f"{'Hang the motif from this point' if hangs else 'Stand the motif on its edge'} and sew it on by {w_en}; "
                  f"the seam covers {_foot_text(fp, lang, of_en)}.")
            along = (st.get("fine") or {}).get("along")
            if along == "over":
                s += (" Ведите край поперёк детали, от одного бока до другого, серединой в этом месте: он огибает основу без "
                      "зазора и складок." if ru else
                      " Let the edge run across the piece from one side to the other, its middle at this place: it bends over the "
                      "base with no gap and no fold.")
            elif along:
                s += (" Ведите край точно по ряду, петля в петлю: он огибает основу без зазора и складок." if ru else
                      " Let the edge follow the round, stitch by stitch: it bends round the base with no gap and no fold.")
        elif st["kind"] == "by_edge":
            k = st.get("edge_stitches", 4)
            s += (f"Сложенную двойную деталь (два кружка, обвязанные вместе) поставьте ребром и пришейте только "
                  f"нижним краем — ≈ {k} п. края; шов — {_foot_text(fp, lang, of_ru)}." if ru else
                  f"Stand the joined double circle on its edge and sew it on by its bottom edge only — about {k} st "
                  f"of the edge; the seam covers {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "applique":
            if st.get("anchor") == "eyes":
                s += ("Центр детали — посередине между глазками (глазки проходят сквозь неё). " if ru else
                      "The piece is centred between the eyes (the eyes go through it). ")
            elif st.get("anchor") == "eye":
                s += ("Деталь кладётся вокруг глазка своей стороны. " if ru else
                      "The piece goes around the eye on its side. ")
            if st.get("under_eye") and st.get("anchor") != "eyes":
                s += "Ножка глазка проходит сквозь неё. " if ru else "The post of the eye goes through it. "
            if st.get("drape") and st.get("hang"):
                bname = part_name(st["hang_pid"], "ru" if ru else "en")
                hid_d = f"<!-- drape_ext hang 1 thick {float(st.get('thick') or 0):g} -->"
                s += (f"Это продолжение ободка: приложите верхний край (начальную цепочку) к нижнему краю детали "
                      f"«{bname}» спереди, серединой к центру переда, и пришейте петля в петлю по всей ширине "
                      f"края — без зазора. Мотив свободно свисает от ободка вниз и ложится по изгибу груди, не "
                      f"растягиваясь; уголки верхнего края не оттягивайте в стороны.{hid_d} " if ru else
                      f"It continues the band: hold its top edge (the foundation chain) against the lower front "
                      f"edge of the {bname.lower()}, its middle at the centre front, and sew stitch to stitch along "
                      f"the whole width of the edge — no gap. The motif hangs down from the band and lies along "
                      f"the curve of the chest without stretching; do not pull the corners of the top edge "
                      f"sideways.{hid_d} ")
                s += (f"Низ остаётся свободным (можно прихватить остриё одним стежком); место: "
                      f"{_foot_text(fp, lang, of_ru)}." if ru else
                      f"The rest stays free (tack the point with one stitch if you like); it covers "
                      f"{_foot_text(fp, lang, of_en)}.")
            elif st.get("drape"):
                hid_d = ""
                if st.get("drape_over") or st.get("thick"):
                    bits_d = []
                    if st.get("drape_over"):
                        bits_d.append("over 1")
                    if st.get("thick"):
                        bits_d.append(f"thick {_num(st['thick'], 'en')}")
                    hid_d = f"<!-- drape_ext {' '.join(bits_d)} -->"
                s += ("Накиньте мотив на изгиб детали, не растягивая: от центра ряды ложатся вокруг детали, острый "
                      f"край/середина — вдоль неё.{hid_d} " if ru else
                      "Drape it over the curve without stretching: from its centre the rows run around the piece "
                      f"and its length runs along it.{hid_d} ")
            if st.get("stiff"):
                s += ("Пришейте деталь только серединой, насквозь через все слои: она лежит ровно, края ни к чему не "
                      "пришиты." if ru else
                      "Sew it on by its middle only, through all its layers: it lies flat and its edges stay free.")
            elif not (st.get("drape") and st.get("hang")):
                s += (f"Пришейте {pn(part, 'acc')} плоско, по всему краю, потайным швом; место: "
                      f"{_foot_text(fp, lang, of_ru)}." if ru else
                      f"Sew it flat all round its edge; it covers {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "by_opening":
            sm = st.get("seam")
            if st.get("rim_arc"):
                ra = st["rim_arc"]
                hid = f"<!-- rim arc {_num(ra['az'][0], 'en')} {_num(ra['az'][1], 'en')} -->"
                s += (f"Пришейте только часть края отверстия — ≈ {ra['stitches']} п. из {st['opening']}, ту, что "
                      f"на готовой игрушке смотрит {DIR_RU[ra['faces']]}; остальной край оставьте свободным "
                      f"(получится открытый карман). Шов: {_foot_text(fp, lang, of_ru)}.{hid}" if ru else
                      f"Sew on only part of the opening's edge — about {ra['stitches']} of its {st['opening']} st, "
                      f"the part that faces {DIR_EN[ra['faces']]} on the finished toy; leave the rest of the edge "
                      f"free (an open pocket). The seam: {_foot_text(fp, lang, of_en)}.{hid}")
            elif sm:
                n_op = st["opening"]
                gen = _parent_text(st, lang, pn, "gen") if ru else par_nom
                line = (SEAMLINE_RU if ru else SEAMLINE_EN)[sm["line"]].format(gen=gen)
                rel = ""
                if sm["along_round"] is not None:
                    rel = ((", вдоль ряда" if sm["along_round"] else ", поперёк рядов") if ru else
                           (", along the round" if sm["along_round"] else ", across the rounds"))
                jn = st.get("join")
                if jn and ru:
                    s += (f"Сплющите отверстие ({n_op // 2} п. на {n_op - n_op // 2} п.) — деталь уже привязана в "
                          f"{jn['round']}-м ряду {gen} (шить не нужно): {jn['k']} п. этого ряда после {jn['st_start']}-й "
                          f"провязаны через обе стенки её края; шов идёт {line}{rel}: "
                          f"{_foot_text(fp, lang, of_ru)}.<!-- join crochet -->")
                elif jn:
                    s += (f"Flatten the opening ({n_op // 2} st against {n_op - n_op // 2} st) - it is already crocheted "
                          f"into round {jn['round']} of the {gen} (no sewing): {jn['k']} st of that round after stitch "
                          f"{jn['st_start']} went through both layers of its edge; the seam runs {line}{rel}: "
                          f"{_foot_text(fp, lang, of_en)}.<!-- join crochet -->")
                elif ru:
                    s += (f"Сплющите отверстие ({n_op // 2} п. на {n_op - n_op // 2} п.) и пришейте прямой линией "
                          f"{line}{rel}: {_foot_text(fp, lang, of_ru)}.")
                else:
                    s += (f"Flatten the opening ({n_op // 2} st against {n_op - n_op // 2} st) and sew it on in a "
                          f"straight line {line}{rel}: {_foot_text(fp, lang, of_en)}.")
            else:
                # a round seam is at least as wide as its opening's diameter (a steeply tilted piece made the
                # measured width 1-2 st for a 12-st opening)
                fp = dict(fp, stitches_across=max(fp["stitches_across"], int(round(st["opening"] / math.pi))))
                s += (f"Пришейте по кругу отверстия ({st['opening']} п.); шов занимает "
                      f"{_foot_text(fp, lang, of_ru)}." if ru else
                      f"Sew around the opening ({st['opening']} st); the seam covers {_foot_text(fp, lang, of_en)}.")
            if st.get("spoon") and st.get("join"):
                s += (" Ложечка — вогнутой стороной вперёд." if ru else " Keep the spoon hollow side forward.")
            elif st.get("spoon"):
                s += (" Держите ложечку вогнутой стороной вперёд; край отверстия ложится дугой по изгибу "
                      f"{_parent_text(st, lang, pn, 'gen')}, оба слоя пришиваются." if ru else
                      " Keep the spoon hollow side forward; the opening lies in a curve following the "
                      f"{par_nom}, both layers sewn down.")
            if st.get("seat") == "curve":
                s += (f" Посадите деталь глубоко, по изгибу {_parent_text(st, lang, pn, 'gen')}: примерно половина "
                      "края утапливается в поверхность, затем пришейте край по кругу." if ru else
                      f" Seat it deep, following the curve of the {par_nom}: let about half of the edge sink into "
                      "the surface, then sew the edge down all round.")
            elif st.get("seat") == "mid":
                s += (f" Посадите деталь неглубоко: до пришивания край касается {_parent_text(st, lang, pn, 'gen')} "
                      "только ближней точкой." if ru else
                      f" Seat it shallow: before you sew, the edge only touches the {par_nom} at its nearest point.")
        elif st["kind"] == "worn":
            a_, b_ = st["rest_rounds"]
            rows_ru = f"по {a_}-му ряду" if a_ == b_ else f"по рядам {a_}–{b_}"
            rows_en = f"along round {a_}" if a_ == b_ else f"along rounds {a_}-{b_}"
            gap = st.get("edge_gap_mm", 0)
            if ru:
                lean_ru = ""
                if st.get("lean"):
                    way_ru = {"back": "на затылок", "front": "на лоб", "left": "к левому боку игрушки",
                              "right": "к правому боку игрушки"}[st["lean"][1]]
                    lean_ru = (f"; деталь сдвинута {way_ru} примерно на {st['lean'][0]}°: с этой стороны её край "
                               "ниже, с противоположной — выше")
                if st.get("frill"):
                    lean_ru = ", край с резинкой — вокруг личика, рюша — перед ним"
                s += (f"Наденьте {pn(part, 'acc')} на {pn(parent, 'acc')}, как шапочку: кольцо амигуруми — над этой "
                      f"точкой" + lean_ru + (", вырез (непровязанные петли) — спереди" if st.get("opening") else "")
                      + (". Острую верхушку не набивайте: она мягкая и сама заваливается набок. " if st.get("floppy") else
                         ". Набивку не подкладывайте: деталь лежит прямо на основе. " if st.get("frill") else
                         f". Подложите под деталь набивку — {_pad_words(st, lang)}: деталь шире основы и сама держит форму. ")
                      + f"Пришейте её {rows_ru} {pn(part, 'gen')} — там, где она лежит на основе; место: "
                      f"{_foot_text(fp, lang, of_ru)}.")
                if gap >= 3 and not st.get("frill"):
                    s += (f" Нижний край не притягивайте: изнутри прихватите его к основе в 4–6 местах свободными "
                          f"стежками длиной ≈ {gap} мм, чтобы сохранилась форма.")
            else:
                lean_en = ""
                if st.get("lean"):
                    way_en = {"back": "back toward the nape", "front": "forward onto the forehead",
                              "left": "toward the toy's left", "right": "toward the toy's right"}[st["lean"][1]]
                    lean_en = (f"; it is pushed {way_en} by about {st['lean'][0]}°: its edge comes down lower on "
                               "that side and sits higher on the opposite one")
                if st.get("frill"):
                    lean_en = ", its ribbed edge round the face and its frill in front of that"
                s += (f"Put the {pn(part)} on the {par_nom} like a hat: its magic ring over this point" + lean_en
                      + (", the opening (the unworked stitches) at the front" if st.get("opening") else "")
                      + (". Leave its pointed top empty: it is soft and flops over by itself. " if st.get("floppy") else
                         f". Put no stuffing under it: it lies right on the {par_nom}. " if st.get("frill") else
                         f". Put stuffing under it - {_pad_words(st, lang)}: it is wider than the {par_nom} and keeps its "
                         "own shape. ")
                      + f"Sew it on {rows_en} of the {pn(part)}, where it rests on the {par_nom}; it covers "
                      f"{_foot_text(fp, lang, of_en)}.")
                if gap >= 3 and not st.get("frill"):
                    s += (f" Do not pull the lower edge in: tack it from the inside in 4-6 places with loose stitches "
                          f"about {gap} mm long so it keeps its shape.")
        elif st["kind"] == "across" and st.get("lies") and st.get("lies_round") is not None:
            r_ = _num(float(st["lies_round"]), lang)
            if ru:
                s += (f"Приложите деталь к этой точке нижней стороной ряда {r_} и пришейте, не сминая; место касания — "
                      f"{_foot_text(fp, lang, of_ru)}.")
            else:
                s += (f"Set the piece on this point by the underside of its round {r_} and sew it on, keeping its shape; "
                      f"it touches {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "across" and st.get("lies") and st["pose"] != "lies":
            if ru:
                s += (f"{SIDE_POSE_RU[st['pose']]}, и пришейте там, где она касается, не сминая; место касания — "
                      f"{_foot_text(fp, lang, of_ru)}.")
            else:
                s += (f"{SIDE_POSE_EN[st['pose']]}, and sew it on where it touches, keeping its shape; it touches "
                      f"{_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "across" and st.get("lies"):
            if ru:
                s += (f"Положите деталь на эту точку серединой нижней стороны и пришейте её снизу, не сминая; место "
                      f"касания — {_foot_text(fp, lang, of_ru)}.")
            else:
                s += (f"Lay the piece on this point by the middle of its underside and sew it on from below, keeping "
                      f"its shape; it touches {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "across":
            k_ = st["knot_round"]
            if ru:
                s += (f"Туго обмотайте хвостом нити самый узкий ряд в середине (Р{k_}) 6–8 раз — это узелок банта, "
                      f"по бокам от него — две пухлые петли. Положите бант узелком на эту точку, петлями поперёк "
                      f"{pn(parent, 'gen')} (из стороны в сторону), плоской стороной вперёд; пришейте узелок и "
                      f"прихватите низ каждой петли к {pn(parent, 'dat')}, чтобы петли лежали на ней, а не висели в "
                      f"воздухе; место касания — {_foot_text(fp, lang, of_ru)}.")
            else:
                s += (f"Wrap the yarn tail tightly round the narrowest middle round (R{k_}) 6-8 times: the bow's "
                      f"knot, with a plump loop either side. Lay the bow by its knot on this point, its loops running "
                      f"across the {par_nom} (side to side), flat side to the front; sew the knot on and tack the "
                      f"underside of each loop to the {par_nom} so the loops lie on it instead of standing in the "
                      f"air; it touches {_foot_text(fp, lang, of_en)}.")
        elif st["kind"] == "closed_end":
            s += (f"Пришейте деталь закрытым концом (последними рядами); место касания — "
                  f"{_foot_text(fp, lang, of_ru)}." if ru else
                  f"Sew the piece on by its closed end (last rounds); it touches {_foot_text(fp, lang, of_en)}.")
        else:
            s += (f"Пришейте деталь её началом (стороной кольца амигуруми); место касания — "
                  f"{_foot_text(fp, lang, of_ru)}." if ru else
                  f"Sew the piece on by its start (the magic ring side); it touches {_foot_text(fp, lang, of_en)}.")
        if dirt and st["kind"] != "applique" and not st.get("dish"):
            s += (f" Направление: {dirt}." if ru else f" It points {dirt}.")
        if st.get("holds"):
            s += (f" Свободный конец приложите сбоку к {pn(st['holds'], 'dat')} и прихватите 2–3 стежками." if ru else
                  f" Lay its free end on the side of the {pn(st['holds']).lower()} and catch it there with 2–3 stitches.")
        s += fine_text(st, lang)
        L.append(s)
    return _group_repeats(L, model, lang)


GROUP_MIN = 5          # this many consecutive steps of one piece on one parent become one written step


def _hide_line(s):
    """A step line kept for the exact rebuild only: one comment line, its own comments escaped."""
    return "<!-- step: " + s.replace("<!--", "<!~~").replace("-->", "~~>") + " -->"


def _group_repeats(L, model, lang):
    """Many copies of one small piece sewn on one parent (bobbles, spikes, spots, toe beans) are one step for the
    crocheter - how many, where - instead of dozens of numbered steps with angles. The original steps stay below it
    as hidden lines for the exact rebuild (reverse.py reads them); the visible steps are numbered again."""
    steps = model["assembly"]
    if len(L) != len(steps):
        return L
    ru = lang == "ru"
    out, i = [], 0
    while i < len(L):
        st = steps[i]
        key = (st["part"], st.get("on"), st["kind"])
        j = i
        while j + 1 < len(L) and st["kind"] != "root" and (
                steps[j + 1]["part"], steps[j + 1].get("on"), steps[j + 1]["kind"]) == key:
            j += 1
        if j - i + 1 < GROUP_MIN:
            out.extend(L[i:j + 1])
            i = j + 1
            continue
        grp = steps[i:j + 1]
        count = sum(2 if s["mirror"] else 1 for s in grp)
        rr = []
        for s in grp:
            at = s.get("at") or {}
            rr += list(at.get("between", [])) or ([at["round"]] if "round" in at else [])
        both = any(s["mirror"] for s in grp) or {(s.get("at") or {}).get("side") for s in grp} >= {"left", "right"}
        part, parent = st["part"], st.get("on")
        name = part_name(part, lang, "nom", True)
        where = (f"ряды {min(rr)}–{max(rr)} {part_name(parent, lang, 'gen')}" if ru else
                 f"rounds {min(rr)}–{max(rr)} of the {part_name(parent, lang)}") if rr else ""
        if ru:
            vis = (f"**{name} → {part_name(parent, lang)}** — {count} шт. Расставьте детали булавками по "
                   f"{part_name(parent, lang, 'dat')}" + (f" ({where})" if where else "")
                   + (", с обеих сторон симметрично" if both else "")
                   + ", сверяясь с картинкой готовой игрушки, затем пришейте по одной.")
        else:
            vis = (f"**{name} → {part_name(parent, lang)}** — {count} pieces. Pin them over the "
                   f"{part_name(parent, lang)}" + (f" ({where})" if where else "")
                   + (", symmetrically on both sides" if both else "")
                   + ", checking against the picture of the finished toy, then sew them on one by one.")
        # how to sew each one: the first copy's own step as the worked example (without its number and title)
        ex = re.sub(r"<!--.*?-->", "", L[i])
        ex = re.sub(r"^\d+\.\s+\*\*.+?\*\*\s*", "", ex).strip().lstrip(".").strip()
        if ex:
            vis += (" Как пришить каждую — на примере первой: " if ru else " How to sew each - the first one as the example: ") + ex
        out.append(vis + " <!-- grouped -->")
        out.extend(_hide_line(x) for x in L[i:j + 1])
        i = j + 1
    # number the visible steps again (hidden lines keep their own numbers; the reader does not use them)
    k = 0
    for idx, s in enumerate(out):
        if s.startswith("<!-- step:"):
            continue
        k += 1
        out[idx] = re.sub(r"^\d+\.\s", "", s) if re.match(r"^\d+\.\s", s) else s
        out[idx] = f"{k}. " + out[idx]
    return out


def _pair_note(it, lang, count=True):
    """' (2 шт., симметрично: описана левая сторона, правую — зеркально)' for mirrored face items."""
    if not it["pair"]:
        return ""
    if it.get("on_pair"):
        if lang == "ru":
            g = _G[_g(it["on"])]
            left = ru_decline(QUAL_RU["left"][g] + " " + part_name(it["on"], "ru"), "gen")
            right = ru_decline(QUAL_RU["right"][g], "prep")
            return ((" (2 шт.: " if count else " (") + f"на {_each_ru(it['on'])}; описано для {left}, на {right} — "
                    "зеркально)")
        return ((" (2 шт.: " if count else " (") + f"на {_each_ru(it['on'])}; описано для левой, на правой — зеркально)"
                if lang == "ru" else
                (" (2: " if count else " (") + f"one on each {part_name(it['on'], 'en')}; the left one is described, "
                "the right is its mirror)")
    return ((" (2 шт., симметрично: " if count else " (симметрично: ")
            + "описана сторона на левом боку игрушки, на правом — зеркально)" if lang == "ru"
            else (" (2, symmetric: " if count else " (symmetric: ")
            + "the toy's left side is described, the right is its mirror image)")


def _curl_ref(it, lang):
    """Short pointer in a curled fringe item to the curling instructions given once at the end of 'Face'; a
    brushed fringe says how to brush it."""
    curl = float(it.get("curl", 0) or 0)
    if float(it.get("brushed", 0) or 0) > 0:
        if lang == "ru":
            return (" Затем раскрутите каждую прядь на отдельные нити и расчешите щёткой-пуходёркой (для шерсти "
                    "питомцев) от узла к кончикам, пока пряди не станут пушистыми; подровняйте ножницами по форме.")
        return (" Then untwist each strand into its plies and brush it with a slicker (pet) brush from the knot to "
                "the tips until it is fluffy; trim to shape with scissors.")
    if curl <= 0:
        return ""
    if lang == "ru":
        return (" Пряди завейте (как — в последнем пункте раздела)." if curl >= 90 else
                " Пряди слегка распушите волной (как — в последнем пункте раздела).")
    return (" Curl the strands (see the last item of this section)." if curl >= 90 else
            " Give the strands a soft wave (see the last item of this section).")


LAID = {"left": ("уложите их влево (от игрушки)", "lay them to the toy's left"),
        "right": ("уложите их вправо (от игрушки)", "lay them to the toy's right"),
        "front": ("уложите их вперёд", "lay them forward"), "back": ("уложите их назад", "lay them back")}


def _ringlet_text(it, where, cols, lang):
    """Crocheted curls (toy._ringlets): how one is worked, how many in which colours, where they go."""
    ru = lang == "ru"
    n, ch = int(it.get("count", 6)), it["chains"]
    long, wide = _num(it.get("length_mm", 30), lang), _num(it["ringlet"], lang)
    named = ", ".join(colour_word(c, lang) for c in cols)
    line = (" → " if ru else " -> ").join(pos_text(p, lang) for p in it.get("points", []))
    laid = LAID.get(it.get("fall"))
    if ru:
        return (f"- **Локоны** {where}: свяжите {n} (цвет{'а по очереди' if len(cols) > 1 else ''}: {named}). Один локон: "
                f"{ch + 1} цеп. п., затем по 2 сбн во вторую петлю от крючка и в каждую до конца. Полоска сама скручивается "
                f"спиралью, помогите ей пальцами: локон ≈ {long} мм в длину и {wide} мм в толщину. Пришейте их одним концом вдоль "
                f"линии: {line}, равномерно" + (f", и {laid[0]}." if laid else "."))
    return (f"- **Curls** {where}: make {n} ({'in turn in ' if len(cols) > 1 else 'in '}{named}). One curl: ch {ch + 1}, then 2 sc "
            f"in the second ch from the hook and in each ch to the end. The strip rolls up into a spiral by itself, help it with "
            f"your fingers: a curl about {long} mm long and {wide} mm across. Sew them on by one end along a line: {line}, evenly spaced"
            + (f", and {laid[1]}." if laid else "."))


def _curl_text(it, lang, cow):
    ru = lang == "ru"
    curl = float(it.get("curl", 0) or 0)
    if curl <= 0:
        return ""
    if curl >= 90:
        s = (" Завитки: до привязывания плотно намотайте отрезки спиралью на спицу или деревянную шпажку Ø 3–4 мм, "
             "закрепите концы скотчем, смочите водой (или подержите над паром утюга, не касаясь пряжи) и дайте "
             "полностью высохнуть на спице; снимите — пряди останутся пружинками. Для пушистых волн вместо этого "
             "раскрутите каждую прядь на отдельные нити и слегка расчешите." if ru else
             " Curls: before knotting, wrap the pieces tightly in a spiral around a knitting needle or a wooden skewer "
             "(3–4 mm), tape the ends, dampen (or steam with an iron held above, not touching) and let them dry "
             "completely on the needle; slide them off and they stay curly. For fluffy waves instead, untwist each "
             "strand into its plies and brush lightly.")
    else:
        s = (" Лёгкая волна: раскрутите каждую прядь на отдельные нити и слегка расчешите." if ru else
             " Soft waves: untwist each strand into its plies and brush lightly.")
    if cow:
        s += (" Примечание: вместо привязанных прядей чёлку можно связать прямо по рядам вытянутыми петлями "
              "(петельчатыми столбиками) — это вариант, в счёт петель схемы он не входит." if ru else
              " Note: instead of knotted strands the fringe can be worked as loop stitches along the rounds — an "
              "alternative that is not part of this pattern's stitch counts.")
    return s


def _button_facts(f):
    """Size, holes and material of a button (toy._button has the same defaults)."""
    size = float(f.get("size_mm", 8.0))
    return {"size_mm": size, "holes": 4 if int(f.get("holes", 4 if size >= 7.0 else 2)) == 4 else 2,
            "material": "wood" if f.get("material") == "wood" else "plastic",
            "colour": f.get("colour", "wood" if f.get("material") == "wood" else "white")}


def _hx(c, model_hex):
    h = (model_hex or {}).get(c)
    return f" `{h}`" if h else ""


def _face_extra(it, lang, hexes=None):
    """' Exact: thread 1.1 mm thick; raised 0.9 mm.' — the sizes that decide how a face detail looks."""
    ru = lang == "ru"
    t = it["type"]
    b = []
    if t in ("safety_eye", "eye"):
        if "sink" in it:
            b.append(f"утоплен на {int(round(100 * it['sink']))} %" if ru else f"sunk {int(round(100 * it['sink']))} %")
        if "sculpt_mm" in it and float(it["sculpt_mm"]) > 0:
            b.append(f"утяжка глазниц {_num(it['sculpt_mm'], lang)} мм" if ru else
                     f"eye-socket needle sculpting {_num(it['sculpt_mm'], lang)} mm")
        if "aspect" in it:
            b.append(f"вытянутость {_num(it['aspect'], lang)}" if ru else f"aspect {_num(it['aspect'], lang)}")
        if "iris" in it:
            b.append(f"радужка {colour_word(it['iris'], lang)}{_hx(it['iris'], hexes)}" if ru else
                     f"iris {it['iris']}{_hx(it['iris'], hexes)}")
        if "pupil" in it:
            b.append(f"зрачок {int(round(100 * it['pupil']))} %" if ru else f"pupil {int(round(100 * it['pupil']))} %")
        if float(it.get("white_mm", 0) or 0) > 0:
            # an eye white is a part the maker cuts: a felt disc on the eye's post, under the bead
            o = it.get("white_at") or [0, 0]
            ox, oy = float(o[0]), float(o[1])
            if ox or oy:
                where = (f"сдвиг {_num(abs(ox), lang)} мм {'наружу' if ox >= 0 else 'к середине'} и "
                         f"{_num(abs(oy), lang)} мм {'вверх' if oy >= 0 else 'вниз'}" if ru else
                         f"shifted {_num(abs(ox), lang)} mm {'out' if ox >= 0 else 'in'} and "
                         f"{_num(abs(oy), lang)} mm {'up' if oy >= 0 else 'down'}")
            else:
                where = "ровно по центру" if ru else "centred"
            b.append(f"белок: кружок белого фетра {_num(it['white_mm'], lang)} мм под глазком, надет на ножку, {where}"
                     if ru else
                     f"eye white: a white felt disc {_num(it['white_mm'], lang)} mm under the eye, on its post, {where}")
        if int(it.get("glints", 1) or 1) >= 2:
            b.append("бликов 2" if ru else "glints 2")
        if it.get("lift_mm"):
            b.append(f"приподнято на {_num(it['lift_mm'], lang)} мм" if ru else f"raised {_num(it['lift_mm'], lang)} mm")
        if it.get("colour", "black") != "black":
            b.append(f"цвет {colour_word(it['colour'], lang)}{_hx(it['colour'], hexes)}" if ru else
                     f"colour {it['colour']}{_hx(it['colour'], hexes)}")
    elif t == "safety_nose":
        if it.get("colour", "black") != "black":
            b.append(f"цвет {colour_word(it['colour'], lang)}{_hx(it['colour'], hexes)}" if ru else
                     f"colour {it['colour']}{_hx(it['colour'], hexes)}")
    elif t in ("stitch", "embroidery", "line", "satin", "strap"):
        if "thickness_mm" in it:
            b.append(f"нить {_num(it['thickness_mm'], lang)} мм" if ru else f"thread {_num(it['thickness_mm'], lang)} mm thick")
        if "strands" in it:
            b.append(f"{it['strands']} стежков" if ru else f"{it['strands']} strands")
        if "lift_mm" in it:
            b.append(f"приподнято на {_num(it['lift_mm'], lang)} мм" if ru else f"raised {_num(it['lift_mm'], lang)} mm")
    elif t == "button":
        if "rotate" in it:
            b.append(f"повёрнута на {_num(it['rotate'], lang)}°" if ru else f"turned {_num(it['rotate'], lang)}°")
        if "lift_mm" in it:
            b.append(f"приподнято на {_num(it['lift_mm'], lang)} мм" if ru else f"raised {_num(it['lift_mm'], lang)} mm")
    elif t == "blush":
        b.append(f"цвет {colour_word(it.get('colour', 'pink'), lang)}" if ru else f"colour {it.get('colour', 'pink')}")
        if "strength" in it:
            b.append(f"интенсивность {int(round(100 * it['strength']))} %" if ru else
                     f"strength {int(round(100 * it['strength']))} %")
    elif t == "fringe":
        for k, ru_w in (("droop", "провис"), ("spread", "разброс")):
            if k in it:
                b.append(f"{ru_w} {int(round(100 * it[k]))} %" if ru else f"{k} {int(round(100 * it[k]))} %")
        if "curl" in it:
            b.append(f"завиток {_num(it['curl'], lang)}°" if ru else f"curl {_num(it['curl'], lang)}°")
        if "seed" in it:
            b.append(f"вариант {it['seed']}" if ru else f"seed {it['seed']}")
        if "doubled" in it:
            b.append(("пряди сложены вдвое" if it["doubled"] else "одиночные пряди") if ru else
                     ("doubled" if it["doubled"] else "single strands"))
        if it.get("brushed"):
            b.append(f"расчёсано {int(round(100 * float(it['brushed'])))} %" if ru else
                     f"brushed {int(round(100 * float(it['brushed'])))} %")
        if it.get("edge"):
            b.append("в свободный край детали" if ru else "on the free edge")
    if not b:
        return ""
    # colours are for the person too; everything else (sink %, mm, strands) only for the exact rebuild
    shown = [x for x in b if x.startswith(("цвет", "радужка", "утяжка", "белок", "бликов", "colour", "iris", "eye-socket",
                                           "eye white", "glints"))]
    vis = (" " + "; ".join(shown).capitalize() + ".") if shown else ""
    return vis + _exact(b, lang, "Exact")


def _covers_eye(face, f, host):
    """A felt or satin shape that an eye sits on (a mask or eye patch): the maker fixes the eye through it."""
    try:
        P0 = np.asarray(host.point(float(f["at"]["round"]), float(f["at"].get("az", 0.0)))[0], float)
    except Exception:       # noqa: BLE001 - a note, not geometry the pattern depends on
        return False
    if f["type"] == "satin":
        reach = min(float(f.get(k, 0.0)) for k in ("width_mm", "height_mm")) / 2.0
    else:
        sz = f.get("size_mm", [10, 7])
        reach = max(sz) / 2.0 if not np.isscalar(sz) else float(sz) / 2.0
    return any(np.linalg.norm(P - P0) < reach for P in _eye_points(face, host))


def _eye_points(face, host):
    """Where the safety eyes of a piece go in."""
    return [np.asarray(host.point(float(e["at"]["round"]), az)[0], float) for e, hosts, _ in face
            if e.get("type") in ("safety_eye", "eye") and "at" in e and host in hosts
            for az in {float(e["at"].get("az", 0.0)), -float(e["at"].get("az", 0.0))}]


def _face(model, lang):
    ru = lang == "ru"
    L = []
    cow = "cow" in (model.get("name", "") + " " + model.get("title", "")).lower()
    curled = [it for it in model["face"] if it["type"] == "fringe" and float(it.get("curl", 0) or 0) > 0
              and not float(it.get("brushed", 0) or 0) > 0]
    marks = []
    for it in model["face"]:
        marks.append((len(L), it))
        host_name = part_name(it["on"], lang, "prep") if ru else part_name(it["on"], lang)
        if it.get("on_side"):              # one copy of a pair: say which (two eyeballs, two cheeks)
            sd = "left" if it["on_side"] == "L" else "right"
            host_name = (ru_decline(QUAL_RU[sd][_G[_g(it["on"])]] + " " + part_name(it["on"], "ru"), "prep") if ru
                         else f"{sd} {host_name}")
        q_ = _copy_label(qualifier(it["on_inst"], it["on"], lang), it.get("on_no"), lang) if it.get("on_inst") else ""
        if q_:
            host_name = (ru_decline(q_ + " " + part_name(it["on"], "ru"), "prep") if ru
                         else f"{q_} {part_name(it['on'], lang)}")
        host = ("на " + host_name) if ru else ("on the " + host_name)
        t = it["type"]
        pair = _pair_note(it, lang)
        if t == "fringe":
            cols = it.get("colours") or [it.get("colour", "black")]
            cn = ", ".join(colour_word(c, lang) for c in cols)
            n_ = it.get("count", 12); L_ = it.get("length_mm", 20)
            pts = it.get("points", [])
            if it.get("ringlet"):
                L.append(_ringlet_text(it, f"({host}){pair}", cols, lang))
                continue
            rr = [p.get("round", (p.get("between") or [0])[0]) for p in pts]
            region = it.get("region", "mixed")
            if region == "front" and rr and max(rr) - min(rr) <= 3:
                nm = "Чёлка" if ru else "Fringe"
            elif region == "back":
                nm = "Грива" if ru else "Mane"
            else:
                nm = "Пряди (грива)" if ru else "Strands (mane)"
            if ru:
                L.append(f"- **{nm}** ({host}){pair}: нарежьте {n_} {_plural_ru(n_, 'отрезок', 'отрезка', 'отрезков')} "
                         f"пряжи (цвет: {cn}) длиной ≈ {2 * L_ + 20:.0f} мм; сложите каждый пополам и привяжите "
                         "узлом «бычий узел» (крючком протяните петлю под петлёй вязания, концы — в неё) вдоль линии "
                         + " → ".join(pos_text(p, lang) for p in pts) +
                         f", равномерно. Подстригите до ≈ {L_:.0f} мм." + _curl_ref(it, lang))
            else:
                L.append(f"- **{nm}** ({host}){pair}: cut {n_} pieces of yarn ({cn}) about {2 * L_ + 20:.0f} mm long; "
                         "fold each in half and attach with a lark's head knot (pull through a stitch with the hook) along "
                         + " -> ".join(pos_text(p, lang) for p in pts) +
                         f", evenly spaced. Trim to about {L_:.0f} mm." + _curl_ref(it, lang))
            continue
        if t == "pompom":
            D_ = float(it.get("size_mm", 35))
            ex = [f"{it['count']} strands" if "count" in it else "", f"seed {it['seed']}" if "seed" in it else ""]
            ex = [x for x in ex if x]
            if ru:
                L.append(f"- **Помпон** ({host}){pair}: пряжей цвета «{colour_word(it['colour'], lang)}» намотайте "
                         f"≈ {it.get('wraps', 80)} витков на помпонницу (или два картонных кольца) диаметром "
                         f"{_num(D_ / 10, lang)} см, крепко завяжите посередине, разрежьте петли и подстригите в "
                         f"шар ≈ {_num(D_ / 10, lang)} см. Пришейте его за завязку: {pos_text(it['at'], lang)}."
                         + (f" Притяните завязку туго через макушку, чтобы помпон утонул в ней на ≈ "
                            f"{_num(float(it['sink']), lang)} мм." if float(it.get("sink") or 0) >= 1 else "")
                         + _exact(ex, lang, "Exact"))
            else:
                L.append(f"- **Pompom** ({host}){pair}: with {colour_word(it['colour'], 'en')}, wind about "
                         f"{it.get('wraps', 80)} turns round a {_num(D_ / 10, lang)} cm pompom maker (or two card "
                         f"rings), tie tightly in the middle, cut the loops and trim to a ball about "
                         f"{_num(D_, lang)} mm across. Sew it on by the tie: {pos_text(it['at'], lang)}."
                         + (f" Pull the tie tight through the crown so the pompom sinks about "
                            f"{_num(float(it['sink']), lang)} mm into it." if float(it.get("sink") or 0) >= 1 else "")
                         + _exact(ex, lang, "Exact"))
            continue
        if t == "strap":
            col = yarn_ru(it["colour"]) if ru else colour_word(it["colour"], "en")
            path = " → ".join("(" + pos_text(p, lang) + ")" for p in it["points"])
            what = it.get("name_ru") or "Лямка" if ru else "Strap" + (f", {it['name_en']}" if it.get("name_en") else "")
            if ru:
                if it.get("rows"):
                    L.append(f"- **{what}** ({host}){pair}: {col} провяжите цепочку из {it['chains'] + 1} цеп. п. "
                             f"(≈ {_num(it['length_mm'] / 10, lang)} см) и {it['rows']} ряд(а) сбн в поворотных рядах "
                             f"(полоска ≈ {_num(it['width_mm'], lang)} мм). Пришейте плашмя вдоль линии {path}, "
                             f"по обоим краям.")
                else:
                    firm = "чтобы она была плотнее," if it.get("name_ru") else "для более плотной лямки"
                    L.append(f"- **{what}** ({host}){pair}: {col} провяжите цепочку из {it['chains']} цеп. п. "
                             f"(≈ {_num(it['length_mm'] / 10, lang)} см); {firm} вернитесь по ней сс. "
                             f"Пришейте вдоль линии {path}, прихватывая цепочку через каждые 2–3 петли.")
            elif it.get("rows"):
                L.append(f"- **{what}** ({host}){pair}: with {col}, ch {it['chains'] + 1} (≈ {_num(it['length_mm'] / 10, lang)} "
                         f"cm), then work {it['rows']} row(s) of sc, turning (a strip ≈ {_num(it['width_mm'], lang)} mm "
                         f"wide). Sew it flat along {path}, along both edges.")
            else:
                L.append(f"- **{what}** ({host}){pair}: with {col}, ch {it['chains']} (≈ {_num(it['length_mm'] / 10, lang)} "
                         f"cm); for a firmer strap sl st back along it. Sew it along {path}, catching it every 2–3 ch.")
            continue
        if t in ("safety_eye", "eye"):
            size = _eye_size_text(it.get("size_mm", 9), lang)
            if it["pair"] and not it.get("on_pair"):
                a = it["at"]
                rr = (f"между {a['between'][0]} и {a['between'][1]} рядами" if "between" in a
                      else f"в {a['round']}-м ряду") if ru else (
                    f"between rounds {a['between'][0]} and {a['between'][1]}" if "between" in a
                    else f"in round {a['round']}")
                line = (LINE_RU if ru else LINE_EN)[a["from"]]
                # the exact round and offset for the reverse reader (the text says whole rounds / ~stitches)
                ex = f" <!-- eyes exact: rnd {_num(float(a.get('exact_round', 0)), 'en', 3)} st {_num(a['stitches'], 'en', 2)} -->"
                hl_ru = " с бликом" if it.get("highlight") else ""
                hl_en = " with a printed glint" if it.get("highlight") else ""
                if ru:
                    L.append(f"- **Глазки**{hl_ru} {size} мм ({host}): {rr}, на расстоянии {it['apart']} п. друг от друга "
                             f"(считайте по {a['count_round']}-му ряду: по ~{_num(a['stitches'], lang)} п. в каждую "
                             f"сторону от {line}).{ex}")
                else:
                    L.append(f"- **Safety eyes**{hl_en} {size} mm ({host}): {rr}, {it['apart']} st apart (count along "
                             f"round {a['count_round']}: about {_num(a['stitches'], lang)} st each side of the "
                             f"{line}).{ex}")
            else:
                hl_ru = " с бликом" if it.get("highlight") else ""
                hl_en = " with a printed glint" if it.get("highlight") else ""
                L.append((f"- **Глазок**{hl_ru} {size} мм ({host}){pair}: {pos_text(it['at'], lang)}." if ru else
                          f"- **Safety eye**{hl_en} {size} mm ({host}){pair}: {pos_text(it['at'], lang)}."))
        elif t == "safety_nose":
            size = it.get("size_mm", 10)
            sz = f"{_num(size[0], lang)}×{_num(size[1], lang)}" if isinstance(size, list) else _num(size, lang)
            shp = it.get("shape", "oval")
            if ru:
                shp_ru = {"oval": "овальный", "triangle": "треугольный"}.get(shp, "")
                L.append(f"- **Носик** {shp_ru} {sz} мм ({host}){pair}: {pos_text(it['at'], lang)}.")
            else:
                L.append(f"- **Safety nose**, {shp}, {sz} mm ({host}){pair}: {pos_text(it['at'], lang)}.")
        elif t in ("stitch", "embroidery", "line"):
            pts = it["points"]
            col = yarn_ru(it["colour"]) if ru else colour_word(it["colour"], "en")
            path = (" → ".join("(" + pos_text(p, lang) + ")" for p in pts))
            if it.get("role") == "closed_eye":
                two = it["pair"]
                L.append(f"- **{'Закрытые глазки' if two else 'Закрытый глазок'}** ({host}){pair}: {col}, мелкими стежками по дуге: "
                         f"{path}." if ru else
                         f"- **Closed eye{'s' if two else ''}** in {col} thread ({host}){pair}, small stitches along the arc: {path}.")
            elif ru:
                L.append(f"- **Вышивка** ({host}){pair}: {col}, прямыми стежками по точкам: {path}.")
            else:
                L.append(f"- **Embroidery** in {col} thread ({host}){pair}, straight stitches through: {path}.")
        elif t == "satin":
            shp = it.get("shape", "triangle")
            if "width_mm" in it:
                wtxt = (f"шириной ≈ {_num(it['width_mm'], lang)} мм" if ru else f"about {_num(it['width_mm'], lang)} mm wide")
            else:
                w = it.get("width_st", 3)
                wtxt = (f"шириной {w} п." if ru else f"{w} st wide")
            if "height_mm" in it:
                htxt = (f"высотой ≈ {_num(it['height_mm'], lang)} мм" if ru else f"{_num(it['height_mm'], lang)} mm tall")
            else:
                h = it.get("height_rounds", 2)
                htxt = (f"высотой {h} {_plural_ru(h, 'ряд', 'ряда', 'рядов')}" if ru else
                        f"{h} round{'' if h == 1 else 's'} tall")
            rot = float(it.get("rotate", 0) or 0)
            rtxt = ""
            if abs(rot) >= 1:
                rtxt = ((f", повернув фигуру на {_num(abs(rot), lang, 0)}° "
                         + ("по часовой стрелке" if rot > 0 else "против часовой стрелки")
                         + " (если смотреть на эту поверхность)") if ru else
                        (f", turned {_num(abs(rot), lang, 0)}° " + ("clockwise" if rot > 0 else "anticlockwise")
                         + " (looking at that surface)"))
            col = yarn_ru(it["colour"]) if ru else colour_word(it["colour"], "en")
            off = it.get("offset_mm") or [0, 0]
            otxt = ""
            if abs(off[0]) >= 0.3 or abs(off[1]) >= 0.3:
                bits = []
                if abs(off[0]) >= 0.3:
                    bits.append((f"на {_num(abs(off[0]), lang)} мм " + ("правее" if off[0] > 0 else "левее")) if ru else
                                (f"{_num(abs(off[0]), lang)} mm to the " + ("right" if off[0] > 0 else "left")))
                if abs(off[1]) >= 0.3:
                    bits.append((f"на {_num(abs(off[1]), lang)} мм " + ("выше" if off[1] > 0 else "ниже")) if ru else
                                (f"{_num(abs(off[1]), lang)} mm " + ("up" if off[1] > 0 else "down")))
                otxt = ((" и ".join(bits) + " (если смотреть игрушке в лицо)") if ru else
                        (" and ".join(bits) + " (looking at the toy's face)"))
            role = it.get("role")
            is_nose = role == "nose"
            if role == "eye":
                ttl_ru, ttl_en = "Глазки вышивкой", "Embroidered eyes"
            elif role == "glint":
                ttl_ru, ttl_en = "Блик на глазке", "Eye glint"
            elif role == "rim":
                ttl_ru, ttl_en = "Ободок глазка", "Eye rim"
            else:
                ttl_ru, ttl_en = "Вышивка гладью", "Satin stitch"
            if ru:
                shp_ru = {"triangle": "треугольник", "oval": "овал", "heart": "сердечко",
                          "rounded_triangle": "скруглённый треугольник вершиной вниз", "soft_oval": "мягкий овал",
                          "wedge": "клин остриём вниз"}.get(shp, "овал")
                where = (f"центр — {pos_text(it['at'], lang)}" + (f", затем сместите {otxt}" if otxt else ""))
                laid = ("горизонтальными стежками" if not is_nose else "вертикальными стежками вплотную от верхнего края вниз"
                        + (", к вершине теснее, затем один длинный стежок вдоль верхнего края" if shp == "rounded_triangle" else ""))
                over = (" поверх уже вышитого глазка" if role == "glint" else
                        " до того, как вставите глазок (он ляжет поверх)," if it.get("under_eye") else
                        " поверх уже вышитого пятна" if role == "rim" else
                        " в несколько слоёв, чтобы гладь выступала" if it.get("lift_mm") else
                        " поверх 2–3 настилочных стежков (носик — пухлая подушечка со скруглёнными углами)" if is_nose else "")
                L.append(f"- **{ttl_ru}** ({host}){pair}: {col}{over} — {shp_ru} {wtxt} и {htxt}, "
                         f"{laid}{rtxt}; {where}.")
            else:
                where = f"centred {pos_text(it['at'], lang)}" + (f", then moved {otxt}" if otxt else "")
                laid = ("horizontal stitches" if not is_nose else "upright stitches side by side from the top edge down"
                        + (", closer together at the point, then one long stitch across the top" if shp == "rounded_triangle" else ""))
                over = (" over the embroidered eye" if role == "glint" else
                        " before the eye goes in (it sits on top)" if it.get("under_eye") else
                        " over the embroidered patch" if role == "rim" else
                        " in several layers so it stands out" if it.get("lift_mm") else
                        " over 2-3 padding stitches (the nose is a plump cushion with round corners)" if is_nose else "")
                shp_en = {"rounded_triangle": "a rounded triangle (point down)", "soft_oval": "a soft oval", "oval": "an oval",
                          "wedge": "a wedge (point down)"}.get(shp, f"a {shp}")
                L.append(f"- **{ttl_en}** ({host}){pair}: in {col} thread{over}, {shp_en} {wtxt} and {htxt}, "
                         f"{laid}{rtxt}; {where}.")
        elif t == "blush":
            s = it.get("size_mm", 8)
            oval = isinstance(s, (list, tuple)) and float(s[0]) != float(s[1])
            s = s if oval or not isinstance(s, (list, tuple)) else s[0]
            if ru:
                pr = ", с обеих сторон симметрично" if it["pair"] else ""
                stxt = (f"{_num(s[0], lang)} мм в ширину и {_num(s[1], lang)} мм в высоту (овал)" if oval
                        else f"{_num(s, lang)} мм")
                L.append(f"- **Румянец** ≈ {stxt} сухой пастелью/румянами ({host}{pr}): "
                         f"{pos_text(it['at'], lang)}.")
            else:
                pr = ", both sides" if it["pair"] else ""
                stxt = (f"{_num(s[0], lang)} mm wide and {_num(s[1], lang)} mm tall" if oval
                        else f"{_num(s, lang)} mm")
                L.append(f"- **Blush** about {stxt}, dry pastel or blush ({host}{pr}): "
                         f"{pos_text(it['at'], lang)}.")
        elif t == "button":
            four, wood = it["holes"] == 4, it["material"] == "wood"
            col = colour_word(it["colour"], lang)
            thr = it.get("thread")
            if ru:
                how = "крест-накрест" if four else "прямым стежком"
                own = f"нитками цвета «{colour_word(thr, lang)}»" if thr else "нитками"
                L.append(f"- **Пуговица** ({host}){pair}: Ø {_num(it['size_mm'], lang)} мм, "
                         f"{it['holes']} {'дырочки' if it['holes'] < 5 else 'дырочек'}, цвет: {col}"
                         f"{', деревянная' if wood else ''}; пришейте {how} {own}: {pos_text(it['at'], lang)}.")
            else:
                how = "crosswise" if four else "straight across"
                own = f"{colour_word(thr, 'en')} thread" if thr else "thread"
                L.append(f"- **Button** ({host}){pair}: {_num(it['size_mm'], lang)} mm across, {it['holes']} holes, "
                         f"{'wooden, ' if wood else ''}colour {col}; sew it on {how} with {own}: "
                         f"{pos_text(it['at'], lang)}.")
        elif t == "felt":
            pair = _pair_note(it, lang, count=False)
            s = it.get("size_mm", [10, 7])
            col = colour_word(it["colour"], lang)
            rot = float(it.get("rotate", 0) or 0)
            rtxt = ""
            if abs(rot) >= 1:
                rtxt = ((f", наклон {_num(abs(rot), lang, 0)}° " + ("по часовой стрелке" if rot > 0 else
                                                                       "против часовой стрелки")) if ru else
                        (f", tilted {_num(abs(rot), lang, 0)}° " + ("clockwise" if rot > 0 else "anticlockwise")))
            drop = it.get("shape") == "teardrop"
            if ru:
                one, two = ("капля", "2 капли") if drop else ("овал", "2 овала")
                what = (f"{two} {_num(s[0], lang)}×{_num(s[1], lang)} мм" if it["pair"] else
                        f"{one} {_num(s[0], lang)}×{_num(s[1], lang)} мм")
                if drop:
                    what += ", острым концом вниз"
                eye = (" — сначала прорежьте в фетре дырочку под ножку глазка и вставьте глазок через фетр"
                       if it.get("under_eye") else "")
                L.append(f"- **Фетр** ({col}), {what}{rtxt} ({host}){pair}{eye}, приклейте или пришейте: "
                         f"{pos_text(it['at'], lang)}.")
            else:
                one, two = ("teardrop", "2 teardrops") if drop else ("oval", "2 ovals")
                what = (f"{two} {_num(s[0], lang)}×{_num(s[1], lang)} mm" if it["pair"] else
                        f"{one} {_num(s[0], lang)}×{_num(s[1], lang)} mm")
                if drop:
                    what += ", point down"
                eye = (" - put it on before the eye: snip a small hole for the eye's post and fix the eye through "
                       "the felt" if it.get("under_eye") else "")
                L.append(f"- **Felt** ({col}), {what}{rtxt} ({host}){pair}{eye}, glue or sew on: "
                         f"{pos_text(it['at'], lang)}.")
    for k in range(len(marks) - 1, -1, -1):
        i0, it = marks[k]
        i1 = marks[k + 1][0] if k + 1 < len(marks) else len(L)
        if i1 > i0:
            L[i1 - 1] = L[i1 - 1] + _face_extra(it, lang, model.get("hex"))
    if curled:
        strong = max(curled, key=lambda x: float(x.get("curl", 0)))
        txt = _curl_text(strong, lang, cow).strip()
        weak = min(curled, key=lambda x: float(x.get("curl", 0)))
        if float(strong.get("curl", 0)) >= 90 and float(weak.get("curl", 0)) < 90:
            txt += " " + _curl_text(weak, lang, False).strip()
        L.append(("- **Как завить пряди**: " if ru else "- **Curling the strands**: ") + txt)
    return L


TITLE_RU = {  # spec "name" (or a word of it) -> the Russian title; the spec has no title_ru key
    "beagle": "Щенок бигль", "black_cat": "Чёрный котик", "bunny": "Розовый зайка", "capybara": "Капибара с черепашкой",
    "corgi": "Щенок корги", "crow": "Воронёнок", "duck": "Утёнок", "fox": "Лисёнок",
    "highland_cow": "Хайлендская коровка", "hippo": "Бегемотик", "mouse": "Мышонок", "panda": "Панда",
    "penguin": "Пингвинёнок", "potato": "Картошка в наушниках", "red_panda": "Красная панда",
    "sage_bunny": "Зайка шалфейного цвета", "shark": "Акула", "sloth": "Ленивец", "tabby": "Полосатый котёнок",
    "teddy": "Мишка", "turtle": "Черепашка", "unicorn": "Единорог",
    "cat": "Котик", "kitten": "Котёнок", "bear": "Мишка", "dog": "Собачка", "puppy": "Щенок", "frog": "Лягушонок",
    "cow": "Коровка", "pig": "Поросёнок", "lion": "Львёнок", "owl": "Совёнок", "chick": "Цыплёнок",
    "elephant": "Слонёнок", "giraffe": "Жирафик", "dino": "Динозаврик", "dinosaur": "Динозаврик",
    "rabbit": "Зайка", "hedgehog": "Ёжик", "raccoon": "Енотик", "koala": "Коала", "sheep": "Овечка",
    "lamb": "Овечка", "monkey": "Обезьянка", "whale": "Кит", "octopus": "Осьминожка", "bee": "Пчёлка",
    "axolotl": "Аксолотль", "blackcat": "Чёрный котик", "greycat": "Серый котик", "highland": "Хайлендская коровка",
    "strawberrycow": "Клубничная коровка",
}


def title_ru(model):
    if model.get("title_ru"):
        return model["title_ru"]
    nm = str(model.get("name", "")).lower()
    if nm in TITLE_RU:
        return TITLE_RU[nm]
    for w in nm.replace("-", "_").split("_")[::-1] + str(model.get("title", "")).lower().split()[::-1]:
        if w in TITLE_RU:
            return TITLE_RU[w]
    return model["title"]


def flag_ru(flag, model):
    """Russian text of an engine flag a maker can use; None for technical flags (left to flags.txt)."""
    import re
    m = re.match(r"(\w+): turned (\d+) deg away from other pieces \(avoid\)", flag)
    if m:
        name, deg = m.group(1), int(m.group(2))
        pid = name
        for p in model["parts"]:
            if name in p["instances"]:
                pid = p["id"]
        q = qualifier(name, pid, "ru")
        return (f"{part_name(pid, 'ru', cap=True)}" + (f" ({q})" if q else "")
                + f" отведена на ≈ {deg}° от соседних деталей, чтобы не упиралась в них; направление в сборке "
                  "это уже учитывает.").replace("отведена", {"m": "отведён", "f": "отведена", "n": "отведено"}[
                      ru_gender(part_name(pid, "ru"))])
    m = re.match(r"(\w+): (?:presses ([\d.]+) mm into other pieces|still intersects after turning away)", flag)
    if m:
        name = m.group(1); pid = name
        for p in model["parts"]:
            if name in p["instances"]:
                pid = p["id"]
        q = qualifier(name, pid, "ru")
        mm = f" на ≈ {_num(float(m.group(2)), 'ru')} мм" if m.group(2) else ""
        return (f"{part_name(pid, 'ru', cap=True)}" + (f" ({q})" if q else "")
                + f" плотно прилегает к соседним деталям (вдавливается{mm}) — это нормально для набитых деталей; "
                  "если мешает, набейте " + ("её" if ru_gender(part_name(pid, "ru")) == "f" else "его")
                + " чуть слабее.")
    m = re.match(r"the toy rests on (\w+); the body is ([\d.]+) mm above the floor", flag)
    if m:
        pid = m.group(1)
        for p in model["parts"]:
            if pid in p["instances"]:
                pid = p["id"]
        return (f"Игрушка опирается на {part_name(pid, 'ru', 'acc')}, а тело приподнято над столом на "
                f"{_num(float(m.group(2)), 'ru')} мм — при сборке проверьте устойчивость.")
    return None


SMALL_PARTS = ("button", "bead", "key_ring")


def _haberdashery(model, lang):
    """Material lines for what is bought ready-made: buttons, wooden rings and sticks, beads."""
    ru = lang == "ru"
    hx = model.get("hex")
    L = []
    same = {}
    for h in model["hardware"]:
        if h["type"] == "button":
            key = (h["size_mm"], h["holes"], h["material"], h["colour"])
            same[key] = same.get(key, 0) + h["count"]
    for (size, holes, stuff, c), n in same.items():
        c_ = colour_word(c, lang) + _hx(c, hx)
        L.append(f"- {'Деревянные пуговицы' if stuff == 'wood' else 'Пуговицы'} Ø {_num(size, lang)} мм, {holes} дырочки "
                 f"({c_}) — {n} шт." if ru else
                 f"- {'Wooden buttons' if stuff == 'wood' else 'Buttons'} {_num(size, lang)} mm across, {holes} holes "
                 f"({c_}) — {n}")
    for h in model["hardware"]:
        c_ = colour_word(h["colour"], lang) + _hx(h["colour"], hx)
        if h["type"] in ("wooden_ring", "wooden_stick"):
            ring, th = h["type"] == "wooden_ring", _num(h["thickness_mm"], lang)
            L.append((f"- Гладкое деревянное кольцо Ø {h['size_mm']} мм, толщина {th} мм ({c_}) — {h['count']} шт.; для "
                      "малыша берите шлифованное, без лака" if ring else
                      f"- Гладкая деревянная палочка {h['size_mm']} мм, толщина {th} мм ({c_}) — {h['count']} шт.") if ru else
                     (f"- Smooth wooden ring, {h['size_mm']} mm across, {th} mm thick ({c_}) — {h['count']}; for a baby "
                      "take sanded, unvarnished wood" if ring else
                      f"- Smooth wooden stick, {h['size_mm']} mm long, {th} mm thick ({c_}) — {h['count']}"))
        elif h["type"] == "board":
            mm = " × ".join(_num(q, lang) for q in h["size_mm"])
            L.append(f"- Пластиковая канва или плотный картон ≈ {mm} мм (вложить внутрь детали «{part_name(h['part'], lang)}») "
                     f"— {h['count']} шт." if ru else
                     f"- Plastic canvas or stiff card, about {mm} mm (it goes inside the {part_name(h['part'], lang)}) — "
                     f"{h['count']}")
        elif h["type"] == "bead":
            wood = h.get("material", "wood") == "wood"
            L.append(f"- {'Деревянные' if wood else 'Пластиковые'} бусины Ø {_num(h['size_mm'], lang)} мм ({c_}) — "
                     f"{h['count']} шт." if ru else
                     f"- {'Wooden' if wood else 'Plastic'} beads {_num(h['size_mm'], lang)} mm across ({c_}) — {h['count']}")
    return L


def _tall_abbreviations(model, lang):
    """What the labels of tall rounds, seed stitch and loop stitch mean, for the abbreviation table."""
    used = {r["loop"] for p in model["parts"] for r in p["rounds"]}
    shaped = any(p.get("motif") or any(r["loop"] == "shell" for r in p["rounds"]) for p in model["parts"])
    names = {"ru": {"hdc": "полустолбик с накидом", "dc": "столбик с одним накидом", "tr": "столбик с двумя накидами"},
             "en": {"hdc": "half double crochet", "dc": "double crochet", "tr": "treble crochet"}}[lang]
    chains = {"hdc": 2, "dc": 3, "tr": 4}
    out = []
    for st in TALL:
        if st not in used and not (st == "dc" and "seed" in used):
            continue
        word = TALL_WORD[lang][st]
        if not shaped:                             # (a motif or a shell edging explains these words itself)
            out.append(f"| {word} | {names[st]} |")
        if st in used:
            out.append(f"| ({word}) | весь ряд вяжите {word}: в начале {chains[st]} цеп. п. подъёма (в счёт не входят), в "
                       f"конце сс в первый {word}; пр = 2 {word} в одну петлю, уб = 2 {word} вместе |" if lang == "ru" else
                       f"| ({word}) | work the whole round in {word}: ch {chains[st]} at its start (not counted), sl st "
                       f"in the first {word} at its end; inc = 2 {word} in the same stitch, dec = 2 {word} together |")
    if "seed" in used:
        out.append("| (через один) | чередуйте сбн и ссн; в следующем таком ряду сбн вяжите в ссн, а ссн в сбн |"
                   if lang == "ru" else
                   "| (seed) | sc and dc by turns; in the next such round work the sc in the dc and the dc in the sc |")
    if "loops" in used:
        out.append("| (вытянутые петли) | каждый сбн ряда с вытянутой петлёй: оберните нить вокруг пальца, захватите обе "
                   "нити за пальцем, протяните их и довяжите сбн; петли остаются на лицевой стороне |" if lang == "ru" else
                   "| (loops) | every sc of the round is a loop stitch: wrap the yarn round a finger, catch both strands "
                   "behind it, pull them through and finish the sc; the loops stay on the right side |")
    return out


def render_markdown(model, lang):
    ru = lang == "ru"
    y = model["yarn"]
    L = []
    title = model["title"]
    if ru:
        title = title_ru(model)
    L.append(f"# {title}" + (" — схема вязания крючком" if ru else " — crochet pattern"))
    L.append("")
    s = model["size"]
    if ru:
        L.append(f"**Готовый размер:** высота ≈ {_num(s['height_cm'], lang)} см, ширина ≈ {_num(s['width_cm'], lang)} "
                 f"см, глубина ≈ {_num(s['depth_cm'], lang)} см (при указанной плотности).")
    else:
        L.append(f"**Finished size:** about {_num(s['height_cm'], lang)} cm tall, {_num(s['width_cm'], lang)} cm wide, "
                 f"{_num(s['depth_cm'], lang)} cm deep (at the stated gauge).")
    L.append("")
    # materials
    L.append("## Материалы" if ru else "## Materials")
    L.append("")
    wt = str(y.get("weight", "DK"))
    if "chenille" in wt.lower():
        wt = wt.lower().replace("chenille", "").strip()
        wt = wt.upper() if wt in ("dk", "aran") else wt.title()
    kind = yarns.toy_yarn(y)
    m100 = YARN_M100.get(wt.lower()) if kind in ("cotton", "wool") else None
    if ru:
        fibre = yarns.NAMES_RU[kind]
        L.append(f"- Пряжа толщины {wt}" + (f" (≈ {m100} м/100 г)" if m100 else "") + f", {fibre}; "
                 f"крючок {_num(y['hook_mm'], lang)} мм (на размер меньше, чем рекомендовано для пряжи, чтобы "
                 "полотно было плотным).")
        L.append("- Цвета (расход — приблизительная оценка: число петель × "
                 f"{_num(model['yarn_per_stitch_m'] * 100, lang)} см на сбн + хвосты для пришивания + 15 %):")
    else:
        fibre = yarns.NAMES_EN[kind]
        L.append(f"- {wt} weight yarn" + (f" (about {m100} m/100 g)" if m100 else "") + f", {fibre}; "
                 f"{_num(y['hook_mm'], lang)} mm hook (smaller than the yarn label suggests, for a tight fabric).")
        L.append("- Colours (amounts are an estimate: stitches × "
                 f"{_num(model['yarn_per_stitch_m'] * 100, lang)} cm per sc + sewing tails + 15 %):")
    other = {}
    for part in model["parts"]:
        if part.get("fibre"):
            other.setdefault(part["fibre"], []).append(part_name(part["id"], lang))
    colours_at = len(L) - 1
    for k_, names_ in other.items():
        L.insert(colours_at, f"- Для {'деталей' if len(names_) > 1 else 'детали'} «{'», «'.join(names_)}» — "
                 f"{yarns.NAMES_RU[k_]} той же толщины." if ru else
                 f"- For the {', '.join(names_)}: {yarns.NAMES_EN[k_]} of the same weight.")
    if kind in yarns.BLIND:
        L.insert(colours_at, "- Петли в такой пряже почти не видны: считайте на ощупь и отмечайте маркером начало каждого "
                 "ряда." if ru else "- The stitches can hardly be seen in this yarn: count by feel and mark the start of "
                 "every round.")
    for c in model["colours"]:
        nm = colour_word(c["name"], lang)
        bits = []
        if c["stitches"]:
            bits.append(f"{c['stitches']} п." if ru else f"{c['stitches']} st")
        if c.get("extra_m"):
            pre = "+ " if bits else ""
            bits.append(f"{pre}≈ {_num(c['extra_m'], lang)} м на пряди/цепочки/полоски" if ru else
                        f"{pre}about {_num(c['extra_m'], lang)} m for strands/chains/strips")
        L.append(f"  - {nm} `{c['hex']}` — ≈ {c['metres']} м ({' '.join(bits)})" if ru else
                 f"  - {nm} `{c['hex']}` — about {c['metres']} m ({' '.join(bits)})")
    curly = [p for p in model["parts"] if isinstance(p.get("fluff"), dict) and p["fluff"].get("curl")]
    if curly:
        dyes = ", ".join(colour_word(c, lang) for c in dict.fromkeys(
            c for p in curly for c in p["fluff"].get("only") or [p["main_colour"]]))
        names_ = [part_name(p["id"], lang) for p in curly]
        L.append(f"- Пряжа букле (с петельками) той же толщины, цвета: {dyes} — для кудрявой шёрстки "
                 f"{'деталей' if len(names_) > 1 else 'детали'} «{'», «'.join(names_)}»" if ru else
                 f"- Bouclé yarn of the same weight, {dyes}, for the curly coat of the {' and '.join(names_)}")
    furry = [p for p in model["parts"] if _fur_yarn(p.get("fluff")) and not p["fluff"].get("curl")]
    if furry:
        dyes = dict.fromkeys(c for p in furry for c in p["fluff"].get("only")
                             or [p["colour" if p["fluff"].get("rounds") else "main_colour"]])
        names_ = [part_name(p["id"], lang) for p in furry]
        dyes = ", ".join(colour_word(c, lang) for c in dyes)
        L.append(f"- Пряжа-травка (искусственный мех), немного, цвета: {dyes} — для ворса "
                 f"{'деталей' if len(names_) > 1 else 'детали'} «{'», «'.join(names_)}»; щётка-пуходёрка" if ru else
                 f"- A little eyelash (faux fur) yarn, {dyes}, for the hair of the {' and '.join(names_)}; a slicker (pet) brush")
    eyes = [h for h in model["hardware"] if h["type"] in ("safety_eye", "eye")]
    noses = [h for h in model["hardware"] if h["type"] == "safety_nose"]
    threads = [h for h in model["hardware"] if h["type"] in ("stitch", "embroidery", "line", "satin")]
    felts = [h for h in model["hardware"] if h["type"] == "felt"]
    blush = [h for h in model["hardware"] if h["type"] == "blush"]
    for h in eyes:
        hl = h.get("highlight")
        L.append(f"- Глазки на безопасном креплении {_eye_size_text(h['size_mm'], lang)} мм"
                 f"{', мультяшные, с белым бликом' if hl else ''}"
                 f" ({colour_word(h['colour'], lang)}{_hx(h['colour'], model.get('hex'))})"
                 f" — {h['count']} шт." if ru else
                 f"- Safety eyes {_eye_size_text(h['size_mm'], lang)} mm"
                 f"{' with a white glint (cartoon eyes)' if hl else ''} "
                 f"({colour_word(h['colour'], lang)}{_hx(h['colour'], model.get('hex'))}) — {h['count']}")
        if float(h.get("white_mm", 0) or 0) > 0:
            L.append(f"- Белый фетр для белков: {h['count']} "
                     f"{_plural_ru(h['count'], 'кружок', 'кружка', 'кружков')} {_num(h['white_mm'], lang)} мм "
                     f"с отверстием под ножку глазка" if ru else
                     f"- White felt for the eye whites: {h['count']} × {_num(h['white_mm'], lang)} mm disc "
                     f"with a hole for the eye's post")
    for h in (h for h in model["hardware"] if h["type"] == "key_ring"):
        L.append(f"- Кольцо для ключей (брелок) Ø ≈ {h['size_mm']} мм — {h['count']} шт." if ru else
                 f"- Split key ring (keychain hardware), about {h['size_mm']} mm across — {h['count']}")
    small = _haberdashery(model, lang)
    L += small
    for h in noses:
        sz = h["size_mm"]
        sz = f"{_num(sz[0], lang)}×{_num(sz[1], lang)}" if isinstance(sz, list) else _num(sz, lang)
        L.append(f"- Носик на безопасном креплении {sz} мм ({'треугольный' if h['shape'] == 'triangle' else 'овальный'})"
                 f" — {h['count']} шт." if ru else f"- Safety nose {sz} mm ({h['shape'] or 'oval'}; "
                 f"{colour_word(h['colour'], lang)}{_hx(h['colour'], model.get('hex'))}) — {h['count']}")
    tcols = sorted({h["colour"] for h in threads})
    if tcols:
        hx = model.get("hex", {})
        L.append(("- Нитки для вышивки (мулине или тонкая пряжа): " if ru else
                  "- Embroidery thread (floss or thin yarn): ")
                 + ", ".join(colour_word(c, lang) + (f" `{hx[c]}`" if hx.get(c) else "") for c in tcols))
    if felts:
        def _fz(h):
            s = h.get("size_mm") or [10, 7]
            return f"{_num(s[0], lang)}×{_num(s[1], lang)}"
        def _fw(h):
            if h.get("shape") == "teardrop":
                return _plural_ru(h["count"], "капля", "капли", "капель") if ru else "teardrop"
            return _plural_ru(h["count"], "овал", "овала", "овалов") if ru else "oval"
        # (with its hex: a felt colour no yarn uses is in no other list, and read back it was the palette shade)
        hx = model.get("hex")
        L.append("- Фетр: " + ", ".join(f"{colour_word(h['colour'], lang)}{_hx(h['colour'], hx)} "
                                        f"({h['count']} {_fw(h)} {_fz(h)} мм)" for h in felts) if ru else
                 "- Felt: " + ", ".join(f"{colour_word(h['colour'], lang)}{_hx(h['colour'], hx)} "
                                        f"({h['count']} × {_fz(h)} mm {_fw(h)})" for h in felts))
    if blush:
        hx = model.get("hex", {})
        bc = sorted({h["colour"] for h in blush})
        tone = ", ".join(colour_word(c, lang) + (f" `{hx[c]}`" if hx.get(c) else "") for c in bc)
        L.append(f"- Сухая пастель или румяна для щёчек (тон: {tone})" if ru else
                 f"- Dry pastel or blush for the cheeks (shade: {tone})")
    if ru:
        L.append("- Наполнитель (холлофайбер / синтепух), маркер для начала ряда, игла с большим ушком, булавки, "
                 "ножницы.")
        if eyes or noses:
            L.append("- Глазки и носик на креплении не подходят для игрушек детям до 3 лет — замените вышивкой.")
        if any(h["type"] in SMALL_PARTS for h in model["hardware"]):
            L.append("- Пуговицы, бусины и кольцо для ключей — мелкие детали: не для детей до 3 лет.")
        elif not (eyes or noses or model.get("faceless")):
            L.append("- Мордочка полностью вышита — твёрдых деталей нет, игрушка подходит и малышам.")
    else:
        L.append("- Fibrefill stuffing, a stitch marker, a yarn needle, pins, scissors.")
        if eyes or noses:
            L.append("- Safety eyes and noses are not safe for children under 3 — embroider them instead.")
        if any(h["type"] in SMALL_PARTS for h in model["hardware"]):
            L.append("- Buttons, beads and a key ring are small parts: not for children under 3.")
        elif not (eyes or noses or model.get("faceless")):
            L.append("- The face is fully embroidered — no hard parts, safe for small children.")
    L.append("")
    # gauge
    w, h = float(y["stitch_mm"]), float(y["round_mm"])
    if ru:
        L.append("## Плотность")
        L.append("")
        L.append(f"1 сбн ≈ {_num(w, lang)} мм в ширину, 1 ряд ≈ {_num(h, lang)} мм в высоту "
                 f"(10 см ≈ {_num(100 / w, lang, 0)} сбн × {_num(100 / h, lang, 0)} рядов); толщина нити ≈ "
                 f"{_num(float(y.get('thickness_mm', 1.9)), lang)} мм. От плотности зависит "
                 "размер игрушки; вяжите плотно, чтобы набивка не просвечивала.")
    else:
        L.append("## Gauge")
        L.append("")
        L.append(f"1 sc ≈ {_num(w, lang)} mm wide, 1 round ≈ {_num(h, lang)} mm tall (10 cm ≈ "
                 f"{_num(100 / w, lang, 0)} sc × {_num(100 / h, lang, 0)} rounds); yarn about "
                 f"{_num(float(y.get('thickness_mm', 1.9)), lang)} mm thick. The gauge sets the size of the "
                 "toy; crochet tightly so the stuffing does not show.")
    L.append("")
    # abbreviations
    if ru:
        L += ["## Сокращения", "",
              "| | |", "|---|---|",
              "| КА | кольцо амигуруми |", "| сбн | столбик без накида |",
              "| пр | прибавка: 2 сбн в одну петлю |", "| уб | убавка: 2 петли провязать вместе одним сбн |",
              "| ЗПС | ряд вязать за заднюю полустенку петли |", "| ППС | ряд вязать за переднюю полустенку петли |",
              "| цеп. п. | цепочечная (воздушная) петля |", "| сс | соединительный столбик |",
              "| п. | петля |", "| Р5 | ряд 5; Р7–14 — ряды с 7 по 14 одинаковые |",
              "| (…) ×6 | повторить 6 раз |", "| (24) | петель в ряду после него |"]
        if any(r["loop"] == "popcorn" for p in model["parts"] for r in p["rounds"]):
            L += ["| попкорн | 5 ссн в одну петлю; выньте крючок из петли, введите его в первый из 5 столбиков, "
                  "захватите оставленную петлю и протяните её — столбики собираются в шишечку снаружи |"]
        if any(r["loop"] == "rib" for p in model["parts"] for r in p["rounds"]):
            L += ["| РЛСН | рельефный лицевой столбик с накидом (крючок вводится под столбик спереди) |",
                  "| РИСН | рельефный изнаночный столбик с накидом (крючок вводится под столбик сзади) |"]
        L += _tall_abbreviations(model, "ru")
        if any(p.get("motif") or any(r["loop"] == "shell" for r in p["rounds"]) for p in model["parts"]):
            L += ["| пссн | полустолбик с накидом |", "| ссн | столбик с одним накидом |",
                  "| сс2н | столбик с двумя накидами |", "| пико | 3 цеп. п., сс в 3-ю цеп. п. от крючка |"]
        L += [""]
        L += ["Вяжите по спирали, не соединяя ряды и без подъёмных петель; отмечайте начало каждого ряда маркером. "
              "«Левый/правый» везде — левый/правый бок самой игрушки (левый бок игрушки — справа от вас, когда "
              "она смотрит на вас)."]
        if any(p["multicolour"] or any(r["change_to"] for r in p["rounds"]) for p in model["parts"]):
            L.append("")
            L.append("Смена цвета: последний протяг предыдущей петли делайте уже новой нитью. Нить неработающего "
                     "цвета ведите по изнанке (внутри детали), не затягивая. Запись «[белым] …» означает: всё до "
                     "следующей скобки вязать этим цветом.")
    else:
        L += ["## Abbreviations", "",
              "| | |", "|---|---|",
              "| MR | magic ring |", "| sc | single crochet |", "| inc | 2 sc in the same stitch |",
              "| dec | single crochet two stitches together (invisible decrease recommended) |",
              "| BLO | work the round in back loops only |", "| FLO | work the round in front loops only |",
              "| ch | chain |", "| sl st | slip stitch |", "| st | stitch |",
              "| R5 | round 5; R7–14 = rounds 7 to 14 are the same |", "| (…) ×6 | repeat 6 times |",
              "| (24) | stitches in the round when it is done |"]
        if any(r["loop"] == "popcorn" for p in model["parts"] for r in p["rounds"]):
            L += ["| popcorn | 5 dc in one stitch; take the hook out of the loop, insert it in the first of the 5 dc, "
                  "catch the dropped loop and pull it through - the dc gather into a bobble on the right side |"]
        if any(r["loop"] == "rib" for p in model["parts"] for r in p["rounds"]):
            L += ["| fpdc | front post dc: yarn over, hook around the post of the st from the front |",
                  "| bpdc | back post dc: yarn over, hook around the post of the st from the back |"]
        L += _tall_abbreviations(model, "en")
        if any(p.get("motif") or any(r["loop"] == "shell" for r in p["rounds"]) for p in model["parts"]):
            L += ["| hdc | half double crochet |", "| dc | double crochet |", "| tr | treble crochet |",
                  "| picot | ch 3, sl st in the 3rd ch from hook |", "| hdc2tog | 2 hdc worked together |"]
            joined = {w for p in model["parts"] if p.get("motif") for r in p["rounds"]
                      for w in re.findall(r"\b(?:sc|hdc|dc|tr)\dtog\b", r["text_en"])} - {"hdc2tog"}
            L += [f"| {w} | {w[-4]} {w[:-4]} worked together |" for w in sorted(joined)]
        L += [""]
        L += ["Work in a continuous spiral, no joins and no turning chains; mark the first stitch of every round. "
              "Left/right always means the toy's own left/right (the toy's left is on your right when it faces "
              "you)."]
        if any(p["multicolour"] or any(r["change_to"] for r in p["rounds"]) for p in model["parts"]):
            L.append("")
            L.append("Colour changes: pull the new colour through on the last yarn-over of the previous stitch. "
                     "Carry the unused colour loosely on the inside. “[white] …” means: everything up to the next "
                     "bracket in that colour.")
    L.append("")
    # parts
    L.append("## Детали" if ru else "## Pieces")
    L.append("")
    for part in model["parts"]:
        L.extend(_part_section(part, model, lang))
    # assembly
    L.append("## Сборка" if ru else "## Assembly")
    L.append("")
    pieces = [st for st in model["assembly"] if st.get("kind") != "root"]
    if pieces and all(st.get("join") for st in pieces):              # (all crocheted in: nothing to sew on)
        L.append("«В k п. от центральной линии» — считайте k петель по указанному ряду." if ru else
                 "“k st from the centre line” means count k stitches along that round.")
    elif ru:
        L.append("Перед пришиванием отметьте маркером центр нужного ряда спереди (центральную линию: середина "
                 "мордочки/животика). «В k п. от центральной линии» — считайте k петель по указанному ряду. "
                 "Сначала приколите все детали булавками и сравните с картинкой, потом шейте. Пришивайте концом, "
                 "оставленным на детали, захватывая по одной петле детали и основы.")
    else:
        L.append("Before sewing, mark the centre front of the round you need (the middle of the face / belly). "
                 "“k st from the centre line” means count k stitches along that round. Pin everything first and "
                 "compare with the picture, then sew with the tail left on each piece, one stitch of the piece and "
                 "one of the base at a time.")
    L.append("")
    L.extend(_assembly(model, lang))
    L.append("")
    if model["face"]:
        L.append("### Лицо" if ru else "### Face")
        L.append("")
        hard = any(h["type"] in ("safety_eye", "eye", "safety_nose") for h in model["hardware"])
        if hard:
            L.append("Глазки и носик на креплении вставляются до набивки/закрытия детали (см. выше в деталях); вышивку "
                     "удобнее делать до пришивания детали." if ru else
                     "Safety eyes and noses go in before the piece is stuffed and closed (see the pieces above); "
                     "embroidery is easier before the piece is sewn on.")
        elif model.get("faceless"):                                          # (a flower: stitches, but no eyes or mouth)
            L.append("Перед вышивкой наметьте центры булавками и сравните с картинкой. Концы ниток выводите в местах, "
                     "которые потом закроет пришитая деталь, или прячьте внутрь набивки." if ru else
                     "Mark the centres with pins first and compare with the picture. Bring thread ends out where a "
                     "sewn-on piece will cover them, or bury them in the stuffing.")
        else:
            roles = {it.get("role") for it in model["face"]}
            rims = "rim" in roles                                            # (a panda's: dark patches with pale rims)
            asleep = "closed_eye" in roles and "eye" not in roles
            eyes_ru = ("сначала закрытые глазки (дуга мелкими стежками)" if asleep else
                       f"{'сначала пятна и ободки глазков, потом сами' if rims else 'сначала'} глазки (чёрная гладь), потом блики "
                       "белой нитью поверх них")
            eyes_en = ("the closed eyes (an arc of small stitches)" if asleep else
                       f"{'the patches and the eye rims, then ' if rims else ''}the eyes (black satin), then the white glints over "
                       "them")
            L.append(f"Вся мордочка вышивается. Порядок: {eyes_ru}, "
                     "затем носик и ротик, румянец — в самом конце. Перед вышивкой наметьте центры "
                     "булавками и сравните с картинкой. Концы ниток выводите в местах, которые потом закроет "
                     "пришитая деталь, или прячьте внутрь набивки." if ru else
                     f"The whole face is embroidered. Order: {eyes_en}, "
                     "then the nose and mouth, blush last. Mark the centres with pins first and compare with the "
                     "picture. Bring thread ends out where a sewn-on piece will cover them, or bury them in the "
                     "stuffing.")
        L.append("")
        L.extend(_face(model, lang))
        L.append("")
    # check: for the engine and the designer, not for the crocheter. A real arithmetic error is shown (a pattern
    # with an error must not look finished); the summary and the engine flags go into a comment (the site and the
    # PDF drop it)
    bad = [(part_name(part["id"], lang, cap=True), part["check"] + part.get("self_check", []))
           for part in model["parts"] if part["check"] + part.get("self_check", [])]
    if bad:
        L.append("## Проверка" if ru else "## Check")
        L.append("")
        for nm, errs in bad:
            L.append(f"- {nm}: " + ("ОШИБКИ: " if ru else "ERRORS: ") + "; ".join(errs))
        L.append("")
    C = ["<!-- engine check:"]
    for part in model["parts"]:
        ok = not (part["check"] + part.get("self_check", []))
        C.append(f"  {part['id']}: {len(part['rounds'])} rounds, max {max(r['n'] for r in part['rounds'])}, "
                 + ("round arithmetic OK" if ok else "ERRORS"))
    for fl in model["flags"]:
        C.append("  flag: " + str(fl).replace("--", "-"))
    C.append("-->")
    L.extend(C)
    L.append("")
    return "\n".join(L)


def self_check(model):
    """Re-read every written round: stated count == computed, colour runs sum to the count."""
    for part in model["parts"]:
        errs = []
        prev = None
        op = part.get("opening")
        for r in part["rounds"]:
            if part.get("motif"):              # motif rows: checked by amikit.motif.check_rows
                break
            if part["start"] == "panel":
                errs = check_panel(part["rounds"])
                break
            if sum(c for _, c in r["colour_runs"]) != r["n"]:
                errs.append(f"R{r['round']}: colour runs sum to {sum(c for _, c in r['colour_runs'])}, not {r['n']}")
            if r["round"] > 1 and r.get("loop") not in ("rib", "shell", "seed"):
                # the first turned row of a front opening leaves the window's stitches of the last full round
                # unworked: it works only the rest
                want = prev - op["stitches"] if op and r.get("turned") and r["round"] == op["from"] + 1 else prev
                for lang in ("ru", "en"):
                    c, p = parse_count(r["text_" + lang])
                    if p != r["n"] or c != want:
                        errs.append(f"R{r['round']} ({lang}): text makes {p} from {c}, expected {r['n']} from {want}")
            prev = r["n"]
        part["self_check"] = errs
    return model


def write_patterns(toy, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    PART_OVERRIDE.clear()
    COLOUR_OVERRIDE.clear()
    COLOUR_OVERRIDE.update(toy.spec.get("colour_names_ru", {}))
    COLOUR_HEX.clear()
    COLOUR_HEX.update(toy.spec.get("colours", {}))
    spec_parts = {p["id"]: p for p in toy.spec.get("parts", [])}
    for p in toy.spec.get("parts", []):
        for lang in ("ru", "en"):
            nm = _given_name(spec_parts, p["id"], lang)
            if nm:
                # a name given capitalised ('Тело') is still a common noun mid-sentence; keep acronyms ('DK')
                if lang == "ru" and nm[:1].isupper() and nm[1:2].islower():
                    nm = nm[:1].lower() + nm[1:]
                PART_OVERRIDE[(p["id"], lang)] = nm
    model = self_check(pattern_model(toy))
    (out / "PATTERN_RU.md").write_text(render_markdown(model, "ru"), encoding="utf8")
    (out / "PATTERN_EN.md").write_text(render_markdown(model, "en"), encoding="utf8")
    (out / "pattern.json").write_text(json.dumps(model, ensure_ascii=False, indent=1, default=_json_default),
                                      encoding="utf8")
    return model


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
