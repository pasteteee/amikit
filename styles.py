"""Style presets: the body plan, proportions, gauge, eyes, colours and starting rounds of each amigurumi style.

Data: skill/styles.json (one entry per amigurumi.ai Create style). A style turns "a cat" into "a long-legged cat"
before the design loop starts, so the designer copies the style's skeleton instead of discovering it:

    from amikit import styles
    styles.ids()                       # ['mini', 'longleg', ...] in priority order
    styles.get("floppy")               # site ids are accepted (floppy -> jellycat)
    styles.concept_look("mochi")       # one sentence for the concept-image prompt
    styles.card("longleg")             # the designer's text block: plan, numbers, rounds, do / don't
    styles.yarn("jumbo")               # the spec's "yarn" dict for the style's gauge
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "skill" / "styles.json"


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _aliases() -> dict[str, str]:
    out = {}
    for sid, s in _data()["styles"].items():
        out[sid] = sid
        if s.get("site_id"):
            out[s["site_id"]] = sid
    return out


def ids() -> list[str]:
    """Style ids in priority order (1 = most wanted)."""
    st = _data()["styles"]
    return sorted(st, key=lambda k: st[k]["priority"])


def resolve(style: str | None) -> str | None:
    """The preset id for a style id or a site alias; None for an empty or unknown style."""
    if not style:
        return None
    return _aliases().get(str(style).strip().lower())


def get(style: str) -> dict:
    sid = resolve(style)
    if sid is None:
        raise KeyError(f"unknown style {style!r}; known: {', '.join(ids())}")
    return _data()["styles"][sid]


def yarn(style: str) -> dict:
    return dict(_data()["yarns"][get(style)["yarn"]])


def concept_look(style: str, cm: float | None = None) -> str:
    s = get(style)
    size = cm if cm else s["size_cm"][1]
    return f"Style: {s['concept_look']}. Finished height about {size:g} cm."


def card(style: str, cm: float | None = None) -> str:
    """The style preset as a short text block for the designer (and a human). Rounds are SPEC.md strings."""
    s = get(style)
    y = yarn(style)
    lo, typ, hi = s["size_cm"]
    size = f"{cm:g} cm asked (style range {lo}-{hi})" if cm else f"{typ} cm ({lo}-{hi})"
    e = s["eyes"]
    lines = [
        f"Style: {s['name']} ({s['name_ru']}). Size {size}, {s['yarn']} yarn: "
        f"\"yarn\": {json.dumps(y)}. Level {s['level']}, {s['hours']} h.",
        f"Body plan: {s['plan']}.",
        "Proportions: " + "; ".join(f"{k.replace('_', ' ')} {v}" for k, v in s["proportions"].items()) + ".",
        "Starting rounds (copy, then tune for the species):",
        *[f"- {name}: {json.dumps(r)}" for name, r in s["pieces"].items()],
        f"Ears: {s['ears']}.",
        f"Eyes: {e['type']}, {e['size_mm'][0]}-{e['size_mm'][1]} mm, at {e['round_frac']:.0%} of the head/body "
        f"rounds from the crown, az +-{e['az'][0]}..{e['az'][1]}.",
        f"Face: {s['face']}.",
        f"Colours: {s['colours']}.",
    ]
    if s.get("details"):
        lines.append("Details: " + "; ".join(s["details"]) + ".")
    if s.get("avoid"):
        lines.append("Avoid: " + "; ".join(s["avoid"]) + ".")
    if s.get("catalog_examples"):
        lines.append("Catalog toys in this style: " + ", ".join(s["catalog_examples"]) + ".")
    return "\n".join(lines)


def catalog_examples(style: str) -> list[str]:
    return list(get(style).get("catalog_examples") or [])
