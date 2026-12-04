"""Style classes: one Python class per amigurumi.ai Create style that turns "a cat" into a full amikit spec.

The data presets live in skill/styles.json (amikit.styles); a style class is the executable side of a preset:
it writes the pieces, assembly, face and colours for a species in that style, so the result builds, renders and
writes a pattern like any hand-made spec.

    from amikit import stylekit
    stylekit.ids()                              # registered style ids
    spec = stylekit.build("loaf", "cat")        # -> spec dict
    spec = stylekit.build("realistic", "dog", palette="husky")

CLI: python -m amikit.stylekit <style> <species> out.json [--palette NAME] [--build OUT_DIR]

Each style lives in its own module sNN_<id>.py (NN = the style's priority) and registers its class with
@register from base.py. Modules are discovered automatically: adding a style never edits this file.
"""
from __future__ import annotations

import importlib
import pkgutil

from .base import REGISTRY, Style, register  # noqa: F401

for _m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _m.name.startswith("s") and _m.name[1:3].isdigit():
        importlib.import_module(f"{__name__}.{_m.name}")


def ids() -> list[str]:
    return sorted(REGISTRY, key=lambda k: REGISTRY[k].number)


def get(style: str) -> Style:
    from .. import styles as _presets
    sid = _presets.resolve(style) or style
    if sid not in REGISTRY:
        raise KeyError(f"no style class for {style!r}; have: {', '.join(ids())}")
    return REGISTRY[sid]()


def build(style: str, species: str, friendly: bool = True, **opts) -> dict:
    """friendly: see stylegen.make (amikit.friendly)."""
    from ..friendly import friendly_face
    spec = get(style).build(species, **opts)
    return friendly_face(spec) if friendly else spec


def species(style: str) -> list[str]:
    return list(get(style).species)
