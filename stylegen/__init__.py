"""Style classes for styles 01-05: style + species -> toy spec. See base.py."""
from .base import REGISTRY, Style, register  # noqa: F401
from . import styles0105  # noqa: F401  (registers the classes)
from .species import SPECIES  # noqa: F401


def make(style: str, species: str, **opts) -> dict:
    from .. import styles as presets
    sid = presets.resolve(style) or style
    colours = opts.pop("colours", None)          # a coat: {"main": "#..", "light": .., "inner": ..}
    return REGISTRY[sid](**opts).build(species, colours=colours)


def ids():
    return list(REGISTRY)
