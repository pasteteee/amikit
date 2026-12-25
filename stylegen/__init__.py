"""Style classes for styles 01-05: style + species -> toy spec. See base.py."""
from .base import REGISTRY, Style, register  # noqa: F401
from . import styles0105  # noqa: F401  (registers the classes)
from .species import SPECIES, coat


def make(style: str, species: str, **opts) -> dict:
    from .. import styles as presets
    sid = presets.resolve(style) or style
    colours = opts.pop("colours", None)          # a coat: {"main": "#..", "light": .., "inner": ..}
    cls = REGISTRY[sid](**opts)
    spec = cls.build(species, colours=colours)
    return coat(spec, SPECIES[species]) if cls.wears_coat else spec


def ids():
    return list(REGISTRY)
