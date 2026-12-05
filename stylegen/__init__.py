"""Style classes for styles 01-05: style + species -> toy spec. See base.py."""
from .base import REGISTRY, Style, register  # noqa: F401
from . import styles0105  # noqa: F401  (registers the classes)
from .species import SPECIES  # noqa: F401


def make(style: str, species: str, friendly: bool = True, **opts) -> dict:
    """friendly: add relaxed brows, soft cheeks and brown-iris eyes where the style wrote none
    (amikit.friendly; the look of the approved AI previews)."""
    from .. import styles as presets
    from ..friendly import friendly_face
    sid = presets.resolve(style) or style
    spec = REGISTRY[sid](**opts).build(species)
    return friendly_face(spec) if friendly else spec


def ids():
    return list(REGISTRY)
