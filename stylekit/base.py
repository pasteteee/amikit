"""Base class and registry for style classes (see stylekit/__init__.py).

A style class:
    @register
    class Loaf(Style):
        id = "loaf"            # the id in skill/styles.json
        number = 9             # the style's priority (file s09_loaf.py)
        species = ("cat", "dog", "bunny")
        def build(self, species, palette=None, **opts) -> dict: ...

build() returns a complete amikit spec (name, title, yarn, colours, parts, assembly, face) that
`python -m amikit.build` accepts. Keep species-specific numbers inside the style module; shared helpers can be
added at the END of this file (other style modules import it).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .. import styles as presets

REGISTRY: dict[str, type["Style"]] = {}


def register(cls: type["Style"]) -> type["Style"]:
    if not cls.id:
        raise ValueError(f"{cls.__name__} has no id")
    REGISTRY[cls.id] = cls
    return cls


class Style:
    id: str = ""
    number: int = 0
    species: tuple[str, ...] = ()
    charm: tuple[str, ...] | None = ()      # steps of charm.soften this style leaves out (None = all of them)

    @property
    def preset(self) -> dict:
        return presets.get(self.id)

    def yarn(self) -> dict:
        return presets.yarn(self.id)

    def card(self) -> str:
        return presets.card(self.id)

    def build(self, species: str, palette: str | None = None, **opts) -> dict:  # pragma: no cover
        raise NotImplementedError

    def check_species(self, species: str) -> str:
        sp = species.strip().lower()
        if self.species and sp not in self.species:
            raise KeyError(f"style {self.id} has no recipe for {species!r}; has: {', '.join(self.species)}")
        return sp

    def skeleton(self, name: str, title: str, subject: str, colours: dict) -> dict:
        return {"name": name, "title": title, "subject": subject, "notes": f"stylekit: {self.id}",
                "yarn": self.yarn(), "colours": dict(colours), "parts": [], "assembly": [], "face": []}


def save(spec: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def deep(d):
    return copy.deepcopy(d)


# ---- shared helpers (append below) -------------------------------------------------------------------------
