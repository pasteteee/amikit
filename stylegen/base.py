"""Style classes for styles 01-05 (mini, longleg, chibi, mochi, food): a style + a species -> a full toy spec.

A style decides the body plan, gauge, proportions, eye size and placement; a species decides the ears, muzzle,
colours, tail and the one iconic cue. `Style.build(species, **opts)` returns a plain SPEC.md dict, so everything
downstream (Toy, build, pattern, reverse) works unchanged.

    from amikit.stylegen import make
    spec = make("chibi", "bunny")                  # registry lookup by style id (site aliases accepted)
    spec = make("food", "cat", food="sushi")       # style options
"""
from __future__ import annotations

import copy
import math

from .. import rounds as R
from ..library import as_ball

REGISTRY: dict[str, type] = {}
SEAM_WIDTH = 1.1        # of a limb that is sewn on flat, in widths of the limb


def register(cls):
    REGISTRY[cls.id] = cls
    return cls


def n_rounds(steps) -> int:
    return len(R.counts(steps))


def widest(steps) -> int:
    c = R.counts(steps)
    return max(c)


def sewn_flat(steps) -> list[str]:
    """The rounds of a limb that is pinched flat and sewn on, the last one narrowed until its seam is about as wide as the limb.
    An open end pinched as it is is half as wide again: its corners stick out beside the limb like those of a box."""
    n = R.counts(steps)
    last = max(5, round(2 * SEAM_WIDTH * max(n[-4:]) / math.pi))
    if last >= n[-1]:
        return list(steps)
    *steps, end = steps
    kept = int(end.split()[1]) - 1 if end.startswith("even") else 0
    return [*steps, *([f"even {kept}"] if kept else []), str(last)]


class Host:
    """A piece that carries a face: converts 'k rounds below the crown' into the piece's own round numbers.
    crown_at_start: the magic ring is the top of the head (a head sewn by its closing end onto a body);
    otherwise the piece starts at the bottom (a root body standing on its magic ring)."""

    def __init__(self, pid, steps, crown_at_start):
        self.id = pid
        self.steps = steps
        self.n = n_rounds(steps)
        self.m = widest(steps)
        self.crown_at_start = crown_at_start
        self.slow = (as_ball(steps) or (0, 0, 2))[2]

    def r(self, from_top: float) -> float:
        """The round that lies `from_top` rounds below the crown (fractions allowed)."""
        return round(from_top if self.crown_at_start else self.n + 1 - from_top, 2)

    def frac(self, f: float) -> float:
        return self.r(f * self.n)

    def down(self, rnd: float, k: float) -> float:
        """k rounds further down from round rnd."""
        return round(rnd + k if self.crown_at_start else rnd - k, 2)


class Style:
    id = "base"
    yarn = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
    options: dict = {}
    wears_coat = True                      # the face is the animal's own (it can carry the marks of its coat)
    shades: dict = {}                      # species: its main yarn in this style, where that is not the species' own

    def __init__(self, **opts):
        o = dict(self.options)
        o.update({k: v for k, v in opts.items() if v is not None})
        self.o = o

    # --- spec assembly helpers -----------------------------------------------------------------
    def new_spec(self, sp, title):
        self.parts, self.assembly, self.face = [], [], []
        self.colours = dict(sp.colours)
        self.sp = sp
        return {"name": f"{self.id}_{sp.id}", "title": title, "subject": sp.subject,
                "yarn": dict(self.yarn), "colours": self.colours, "parts": self.parts,
                "assembly": self.assembly, "face": self.face}

    def part(self, pid, **kw):
        p = {"id": pid}
        p.update(kw)
        self.parts.append(p)
        return p

    def place(self, part, **kw):
        a = {"part": part}
        a.update(kw)
        self.assembly.append(a)
        return a

    def add_face(self, **kw):
        self.face.append(kw)
        return kw

    def colour(self, name, hexv):
        self.colours.setdefault(name, hexv)
        return name

    def build(self, species, **kw) -> dict:  # pragma: no cover - abstract
        raise NotImplementedError


def deep(d):
    return copy.deepcopy(d)
