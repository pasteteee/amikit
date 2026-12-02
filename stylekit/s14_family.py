"""Style 14, Mama and baby: two toys of one species from ONE construction.

What the references (style-references/14-family) share: the mama is a classic sitting animal (or a bean bird);
the baby is the SAME animal with ~0.6 of the stitch counts (0.35-0.5 of her height), with a relatively bigger head
and eyes, in the same palette, sitting right next to her leg, between her paws, or several ducklings around a
duck; the pair touch so it reads as one group; one accessory each at most (a bonnet / bow on the mama).

The engine builds both in one spec: the mama is the first root, each baby is a second root (`pos`) next to her,
turned a little toward her. The written pattern lists both toys' pieces (baby pieces are prefixed "baby_").
"""
from __future__ import annotations

import math
from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal, bean, duck

PALETTES = {
    "bear": {"black": {"main": "#2e2b2b", "light": "#e6c9a3", "pad": "#e6c9a3", "nose": "#1a1414"},
             "brown": {}},
    "bunny": {"cream": {}},
    "cat": {"grey": {}},
    "dog": {"beige": {}},
    "duck": {"yellow": {}, "white": {"main": "#f7f4ee", "light": "#fbf9f4"}},
    "penguin": {"navy": {}},
}
# baby palette: the same as the mama's unless the references show otherwise (black bear + brown cub, white goose +
# yellow goslings)
BABY = {("bear", "black"): {"main": "#6b4b3a", "light": "#e6c9a3", "pad": "#e6c9a3"},
        ("duck", "white"): {"main": "#f7dc62", "light": "#fbe98f"}}


@register
class Family(Style):
    id = "family"
    number = 14
    species = ("bear", "bunny", "cat", "dog", "duck", "penguin")

    def mama_look(self, species: str) -> Look:
        L = Look(yarn=self.yarn(), eye_mm=11, eye_frac=0.47, eye_az=25)
        if species in ("bunny", "cat"):
            L = replace(L, muzzle_rel=0.0, head=54, body=42, body_top=36, sink=14)
        if species in ("duck", "penguin"):
            L = replace(L, eye_mm=12, eye_frac=0.55, eye_az=22, belly=species == "penguin")
        return L

    def baby_look(self, species: str, mama: Look) -> Look:
        if species in ("duck", "penguin"):
            return replace(mama, eye_mm=mama.eye_mm - 3, eye_az=24)
        return replace(
            mama, head=36, head_even=3, body=30, body_even=2, body_top=24, sink=10,
            arm=["mr 6", "9", "even 2", "8", "even 3"], arm_round=-1.5, arm_dir=(0.3, -1, 0.45),
            leg=["mr 6", "10", "even 1", "8", "even 3"], leg_round=2.5,
            eye_mm=max(6, mama.eye_mm - 3), eye_frac=mama.eye_frac + 0.03, eye_az=mama.eye_az + 2,
            ear_rel=1.05, ear_len=(6 if species == "bunny" else None), muzzle_rel=mama.muzzle_rel * 1.05,
            blush=True)

    def build(self, species: str, palette: str | None = None, babies: int | None = None, where: str = "side",
              **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES[sp_]
        pname = palette or next(iter(pals))
        pal = pals[pname] or None
        bpal = BABY.get((sp_, pname), pal)
        sp = Spec(self.skeleton(f"family_{sp_}", f"Mama {sp_} and baby", sp_, {}))
        L = self.mama_look(sp_)
        B = self.baby_look(sp_, L)
        bird = sp_ in ("duck", "penguin")
        if sp_ == "duck":
            duck(sp, L, B=54, H=42, pal=pal, bonnet="#f3a6b8")
            n = babies or 2
            for i, (x, z, yaw) in enumerate([(-68, 30, 0), (66, 26, 0), (0, 84, 0)][:n]):
                duck(sp, replace(L, eye_mm=8, blush=True), B=30, H=30, prefix=f"baby{i + 1}_", pos=[x, 0, z],
                     pal=bpal, yaw=yaw)
        elif bird:
            bean(sp, sp_, L, B=54, even=8, pal=pal)
            n = babies or 2
            spots = [(-58, 30, 18), (60, 26, -14), (0, 70, 0)][:n]
            for i, (x, z, yaw) in enumerate(spots):
                bean(sp, sp_, B, B=30, even=4, prefix=f"baby{i + 1}_" if n > 1 else "baby_", pos=[x, 0, z],
                     pal=bpal)
        else:
            mama = animal(sp, sp_, L, pal=pal)
            if where == "front":
                pos, yaw = [0, 0, 62], 0
            else:
                pos, yaw = [-60, 0, 26], 20       # on her right, a little in front, turned toward her
            babyinfo = animal(sp, sp_, B, prefix="baby_", pos=pos, pal=bpal if bpal is not pal else None, yaw=yaw)
        return sp.s
