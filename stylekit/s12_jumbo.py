"""Style 12, Big plush (jumbo): 30-45 cm toys in Bulky velvet chenille.

What the references (style-references/12-jumbo) share: the SAME simple bodies as small toys (a bean or a head +
body) worked with FEWER stitches in a thick yarn: the 8 mm stitch makes the size, not more rounds. Very round,
puffy, soft silhouettes; few pieces (<= 8), no fine details; one main colour + a light belly / muzzle / paw pads;
stubby short limbs (arms barely past the body's side, legs as round pads in front); big safety eyes (20-30 mm)
or small ones set wide on a big face (bunny, bear); embroidered nose and mouth. The engine draws chenille as
thick round stitches (thickness 4 mm), not as plush pile (known gap).
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal, bean

PALETTES = {
    "bear": {"caramel": {"main": "#c48a4f", "light": "#ecd2ad", "pad": "#ecd2ad", "nose": "#2b1a14"}},
    "cat": {
        "ginger": {"main": "#df8f4c", "light": "#f8ecdc", "pad": "#f8ecdc", "nose": "#e88b9c", "inner": "#f4c0c8"},
        "grey": {"main": "#a7a4a3", "light": "#f3eee8", "pad": "#f4c9cf", "nose": "#f09aa8", "inner": "#f4c0c8"},
    },
    "pig": {"pink": {"main": "#f4b3c0", "light": "#f19aac", "nose": "#c8667c", "pad": "#8d8a8c"}},
    "bunny": {"latte": {"main": "#b89c86", "light": "#f4ece2", "pad": "#f4ece2", "nose": "#f09aa8", "inner": "#c9b09b"}},
    "dog": {"cream": {"main": "#efe2cd", "light": "#fbf6ee", "ear": "#a8774f"}},
    "penguin": {"pink": {"main": "#f09bb0", "light": "#ffffff"}, "navy": {}},
}


@register
class Jumbo(Style):
    id = "jumbo"
    number = 12
    species = ("bear", "cat", "pig", "bunny", "dog", "penguin")

    def look(self, species: str) -> Look:
        L = Look(
            yarn=self.yarn(), head=54, head_even=4, body=42, body_even=5, body_top=36, sink=22,
            arm=["mr 6", "12", "even 2", "10", "even 3"], arm_round=-1.5, arm_az=78, arm_dir=(0.45, -1.0, 0.55),
            leg=["mr 6", "12", "18", "even 1", "15", "even 2"], leg_round=None, leg_az=34,
            eye_mm=22, eye_frac=0.48, eye_az=25, muzzle_rel=0.36, muzzle_frac=0.60, belly=False,
            stuff_limbs="firm", ear_rel=1.0)
        if species == "bunny":
            L = replace(L, eye_mm=20, eye_az=28, muzzle_rel=0.0, ear_stuff="light",
                        ear_rounds=["mr 6", "12", "15", "even 4", "12", "even 2", "10"])
        if species == "bear":
            L = replace(L, eye_mm=20, eye_az=24, ear_rounds=["mr 6", "12", "even 1", "10"])
        if species == "cat":
            L = replace(L, eye_mm=22, eye_az=25, muzzle_rel=0.0, ear_rel=0.82)
        if species == "dog":
            L = replace(L, eye_mm=20, ear_kind="lop",
                        ear_rounds=["mr 6", "10", "14", "even 3", "12", "even 2", "10"],
                        ear_az=88, ear_round_frac=0.34, ear_dir=(1.0, 0.30, -0.05), ear_toward=(0.9, -1.0, 0.05),
                        ear_relax=11, ear_clear=None)
        if species == "pig":
            L = replace(L, eye_mm=22, eye_az=28, eye_frac=0.47, belly=False)
        if species == "penguin":
            L = replace(L, eye_mm=24, eye_frac=0.55, eye_az=26, blush=True, belly=True)
        return L

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES.get(sp_, {})
        pal = pals.get(palette or next(iter(pals), ""), None) if pals else None
        sp = Spec(self.skeleton(f"jumbo_{sp_}", f"Big plush {sp_}", sp_, {}))
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        if sp_ == "penguin":
            bean(sp, sp_, L, B=48, even=8, pal=pal)
        else:
            animal(sp, sp_, L, pal=pal)
        return sp.s
