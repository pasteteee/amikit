"""Style 15, Classic: the base sitting animal everything else is built on.

What the references (style-references/15-classic) share: a round head about as wide as the body's shoulders
plus a little (head:body width ~1.15-1.3), head ~0.42-0.45 of the height; a pear body with a flat base; arms
hanging from just under the head that reach the legs; legs sitting forward with contrasting round soles; a light
muzzle patch low on the face; SMALL eyes (10-12 mm on a 60-st head) set just above the muzzle and fairly wide
apart; round dish ears with a light inside; often a bow or a scarf at the neck. DK, 15-20 cm.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal

PALETTES = {
    "bear": {
        "honey": {"main": "#be8245", "light": "#f3e4cd", "pad": "#f3e4cd", "nose": "#4a2c1d"},
        "brown": {},
        "cream": {"main": "#efe2c6", "light": "#f8f1e2", "pad": "#f8f1e2", "nose": "#5a3a28"},
    },
    "bunny": {"cream": {}, "grey": {"main": "#b9b6b3", "light": "#f3efe9"}},
    "cat": {"grey": {}, "ginger": {"main": "#df8f4c", "light": "#f8ecdc"}},
    "dog": {"beige": {}, "white": {"main": "#f4efe6", "light": "#fbf8f2", "ear": "#a8774f"}},
    "pig": {"pink": {}},
}
ACCENTS = {"red": "#c9343a", "blue": "#2f5fa8", "green": "#6d8b74", "teal": "#3fa5a1"}


@register
class Classic(Style):
    id = "classic"
    number = 15
    species = ("bear", "bunny", "cat", "dog", "pig")

    def look(self, species: str) -> Look:
        # soft cheek blush: every Classic card has it (the cat's whiskers then start outside it)
        L = Look(yarn=self.yarn(), head_even=4, body_even=5, ear_rel=0.85, eye_mm=10.5, eye_frac=0.50, eye_az=26,
                 blush=True)
        if species == "bunny":
            L = replace(L, muzzle_rel=0.0, head=54, body=42, body_even=5, body_top=36, sink=12,
                        arm=["mr 6", "12", "15", "even 2", "12", "even 4", "10"], arm_round=-2.0,
                        arm_dir=(0.35, -0.9, 0.5))
        if species == "cat":
            L = replace(L, muzzle_rel=0.0, head=54, body=42, body_even=5, body_top=36, sink=12,
                        eye_mm=10.5, eye_frac=0.52,
                        arm=["mr 6", "12", "15", "even 2", "12", "even 4", "10"], arm_round=-2.0,
                        arm_dir=(0.35, -0.9, 0.5))
        if species == "dog":
            L = replace(L, ear_kind="lop", ear_rounds=["mr 6", "10", "14", "16", "even 2", "14", "12", "10"],
                        ear_az=86, ear_round_frac=0.32, ear_dir=(1.0, 0.25, 0.0), ear_toward=(0.6, -1.0, 0.05))
        if species == "pig":
            L = replace(L, head=60, body=48, body_top=39, eye_mm=10.5, eye_frac=0.50, eye_az=26)
        return L

    def build(self, species: str, palette: str | None = None, accent: str | None = "red", bow: bool = True,
              **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES[sp_]
        pal = pals.get(palette or next(iter(pals))) or None
        sp = Spec(self.skeleton(f"classic_{sp_}", f"Classic {sp_}", sp_, {}))
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        info = animal(sp, sp_, L, pal=pal)
        if bow and accent:
            col = sp.colour("accent", ACCENTS.get(accent, accent))
            # a neat proportional bow tie snugly seated on the chest below the chin (zero float / head clip)
            sp.part(id="bow", flat={"width_st": 6, "rows": 3}, colour=col, pinch=0.90)
            sp.place(part="bow", on=info["body"], at={"round": round(info["neck"] * 2) / 2, "az": 0}, lift=0.3)
        return sp.s
