"""Style 13, Soft floppy (site id "floppy"; designer soft-toy look).

What the references (style-references/13-jellycat) share: a slim UPRIGHT soft pear body, taller than wide, with a
smaller head sitting on narrow shoulders; very LONG floppy ears that hang from the top of the head down past the
cheeks to the body (1.0-1.6 x the head's height), often with a contrasting inside; long thin arms hanging straight
down; long dangly legs from the front bottom; TINY wide-set dot eyes (no glint), a tiny stitched nose, no or a
tiny mouth, no blush; one muted colour (oatmeal, grey, lilac, teal, cream); light stuffing so it slumps.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal

PALETTES = {
    "bunny": {
        "oatmeal": {"main": "#e8dcc8", "light": "#f4ede2", "inner": "#f2e6d6", "nose": "#5a3d33"},
        "grey": {"main": "#a9a7a6", "light": "#d8d5d2", "inner": "#c9c6c4", "nose": "#3b3534"},
        "lilac": {"main": "#a58bd0", "light": "#f4f1f8", "inner": "#f4f1f8", "nose": "#2b2233"},
        "teal": {"main": "#3fb8c4", "light": "#8fd6dc", "inner": "#3fb8c4", "nose": "#1f3a3d"},
    },
    "dog": {"fudge": {"main": "#c9a27c", "light": "#ead9c2", "ear": "#8a6040", "nose": "#3a2a22"}},
    "elephant": {"grey": {"main": "#a9b0bb", "inner": "#f1c9cf"}},
    "bear": {"oatmeal": {"main": "#d9c4a6", "light": "#efe4d2", "nose": "#4a3428"}},
}


@register
class Jellycat(Style):
    id = "jellycat"
    number = 13
    species = ("bunny", "dog", "elephant", "bear")

    def look(self, species: str) -> Look:
        L = Look(
            yarn=self.yarn(), head=42, head_even=4, body=42, body_even=6, body_top=24, body_kind="pear",
            sink=9, head_tilt=0.02,
            arm=["mr 6", "9", "even 2", "8", "even 10"], arm_round=-1.0, arm_az=58, arm_dir=(0.2, -1, 0.4),
            leg=["mr 6", "12", "even 1", "10", "even 6"], leg_mode="dangle", leg_round=2.0, leg_az=24,
            eye_mm=7, eye_hl=False, eye_frac=0.54, eye_az=29, eye_sink=0.3, muzzle_rel=0.0, mouth=False,
            pads=False, tail=False, stuff_limbs="light", stuff_body="medium", ear_kind="lop", ear_rel=0.9,
            ear_len=34,
            # a long narrow leaf (14 st wide, 29 rounds): the preset's lop is at least 16 wide and reads as paddles
            ear_rounds=["mr 6", "9", "12", "14", "even 6", "13", "even 4", "12", "even 4", "11", "even 4", "10",
                        "even 3"])
        if species == "dog":
            L = replace(L, ear_len=22, muzzle_rel=0.3, mouth=False, ear_rounds=None)
        if species == "elephant":
            L = replace(L, ear_len=14, ear_rel=1.0, ear_rounds=None)
        if species == "bear":
            L = replace(L, muzzle_rel=0.34, ear_kind=None, ear_rel=0.9)
        return L

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES[sp_]
        pname = palette or next(iter(pals))
        pal = pals[pname]
        sp = Spec(self.skeleton(f"floppy_{sp_}_{pname}", f"Soft floppy {sp_}", sp_, {}))
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        animal(sp, sp_, L, pal=pal)
        return sp.s
