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
        "oatmeal": {"main": "#e4dacb", "light": "#f0e9de", "inner": "#a9b59e", "pad": "#a9b59e", "nose": "#e5a3ad"},
        "grey": {"main": "#a9a7a6", "light": "#d8d5d2", "inner": "#c9c6c4", "pad": "#c9c6c4", "nose": "#3b3534"},
        "lilac": {"main": "#a58bd0", "light": "#f4f1f8", "inner": "#f4f1f8", "pad": "#f4f1f8", "nose": "#2b2233"},
        "teal": {"main": "#3fb8c4", "light": "#8fd6dc", "inner": "#8fd6dc", "pad": "#8fd6dc", "nose": "#1f3a3d"},
    },
    "dog": {"fudge": {"main": "#c9a27c", "light": "#ead9c2", "ear": "#8a6040", "nose": "#3a2a22"}},
    "cat": {
        "oatmeal": {"main": "#d8cec0", "light": "#efe8dd", "inner": "#d8c4c0", "nose": "#9e7c78"},
        "grey": {"main": "#aba9a8", "light": "#dad7d4", "inner": "#d5c6c6", "nose": "#5e5656"},
    },
    "elephant": {"grey": {"main": "#a9b0bb", "inner": "#f1c9cf"}},
    "bear": {"oatmeal": {"main": "#d9c4a6", "light": "#efe4d2", "nose": "#4a3428"}},
}


@register
class Jellycat(Style):
    id = "jellycat"
    number = 13
    species = ("bunny", "dog", "cat", "elephant", "bear")

    def look(self, species: str) -> Look:
        L = Look(
            yarn=self.yarn(), head=48, head_even=6, body=42, body_even=12, body_top=24, body_kind="pear",
            sink=10, head_tilt=0.02,
            arm=["mr 6", "9", "even 2", "8", "even 10"], arm_round=-2.0, arm_az=82, arm_dir=(0.45, -1.0, 0.22),
            leg=["mr 6", "12", "even 1", "10", "even 6"], leg_mode="dangle", leg_round=None, leg_az=26,
            leg_dir=(0.22, -0.08, 1.0),
            eye_mm=7.5, eye_hl=False, eye_frac=0.58, eye_az=21, eye_sink=0.35, muzzle_rel=0.0, mouth=False,
            pads=True, tail=False, stuff_limbs="light", stuff_body="medium", ear_kind="lop", ear_rel=0.9,
            ear_az=90, ear_round_frac=0.32, ear_dir=(1.0, 0.22, -0.05), ear_toward=(0.75, -1.0, -0.02),
            ear_relax=16, ear_clear=18.0,
            # graceful drooping bashful leaf (14 st wide, 22 rounds -> ~1.3-1.4x head height)
            ear_rounds=["mr 6", "9", "12", "14", "even 5", "13", "even 4", "12", "even 3", "11", "even 2", "10",
                        "even 1"])
        if species == "dog":
            L = replace(L, muzzle_rel=0.30, mouth=False, pads=False,
                        ear_rounds=["mr 6", "10", "13", "15", "even 4", "14", "even 3", "12", "even 2", "10"],
                        ear_az=88, ear_round_frac=0.28, ear_dir=(1.0, 0.26, -0.05), ear_toward=(0.85, -1.0, 0.05),
                        ear_relax=8, ear_clear=None)
        if species == "cat":
            L = replace(L, muzzle_rel=0.0, mouth=False, pads=False, ear_kind=None, ear_rounds=None, ear_rel=0.85)
        if species == "elephant":
            L = replace(L, ear_len=13, ear_rel=0.95, ear_rounds=None, pads=False,
                        ear_az=94, ear_round_frac=0.38, ear_dir=(1.0, 0.28, -0.25), ear_toward=(1.0, -0.5, -0.2),
                        ear_relax=24, ear_clear=19.0)
        if species == "bear":
            L = replace(L, muzzle_rel=0.32, ear_kind=None, ear_rounds=None, ear_rel=0.85, pads=False)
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
