"""Style 13, Soft floppy (site id "floppy"; designer soft-toy look).

What the references (style-references/13-jellycat) and the site's previews share: a soft UPRIGHT pear body, taller than wide,
with a round head on narrow shoulders; a bunny's and a puppy's ears hang from the top of the head down past the cheeks, often
with a contrasting inside; long thin arms hanging straight down; soft legs from the front bottom; small eyes, a tiny stitched
nose and smile, a warm blush; one muted colour (oatmeal, grey, lilac, teal, cream); light stuffing so it slumps.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal

PALETTES = {
    "bunny": {
        "oatmeal": {"main": "#e2d9cb", "light": "#f3ecdf", "inner": "#979e88", "pad": "#979e88", "nose": "#e99aa6"},
        "grey": {"main": "#a9a7a6", "light": "#d8d5d2", "inner": "#c9c6c4", "pad": "#c9c6c4", "nose": "#3b3534"},
        "lilac": {"main": "#a58bd0", "light": "#f4f1f8", "inner": "#f4f1f8", "pad": "#f4f1f8", "nose": "#2b2233"},
        "teal": {"main": "#3fb8c4", "light": "#8fd6dc", "inner": "#8fd6dc", "pad": "#8fd6dc", "nose": "#1f3a3d"},
    },
    "dog": {"fudge": {"main": "#d3b396", "light": "#fbf6ee", "dark": "#8a5a3c", "nose": "#2e221d"}},
    "cat": {
        "oatmeal": {"main": "#e2d5c6", "light": "#f3ecdf", "inner": "#e8dac6", "nose": "#8a5a4a"},
        "grey": {"main": "#aba9a8", "light": "#dad7d4", "inner": "#d5c6c6", "nose": "#5e5656"},
    },
    "elephant": {"grey": {}},
    "bear": {"oatmeal": {"main": "#dccbb5", "light": "#f8f3ea", "nose": "#4a3428"}},
}


@register
class Jellycat(Style):
    id = "jellycat"
    number = 13
    species = ("bunny", "dog", "cat", "elephant", "bear")

    def look(self, species: str) -> Look:
        # the long thin arms hang straight down, the legs lie in front of the body; light stuffing
        return Look(yarn=self.yarn(), head=48, body=42, body_even=9, body_top=24, pear=True, sink=8, head_tilt=0.02,
                    arm=("mr 6", "9", "even 2", "8", "even 10"), arm_down=2.0, arm_az=82, arm_dir=(0.45, -1.0, 0.22),
                    leg=("mr 6", "12", "15", "even 1", "12", "10", "even 5"), leg_az=26, leg_dir=(0.24, -0.16, 1.0),
                    eye_mm=10.5, ear={"bunny": "lop", "dog": "hound"}.get(species),
                    ear_slim={"dog": 0.7, "bunny": 1.15}.get(species, 1.0), whiskers=False, smile="hooks", muzzle=1.0,
                    pads=species == "bunny", tail=1.0 if species == "dog" else 0,
                    stuff_limbs="light", stuff_body="medium")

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
        if sp_ == "dog":                         # (its tail is as dark as its ears)
            next(p for p in sp.s["parts"] if p["id"] == "tail")["colour"] = "dark"
        return sp.s
