"""Style 14, Mama and baby: two toys of one species from ONE construction.

What the references (style-references/14-family) share: the mama is a classic sitting animal (or a bean bird);
the baby is the SAME animal with ~0.5-0.6 of the stitch counts (0.35-0.5 of her height), with a relatively bigger
head and eyes, in the same palette, sitting right next to her leg, between her paws, or several ducklings around a
duck; the pair touch so it reads as one group; one accessory each at most (a bonnet / bow on the mama).

The engine builds both in one spec: the mama is the first root, each baby is a second root (`pos`) next to her,
turned a little toward her. The written pattern lists both toys' pieces (baby pieces are prefixed "baby_").
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal, bean, duck

PALETTES = {
    "bear": {
        "cocoa": {"main": "#8f5940", "light": "#d8b496", "pad": "#d8b496", "nose": "#2b1a14"},
        "black": {"main": "#2e2b2b", "light": "#e6c9a3", "pad": "#e6c9a3", "nose": "#1a1414"},
        "brown": {},
    },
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
    charm = ("tilt",)            # worn hoods and babies are fitted to a level head
    species = ("bear", "bunny", "cat", "dog", "duck", "penguin")

    def mama_look(self, species: str) -> Look:
        L = Look(yarn=self.yarn(), head_even=4, body_even=6, eye_mm=11, eye_frac=0.49, eye_az=25, ear_rel=0.88)
        if species in ("bunny", "cat"):
            L = replace(L, muzzle_rel=0.0, head=54, body=42, body_even=6, body_top=36, sink=11,
                        eye_frac=0.45 if species == "bunny" else 0.49,
                        arm=["mr 6", "12", "15", "even 2", "12", "even 4", "10"], arm_round=-2.0,
                        arm_dir=(0.35, -0.9, 0.5))
        if species == "dog":
            L = replace(L, ear_kind="lop", ear_rounds=["mr 6", "10", "14", "16", "even 2", "14", "12", "10"],
                        ear_az=86, ear_round_frac=0.32, ear_dir=(1.0, 0.25, 0.0), ear_toward=(0.6, -1.0, 0.05))
        if species in ("duck", "penguin"):
            L = replace(L, eye_mm=12, eye_frac=0.55, eye_az=22, belly=species == "penguin")
        return L

    def baby_look(self, species: str, mama: Look) -> Look:
        if species in ("duck", "penguin"):
            return replace(mama, eye_mm=max(7, mama.eye_mm - 4), eye_az=24, blush=True)
        B = replace(
            mama, head=24, head_even=1, body=18, body_even=2, body_top=15, sink=5,
            arm=["mr 6", "8", "even 2", "7"], arm_round=-1.0, arm_az=86, arm_dir=(0.55, -0.85, 0.35),
            leg=["mr 6", "9", "even 1", "8", "even 2"], leg_round=None, leg_az=32,
            eye_mm=5.8, eye_frac=0.50, eye_az=28,
            ear_rel=1.0, ear_len=(4 if species == "bunny" else None),
            muzzle_rel=(0.30 if mama.muzzle_rel > 0 else 0.0),
            blush=True)
        if species == "bear":
            B = replace(B, ear_rounds=["mr 5", "10", "even 1", "8"])
        if species == "bunny":
            B = replace(B, ear_rounds=["mr 6", "10", "even 3", "8"])
        if species == "dog":
            B = replace(B, ear_rounds=["mr 6", "9", "12", "even 2", "10", "8"],
                        ear_az=88, ear_round_frac=0.34, ear_dir=(1.0, 0.28, 0.0), ear_toward=(0.75, -1.0, 0.05))
        return B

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
            # smaller ducklings sit lower in local Y so their bellies rest on the same floor (Y = 0) as mama
            for i, (x, y, z, yaw) in enumerate([(-62, -10.9, 32, 16), (62, -10.9, 28, -16), (0, -10.9, 74, 0)][:n]):
                duck(sp, replace(L, eye_mm=7.5, blush=True), B=24, H=24, prefix=f"baby{i + 1}_", pos=[x, y, z],
                     pal=bpal, yaw=yaw)
        elif bird:
            bean(sp, sp_, L, B=54, even=8, pal=pal)
            n = babies or 2
            spots = [(-56, 28, 18), (56, 26, -16), (0, 62, 0)][:n]
            for i, (x, z, yaw) in enumerate(spots):
                bean(sp, sp_, B, B=24, even=5, prefix=f"baby{i + 1}_" if n > 1 else "baby_", pos=[x, 0, z],
                     pal=bpal, yaw=yaw)
        else:
            mama = animal(sp, sp_, L, pal=pal)
            # a small bow tie at mama's neck adds warmth without cluttering her ears or the baby
            bow_col = sp.colour("mama_bow", "#e5989b")
            sp.part(id="mama_bow", flat={"width_st": 6, "rows": 3}, colour=bow_col, pinch=0.88)
            sp.place(part="mama_bow", on=mama["body"], at={"round": round(mama["neck"] * 2) / 2, "az": 0}, lift=0.3)
            wide = L.body >= 48
            if where == "front":
                pos, yaw = [0, 0, 58 if wide else 56], 0
            else:
                # snug beside mama's right leg, turned gently toward her, with zero arm/ear overlap
                dx = 72 if sp_ == "dog" else (60 if wide else 56)
                pos, yaw = [-dx, 0, 26], 18
            animal(sp, sp_, B, prefix="baby_", pos=pos, pal=bpal, yaw=yaw)
        return sp.s
