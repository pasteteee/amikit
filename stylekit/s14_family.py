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
        "cocoa": {"main": "#96624a", "light": "#d8b496", "pad": "#d8b496", "nose": "#2b1a14"},
        "black": {"main": "#2e2b2b", "light": "#e6c9a3", "pad": "#e6c9a3", "nose": "#1a1414"},
        "brown": {},
    },
    "bunny": {"cream": {}},
    "cat": {"grey": {}},
    "dog": {"beige": {}},
    "duck": {"yellow": {"main": "#facc58"}, "white": {"main": "#f7f4ee", "light": "#fbf9f4"}},
    "penguin": {"navy": {"main": "#23324f"}},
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
        L = Look(yarn=self.yarn(), ear="drops" if species == "dog" else None, ear_slim=0.88,
                 ear_size={"bunny": 0.9, "cat": 0.82}.get(species, 1.0))
        if species == "penguin":
            L = replace(L, eye_mm=11.5, eye_at=0.39, eye_az=29)
        elif species == "duck":
            L = replace(L, eye_mm=10, eye_az=28)
        return L

    def baby_look(self, species: str, mama: Look) -> Look:
        """The same toy with fewer stitches: a relatively bigger head and eyes, stubby limbs."""
        if species in ("duck", "penguin"):
            return replace(mama, eye_mm=6)
        return replace(mama, head=36, head_even=2, body=24, body_even=2, body_top=18, sink=5, arm=("mr 6", "8", "even 2", "7"),
                       arm_down=1.2, arm_az=84, arm_dir=(0.72, -1.0, 0.35), leg=("mr 6", "9", "even 1", "8", "even 2"),
                       leg_up=1.0, leg_az=34, leg_dir=(0.42, 0.0, 1.0), eye_mm=7.5, tail=0.5,
                       ear_size=1.15 if species == "cat" else mama.ear_size)

    def build(self, species: str, palette: str | None = None, babies: int | None = None, where: str | None = None,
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
        own = bpal is not pal
        if sp_ == "duck":
            duck(sp, L, B=54, H=42, pal=pal, bonnet="#f3a6b8")
            # at her sides, a few mm from her, the third one before her
            # (a smaller body has its middle lower when its belly is on the table beside hers)
            for i, (x, y, z, yaw) in enumerate([(-48, -13.9, 5, 16), (45, -13.9, 12, -16), (0, -13.9, 44, 0)][:babies or 2]):
                duck(sp, B, B=24, H=24, prefix=f"baby{i + 1}_", pos=[x, y, z], pal=bpal, yaw=yaw, own_yarn=own)
        elif bird:
            bean(sp, sp_, L, B=54, pal=pal)
            n = babies or 2
            for i, (x, z, yaw) in enumerate([(-56, 28, 18), (56, 26, -16), (0, 62, 0)][:n]):
                bean(sp, sp_, B, B=24, prefix=f"baby{i + 1}_" if n > 1 else "baby_", pos=[x, 0, z], pal=bpal, yaw=yaw,
                     own_yarn=own)
        else:
            mama = animal(sp, sp_, L, pal=pal)
            # a small bow tie at mama's neck adds warmth without cluttering her ears or the baby
            sp.colour("mama_bow", "#efa7b0")
            sp.part("mama_bow", preset="bow", where="neck", colour="mama_bow")
            sp.place("mama_bow", on=mama["body"])
            # in front of her, between her feet (a cub), or snug beside her right leg, turned a little toward her
            where = where or ("front" if sp_ == "bear" else "side")
            pos, yaw = ([-6, 0, 74], 3) if where == "front" else ([-66, 0, 30], 18)
            animal(sp, sp_, B, prefix="baby_", pos=pos, pal=bpal, yaw=yaw, own_yarn=own)
        return sp.s
