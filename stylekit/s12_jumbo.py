"""Style 12, Big plush (jumbo): 30-45 cm toys in chunky yarn (`yarn="velvet"`: in Bulky chenille).

What the references (style-references/12-jumbo) share: the SAME simple bodies as small toys (a bean or a head +
body) worked with FEWER stitches in a thick yarn: the 8 mm stitch makes the size, not more rounds. Very round,
puffy, soft silhouettes; few pieces (<= 8), no fine details; one main colour + a light belly / muzzle / paw pads;
stubby short limbs (arms barely past the body's side, legs as round pads in front); big safety eyes (20-30 mm)
or small ones set wide on a big face (bunny, bear); embroidered nose and mouth. In chunky cotton or wool every
stitch shows, the way the style's own pictures do; velvet hides them.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import Look, Spec, animal, bean

PALETTES = {
    "bear": {"caramel": {"main": "#c79365", "light": "#f3e4cd", "pad": "#f3e4cd", "nose": "#2b1a14"}},
    "cat": {
        "ginger": {"main": "#e08c4e", "light": "#f8ecdc", "pad": "#f8ecdc"},
        "grey": {},
    },
    "pig": {"pink": {"pad": "#9b989a", "rose": "#7f7b81"}},
    "bunny": {"latte": {"main": "#c0a48c", "light": "#f4ece2", "pad": "#f4ece2", "inner": "#d3bba5"}},
    "dog": {"cream": {"main": "#efe2cd", "light": "#fbf6ee", "dark": "#a8774f"}},
    "penguin": {"pink": {"main": "#f0adbd", "light": "#ffffff"}, "navy": {}},
}


@register
class Jumbo(Style):
    id = "jumbo"
    number = 12
    species = ("bear", "cat", "pig", "bunny", "dog", "penguin")

    def look(self, species: str, velvet: bool = False) -> Look:
        # stubby limbs and big eyes; 8 mm stitches make the size
        yarn = self.yarn()
        if not velvet:
            yarn["weight"] = yarn["weight"].replace(" chenille", "")
        L = Look(yarn=yarn, head=54, body=42, body_even=5, body_top=33, sink=18, eye_mm=22,
                 muzzle=1.05 if species == "pig" else 1.25, chin=False, tail=1.8,
                 arm=("mr 6", "12", "14", "even 2", "12", "even 3"), arm_down=1.8, arm_dir=(0.66, -1.0, 0.39),
                 leg=("mr 6", "12", "18", "21", "even 1", "18", "even 2"), leg_dir=(0.42, -0.1, 1.0),
                 ear="drops" if species == "dog" else None,
                 ear_size={"bunny": 0.68, "pig": 0.85, "cat": 0.7}.get(species, 1.0), ear_lining=species != "bunny")
        if species == "penguin":
            L = replace(L, eye_mm=24, eye_at=0.38, eye_az=30)
        return L

    def build(self, species: str, palette: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        pals = PALETTES.get(sp_, {})
        pal = pals.get(palette or next(iter(pals), ""), None) if pals else None
        sp = Spec(self.skeleton(f"jumbo_{sp_}", f"Big plush {sp_}", sp_, {}))
        L = self.look(sp_, velvet=opts.get("yarn") in ("velvet", "chenille", "plush"))
        sp.s["yarn"] = dict(L.yarn)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        if sp_ == "penguin":
            bean(sp, sp_, L, B=48, pal=pal)
        else:
            animal(sp, sp_, L, pal=pal)
        return sp.s
