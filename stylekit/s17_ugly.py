"""17 Ugly-cute: deliberately off, funny faces that are charming, not scary.

What makes the style (style-references/17-ugly):
- One muted, saturated colour for the whole body (slate grey-blue, mustard, olive, brown), no pastel blush.
- BULGING EYEBALLS: white crocheted domes sewn on the face with a black pupil each; the pupils look in different
  directions and the two eyes differ in size and height. Half-closed lids (the top of the eyeball in the body
  colour) give the bored / grumpy look.
- A wide flat or frowning mouth, often 1-2 white buck teeth or a fang hanging over it; heavy slanted brows.
- Lumpy pear or bean body (wider at the bottom), no neck; stubby limbs that hang; small odd horns or ears.
"""
from __future__ import annotations

from . import _late_common as C
from .base import Style, register

PALETTES = {
    "slate": {"main": "#7f8fa6", "accent": "#a9b5c6"},
    "mustard": {"main": "#e3b23c", "accent": "#f0d27f"},
    "olive": {"main": "#5f7a3a", "accent": "#a7b86e"},
    "brown": {"main": "#9a6a44", "accent": "#c79b74"},
    "grey": {"main": "#6d6a70", "accent": "#bdb8c0"},
}


def eyeball(spec, name, on, rnd, az, size_st=18, look=(2.6, 30), lid=0.0, pupil_mm=8, dir=None):
    """A bulging eyeball: a white closed dome sewn on `on`, a black pupil looking toward `look` (round, az on the
    eyeball: az 0 = up, +90 = toy's left), and a lid in the body colour over the top `lid` (0..1) of it."""
    pid = f"{name}ball"
    k = size_st // 6
    rounds = ["mr 6"] + [str(6 * i) for i in range(2, k + 1)] + ["even 2", str(size_st - 6)]
    zones = []
    if lid > 0:
        r = max(1, int(round(lid * (k + 1))))
        zones.append({"rounds": [1, r + 1], "az": [-80, 80], "colour": "main"})
    C.part(spec, pid, rounds, colour="eyeball", stuff="firm", name_en="eyeball", name_ru="глазное яблоко",
           colours=zones)
    e = C.entry(spec, pid, on=on, at={"round": rnd, "az": az}, sink=3.5)
    if dir:
        e["dir"] = dir
    C.face(spec, type="safety_eye", on=pid, at={"round": look[0], "az": look[1]}, size_mm=pupil_mm,
           highlight=True, id=f"{name}_pupil")


def teeth(spec, on, rnd, n=2, az0=0.0, gap=6.0):
    for i in range(n):
        a = az0 + (i - (n - 1) / 2) * gap
        C.face(spec, type="satin", on=on, at={"round": rnd, "az": a}, width_mm=4.2, height_mm=5.0, shape="oval",
               colour="tooth", thickness_mm=1.6, id=f"tooth{i}")


def mouth_line(spec, on, rnd, w=14, sag=0.5, colour="mouth", id="mouth"):
    pts = [[rnd + sag, -w], [rnd, -w * 0.5], [rnd - 0.1, 0], [rnd, w * 0.5], [rnd + sag, w]]
    C.face(spec, type="stitch", on=on, points=pts, colour=colour, thickness_mm=1.4, id=id)


@register
class Ugly(Style):
    id = "ugly"
    number = 17
    species = ("monster", "frog", "cat", "bird", "blob")

    def build(self, species, palette=None, **opts):
        sp = self.check_species(species)
        default = {"monster": "slate", "frog": "olive", "cat": "mustard", "bird": "grey", "blob": "brown"}[sp]
        pal = PALETTES[palette or default]
        colours = dict(C.BASE_COLOURS)
        colours.update(pal)
        colours.update({"eyeball": "#f7f4ee", "tooth": "#fbfaf6", "mouth": "#2b2226"})
        titles = {"monster": ("Derpy monster", "Чудик-монстрик"), "frog": ("Grumpy frog", "Ворчливая лягушка"),
                  "cat": ("Bug-eyed cat", "Пучеглазый кот"), "bird": ("Grumpy crow", "Ворчливая ворона"),
                  "blob": ("Grumpy potato", "Ворчун-картошка")}
        spec = self.skeleton(f"ugly_{sp}", titles[sp][0], sp if sp != "blob" else "potato", colours)
        spec["title_ru"] = titles[sp][1]
        if sp == "monster":
            # tall pear: from the bottom, wide hips, narrowing to a rounded top
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 8", "dec 6 to 48 every 3", "even 4",
                    "dec 6 to 42 every 2", "even 3", "dec 6 to 12 every 1", "6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело")
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            eyeball(spec, "eyeL", "body", n - 7.5, 16, size_st=18, look=(2.4, 140), lid=0.25, pupil_mm=7)
            eyeball(spec, "eyeR", "body", n - 6.5, -15, size_st=12, look=(2.2, -60), lid=0.0, pupil_mm=6)
            mouth_line(spec, "body", n - 11.0, w=16, sag=-0.4)
            teeth(spec, "body", n - 12.6, n=2, az0=-2, gap=7.0)
            C.part(spec, "horn", ["mr 4", "6", "even 2"], colour="accent", end="open", stuff="light",
                   name_en="horn", name_ru="рожка")
            C.entry(spec, "horn", on="body", at={"round": n - 3.5, "az": 72}, dir=[0.9, 1, 0], name="hornL")
            C.entry(spec, "horn", on="body", at={"round": n - 2.5, "az": -60}, dir=[-0.6, 1, 0.1], name="hornR")
            C.part(spec, "arm", ["mr 6", "10", "even 2", "8", "even 6"], end="open", stuff="light",
                   name_en="arm", name_ru="лапка")
            C.entry(spec, "arm", on="body", at={"round": n - 11, "az": 86}, dir=[0.6, -1, 0.1], mirror=True,
                    seam="flat")
            C.part(spec, "leg", ["mr 6", "12", "even 3", "10"], end="open", stuff="firm",
                   name_en="leg", name_ru="ножка")
            C.entry(spec, "leg", on="body", at={"round": 5, "az": 30}, dir=[0.15, -0.6, 1], mirror=True)
        elif sp == "frog":
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 6", "dec 6 to 42 every 2", "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", squash=0)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            eyeball(spec, "eyeL", "body", n - 3.5, 22, size_st=18, look=(2.0, 15), lid=0.5, pupil_mm=7,
                    dir=[0.3, 1, 0.55])
            eyeball(spec, "eyeR", "body", n - 3.0, -22, size_st=18, look=(1.8, -25), lid=0.45, pupil_mm=7,
                    dir=[-0.3, 1, 0.55])
            mouth_line(spec, "body", n - 7.0, w=20, sag=-0.6)
            C.part(spec, "leg", ["mr 6", "12", "even 2", "9", "even 2"], end="open", stuff="light",
                   name_en="leg", name_ru="лапка")
            C.entry(spec, "leg", on="body", at={"round": 4, "az": 28}, dir=[0.2, -0.4, 1], mirror=True)
        elif sp == "cat":
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 9", "dec 6 to 42 every 2", "even 2",
                    "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело")
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            spec["colours"]["inner"] = pal["main"]
            # two separate tall cones (a merged pair read as a box / hat): narrower, set apart and leaning out
            C.part(spec, "ear", ["mr 4", "6", "8", "10", "12", "14", "16", "even 3"], end="open", stuff="light",
                   spoon=0.4, name_en="ear", name_ru="ухо")
            C.entry(spec, "ear", on="body", at={"round": n - 2.2, "az": 42}, dir=[0.9, 1, 0.05], mirror=True)
            eyeball(spec, "eyeL", "body", n - 6.5, 32, size_st=18, look=(2.0, 55), lid=0.0, pupil_mm=8,
                    dir=[0.6, 0, 1])
            eyeball(spec, "eyeR", "body", n - 6.5, -32, size_st=18, look=(2.0, -55), lid=0.0, pupil_mm=8,
                    dir=[-0.6, 0, 1])
            C.face(spec, type="satin", on="body", at={"round": n - 5.8, "az": 0}, width_mm=8, height_mm=6,
                   shape="triangle", colour="mouth", thickness_mm=1.4, id="nose")
            # body worked bottom-up: a U drawn "down" in rounds is an arch on the toy, i.e. a frown
            C.smile(spec, "body", n - 9.0, w=12, depth=1.3, thickness=1.3)
            C.part(spec, "arm", ["mr 6", "10", "even 2", "8", "even 7"], end="open", stuff="light",
                   name_en="arm", name_ru="лапка")
            C.entry(spec, "arm", on="body", at={"round": n - 11, "az": 75}, dir=[0.4, -1, 0.3], mirror=True,
                    seam="flat")
        elif sp == "bird":
            body = ["mr 6", "inc 6 to 36", "inc 6 to 48 every 2", "even 14", "dec 6 to 36 every 2", "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело")
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            # big white eye rings with small pupils and angry lids, a white frill, a dark beak
            eyeball(spec, "eyeL", "body", n - 6.5, 20, size_st=18, look=(1.6, 0), lid=0.35, pupil_mm=8)
            eyeball(spec, "eyeR", "body", n - 6.5, -20, size_st=18, look=(1.6, 0), lid=0.35, pupil_mm=8)
            spec["colours"]["beak"] = "#3a3438"
            C.part(spec, "beak", ["mr 4", "6", "8"], colour="beak", end="open", stuff="light",
                   name_en="beak", name_ru="клюв")
            C.entry(spec, "beak", on="body", at={"round": n - 9.5, "az": 0}, dir=[0, -0.4, 1])
            C.part(spec, "frill", ["ring 48", "shells 7 every 6"], colour="eyeball", end="open", stuff="none",
                   name_en="frill", name_ru="воротничок")
            C.entry(spec, "frill", on="body", at={"round": n - 13}, around=True)
            C.part(spec, "wing", ["mr 6", "9", "even 4", "7"], end="open", stuff="none", flatten=0.85,
                   name_en="wing", name_ru="крыло")
            C.entry(spec, "wing", on="body", at={"round": n - 15, "az": 88}, dir=[0.3, -1, -0.1], mirror=True,
                    seam="flat")
        elif sp == "blob":
            body = ["ch 7", "inc 6 to 38", "inc 6 to 50 every 2", "even 10", "dec 6 to 38 every 2",
                    "dec 6 to 8"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", squash=0)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            C.eyes(spec, "body", n - 7.0, 16, 6)
            C.brows(spec, "body", n - 5.4, 16, w=10, angry=False, thickness=1.6)   # bottom-up: flipped
            C.smile(spec, "body", n - 10.5, w=7, depth=1.0, thickness=1.3)          # bottom-up: a frown
            spots = [[n - 3, 50], [n - 11, -45], [n - 13, 70], [n - 5, -70]]
            for i, (r, a) in enumerate(spots):
                C.face(spec, type="satin", on="body", at={"round": r, "az": a}, width_mm=4, height_mm=3,
                       shape="oval", colour="accent", thickness_mm=1.0, id=f"spot{i}")
            C.part(spec, "leg", ["mr 6", "9", "even 1"], end="open", stuff="light", name_en="leg",
                   name_ru="ножка")
            C.entry(spec, "leg", on="body", at={"round": 3, "az": 40}, dir=[0.3, -1, 0.4], mirror=True)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
