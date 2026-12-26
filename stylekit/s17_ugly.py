"""17 Ugly-cute: deliberately off, funny faces that are charming, not scary.

What makes the style (style-references/17-ugly):
- One muted, saturated colour for the whole body (slate grey-blue, mustard, olive, brown), no pastel blush.
- BULGING EYEBALLS: white crocheted domes sewn on the face with a black pupil each; the pupils look in different
  directions and the two eyes differ in size and height. Half-closed lids (the top of the eyeball in the body
  colour) give the bored / grumpy look, with the pupil always cleanly on the white lower/front face.
- A wide flat or frowning mouth, often 1-2 white buck teeth hanging directly from the mouth line; grumpy brows.
- Lumpy pear or bean body (wider at the bottom), grounded flat on the floor; stubby hanging arms; crooked ears/horns.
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


def eyeball(spec, name, on, rnd, az, size_st=18, look=(1.7, 170), lid=0.0, pupil_mm=7.5, dir=None):
    """A bulging eyeball: an open white dome sewn flat against `on` with `front=[0, 1, 0]` so az=0 is ALWAYS UP
    and az=180 is DOWN. `lid` > 0: a flat circle in the body colour sewn over its top is the droopy eyelid, down to just
    under the middle of the ball at 0.5; `look=(round, az)` places the black pupil cleanly on the white lower/front face
    (az ~120..240)."""
    pid = f"{name}ball"
    side_en, side_ru = ("left", "левое") if name.endswith("L") else ("right", "правое")
    k = size_st // 6
    rounds = ["mr 6"] + [str(6 * i) for i in range(2, k + 1)] + ["even 2", str(max(6, size_st - 6))]
    C.part(spec, pid, rounds, colour="eyeball", end="open", stuff="firm",
           name_en=f"{side_en} eyeball", name_ru=f"{side_ru} глазное яблоко")
    e = C.entry(spec, pid, on=on, at={"round": rnd, "az": az}, sink=3.5, front=[0, 1, 0])
    if dir:
        e["dir"] = dir
    if lid > 0:
        C.part(spec, f"{name}lid", ["mr 6"] + [str(6 * i) for i in range(2, k + 2)], colour="main", end="open", stuff="none",
               name_en=f"{side_en} eyelid", name_ru=f"{side_ru} веко")
        C.entry(spec, f"{name}lid", on=pid, at={"round": round(k + 1.1 + (0.5 - lid) * 1.8 * k, 2), "az": 0}, applique=True, lift=0.6)
    C.face(spec, type="safety_eye", on=pid, at={"round": look[0], "az": look[1]}, size_mm=pupil_mm,
           highlight=True, id=f"{name}_pupil")


def teeth(spec, on, rnd, n=2, az0=0.0, gap=8.0):
    for i in range(n):
        a = az0 + (i - (n - 1) / 2) * gap
        C.face(spec, type="satin", on=on, at={"round": rnd, "az": a}, width_mm=4.2, height_mm=4.6, shape="oval",
               colour="tooth", thickness_mm=1.5, id=f"tooth{i}")


def mouth_line(spec, on, rnd, w=16, sag=0.5, colour="mouth", id="mouth"):
    pts = [[rnd + sag, -w], [rnd, -w * 0.5], [rnd - 0.1, 0], [rnd, w * 0.5], [rnd + sag, w]]
    C.face(spec, type="stitch", on=on, points=pts, colour=colour, thickness_mm=1.5, id=id)


@register
class Ugly(Style):
    id = "ugly"
    number = 17
    charm = None
    species = ("monster", "frog", "cat", "bird", "blob")

    def build(self, species, palette=None, **opts):
        sp = self.check_species(species)
        default = {"monster": "slate", "frog": "olive", "cat": "mustard", "bird": "grey", "blob": "brown"}[sp]
        pal = PALETTES.get(palette or default, PALETTES[default])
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
            # Mismatched eyeballs: big sleepy left, smaller wide-eyed right, zero midline overlap
            eyeball(spec, "eyeL", "body", n - 9.0, 23, size_st=18, look=(1.8, 160), lid=0.45, pupil_mm=7.5,
                    dir=[0.3, 0.05, 1.0])
            eyeball(spec, "eyeR", "body", n - 8.0, -21, size_st=12, look=(1.7, -145), lid=0.2, pupil_mm=6.0,
                    dir=[-0.3, 0.05, 1.0])
            C.face(spec, type="satin", on="body", at={"round": n - 11.4, "az": 0}, width_mm=6.5, height_mm=4.5,
                   shape="triangle", colour="mouth", thickness_mm=1.3, id="nose")
            mouth_line(spec, "body", n - 13.0, w=18, sag=0.8)
            # Buck teeth hanging directly from the mouth line
            teeth(spec, "body", n - 13.6, n=2, az0=-1.5, gap=12.0)
            C.part(spec, "horn", ["mr 4", "6", "8", "even 2"], colour="accent", end="open", stuff="light",
                   name_en="horn", name_ru="рожка")
            C.entry(spec, "horn", on="body", at={"round": n - 3.5, "az": 68}, dir=[0.85, 1, 0], name="hornL")
            C.entry(spec, "horn", on="body", at={"round": n - 2.6, "az": -55}, dir=[-0.55, 1, 0.1], name="hornR")
            C.part(spec, "arm", ["mr 6", "10", "even 2", "8", "even 5", "6"], end="open", stuff="light",
                   name_en="arm", name_ru="лапка")
            C.entry(spec, "arm", on="body", at={"round": n - 12.5, "az": 86}, dir=[0.55, -1, 0.1], mirror=True,
                    seam="flat")
            # Grounded sitting feet along the floor plane (body rests solidly on the floor)
            C.part(spec, "leg", ["mr 6", "12", "even 2", "10"], end="open", stuff="firm",
                   name_en="leg", name_ru="ножка")
            C.entry(spec, "leg", on="body", at={"round": 5.7, "az": 34}, dir=[0.25, -0.2, 1.0], mirror=True, sink=3)
        elif sp == "frog":
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 6", "dec 6 to 42 every 2", "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", squash=0)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            # Bulging sleepy frog eyes: lids cleanly on TOP, pupils cleanly on WHITE front/lower face, zero overlap
            eyeball(spec, "eyeL", "body", n - 4.5, 29, size_st=18, look=(1.9, 175), lid=0.5, pupil_mm=7.5,
                    dir=[0.35, 0.55, 0.85])
            eyeball(spec, "eyeR", "body", n - 4.0, -27, size_st=18, look=(1.8, -165), lid=0.45, pupil_mm=6.5,
                    dir=[-0.35, 0.55, 0.85])
            mouth_line(spec, "body", n - 8.5, w=22, sag=-0.7)
            teeth(spec, "body", n - 9.2, n=1, az0=6.0)
            # Grounded forward sitting feet resting at floor level (not lifting body off ground)
            C.part(spec, "leg", ["mr 6", "12", "even 2", "9", "even 1"], end="open", stuff="light",
                   name_en="leg", name_ru="лапка")
            C.entry(spec, "leg", on="body", at={"round": 6.0, "az": 36}, dir=[0.3, -0.2, 1.0], mirror=True, sink=3)
        elif sp == "cat":
            body = ["mr 6", "inc 6 to 42", "inc 6 to 54 every 2", "even 9", "dec 6 to 42 every 2", "even 2",
                    "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело")
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            spec["colours"]["inner"] = pal["main"]
            # Crooked uneven ears (asymmetric: tall perky left ear, shorter flopped-out right ear)
            C.part(spec, "ear_l", ["mr 4", "6", "8", "10", "12", "14", "16", "even 2"], end="open", stuff="light",
                   spoon=0.4, name_en="left ear", name_ru="левое ухо")
            C.part(spec, "ear_r", ["mr 4", "6", "8", "10", "12", "14", "even 1"], end="open", stuff="light",
                   spoon=0.4, name_en="right ear", name_ru="правое ухо")
            C.entry(spec, "ear_l", name="earL", on="body", at={"round": n - 2.6, "az": 48}, dir=[0.7, 1.0, 0.05])
            C.entry(spec, "ear_r", name="earR", on="body", at={"round": n - 3.6, "az": -54}, dir=[-1.0, 0.7, 0.15])
            # Mismatched bulging eyeballs (different sizes, heights, lids, gaze)
            eyeball(spec, "eyeL", "body", n - 7.8, 28, size_st=18, look=(1.8, 155), lid=0.4, pupil_mm=7.5,
                    dir=[0.4, 0.0, 1.0])
            eyeball(spec, "eyeR", "body", n - 8.8, -26, size_st=12, look=(1.7, -145), lid=0.0, pupil_mm=6.5,
                    dir=[-0.4, 0.0, 1.0])
            # Nose cleanly BELOW the eyes (bottom-up body: smaller round = lower!)
            C.face(spec, type="satin", on="body", at={"round": n - 10.6, "az": 0}, width_mm=7.5, height_mm=5.5,
                   shape="triangle", colour="mouth", thickness_mm=1.4, id="nose")
            # Grumpy frown below nose + one cheeky buck tooth
            C.smile(spec, "body", n - 12.2, w=13, depth=1.2, thickness=1.4)
            C.face(spec, type="satin", on="body", at={"round": n - 12.7, "az": -5.0}, width_mm=3.6, height_mm=4.0,
                   shape="oval", colour="tooth", thickness_mm=1.4, id="tooth0")
            C.part(spec, "arm", ["mr 6", "10", "even 2", "8", "even 5", "6"], end="open", stuff="light",
                   name_en="arm", name_ru="лапка")
            C.entry(spec, "arm", on="body", at={"round": n - 12.0, "az": 80}, dir=[0.5, -1, 0.25], mirror=True,
                    seam="flat")
        elif sp == "bird":
            body = ["mr 6", "inc 6 to 36", "inc 6 to 48 every 2", "even 14", "dec 6 to 36 every 2", "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело")
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            # Asymmetric sleepy eyeballs: pupils cleanly on white below the grey lids
            eyeball(spec, "eyeL", "body", n - 8.2, 24, size_st=18, look=(1.8, 175), lid=0.45, pupil_mm=7.5,
                    dir=[0.3, 0.0, 1.0])
            eyeball(spec, "eyeR", "body", n - 7.2, -22, size_st=12, look=(1.7, -170), lid=0.35, pupil_mm=6.0,
                    dir=[-0.3, 0.0, 1.0])
            spec["colours"]["beak"] = "#3a3438"
            C.part(spec, "beak", ["mr 4", "6", "8"], colour="beak", end="open", stuff="light",
                   name_en="beak", name_ru="клюв")
            C.entry(spec, "beak", on="body", at={"round": n - 10.8, "az": 0}, dir=[0, -0.35, 1])
            C.part(spec, "frill", ["ring 48", "shells 7 every 6"], colour="eyeball", end="open", stuff="none",
                   name_en="frill", name_ru="воротничок")
            C.entry(spec, "frill", on="body", at={"round": n - 14}, around=True)
            # Lightly stuffed wings angled cleanly outward so zero collision with body
            C.part(spec, "wing", ["mr 6", "9", "even 4", "7"], end="open", stuff="light", flatten=0.8,
                   name_en="wing", name_ru="крыло")
            C.entry(spec, "wing", on="body", at={"round": n - 16, "az": 88}, dir=[0.75, -0.75, -0.15], mirror=True,
                    seam="flat")
        elif sp == "blob":
            body = ["mr 6", "inc 6 to 36", "inc 6 to 48 every 2", "even 10", "dec 6 to 36 every 2", "dec 6 to 6"]
            C.part(spec, "body", body, stuff="firm", name_en="body", name_ru="тело", squash=0, flatten=0.16)
            C.entry(spec, "body", axis=[0, 1, 0])
            n = C.nrounds(body)
            # Genuinely asymmetric potato: mismatched eye sizes/heights (mirror=False), uneven grumpy brows, buck tooth
            C.face(spec, type="safety_eye", on="body", at={"round": n - 8.2, "az": 18}, size_mm=8.5,
                   highlight=True, id="eyeL")
            C.face(spec, type="safety_eye", on="body", at={"round": n - 7.0, "az": -15}, size_mm=6.0,
                   highlight=True, id="eyeR")
            # Asymmetric grumpy brows (bottom-up body: inner end lower -> smaller round)
            C.face(spec, type="stitch", on="body", points=[[n - 7.1, 10], [n - 5.6, 26]],
                   colour="mouth", thickness_mm=1.6, id="browL")
            C.face(spec, type="stitch", on="body", points=[[n - 5.9, -9], [n - 5.2, -23]],
                   colour="mouth", thickness_mm=1.5, id="browR")
            C.smile(spec, "body", n - 11.2, w=10, depth=1.1, thickness=1.4)          # bottom-up: a frown
            teeth(spec, "body", n - 11.5, n=1, az0=4.5)
            spots = [[n - 3, 50], [n - 11, -45], [n - 13, 70], [n - 5, -70]]
            for i, (r, a) in enumerate(spots):
                C.face(spec, type="satin", on="body", at={"round": r, "az": a}, width_mm=4, height_mm=3,
                       shape="oval", colour="accent", thickness_mm=1.0, id=f"spot{i}")
            # Grounded forward stub legs resting on the floor plane
            C.part(spec, "leg", ["mr 6", "9", "even 1"], end="open", stuff="light", name_en="leg",
                   name_ru="ножка")
            C.entry(spec, "leg", on="body", at={"round": 4.6, "az": 38}, dir=[0.3, -0.2, 1.0], mirror=True, sink=2.5)
        spec["colour_names_ru"] = C.colours_ru(spec["colours"])
        return C.finish(spec)
