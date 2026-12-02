"""Styles 01-05 as classes. Numbers come from skill/styles.json (amikit#2) and were tuned against the reference
photos in project files style-references/01-mini .. 05-food (internal, never published)."""
from __future__ import annotations

from . import species as S
from .base import Host, Style, register

FINGERING = {"weight": "Fingering", "hook_mm": 2.0, "stitch_mm": 3.0, "round_mm": 2.7, "thickness_mm": 1.4}
SPORT = {"weight": "Sport", "hook_mm": 2.25, "stitch_mm": 3.5, "round_mm": 3.2, "thickness_mm": 1.7}
DK = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
BULKY = {"weight": "Bulky chenille", "hook_mm": 6.0, "stitch_mm": 8.0, "round_mm": 7.0, "thickness_mm": 4.0}


def head_steps(M, even=None):
    """Designers' round head: +6 to M-12, the last two increases every other round, a short band, slow first
    decreases (full low cheeks), quick close (recipes §2)."""
    even = even if even is not None else max(1, M // 15)
    return ["mr 6", f"inc 6 to {M - 12}", f"inc 6 to {M} every 2", f"even {even}", f"dec 6 to {M - 12} every 2",
            "dec 6 to 6"]


# --------------------------------------------------------------------------------------------- 01 mini
@register
class MiniKeychain(Style):
    """01 Mini keychain, 4-6 cm, Fingering. 6 of the 10 references are a tiny chibi (separate head ~1.3x the
    body, stubby limbs, small eyes set wide) hanging from a key ring; the rest are one bean. plan: chibi | bean."""
    id = "mini"
    yarn = FINGERING
    options = {"plan": "chibi", "ring": True}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Mini {sp.title} Keychain")
        self.colour("main", sp.colours["main"])
        if o["plan"] == "bean":
            steps = ["mr 6", "inc 6 to 30", "inc 6 to 36 every 2", "even 7", "dec 6 to 30 every 2", "dec 6 to 6"]
            body = self.part("body", rounds=steps, colour="main", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            host = Host("body", steps, crown_at_start=False)
            S.body_marks(self, sp, body, host.n)
            S.add_ears(self, sp, host, size=0.8)
            S.add_face(self, sp, host, eye_from_top=host.n * 0.45, eye_az=26, eye_mm=6, blush_mm=5, mouth_k=0.6)
            self.part("arm", rounds=["mr 5", "even 2"], colour="main", end="open", stuff="light")
            self.place("arm", on="body", at={"round": host.r(host.n * 0.62), "az": 55}, dir=[-0.3, -0.4, 1],
                       mirror=True, seam="flat")
            self.part("foot", rounds=["mr 6", "9", "even 1"], colour="main", end="open", stuff="light",
                      flatten=0.4)
            self.place("foot", on="body", at={"round": 2.5, "az": 30}, dir=[0.3, -0.4, 1], mirror=True)
            S.add_tail(self, sp, host, at_round=4, size=0.5)
            crown = "body"
        else:
            hs = head_steps(36, even=2)
            bs = ["mr 6", "inc 6 to 24", "27", "even 3", "24", "21"]
            body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            self.part("head", rounds=hs, colour="main", stuff="firm")
            self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=9,
                       sink_dir="axis")
            host = Host("head", hs, crown_at_start=True)
            S.body_marks(self, sp, body, len(bs) + 4)
            if "cow_spots" in sp.marks:
                body["colours"] = body.get("colours", [])[:1]
            S.add_ears(self, sp, host, size=1.0)
            S.add_face(self, sp, host, eye_from_top=host.n * 0.56, eye_az=27, eye_mm=6, blush_mm=5, mouth_k=0.6)
            arm_col = "dark" if "panda" in sp.marks else "main"
            self.part("arm", rounds=["mr 5", "6", "even 3"], colour=arm_col, end="open", stuff="light")
            self.place("arm", on="body", at={"round": 7.5, "az": 68}, dir=[0.15, -1, 0.35], mirror=True,
                       seam="flat")
            self.part("leg", rounds=["mr 6", "9", "even 2"], colour=arm_col, end="open", stuff="firm")
            self.place("leg", on="body", at={"round": 2.2, "az": 38}, dir=[0.12, -1, 0.25], mirror=True)
            S.add_tail(self, sp, Host("body", bs, False), at_round=3, size=0.45)
            crown = "head"
        if o.get("ring"):
            at = {"round": "start"} if crown == "head" else {"round": "end"}
            self.part("loop", name_ru="петелька", name_en="hanging loop", colour="main", cord={"length_mm": 15, "thickness_mm": 1.6, "ring": True,
                                                  "slip_back": False})
            self.place("loop", on=crown, at=at, dir=[0, 1, 0], toward=[0, 0, 1])
            self.colour("metal", "#c9ccd3")
            self.part("key_ring", name_ru="кольцо для ключей", name_en="key ring", colour="metal", cord={"length_mm": 82, "thickness_mm": 1.4, "ring": True,
                                                       "metal": True})
            self.place("key_ring", on=crown, at=at, dir=[0, 1, 0], toward=[1, 0, 0])
        return spec


# ------------------------------------------------------------------------------------------ 02 longleg
@register
class LongLegged(Style):
    """02 Long-legged, 20-32 cm, Sport. Round head on a small slim body; legs 1.3-1.6x the body height, arms about
    the body's height, all thin tubes; small eyes set wide; contrast paws; stripes on the body or legs."""
    id = "longleg"
    yarn = SPORT
    options = {"stripes": "body", "accent": "#e9e2d6", "paws": True, "leg_rounds": 24, "pose": "sit"}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Long-legged {sp.title}")
        self.colour("main", sp.colours["main"]); self.colour("light", sp.colours["light"])
        acc = self.colour("accent", o["accent"])
        hs = head_steps(54, even=3)
        bs = ["mr 6", "inc 6 to 36", "even 5", "33", "even 2", "30", "even 2", "27", "even 1", "24"]
        body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        from .base import n_rounds
        nb = n_rounds(bs)
        if o["stripes"] == "body":
            body["colours"] = [{"rounds": [r, r + 1], "colour": acc} for r in range(5, nb + 1, 4)]
        S.body_marks(self, sp, body, nb)
        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=7, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.2 if sp.ear in ("long", "lop") else 1.0 if sp.ear == "round" else 0.7)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.56, eye_az=25, eye_mm=8, blush_mm=8)
        L = int(o["leg_rounds"])
        leg = ["mr 6", "12", "15", "even 2", "12", "even 1", "11", f"even {L}"]
        paw = "light" if o["paws"] else "main"
        limb_col = "dark" if "panda" in sp.marks else "main"
        lz = [{"rounds": [1, 5], "colour": paw}]
        if o["stripes"] == "legs":
            lz += [{"rounds": [r, r + 1], "colour": acc} for r in range(9, 7 + L, 4)]
        self.part("leg", rounds=leg, colour=limb_col, end="open", stuff="light", colours=lz)
        if o["pose"] == "sit":
            # sitting on the floor, legs straight out in front (the photo pose of most long-legged dolls)
            self.place("leg", on="body", at={"round": 3.5, "az": 26}, dir=[0.12, -0.3, 1], mirror=True,
                       seam="flat")
        else:
            self.place("leg", on="body", at={"round": 2.6, "az": 34}, dir=[0.08, -1, 0.06], mirror=True,
                       seam="flat")
        A = max(12, int(L * 0.6))
        arm = ["mr 6", "10", "even 2", "9", f"even {A}"]
        self.part("arm", rounds=arm, colour=limb_col, end="open", stuff="light",
                  colours=[{"rounds": [1, 3], "colour": paw}])
        self.place("arm", on="body", at={"round": nb - 1.5, "az": 80},
                   dir=[0.25, -1, 0.25] if o["pose"] == "sit" else [0.22, -1, 0.05], mirror=True,
                   seam="flat", avoid=True)
        S.add_tail(self, sp, Host("body", bs, False), at_round=4, size=1.0)
        return spec


# ------------------------------------------------------------------------------------------- 03 chibi
@register
class Chibi(Style):
    """03 Chibi / kawaii, 10-15 cm, DK. Head 1.4-1.7x the body width and ~55 % of the height, wider than tall;
    big shiny eyes low and wide; tiny body; stubby limbs; one accessory (bow)."""
    id = "chibi"
    yarn = DK
    options = {"head": 60, "bow": None}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Chibi {sp.title}")
        self.colour("main", sp.colours["main"])
        M = int(o["head"])
        hs = head_steps(M, even=4)
        bs = ["mr 6", "inc 6 to 36", "blo 36", "even 4", "33", "even 1", "30"]
        body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        from .base import n_rounds
        S.body_marks(self, sp, body, n_rounds(bs))
        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=12, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.0)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.6, eye_az=24, eye_mm=13, blush_mm=10)
        limb = "dark" if "panda" in sp.marks else "main"
        self.part("arm", rounds=["mr 6", "9", "even 2", "8"], colour=limb, end="open", stuff="light")
        self.place("arm", on="body", at={"round": n_rounds(bs) - 1.5, "az": 55}, dir=[-0.1, -0.6, 1],
                   mirror=True, seam="flat")
        self.part("leg", rounds=["mr 6", "12", "even 1", "10"], colour=limb, end="open", stuff="light",
                  flatten=0.3)
        self.place("leg", on="body", at={"round": 3, "az": 30}, dir=[0.3, -0.35, 1], mirror=True)
        S.add_tail(self, sp, Host("body", bs, False), at_round=4, size=0.7)
        if o.get("bow"):
            self.colour("bow", o["bow"])
            self.part("bow", colour="bow", flat={"width_st": 8, "rows": 4}, pinch=0.85)
            ear_az = 44 if sp.ear in ("pointed", "pig") else 28 if sp.ear == "long" else 60
            self.place("bow", on="head", at={"round": host.r(host.n * 0.2), "az": -ear_az + 12}, lift=1.5,
                       roll=-30)
        return spec


# -------------------------------------------------------------------------------------------- 04 mochi
@register
class Mochi(Style):
    """04 Mochi ball, 6-10 cm (12-15 cm in chenille). ONE closed piece wider than tall with a flat base; tiny ears;
    a tiny face in the lower half, eyes close together, big blush; no limbs (or tiny nubs)."""
    id = "mochi"
    yarn = DK
    options = {"plush": False, "closed_eyes": False, "nubs": True}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        if o["plush"]:
            self.yarn = BULKY
        spec = self.new_spec(sp, f"{sp.title} Mochi")
        self.colour("main", sp.colours["main"])
        steps = ["mr 6", "inc 6 to 54", "blo 54", "even 4", "dec 6 to 42 every 2", "dec 6 to 6"]
        if o["plush"]:
            steps = ["mr 6", "inc 6 to 30", "blo 30", "even 4", "dec 6 to 24 every 2", "dec 6 to 6"]
        body = self.part("body", rounds=steps, colour="main", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)
        if "cow_spots" in sp.marks:
            S.body_marks(self, sp, body, host.n)
        S.add_ears(self, sp, host, size=0.4 if sp.ear in ("long", "lop") else 0.6, spread=0.95)
        em = 7 if not o["plush"] else 9
        S.add_face(self, sp, host, eye_from_top=host.n * 0.55, eye_az=20 if sp.muzzle == "none" else 26, eye_mm=em, blush_mm=em * 1.3,
                   closed_eyes=o["closed_eyes"], mouth_k=0.8)
        if o["nubs"]:
            self.part("nub", rounds=["mr 5", "even 1"] if not o["plush"] else ["mr 5"], colour="main",
                      end="open", stuff="light")
            self.place("nub", on="body", at={"round": host.r(host.n * 0.8), "az": 38}, dir=[0.2, -0.3, 1],
                       mirror=True)
        S.add_tail(self, sp, host, at_round=7, size=0.4)
        return spec


# --------------------------------------------------------------------------------------------- 05 food
@register
class FoodHybrid(Style):
    """05 Food hybrid, 8-14 cm, DK. The food IS the body (its own silhouette and colours); the animal is only ears,
    a simple face and tiny paws on it. food: sushi | toast | strawberry."""
    id = "food"
    yarn = DK
    options = {"food": "sushi", "topping": "salmon"}

    TOPPINGS = {"salmon": ("#ff8a5c", "#ffd9c4"), "tamago": ("#ffd84d", "#fff1a8"), "tuna": ("#e0485a", "#f59aa5")}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        food = o["food"]
        if food == "sushi":
            colours = {"main": "#fdfbf7", "light": "#ffffff", **(colours or {})}
        elif food == "toast":
            colours = {"main": "#f7dfae", "light": "#fff1d2", **(colours or {})}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"{sp.title} {food.title()}")
        self.colour("main", sp.colours["main"])
        getattr(self, "_" + food)(sp, o)
        return spec

    def _sushi(self, sp, o):
        steps = ["ch 10", "inc 6 to 44", "blo 44", "even 6", "dec 6 to 32 every 2", "dec 6 to 8"]
        from .base import n_rounds
        n = n_rounds(steps)
        nori = self.colour("nori", "#2b2f2a")
        body = self.part("body", rounds=steps, colour="main", stuff="firm",
                         colours=[{"rounds": [3, n - 4], "az": [70, 290], "colour": nori}])
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)
        top, stripe = self.TOPPINGS[o["topping"]]
        self.colour("topping", top); self.colour("stripe", stripe)
        self.part("topping", rounds=["ch 10", "inc 6 to 50"], colour="topping", end="open",
                  stuff="none", colours=[{"rounds": [1, 5], "az": [a, a + 12], "colour": "stripe"}
                                         for a in (-70, -25, 20, 65)])
        self.place("topping", on="body", at={"round": "end"}, applique=True, pad=6, lift=1.0)
        S.add_ears(self, sp, host, size=0.8)
        for ear in (a for a in self.assembly if a["part"] == "ear" and sp.ear in ("pointed", "pig")):
            ear["at"]["az"] = 34                          # ears forward, in front of the topping
            ear["at"]["round"] = host.r(host.n * 0.22)
            ear["dir"] = [0.45, 1, 0.35]
        S.add_face(self, sp, host, eye_from_top=host.n * 0.5, eye_az=24, eye_mm=8, blush_mm=8)
        self.part("paw", rounds=["mr 6", "even 1"], colour="main", end="open", stuff="light")
        self.place("paw", on="body", at={"round": 3.5, "az": 26}, dir=[0.2, -0.2, 1], mirror=True)

    def _toast(self, sp, o):
        steps = ["ch 12", "inc 6 to 48", "even 12", "dec 6 to 36 every 2", "dec 6 to 12"]
        from .base import n_rounds
        n = n_rounds(steps)
        crust = self.colour("crust", "#b9773f")
        z = [{"rounds": [1, 3], "colour": crust}, {"rounds": [n - 2, n], "colour": crust},
             {"rounds": [1, n], "az": [72, 108], "colour": crust}, {"rounds": [1, n], "az": [-108, -72],
                                                                     "colour": crust}]
        self.part("body", rounds=steps, colour="main", stuff="medium", flatten=0.45, colours=z)
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)
        S.add_ears(self, sp, host, size=0.8, colour="crust")
        S.add_face(self, sp, host, eye_from_top=host.n * 0.4, eye_az=22, eye_mm=8, blush_mm=8)
        self.colour("butter", "#ffe27a")
        self.part("butter", flat={"width_st": 5, "rows": 4}, colour="butter")
        self.place("butter", on="body", at={"round": host.r(host.n * 0.72), "az": -24}, lift=1.2, roll=10)
        self.part("paw", rounds=["mr 6", "even 1"], colour="crust", end="open", stuff="light")
        self.place("paw", on="body", at={"round": 2.5, "az": 30}, dir=[0.2, -0.4, 1], mirror=True)

    def _strawberry(self, sp, o):
        berry = self.colour("berry", "#e8414f")
        bs = ["mr 6", "12", "18", "24", "30", "36", "42", "48", "54", "even 4", "48", "42"]
        from .base import n_rounds
        nb = n_rounds(bs)
        self.part("body", rounds=bs, colour="berry", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        hs = head_steps(48, even=3)
        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=4, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.0)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.58, eye_az=24, eye_mm=10, blush_mm=9)
        leaf = self.colour("leaf", "#4fae4a")
        self.part("calyx", rounds=["ring 42", "inc 6 to 60", "shells 5 every 4"], colour="leaf", end="open",
                  stuff="none")
        self.place("calyx", on="body", at={"round": "end"}, around=True)
        self.colour("seed", "#ffe9a8")
        k = 0
        for r in range(3, nb - 2, 3):
            for a in range(-150 + (r % 2) * 22, 180, 45):
                k += 1
                self.add_face(type="satin", on="body", at={"round": r + 0.5, "az": a}, width_mm=2.2, height_mm=3.2,
                              shape="oval", colour="seed", thickness_mm=1.0, id=f"seed{k}")
