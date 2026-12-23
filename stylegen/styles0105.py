"""Styles 01-05 as classes. Numbers come from skill/styles.json (amikit#2) and were tuned against the reference
photos in project files style-references/01-mini .. 05-food (internal, never published)."""
from __future__ import annotations

from dataclasses import replace

from . import species as S
from .base import Host, Style, n_rounds, register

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


def _flat_face_sp(sp: S.Species) -> S.Species:
    """Suppress 3D muzzles for flat food bodies (sushi/toast) while keeping a cute kawaii nose + mouth."""
    if sp.muzzle in ("none", "pig"):             # (a pig without its snout is a pink slice of toast)
        return sp
    if sp.muzzle == "cow":                       # (without its muzzle it is a kitten with horns)
        return replace(sp, eye_lift=0.0, marks=tuple(m for m in sp.marks if m != "big_muzzle") + ("small_muzzle",))
    nose = sp.nose if sp.nose != "none" else ("oval" if sp.ear != "frog" else "none")
    mouth = sp.mouth if sp.mouth != "none" else "u"
    return replace(sp, muzzle="none", eye_lift=0.0, nose=nose, mouth=mouth)


# --------------------------------------------------------------------------------------------- 01 mini
@register
class MiniKeychain(Style):
    """01 Mini keychain, 4.5-5.5 cm, Fingering. Default one-piece bean charm with flat BLO base, stubby arms,
    little flat feet, visible ears, big low eyes and a proportional metal key ring hanging above the crown loop.
    plan: bean | chibi."""
    id = "mini"
    yarn = FINGERING
    options = {"plan": "bean", "ring": True}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Mini {sp.title} Keychain")
        self.colour("main", sp.colours["main"])
        limb_col = "dark" if "panda" in sp.marks else "main"
        if limb_col == "dark":
            self.colour("dark", sp.colours["dark"])

        if o["plan"] == "bean":
            steps = ["mr 6", "inc 6 to 36", "blo 36", "42", "even 7", "dec 6 to 36 every 2", "dec 6 to 6"]
            body = self.part("body", rounds=steps, colour="main", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            host = Host("body", steps, crown_at_start=False)
            S.body_marks(self, sp, body, host.n, one_piece=True)
            ear_sz = 0.85 if sp.ear in ("long", "lop") else (0.95 if sp.ear == "pointed" and sp.ear_size > 1.1 else 1.05)
            S.add_ears(self, sp, host, size=ear_sz, spread=1.08 if sp.ear == "pointed" else 1.0)
            eye_f = 0.44 if sp.muzzle != "none" else 0.50
            S.add_face(self, sp, host, eye_from_top=host.n * eye_f, eye_az=22, eye_mm=7, blush_mm=6, mouth_k=0.65)
            self.part("arm", rounds=["mr 5", "even 2"], colour=limb_col, end="open", stuff="light")
            self.place("arm", on="body", at={"round": host.r(host.n * 0.56), "az": 82}, dir=[0.9, -0.25, 0.2],
                       mirror=True, seam="flat")
            self.part("foot", rounds=["mr 6", "even 1"], colour=limb_col, end="open", stuff="light", flatten=0.45)
            self.place("foot", on="body", at={"round": 6.5, "az": 32}, dir=[0.15, -0.45, 0.82], mirror=True)
            S.add_tail(self, sp, host, at_round=9.5, size=0.45)
            crown = "body"
        else:
            hs = head_steps(36, even=2)
            bs = ["mr 6", "inc 6 to 24", "27", "even 3", "24", "21"]
            body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            self.part("head", rounds=hs, colour="main", stuff="firm")
            self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=8,
                       sink_dir="axis")
            host = Host("head", hs, crown_at_start=True)
            S.body_marks(self, sp, body, n_rounds(bs))
            if "cow_spots" in sp.marks:
                body["colours"] = body.get("colours", [])[-1:]
            S.add_ears(self, sp, host, size=1.0)
            S.add_face(self, sp, host, eye_from_top=host.n * 0.56, eye_az=25, eye_mm=6, blush_mm=5, mouth_k=0.6)
            self.part("arm", rounds=["mr 5", "6", "even 3"], colour=limb_col, end="open", stuff="light")
            self.place("arm", on="body", at={"round": 6.5, "az": 76}, dir=[0.4, -0.85, 0.25], mirror=True,
                       seam="flat")
            self.part("leg", rounds=["mr 6", "9", "even 2"], colour=limb_col, end="open", stuff="firm")
            self.place("leg", on="body", at={"round": 2.5, "az": 44}, dir=[0.18, -1, 0.2], mirror=True)
            S.add_tail(self, sp, Host("body", bs, False), at_round=3.5, size=0.45)
            crown = "head"

        if o.get("ring"):
            at = {"round": "start"} if crown == "head" else {"round": "end"}
            # Crocheted crown loop tab lifts the metal split ring cleanly above the crown & ears
            self.part("loop", name_ru="петелька", name_en="hanging loop", colour="main",
                      rounds=["mr 4", "even 1"], end="open", stuff="none", flatten=0.65)
            self.place("loop", on=crown, at=at, dir=[0, 1, 0])
            self.colour("metal", "#c9ccd3")
            self.part("key_ring", name_ru="кольцо для ключей", name_en="key ring", colour="metal",
                      cord={"length_mm": 52, "thickness_mm": 1.3, "ring": True, "metal": True})
            self.place("key_ring", on="loop", at={"round": "start"}, dir=[0, 1, 0], toward=[1, 0, 0])
        return spec


# ------------------------------------------------------------------------------------------ 02 longleg
# striped shorts and socks in a colour that suits the coat, where the default caramel clashes
LEG_ACCENT = {"cat": "#8fb8d9", "bunny": "#f3a6b8", "cow": "#8fc3a0", "sloth": "#8fb39a",
              "hedgehog": "#e8b04a", "axolotl": "#ee8ba6", "highland": "#f3e6d3",
              "strawberrycow": "#7dbb6a", "capybara": "#f0a04b"}


@register
class LongLegged(Style):
    """02 Long-legged, 20-32 cm, Sport. Round doll head on a slim pear body; long thin striped legs and arms;
    grounded sitting pose with separated thighs and high-contrast stripes."""
    id = "longleg"
    yarn = SPORT
    options = {"stripes": "legs", "accent": "#c98b4b", "paws": True, "leg_rounds": 24, "pose": "sit"}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Long-legged {sp.title}")
        self.colour("main", sp.colours["main"]); self.colour("light", sp.colours["light"])
        # Pick high-contrast default accent when coat itself is warm brown/orange
        acc_hex = o["accent"]
        if acc_hex == self.options["accent"] and sp.id in ("bear", "dog", "fox"):
            acc_hex = "#f3e6d3"
        elif acc_hex == self.options["accent"] and sp.id in LEG_ACCENT:
            acc_hex = LEG_ACCENT[sp.id]
        acc = self.colour("sock", acc_hex)

        hs = head_steps(48, even=6)
        bs = ["mr 6", "inc 6 to 30", "blo 30", "inc 6 to 36 every 2", "even 6", "33", "even 1", "30",
              "even 2", "27", "even 1", "24", "even 1", "21", "18"]
        body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        nb = n_rounds(bs)
        if o["stripes"] == "body":
            body["colours"] = [{"rounds": [r, r + 1], "colour": acc} for r in range(7, nb + 1, 4)]
        else:
            S.body_marks(self, sp, body, nb)
            if o["stripes"] == "legs":
                # Matching shorts band at lower hip (matches 02-longleg reference)
                body.setdefault("colours", []).append({"rounds": [1, 10], "colour": acc})

        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0.09, 1, 0.05], sink=5, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.15 if sp.ear in ("long", "lop") else 1.05)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.58, eye_az=25, eye_mm=9, blush_mm=9, mouth_k=1.25)

        L = int(o["leg_rounds"])
        leg = ["mr 6", "12", "even 2", "10", f"even {L}"]
        paw = "light" if o["paws"] else "main"
        limb_col = "dark" if "panda" in sp.marks else "main"
        if limb_col == "dark":
            self.colour("dark", sp.colours["dark"])
        lz = [{"rounds": [1, 4], "colour": paw}]
        if o["stripes"] == "legs":
            lz += [{"rounds": [r, r + 1], "colour": acc} for r in range(6, 5 + L, 4)]
        leg_p = self.part("leg", rounds=leg, colour=limb_col, end="open", stuff="light", colours=lz)
        if o["pose"] == "sit":
            leg_p["bend"] = {"deg": 24, "at": round(0.5 * n_rounds(leg)), "over": 6, "toward": [-1, 0, 0]}
            # Seated flat on the ground: legs project forward horizontally from separated hips (body_minY ~ 0)
            self.place("leg", on="body", at={"round": 7.5, "az": 40}, dir=[0.42, 0.02, 1.0], mirror=True,
                       seam="flat")
        else:
            self.place("leg", on="body", at={"round": 5.0, "az": 38}, dir=[0.08, -1, 0.05], mirror=True,
                       seam="flat")

        A = max(14, int(L * 0.65))
        arm = ["mr 6", "9", "even 2", "8", f"even {A}"]
        arm_p = self.part("arm", rounds=arm, colour=limb_col, end="open", stuff="light",
                          colours=[{"rounds": [1, 3], "colour": paw}])
        if o["pose"] == "sit":
            arm_p["bend"] = {"deg": 38, "at": round(0.55 * n_rounds(arm)), "over": 5, "toward": [-0.35, 0.1, 1]}
        self.place("arm", on="body", at={"round": nb - 2.0, "az": 84},
                   dir=[0.5, -1.0, 0.1] if o["pose"] == "sit" else [0.3, -1.0, 0.05], mirror=True,
                   seam="flat")
        S.add_tail(self, sp, Host("body", bs, False), at_round=8.0, size=0.95)
        return spec


# ------------------------------------------------------------------------------------------- 03 chibi
CHIBI_BOW = {"strawberrycow": "#7dbb6a", "axolotl": "#8fc7d9", "pig": "#8fc7d9"}


@register
class Chibi(Style):
    """03 Chibi / kawaii, 10-15 cm, DK. Huge adorable rounded head on a compact sitting body with flat BLO base,
    stubby arms below the chin, separated feet resting flat, big shiny low eyes, and an optional neck bow."""
    id = "chibi"
    yarn = DK
    options = {"head": 60, "bow": "#f4b8cc"}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"Chibi {sp.title}")
        self.colour("main", sp.colours["main"])
        M = int(o["head"])
        hs = head_steps(M, even=6)
        bs = ["mr 6", "inc 6 to 42", "blo 42", "even 5", "dec 6 to 36", "even 1"]
        body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        nb = n_rounds(bs)
        S.body_marks(self, sp, body, nb)

        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0.07, 1, 0.05], sink=14, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.0)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.58, eye_az=23, eye_mm=13, blush_mm=12, mouth_k=1.35)

        limb = "dark" if "panda" in sp.marks else "main"
        if limb == "dark":
            self.colour("dark", sp.colours["dark"])
        self.part("arm", rounds=["mr 6", "9", "even 2", "8"], colour=limb, end="open", stuff="light")
        self.place("arm", on="body", at={"round": nb - 3.1, "az": 74}, dir=[0.75, -0.4, 0.5],
                   mirror=True, seam="flat")
        self.part("leg", rounds=["mr 6", "12", "even 2", "10"], colour=limb, end="open", stuff="light",
                  flatten=0.25)
        self.place("leg", on="body", at={"round": 8.8, "az": 40}, dir=[0.24, -0.02, 1.0], mirror=True)
        S.add_tail(self, sp, Host("body", bs, False), at_round=9.5, size=0.7)

        if o.get("bow"):
            bow = o["bow"]
            if bow == self.options["bow"]:       # a bow that suits the coat unless one was asked for
                bow = CHIBI_BOW.get(sp.id, bow)
            self.colour("bow", bow)
            # a small puffy bow tie: one tube pinched in the middle, two plump loops
            self.part("bow", colour="bow", rounds=["mr 6", "12", "even 1", "9", "6", "9", "12", "even 1", "6"],
                      stuff="light", flatten=0.35)
            self.place("bow", on="body", at={"round": nb - 2.6, "az": 0}, across=True, sink=1.5)
        return spec


# -------------------------------------------------------------------------------------------- 04 mochi
@register
class Mochi(Style):
    """04 Mochi ball, 7-9 cm DK (12-14 cm in Bulky plush). ONE closed wide flattened piece with a flat BLO base,
    cute upper-corner ears, low close-set kawaii face and big rosy blush; optional subtle nubs."""
    id = "mochi"
    yarn = DK
    options = {"plush": False, "closed_eyes": False, "nubs": False}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = S.get(species, colours)
        prev_yarn = self.yarn
        self.yarn = BULKY if o["plush"] else DK
        try:
            spec = self.new_spec(sp, f"{sp.title} Mochi")
            self.colour("main", sp.colours["main"])
            if o["plush"]:
                steps = ["mr 6", "inc 6 to 48", "blo 48", "even 3", "dec 6 to 36 every 2", "dec 6 to 6"]
                blo_r = 9
            else:
                steps = ["mr 6", "inc 6 to 54", "blo 54", "even 4", "dec 6 to 42 every 2", "dec 6 to 6"]
                blo_r = 10
            body = self.part("body", rounds=steps, colour="main", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            host = Host("body", steps, crown_at_start=False)
            if "cow_spots" in sp.marks or "belly" in sp.marks:
                S.body_marks(self, sp, body, host.n, one_piece=True)
            ear_sz = 0.55 if sp.ear in ("long", "lop") else (0.75 if o["plush"] else 0.85)
            S.add_ears(self, sp, host, size=ear_sz, spread=0.98)
            em = 14 if o["plush"] else 8
            # Rounds 1..blo_r form the flat base disc; place face cleanly on the lower-middle visible front wall
            eye_f = 0.41 if sp.muzzle == "cow" else (0.43 if sp.muzzle != "none" else 0.49)
            S.add_face(self, sp, host, eye_from_top=host.n * eye_f,
                       eye_az=19 if sp.muzzle == "none" else 26, eye_mm=em, blush_mm=em * 1.35,
                       closed_eyes=o["closed_eyes"], mouth_k=1.1)
            if o["nubs"]:
                nub_col = "dark" if "panda" in sp.marks else "main"
                if nub_col == "dark":
                    self.colour("dark", sp.colours["dark"])
                self.part("nub", rounds=["mr 5", "even 1"] if not o["plush"] else ["mr 5"], colour=nub_col,
                          end="open", stuff="light")
                self.place("nub", on="body", at={"round": blo_r + 1.0, "az": 36}, dir=[0.2, -0.1, 1.0],
                           mirror=True)
            S.add_tail(self, sp, host, at_round=blo_r + 2.0, size=0.7 if o["plush"] else 0.45)
            return spec
        finally:
            self.yarn = prev_yarn


# --------------------------------------------------------------------------------------------- 05 food
@register
class FoodHybrid(Style):
    """05 Food hybrid, 8-14 cm, DK. The food IS the body (its own silhouette and colours); the animal is ears,
    a simple kawaii face and tiny paws on it. food: toast | sushi | strawberry."""
    id = "food"
    yarn = DK
    options = {"food": "toast", "topping": "salmon"}

    @property
    def wears_coat(self):                  # (a slice of toast has no spots)
        return self.o["food"] == "strawberry"

    TOPPINGS = {"salmon": ("#ff8a5c", "#ffd9c4"), "tamago": ("#ffd84d", "#fff1a8"), "tuna": ("#e0485a", "#f59aa5")}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        food = o["food"]
        orig_main = (colours or {}).get("main", S.SPECIES[species].colours["main"])
        if food == "sushi":
            colours = {"main": "#fdfbf7", "light": "#ffffff", **(colours or {})}
        elif food == "toast":
            colours = {"main": "#fbf2dc", "light": "#fff8e8", **(colours or {})}
        sp = S.get(species, colours)
        spec = self.new_spec(sp, f"{sp.title} {food.title()}")
        self.colour("main", sp.colours["main"])
        if food == "sushi":
            self._sushi(sp, o, orig_main)
        elif food == "toast":
            self._toast(sp, o, orig_main)
        elif food == "strawberry":
            self._strawberry(sp, o)
        else:
            raise ValueError(f"unknown food {food!r}")
        return spec

    def _toast(self, sp, o, animal_col):
        # Upright golden-crust toast slice (W/H ~ 0.95) with gentle loaf-top shoulder puff and flat BLO base
        steps = ["ch 8", "inc 6 to 40", "blo 40", "even 11", "46", "even 3", "40", "dec 6 to 16"]
        n = n_rounds(steps)
        crust = self.colour("crust", "#d49547")
        z = [{"rounds": [1, 7], "colour": crust},
             {"rounds": [n - 4, n], "colour": crust},
             {"rounds": [1, n], "az": [52, 128], "colour": crust},
             {"rounds": [1, n], "az": [-128, -52], "colour": crust}]
        self.part("body", rounds=steps, colour="main", stuff="medium", flatten=0.50, colours=z)
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)
        pig = sp.ear == "pig"
        S.add_ears(self, sp, host, size=0.90, colour=self.colour("ear_col", animal_col) if pig else "crust", inner=pig)
        for ear in (a for a in self.assembly if a["part"] in ("ear", "bump")):
            if sp.ear == "pointed":
                ear["at"]["round"] = host.r(host.n * 0.14)
                ear["at"]["az"] = 48
                ear["dir"] = [0.45, 1.0, 0.08]
            elif sp.ear == "round":
                ear["at"]["round"] = host.r(host.n * 0.14)
                ear["at"]["az"] = 52
        face_sp = _flat_face_sp(sp)
        S.add_face(self, face_sp, host, eye_from_top=host.n * 0.56, eye_az=17, eye_mm=7.5, blush_mm=9, mouth_k=0.85)
        for p in self.parts:
            if p["id"] == "muzzle":
                p["colour"] = "inner"
            elif p["id"] == "body":              # (a fox's white cheeks stay inside the crust)
                p["colours"].sort(key=lambda z: z["colour"] == crust)
        # Melting butter pat nestled inside the top-right crumb (+az = toy's left = viewer's right)
        self.colour("butter", "#ffe27a")
        self.part("butter", flat={"width_st": 4, "rows": 3}, colour="butter")
        self.place("butter", on="body", at={"round": host.r(host.n * 0.31), "az": 13}, lift=0.4, roll=-10)
        # Tiny crust stub arms hugged gently on sides and little feet along the bottom crust
        self.part("arm", rounds=["mr 5", "even 1"], colour="crust", end="open", stuff="light")
        self.place("arm", on="body", at={"round": host.r(host.n * 0.56), "az": 86}, dir=[0.65, -0.55, 0.25],
                   mirror=True, seam="flat")
        self.part("paw", rounds=["mr 6", "even 1"], colour="crust", end="open", stuff="light", flatten=0.35)
        self.place("paw", on="body", at={"round": 5.5, "az": 24}, dir=[0.08, -0.45, 0.75], mirror=True)

    def _sushi(self, sp, o, animal_col):
        steps = ["ch 10", "inc 6 to 44", "blo 44", "even 6", "dec 6 to 32 every 2", "dec 6 to 8"]
        nori = self.colour("nori", "#2b2f2a")
        # Narrow nori belt around the lower waist of the white rice block (never a black back cloak)
        self.part("body", rounds=steps, colour="main", stuff="firm",
                  colours=[{"rounds": [7, 9], "colour": nori}])
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)

        top, stripe = self.TOPPINGS[o["topping"]]
        self.colour("topping", top); self.colour("stripe", stripe)
        top_part = dict(rounds=["ch 10", "inc 6 to 38", "even 1"], colour="topping", end="open", stuff="none")
        if o["topping"] == "salmon":
            # Clean front-to-back salmon marbling stripes (only on salmon, never tamago/tuna)
            top_part["colours"] = [
                {"rounds": [1, 5], "az": [a, a + 9], "colour": "stripe"}
                for a in (-44, -18, 9, 35, 136, 162, -171, -145)
            ]
        self.part("topping", **top_part)
        self.place("topping", on="body", at={"round": "end"}, applique=True, pad=5, lift=1.0)

        # Keep the animal's own coat colour for ears & paws, positioned cleanly visible above/beside the topping
        self.colour("ear_col", animal_col)
        S.add_ears(self, sp, host, size=0.85, colour="ear_col")
        for ear in (a for a in self.assembly if a["part"] in ("ear", "bump", "horn")):
            if sp.ear in ("pointed", "pig"):
                ear["at"]["az"] = 42
                ear["at"]["round"] = host.r(host.n * 0.24)
                ear["dir"] = [0.5, 1.0, 0.35]
            elif sp.ear == "round":
                ear["at"]["az"] = 58
                ear["at"]["round"] = host.r(host.n * 0.26)
                ear["dir"] = [0.65, 1.0, 0.25]
        face_sp = _flat_face_sp(sp)
        S.add_face(self, face_sp, host, eye_from_top=host.n * 0.44, eye_az=22, eye_mm=7.5, blush_mm=8)
        for p in self.parts:
            if p["id"] == "muzzle":              # (a white one is lost on the rice)
                p["colour"] = "inner"
            elif p["id"] == "body":              # (a fox's white cheeks stay behind the nori)
                p["colours"].sort(key=lambda z: z["colour"] == nori)
        self.part("paw", rounds=["mr 6", "even 1"], colour="ear_col", end="open", stuff="light")
        self.place("paw", on="body", at={"round": 6.5, "az": 28}, dir=[0.2, -0.1, 1.0], mirror=True)

    def _strawberry(self, sp, o):
        berry = self.colour("berry", "#e8414f")
        # Plump tapered strawberry silhouette with sturdy flat sitting base
        bs = ["mr 6", "12", "18", "24", "30", "blo 30", "36", "even 1", "42", "even 2", "48",
              "even 3", "42", "36"]
        nb = n_rounds(bs)
        self.part("body", rounds=bs, colour="berry", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        hs = head_steps(48, even=4)
        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=8, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.0)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.58, eye_az=24, eye_mm=10, blush_mm=9)
        # Cute leafy calyx draping gently over the berry shoulder (snug, never a giant UFO disc)
        self.colour("leaf", "#4fae4a")
        self.part("calyx", rounds=["ring 36", "42", "shells 5 dc every 4"], colour="leaf", end="open",
                  stuff="none")
        self.place("calyx", on="body", at={"round": "end"}, around=True, fall=True)
        # Cute little paws peeking out over the berry rim
        limb = "dark" if "panda" in sp.marks else "main"
        if limb == "dark":
            self.colour("dark", sp.colours["dark"])
        self.part("paw", rounds=["mr 6", "even 2"], colour=limb, end="open", stuff="light")
        self.place("paw", on="body", at={"round": nb - 1.5, "az": 48}, dir=[0.15, -0.25, 1.0], mirror=True,
                   seam="flat")
        # Clean seeds only on the visible sides of the strawberry
        self.colour("seed", "#ffe9a8")
        k = 0
        for r in range(8, nb - 2, 3):
            for a in range(-150 + (r % 2) * 30, 180, 60):
                k += 1
                self.add_face(type="satin", on="body", at={"round": r + 0.5, "az": a}, width_mm=2.0, height_mm=3.0,
                              shape="oval", colour="seed", thickness_mm=0.9, strands=5, id=f"seed{k}")
