"""Styles 01-05 as classes. Numbers come from skill/styles.json (amikit#2) and were tuned against the reference
photos in project files style-references/01-mini .. 05-food (internal, never published)."""
from __future__ import annotations

from dataclasses import replace

from ..library import ball_steps as head_steps
from ..piece import LEAN
from . import species as S
from .base import Host, Style, n_rounds, register, sewn_flat, widest

FINGERING = {"weight": "Fingering", "hook_mm": 2.0, "stitch_mm": 3.0, "round_mm": 2.7, "thickness_mm": 1.4}
SPORT = {"weight": "Sport", "hook_mm": 2.25, "stitch_mm": 3.5, "round_mm": 3.2, "thickness_mm": 1.7}
DK = {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6, "thickness_mm": 1.9}
BULKY = {"weight": "Bulky chenille", "hook_mm": 6.0, "stitch_mm": 8.0, "round_mm": 7.0, "thickness_mm": 4.0}


def _centred(widths):
    """How many stitches wide a panel is in each round, so that it stays in the middle of the front while the stitch columns
    drift along the spiral: of a tenth of a stitch a round, now an even count sits in the middle and now an odd one.
    widths: round -> the width wanted, in stitches. Returns [first round, last round, stitches] of each stretch."""
    out = []
    for r, want in sorted(widths.items()):
        def off(c):
            q = (LEAN * (r - 0.5) + 0.5 * c) % 1.0
            return min(q, 1.0 - q) + 0.35 * abs(c - want)
        c = min(range(int(want) - 1, int(want) + 3), key=off)
        if out and out[-1][2] == c:
            out[-1][1] = r
        else:
            out.append([r, r, c])
    return out


def _flat_face_sp(sp: S.Species) -> S.Species:
    """The face of an animal that is a piece of food (sushi, toast): a small stitched nose and a smile instead of a muzzle."""
    if sp.id == "blackcat":                      # (no white felt round the eyes on pale rice or crumb)
        sp = replace(sp, id="cat")
    if sp.muzzle == "none":
        return replace(sp, eye_lift=0.0)
    if sp.muzzle == "pig":                       # (without its snout it is a kitten: a tiny one)
        return replace(sp, eye_lift=0.0, marks=(*sp.marks, "small_muzzle"))
    nose = sp.nose if sp.nose != "none" else ("oval" if sp.ear != "frog" else "none")
    mouth = sp.mouth if sp.mouth != "none" else "u"
    return replace(sp, muzzle="none", eye_lift=0.0, nose=nose, mouth=mouth)


def _ears_down(sp: S.Species) -> S.Species:
    """A puppy whose ears hang down to its eyes (on a ball its short flaps are wings)."""
    return replace(sp, ear="drops") if sp.ear == "floppy" else sp


def _eyes_down(sp: S.Species) -> float:
    """How far down a toy that is one ball its eyes are, a share of its rounds: higher where a muzzle or a beak is below them (the
    eyes of a pig and a cow are already up over their big snouts, see `eye_lift`)."""
    return {"bear": 0.425, "bill": 0.425, "cow": 0.45}.get(sp.muzzle, 0.47)


# On its cards a capybara has a light face, a small nose and a smile, not the broad brown snout of the styles without a card: its
# yarns, and its markings in each style
CAPYBARA = dict(light="#f1e3cf", inner="#4f2e21", nose="#47271b", dark="#43251b")
CAPYBARA_MARKS = {"mini": ("pale_face", "ear_dots"), "longleg": ("belly", "ear_dots"), "chibi": ("plain_muzzle", "ear_dots"),
                  "mochi": ("pale_face", "ear_dots")}


def _animal(style, species, colours) -> S.Species:
    """The animal in its own yarns, in the shade it has in this style (`shades`) and in the ones asked for."""
    shade = style.shades.get(species)
    card = species == "capybara" and style.o.get("as_card", True)
    yarns = {**(CAPYBARA if card else {}), **({"main": shade} if shade else {}), **(colours or {})}
    sp = S.get(species, yarns)
    if card:
        sp = replace(sp, muzzle="bear", nose="oval", mouth="u", eye_lift=0.0, marks=CAPYBARA_MARKS[style.id])
    return sp


# --------------------------------------------------------------------------------------------- 01 mini
@register
class MiniKeychain(Style):
    """01 Mini keychain, 4.5-5.5 cm, Fingering. Default one-piece bean charm with flat BLO base, stubby arms,
    little round feet, visible ears, big low eyes and a proportional metal key ring hanging above the crown loop.
    plan: bean | chibi."""
    id = "mini"
    yarn = FINGERING
    options = {"plan": "bean", "ring": True}
    shades = {"bear": "#895640", "penguin": "#31435b", "frog": "#80a76d", "dino": "#88bda5", "capybara": "#9a5e3c"}
    NO_BROWS = ("bear", "bunny", "cat", "greycat", "blackcat", "dino", "koala", "mouse")       # (as heavy as that they look stern)
    SNOUTS = {"cow": 0.8, "duck": 0.85, "penguin": 1.15}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = _animal(self, species, colours)
        spec = self.new_spec(sp, f"Mini {sp.title} Keychain")
        self.colour("main", sp.colours["main"])
        limb_col = "dark" if "panda" in sp.marks else "main"
        foot_col = "dark" if sp.id == "capybara" else limb_col
        if "dark" in (limb_col, foot_col):
            self.colour("dark", sp.colours["dark"])

        if o["plan"] == "bean":
            steps = head_steps(42, even=3, slow=3)
            body = self.part("body", rounds=steps, colour="main", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            host = Host("body", steps, crown_at_start=False)
            S.body_marks(self, sp, body, host.n, one_piece=True)
            ear_sz = {"long": 0.77, "lop": 0.85, "floppy": 1.25, "pointed": 1.18}.get(sp.ear, 1.05)
            S.add_ears(self, _ears_down(sp), host, size=ear_sz, lining=0.34, slim=0.8, spread=1.12 if sp.ear == "pointed" else 1.0)
            S.add_face(self, sp, host, eye_from_top=host.n * (0.36 if sp.ear == "frog" else _eyes_down(sp)), eye_az=31,
                       eye_mm=7 if sp.muzzle == "none" else 6.3, brows=sp.id not in self.NO_BROWS,
                       muzzle=self.SNOUTS.get(sp.id, 1.0))
            self.part("arm", rounds=["mr 6", "8", "even 1", "9"], colour=limb_col, end="open", stuff="light")
            self.place("arm", on="body", at={"round": host.r(host.n * 0.56), "az": 84}, dir=[0.85, -0.55, 0.25], mirror=True,
                       sink=1.5)
            self.part("foot", rounds=["mr 6", "10", "even 2"], colour=foot_col, end="open", stuff="light")
            self.place("foot", on="body", at={"round": 4.6, "az": 42}, dir=[0.3, -0.3, 1.0], mirror=True, sink=2)
            S.add_tail(self, sp, host, at_round=11 if sp.ear == "pointed" else 6.5, size=0.45, peek=True)
            crown = "body"
        else:
            hs = head_steps(36)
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
            S.add_face(self, sp, host, eye_from_top=host.n * 0.56, eye_az=31, eye_mm=6.5, brows=True)
            self.part("arm", rounds=sewn_flat(["mr 5", "6", "even 3"]), colour=limb_col, end="open", stuff="light")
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
            self.colour("metal", "#aaa59f")
            self.part("key_ring", name_ru="кольцо для ключей", name_en="key ring", colour="metal",
                      cord={"length_mm": 52, "thickness_mm": 2.0, "ring": True, "metal": True})
            self.place("key_ring", on="loop", at={"round": "start"}, dir=[0, 1, 0], toward=[1, 0, 0], lift=-2.2)
        return spec


# ------------------------------------------------------------------------------------------ 02 longleg
# striped shorts and socks in a colour that suits the coat, where the default caramel clashes
LEG_ACCENT = {"sloth": "#8fb39a", "hedgehog": "#e8b04a", "axolotl": "#ee8ba6", "highland": "#f3e6d3",
              "strawberrycow": "#7dbb6a", "capybara": "#cf9257"}


@register
class LongLegged(Style):
    """02 Long-legged, 20-32 cm, Sport. Round doll head on a slim pear body; long thin striped legs and arms;
    grounded sitting pose with separated thighs and high-contrast stripes."""
    id = "longleg"
    yarn = SPORT
    options = {"stripes": "legs", "accent": "#a06c46", "paws": True, "leg_rounds": 19, "pose": "sit"}
    shades = {"bear": "#b88e74", "capybara": "#82533a", "dog": "#c89c77", "dino": "#73b090"}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = _animal(self, species, colours)
        spec = self.new_spec(sp, f"Long-legged {sp.title}")
        self.colour("main", sp.colours["main"]); self.colour("light", sp.colours["light"])
        # Pick high-contrast default accent when coat itself is warm brown/orange
        acc_hex = o["accent"]
        if acc_hex == self.options["accent"] and sp.id in ("bear", "dog", "fox"):
            acc_hex = sp.colours["light"]
        elif acc_hex == self.options["accent"] and sp.id in LEG_ACCENT:
            acc_hex = LEG_ACCENT[sp.id]
        acc = self.colour("sock", acc_hex)

        hs = head_steps(54, even=7)
        bs = ["mr 6", "inc 6 to 30", "blo 30", "inc 6 to 36 every 2", "even 8", "33", "even 1", "30",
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
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0.05], sink=5, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, _ears_down(sp), host, size=1.15 if sp.ear in ("long", "lop") else 1.0, lining=0.55,
                   spread=1.4 if sp.ear == "long" else 1.0)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.58, eye_az=31, eye_mm=10, brows=True, mask="band",
                   muzzle=0.8 if sp.muzzle == "bill" else 1.0)

        L = int(o["leg_rounds"])
        leg = sewn_flat(["mr 7", "14", "even 2", "13", f"even {L}"])
        paw = "light" if o["paws"] else "main"
        limb_col = "dark" if "panda" in sp.marks else "main"
        if limb_col == "dark":
            self.colour("dark", sp.colours["dark"])
        lz = [{"rounds": [1, 4], "colour": paw}]
        if o["stripes"] == "legs":
            lz += [{"rounds": [r, r + 1], "colour": acc} for r in range(6, 5 + L, 4)]
        leg_p = self.part("leg", rounds=leg, colour=limb_col, end="open", stuff="light", colours=lz)
        if o["pose"] == "sit":
            leg_p["bend"] = {"deg": 10, "at": round(0.5 * n_rounds(leg)), "over": 6, "toward": [-1, 0, 0]}
            # Seated flat on the ground: legs project forward horizontally from separated hips, body, legs and hands all
            # on the table (body_minY ~ 0)
            self.place("leg", on="body", at={"round": 7.5, "az": 40}, dir=[0.3, 0.02, 1.0], mirror=True,
                       seam="flat")
        else:
            self.place("leg", on="body", at={"round": 5.0, "az": 38}, dir=[0.08, -1, 0.05], mirror=True,
                       seam="flat")

        A = max(14, int(L * 0.8) + 5)                              # (the hands reach the table beside the hips)
        arm = sewn_flat(["mr 6", "12", "even 2", "10", f"even {A}"])
        arm_p = self.part("arm", rounds=arm, colour=limb_col, end="open", stuff="light",
                          colours=[{"rounds": [1, 3], "colour": paw}])
        if o["pose"] == "sit":
            arm_p["bend"] = {"deg": 38, "at": round(0.55 * n_rounds(arm)), "over": 5, "toward": [-0.5, 0.1, 1]}
        self.place("arm", on="body", at={"round": nb - 2.1, "az": 84},
                   dir=[0.6, -1.0, 0.1] if o["pose"] == "sit" else [0.3, -1.0, 0.05], mirror=True,
                   seam="flat")
        S.add_tail(self, sp, Host("body", bs, False), at_round=8.5, size=0.95)       # (a round one ends just above the table)
        return spec


# ------------------------------------------------------------------------------------------- 03 chibi
CHIBI_BOW = {"strawberrycow": "#7dbb6a", "axolotl": "#8fc7d9", "pig": "#ea8ca4"}


@register
class Chibi(Style):
    """03 Chibi / kawaii, 10-15 cm, DK. Huge adorable rounded head on a compact sitting body with flat BLO base,
    stubby arms below the chin, separated feet resting flat, big shiny low eyes, and an optional neck bow. as_card: with the face
    of its card, where that is another than the animal's own (a style that is made from this one has no cards)."""
    id = "chibi"
    yarn = DK
    options = {"head": 60, "bow": "#f5a9ba", "as_card": True}
    shades = {"bear": "#a16d50", "bunny": "#f8f6f3", "capybara": "#c39b7c"}
    EYES = {"panda": 11, "cat": 15, "fox": 15.5}               # (a panda's are small in its black patches)
    PLAIN = ("duck", "frog", "mouse")                          # whose belly is no other colour

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = _animal(self, species, colours)
        if sp.ear == "dino" and "spike" not in (colours or {}):       # (a crest as pale as its belly)
            sp = replace(sp, colours={**sp.colours, "spike": sp.colours["light"]})
        spec = self.new_spec(sp, f"Chibi {sp.title}")
        self.colour("main", sp.colours["main"])
        M = int(o["head"])
        hs = head_steps(M, even=max(1, round(M / 5) - 5))
        bs = ["mr 6", "inc 6 to 48", "blo 48", "even 2", "42", "even 2", "36", "even 1", "30"]
        body = self.part("body", rounds=bs, colour="main", end="open", stuff="firm")
        self.place("body", axis=[0, 1, 0])
        nb = n_rounds(bs)
        if sp.id not in self.PLAIN:
            S.body_marks(self, sp, body, nb)

        self.part("head", rounds=hs, colour="main", stuff="firm")
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0.05], sink=10, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, lining=0.55)
        S.add_face(self, sp, host, eye_from_top=host.n * 0.565, eye_az=32, eye_mm=round(self.EYES.get(sp.id, 14) * M / 60, 1),
                   brows=True, mask="band", muzzle=0.7 if sp.id == "capybara" else 1.0)

        limb = "dark" if "panda" in sp.marks else "main"
        if limb == "dark":
            self.colour("dark", sp.colours["dark"])
        self.part("arm", rounds=["mr 6", "11", "13", "even 2", "11", "10", "9"], colour=limb, end="open", stuff="light")
        self.place("arm", on="body", at={"round": nb - 2.6, "az": 80}, dir=[0.62, -0.8, 0.4],
                   mirror=True, seam="flat")
        self.part("leg", rounds=["mr 6", "12", "18", "even 2", "15", "12"], colour=limb, end="open", stuff="medium")
        self.place("leg", on="body", at={"round": 8.0, "az": 40}, dir=[0.34, -0.21, 1.0], mirror=True)     # (on the table)
        S.add_tail(self, sp, Host("body", bs, False), at_round=9.5, size=0.7)

        if o.get("bow"):
            bow = o["bow"]
            if bow == self.options["bow"]:       # a bow that suits the coat unless one was asked for
                bow = CHIBI_BOW.get(sp.id, bow)
            self.colour("bow", bow)
            # a small bow tie right under the chin, wherever a bigger head has that (presets.py)
            self.part("bow", preset="bow", where="neck", colour="bow")
            self.place("bow", on="body")
        return spec


# -------------------------------------------------------------------------------------------- 04 mochi
@register
class Mochi(Style):
    """04 Mochi ball, 7-9 cm DK (12-14 cm in Bulky plush). ONE closed wide flattened piece with a flat BLO base,
    ears at the upper corners, a wide-set kawaii face in the middle and big rosy blush; optional subtle nubs."""
    id = "mochi"
    yarn = DK
    options = {"plush": False, "closed_eyes": False, "nubs": False}
    shades = {"bear": "#ca945e", "penguin": "#566074", "fox": "#ef7437", "dino": "#88bda5", "capybara": "#b57e55"}
    NO_BROWS = ("capybara", "cat", "greycat", "blackcat", "dino", "koala", "mouse")
    # a pig's snout is big and a deeper pink, a duck's beak small, a cat's smile broad
    FACES = {"pig": {"snout": "light", "muzzle": 1.3}, "duck": {"muzzle": 0.8}, "capybara": {"muzzle": 0.7},
             **dict.fromkeys(("cat", "greycat", "blackcat"), {"mouth_k": 1.3})}
    # the straight rounds and the slow increases of the ball: a pig is as high as it is wide, a rabbit a flat bun
    BALL = {**dict.fromkeys(("cat", "dog", "duck", "panda"), (3, 4)), "pig": (5, 4),
            **dict.fromkeys(("bunny", "capybara", "cow", "dino", "mouse", "penguin"), (4, 3))}

    def build(self, species, colours=None, **kw):
        o = {**self.o, **kw}
        sp = _animal(self, species, colours)
        prev_yarn = self.yarn
        self.yarn = BULKY if o["plush"] else DK
        try:
            spec = self.new_spec(sp, f"{sp.title} Mochi")
            self.colour("main", sp.colours["main"])
            if o["plush"]:
                steps = ["mr 6", "inc 6 to 48", "blo 48", "even 3", "dec 6 to 36 every 2", "dec 6 to 6"]
                blo_r = 9
            else:
                steps = head_steps(54, *self.BALL.get(sp.id, (5, 3)))
                blo_r = 6
            body = self.part("body", rounds=steps, colour="main", stuff="firm")
            self.place("body", axis=[0, 1, 0])
            host = Host("body", steps, crown_at_start=False)
            if "cow_spots" in sp.marks or "belly" in sp.marks:
                S.body_marks(self, sp, body, host.n, one_piece=True)
            ear_sz = {"long": 0.8, "lop": 0.55, "floppy": 1.25, "pig": 0.85}.get(
                sp.ear, 0.8 if o["plush"] else 1.12 if sp.ear == "pointed" else 1.0)
            S.add_ears(self, _ears_down(sp), host, size=ear_sz, spread={"pointed": 1.12, "long": 0.75}.get(sp.ear, 0.98), lining=0.4,
                       bare=0.3, slim=0.88, lean=0.15)
            em = (14 if o["plush"] else 9.5) * (0.8 if "panda" in sp.marks else 1.0)       # (small in its black patches)
            S.add_face(self, sp, host, eye_from_top=host.n * _eyes_down(sp), eye_az=32, eye_mm=round(em, 1),
                       closed_eyes=o["closed_eyes"], brows=sp.id not in self.NO_BROWS, mask="band", patch=["ch 3", "inc 6 to 24"],
                       **self.FACES.get(sp.id, {}))
            if o["nubs"]:
                nub_col = "dark" if "panda" in sp.marks else "main"
                if nub_col == "dark":
                    self.colour("dark", sp.colours["dark"])
                self.part("nub", rounds=["mr 5", "even 1"] if not o["plush"] else ["mr 5"], colour=nub_col,
                          end="open", stuff="light")
                self.place("nub", on="body", at={"round": blo_r + 1.0, "az": 36}, dir=[0.2, -0.1, 1.0],
                           mirror=True)
            S.add_tail(self, sp, host, at_round=blo_r + 2.0, size=0.7 if o["plush"] else 0.45, peek=True)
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
        if species == "blackcat" and food in ("sushi", "toast"):       # (a dark mouth there, not the pale one of its coat)
            colours = {"dark": S.PALETTE["cat"]["dark"], **(colours or {})}
        if food == "sushi":
            colours = {"main": "#fdfbf7", "light": "#ffffff", **(colours or {})}
        elif food == "toast":
            colours = {"main": "#faf0e2", "light": "#fff8ee", **(colours or {})}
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
        # a cushion of a slice, as high as it is wide: worked up from a long chain, so its front and back are flat and its
        # edges and corners round, and closed with a flat seam. The crumb is a slice's: two shoulders over a waist
        steps = ["ch 12", "inc 6 to 42", "even 17", "dec 6 to 24"]
        n = n_rounds(steps)
        st_deg = 360.0 / widest(steps)
        crust = self.colour("crust", "#d2964c")
        z = [{"rounds": [1, 6], "colour": crust}, {"rounds": [n - 3, n], "colour": crust}]
        for a, b, wide in _centred({r: 13.8 if r < 15 else 15.6 for r in range(7, n - 3)}):
            side = round(0.5 * wide * st_deg, 1)
            z += [{"rounds": [a, b], "az": az, "colour": crust} for az in ([side, 180 - side], [side - 180, -side])]
        self.part("body", rounds=steps, colour="main", stuff="medium", colours=z)
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)
        self._toast_ears(sp, host, animal_col)
        face_sp = _flat_face_sp(sp)
        S.add_face(self, face_sp, host, eye_from_top=host.n * 0.55, eye_az=23, eye_mm=8.5,
                   nose_mm=5.0, blush_mm=10, brows=sp.ear in ("floppy", "lop", "hound"))
        for p in self.parts:
            if p["id"] == "muzzle":
                p["colour"] = "inner"
            elif p["id"] == "body":              # (a fox's white cheeks stay inside the crust)
                p["colours"].sort(key=lambda z: z["colour"] == crust)
        # a melting pat of butter high on the crumb, to one side (+az = the toy's left = the viewer's right)
        self.colour("butter", "#fbd570")
        self.part("butter", flat={"width_st": 4, "rows": 3}, colour="butter")
        self.place("butter", on="body", at={"round": n - 5.8, "az": 22}, lift=0.4, roll=-12)
        # little arms at its sides, two round feet under the front edge
        self.part("arm", rounds=["mr 5", "7", "even 2"], colour="crust", end="open", stuff="light")
        self.place("arm", on="body", at={"round": 11.0, "az": 88}, dir=[0.8, -0.6, 0.1], mirror=True)
        self.part("paw", rounds=["mr 6", "9", "even 1"], colour="crust", end="open", stuff="light")
        self.place("paw", on="body", at={"round": 4.0, "az": 29}, dir=[0.06, -0.35, 1.0], mirror=True)

    # the ears of a slice are baked with it, small and plain: their rounds, where they stand on its upper corners and how
    TOAST_EARS = {"pointed": (["mr 4", "7", "10", "even 1"], {}, 1.6, 62, [0.34, 1.0, 0.05]),
                  "long": (["mr 5", "10", "even 7", "9", "even 1"], {"flatten": 0.45}, 1.0, 36, [0.3, 1.0, 0.0]),
                  "pig": (["mr 4", "8", "even 1"], {}, 1.6, 60, [0.36, 1.0, 0.1])}

    def _toast_ears(self, sp, host, animal_col):
        kind = "pig" if sp.ear == "fold" else sp.ear
        if kind in self.TOAST_EARS:
            rounds, more, down, az, way = self.TOAST_EARS[kind]
            self.part("ear", rounds=rounds, colour="crust", end="open", stuff="light", **more)
            self.place("ear", on="body", at={"round": host.r(down), "az": az}, dir=way, mirror=True)
            if "ear_tips" in sp.marks:                        # (a fox's are taller, with dark tips)
                self.colour("dark", sp.colours["dark"])
                self.parts[-1].update(rounds=["mr 4", "6", "9", "12", "14", "even 1"],
                                      colours=[{"id": "ear_tips", "rounds": [1, 2], "colour": "dark"}])
            return
        hangs = {"floppy": "drops", "lop": "hound", "hound": "hound"}.get(kind)
        S.add_ears(self, replace(sp, ear=hangs) if hangs else sp, host, colour=None if hangs else "crust", inner=False,
                   size=1.25 if hangs == "drops" else 0.8 if hangs or kind in ("koala", "cow") else 0.95)
        if kind == "dino":                                    # (one spike in the middle of the upper edge)
            self.assembly[:] = [a for a in self.assembly if a["part"] != "spike" or a["name"] == "spike1"]
            self.assembly[-1]["at"]["round"] = host.r(1.2)
        for ear in (a for a in self.assembly if a["part"] == "ear"):
            if kind in ("round", "koala"):
                ear.update(at={"round": host.r(2.4), "az": 74}, dir=[0.6, 1.0, 0.0])
            elif kind == "cow":
                ear["at"]["round"] = host.r(5.0)

    def _sushi(self, sp, o, animal_col):
        # a plump pillow of rice worked up from a long chain, a belt of nori round its foot; the slice of fish lies over its
        # top like a blanket, rounded on every side
        steps = ["ch 12", "inc 6 to 48", "even 9", "dec 6 to 36 every 2", "dec 6 to 24"]
        nori = self.colour("nori", "#2b2f2a")
        self.part("body", rounds=steps, colour="main", stuff="firm",
                  colours=[{"rounds": [5, 7], "colour": nori}])
        self.place("body", axis=[0, 1, 0])
        host = Host("body", steps, crown_at_start=False)

        top, stripe = self.TOPPINGS[o["topping"]]
        self.colour("topping", top); self.colour("stripe", stripe)
        top_part = dict(rounds=["ch 12", "inc 6 to 48", "even 1"], colour="topping", end="open", stuff="none")
        if o["topping"] == "salmon":
            # Clean front-to-back salmon marbling stripes (only on salmon, never tamago/tuna)
            top_part["colours"] = [
                {"rounds": [1, 6], "az": [a, a + 9], "colour": "stripe"}
                for a in (-44, -18, 9, 35, 136, 162, -171, -145)
            ]
        self.part("topping", **top_part)
        self.place("topping", on="body", at={"round": "end"}, applique=True, pad=5, lift=1.0)

        # Keep the animal's own coat colour for ears & paws, positioned cleanly visible above/beside the topping
        self.colour("ear_col", animal_col)
        S.add_ears(self, sp, host, size=0.85, colour="ear_col")
        for i, spike in enumerate([a for a in self.assembly if a["part"] == "spike"]):    # (three beside each other on the fish)
            if i < 3:
                spike.update(on="topping", at={"round": 1.5, "az": 50 * (1 - i)})
            else:
                self.assembly.remove(spike)
        for ear in (a for a in self.assembly if a["part"] in ("ear", "bump", "horn")):
            if sp.ear in ("pointed", "pig"):
                ear["at"]["az"] = 42
                ear["at"]["round"] = host.r(host.n * 0.24)
                ear["dir"] = [0.5, 1.0, 0.35]
            elif sp.ear == "round":
                ear["at"]["az"] = 58
                ear["at"]["round"] = host.r(host.n * 0.26)
                ear["dir"] = [0.65, 1.0, 0.25]
            elif ear["part"] == "horn":                       # (in front of the fish, not under it)
                ear.update(at={"round": host.r(host.n * 0.3), "az": 30}, dir=[0.4, 1.0, 0.45])
        face_sp = _flat_face_sp(sp)
        S.add_face(self, face_sp, host, eye_from_top=host.n * 0.44, eye_az=22, eye_mm=7.5, nose_mm=4.5, blush_mm=8)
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
        self.place("head", on="body", at={"round": "end"}, attach="end", dir=[0, 1, 0], sink=6, sink_dir="axis")
        host = Host("head", hs, crown_at_start=True)
        S.add_ears(self, sp, host, size=1.0)
        # (a muzzle stays clear of the leaves)
        S.add_face(self, sp, host, eye_from_top=host.n * (0.56 if sp.muzzle == "none" else 0.48), eye_az=24, eye_mm=10, blush_mm=9,
                   brows=True)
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
