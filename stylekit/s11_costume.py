"""Style 11, In a costume: a chibi animal wearing the hood (and onesie) of ANOTHER animal.

What the references (style-references/11-costume) share: a chibi wearer (head 1.3-1.5x the body's width) whose
face shows in a round opening of a WORN hood about 1.2-1.3x the head's count, standing off the head; the hood
carries the costume animal's cue (shark fin + white teeth round the opening, frog eye bumps, bear ears, dino
spikes, bunny ears, a dragon's horns and wings, a whale's spout, an octopus' arms, an axolotl's gills, a fish's
scalloped fin); the body and limbs are the costume's onesie colour, often with a light belly and a matching tail;
the wearer's own ears are hidden; big glinting eyes and blush on the wearer's face.
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..colourways import apart
from ..creatures import hood_arms, op_dragon_wings, op_gills, op_spout, whale_tail
from ..fish import dorsal_fin, tail_fin
from ..pattern_text import TITLE_RU
from ..reptiles import op_shell
from ..rounds import counts
from ..stylegen.species import crest
from .base import Style, register
from ._kit1115 import Look, Spec, animal, m6, n_rounds

COSTUMES = {
    "shark": {"main": "#718092", "light": "#f4f2ee"},
    "frog": {"main": "#709a5c", "light": "#f5efdb"},
    "bear": {"main": "#b27f61", "light": "#ebdbc4"},
    "dino": {"main": "#8ab8a9", "light": "#f1e6ac", "spike": "#f0b545"},
    "bunny": {"main": "#f3c6d3", "light": "#fbeef2"},
    "dragon": {"main": "#6fb99a", "light": "#f3e3b0", "spike": "#ef8f6b"},
    "whale": {"main": "#7fb2dc", "light": "#f7f4ee"},
    "octopus": {"main": "#8f9fe0", "light": "#f3c3d8"},
    "axolotl": {"main": "#f7bfcb", "light": "#fff1f0"},
    "turtle": {"main": "#9ccb7c", "light": "#f0ebc4"},
    "fish": {"main": "#f0923f", "light": "#fbe6c4", "edge": "#fbe3c0"},
    "clownfish": {"main": "#f0853a", "light": "#faf7f2", "edge": "#3a3230"},
}
OF_RU = {"shark": "акулы", "frog": "лягушки", "bear": "мишки", "dino": "динозавра", "bunny": "зайки", "dragon": "дракона",
         "whale": "кита", "octopus": "осьминога", "axolotl": "аксолотля", "turtle": "черепахи", "fish": "рыбки",
         "clownfish": "рыбы-клоуна"}
WORN_BY = {"cat": "shark", "pig": "bear", "bear": "frog", "bunny": "dino", "dog": "shark", "duck": "dino"}
WEARER = {"cat": {"main": "#f0b27a", "light": "#fbf1e4"},      # a ginger kitten face: contrast with white teeth
          "bear": {"main": "#d9b08a"}, "bunny": {"main": "#fbf6ee", "light": "#ffffff"}, "dog": {"main": "#dfc1a2"},
          "pig": {"light": "#f7bfc7"}}
CREAM_KITTEN = {"main": "#f6ecdc", "light": "#fffaf0"}         # ... which would be lost in an orange or a sandy hood
LIGHT_SHARK = "#7f97ad"                                        # a puppy's shark is a lighter blue than a kitten's


def kitten(suit: str) -> dict:
    """The coat of a kitten in a costume of this colour."""
    return CREAM_KITTEN if apart(suit, WEARER["cat"]["main"]) < 32 else WEARER["cat"]


@register
class Costume(Style):
    id = "costume"
    number = 11
    charm = ("tilt",)            # worn hoods and babies are fitted to a level head
    species = ("cat", "pig", "bear", "bunny", "dog", "duck")
    costumes = tuple(COSTUMES)

    def look(self, species: str) -> Look:
        return Look(yarn=self.yarn(), head=54, body=36, body_even=3, body_top=27, sink=8,
                    arm=("mr 6", "9", "even 2", "8", "even 3"), arm_down=1.5, arm_az=78, arm_dir=(0.5, -1.0, 0.48),
                    leg=("mr 6", "12", "even 1", "10", "even 3"), leg_up=1.2, leg_az=32, leg_dir=(0.32, 0.0, 1.0),
                    eye_mm=11, eye_at=0.52, eye_az=28, muzzle=0.9, smile="hooks", pads=False, tail=0, ear_size=0.9)

    def build(self, species: str, palette: str | None = None, costume: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        cos = costume or palette or WORN_BY[sp_]
        if cos not in COSTUMES:
            raise KeyError(f"costume {cos!r}; have: {', '.join(COSTUMES)}")
        C = COSTUMES[cos]
        sp = Spec(self.skeleton(f"costume_{sp_}_{cos}", f"{sp_.title()} in {'an' if cos[0] in 'ao' else 'a'} {cos} costume", sp_, {}))
        sp.s["title_ru"] = f"{TITLE_RU[sp_]} в костюме {OF_RU[cos]}"
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        info = animal(sp, sp_, L, pal=kitten(C["main"]) if sp_ == "cat" else WEARER.get(sp_) or None)
        cm = sp.colour("costume", LIGHT_SHARK if (sp_, cos) == ("dog", "shark") else C["main"])
        cl = sp.colour("costume_light", C["light"])
        # the onesie: body and limbs in the costume colour, a light belly; the wearer's own ears hidden by the hood
        ears_out = self._ears_through(opts)
        if not ears_out:
            sp.s["parts"] = [p for p in sp.s["parts"] if p["id"] not in ("ear", "inner_ear")]
            sp.s["assembly"] = [e for e in sp.s["assembly"] if e["part"] not in ("ear", "inner_ear")]
        for p in sp.s["parts"]:
            if p["id"] in ("body", "arm", "leg"):
                p["colour"] = cm
                p["colours"] = []
        body = next(p for p in sp.s["parts"] if p["id"] == "body")
        body["colours"] = [{"id": "belly", "shape": self._belly(body["rounds"], info["blo_r"], L.yarn["stitch_mm"]), "colour": cl}]
        # paws peek out of the sleeves in the wearer's colour
        for p in sp.s["parts"]:
            if p["id"] in ("arm", "leg"):
                p["colours"] = [{"rounds": [1, 2], "colour": info["main"]}]

        # ---- the hood. Default "snug" (refs 03, 07, 10): the head itself is worked in the costume colour with the
        # wearer's face as an oval colour zone, and a crocheted chain sewn round the face is the hood's rim. A
        # separate worn hood ("worn") stands off around the head with an opening around the face.
        head = next(p for p in sp.s["parts"] if p["id"] == "head")
        Nh, er = info["Nh"], info["eye_r"]
        blo_r = info["blo_r"]
        opening_from = None
        if opts.get("hood", "snug") == "worn":
            # real back-to-front crocheted hood: magic ring at the back of the head, open circular rim framing the face
            M = info["M"]
            H = m6(float(opts.get("hood_rel", 1.22)) * M, 36)
            hood = ["mr 6", f"inc 6 to {H}", "even 7", f"dec 6 to {M}"]
            hood_N = n_rounds(hood)
            sp.part(id="hood", rounds=hood, colour=cm, end="open", stuff="firm")
            sp.place(part="hood", on="head", at={"round": round(Nh * 0.50, 1), "az": 180},
                     wear=True, dir=[0, -0.05, 1.0], pad=0.2)
            host = "hood"
            opening_from = hood_N
            fa = 64.0
            face = (hood_N, 4.0, fa)
            cue_N = hood_N
        else:
            # keep face ellipse + rim strap cleanly above the sunk chin so nothing is buried in the body
            round_mm = float(L.yarn.get("round_mm", 3.6))
            chin_clear = Nh - L.sink / round_mm - 4.0
            fc = er + 0.5
            fr = max(3.6, min(chin_clear - fc - 0.5, fc - 5.8))
            fa = 57.0
            head["colour"] = cm
            # keep colour ellipse slightly inside the crocheted rim strap so the strap hides stitch staircases cleanly
            head["colours"] = [{"ellipse": {"center": [fc, 0], "radii": [fr - 0.30, fa - 3.0]}, "colour": info["main"]}]
            pts = []
            for i in range(25):
                t = 2 * math.pi * i / 24
                pts.append([round(fc - (fr + 0.20) * math.cos(t), 2), round((fa + 3.0) * math.sin(t), 1)])
            sp.face(type="strap", on="head", points=pts, colour=cm, thickness_mm=4.4)
            host, face, cue_N = "head", (fc, fr, fa), Nh
            if ears_out:
                self._ears_on_crown(sp, fc, fr)
        self._cue(sp, cos, C, host, face, cue_N, blo_r, cm, cl, opening_from=opening_from)
        return sp.s

    @staticmethod
    def _belly(steps, base, stitch_mm):
        """The light tummy: an oval as the eye sees it from the front, from the seat to just below the neck (an oval in
        rounds and degrees was a mountain, for the body narrows to the neck)."""
        around = [n * stitch_mm / (2 * math.pi) for n in counts(steps)]
        low, top = base + 0.4, len(around) - 1.0
        wide, out = 0.6 * max(around), []
        for i in range(24):
            t = 2 * math.pi * i / 24
            r = (low + top) / 2 - (top - low) / 2 * math.cos(t)
            R = around[min(max(int(round(r)) - 1, 0), len(around) - 1)]
            out.append([round(r, 2), round(math.degrees(math.asin(max(-0.95, min(0.95, wide * math.sin(t) / R)))), 1)])
        return out

    @staticmethod
    def _ears_through(opts):
        """Whether the wearer's own ears come out through holes in a snug hood (`ears`: "through"; "hidden" by default: a
        hood covers them, and its own fin, spikes, bumps or ears are what is on it)."""
        return opts.get("ears") == "through" and opts.get("hood", "snug") != "worn"

    @staticmethod
    def _ears_on_crown(sp, fc, fr):
        """Ears that come out through a snug hood sit on its crown, above the rim round the face (sewn inside the
        face oval they read as part of the face, not as ears poking out of the hood)."""
        top = fc - fr - 2.6                         # (the ear's seat is ~2 rounds across)
        lop = any(p["id"] == "ear" and p.get("kind") == "lop" for p in sp.s["parts"])
        for e in sp.s["assembly"]:
            if lop:
                break                                   # (at the sides of the hood, clear of the rim already)
            r = (e.get("at") or {}).get("round")
            if e["part"] == "ear" and e.get("on") == "head" and isinstance(r, (int, float)) and r > top:
                e["at"]["round"] = round(max(1.6, top), 1)

    def _cue(self, sp, cos, C, host, face, N, blo_r, cm, cl, opening_from=None):
        """The costume animal's cue on the hood (host = the head for a snug hood, the worn hood otherwise)."""
        worn = opening_from is not None
        top = 1.5                                   # crown on snug head
        fc, fr, fa = face
        brow = opening_from if worn else (fc - fr)
        tail_r = blo_r + 1.5
        if cos == "shark":
            # white teeth: crisp triangles emerging seamlessly from under the grey top hood rim, pointing straight down
            tooth_rounds = ["mr 3", "5", "7", "9"] if worn else ["mr 3", "5", "7", "9", "11"]
            sp.part(id="tooth", rounds=tooth_rounds, colour=cl, end="open", stuff="light", squash=0.55)
            if worn:
                # back-to-front worn hood: sew teeth directly inside the top arc of the circular front rim
                r_tooth = max(2.0, N - 0.5)
                for i, az in enumerate((46.0, 28.0, 10.0)):
                    sp.place(part="tooth", name=f"tooth{i}", on=host, at={"round": r_tooth, "az": az},
                             dir=[0.06 * (i - 1), -0.95, 0.35], mirror=True, sink=1.0)
            else:
                # snug hood: tooth base tucked right inside the grey rim strap curve (zero orange gap above),
                # triangular tip following the forehead tangent cleanly in front of the orange brow above the eyes
                for i, t in enumerate((-34, -20, -7)):
                    tt = math.radians(t)
                    r = fc - (fr + 0.65) * math.cos(tt)
                    az = abs((fa + 2.5) * math.sin(tt))
                    sp.place(part="tooth", name=f"tooth{i}", on=host, at={"round": round(r, 2), "az": round(az, 1)},
                             dir=[0.06 * (i - 1), -0.78, 0.68], mirror=True, lift=2.2)
            # (a tall plump fin on the crown, its tip swept back: pressed flat it was a rod when seen from the front)
            sp.part(id="fin", rounds=["mr 5", "7", "10", "13", "16", "19", "22", "25", "27"], colour=cm, end="open",
                    stuff="light", flatten=0.35, bend={"deg": 55, "at": 5, "over": 5, "toward": [0, 0, -1]})
            fin_at = {"round": round(N * 0.60, 1), "az": 0} if worn else {"round": top + 2, "az": 180}
            sp.place(part="fin", on=host, at=fin_at, dir=[0, 1, 0.1], front=[1, 0, 0])
            sp.part(id="tailfin", rounds=["mr 4", "8", "12", "16", "even 2", "14", "12"], colour=cm, end="open",
                    stuff="light", flatten=0.7)
            sp.place(part="tailfin", on="body", at={"round": tail_r + 1, "az": 180}, dir=[0, 0.4, -1], front=[1, 0, 0])
        elif cos == "frog":
            sp.part(id="bump", rounds=["mr 6", "12", "18", "even 3", "15"], colour=cm, end="open", stuff="firm")
            bump_at = {"round": round(N * 0.68, 1), "az": 34} if worn else {"round": top + 2.8, "az": 36}
            sp.place(part="bump", on=host, at=bump_at, dir=[0.32, 0.9, 0.45], mirror=True)
            # frog eyes sit on the front equator of the bump so they look straight forward at the viewer
            sp.part(id="bump_white", rounds=["mr 6", "12"], colour=sp.colour("white", "#ffffff"), end="open")
            sp.place(part="bump_white", on="bump", at={"round": 3.5, "az": 0}, applique=True, mirror=True)
            sp.face(type="safety_eye", on="bump", at={"round": 3.5, "az": 0}, size_mm=8.5, mirror=True, highlight=True)
        elif cos == "bear":
            sp.part(id="hood_ear", preset="ear", kind="round", max=18, inner=cl, colour=cm)
            ear_at = {"round": round(N * 0.62, 1), "az": 56} if worn else {"round": top + 4, "az": 62}
            sp.place(part="hood_ear", on=host, at=ear_at, mirror=True)
            sp.part(id="costume_tail", rounds=["mr 6", "12", "even 2", "6"], colour=cm, end="closed", stuff="firm")
            sp.place(part="costume_tail", on="body", at={"round": tail_r, "az": 180}, attach="end",
                     dir=[0, 0.2, -1], sink=3)
        elif cos in ("dino", "dragon"):
            spike = sp.colour("spike", C["spike"])
            sp.part(id="spike", rounds=["mr 4", "6", "8", "10"], colour=spike, end="open", stuff="firm")
            if worn:                                  # (like a dino's own, species.crest: one, two side by side, a row)
                pts = [(N - 4.6, 12), (N - 1.5, 0), (N - 4.6, -12), (N - 8.0, 0), (N - 11.5, 0), (4.0, 0), (2.0, 180)]
            else:
                pts = crest(N, min(3.4, brow - 1.8))
                if cos == "dragon":                   # (its horns stand where the two side by side would)
                    pts = [(1.2, 0.0), *pts[3:]]
            for i, (r, az) in enumerate(pts):
                sp.place(part="spike", name=f"spike{i}", on=host, at={"round": r, "az": az}, sink=1.5)
            sp.part(id="dino_tail", rounds=["mr 6", "9", "12", "15", "even 2", "18", "even 1"], colour=cm,
                    end="open", stuff="firm")
            sp.place(part="dino_tail", on="body", at={"round": tail_r, "az": 180}, dir=[0, 0.15, -1])
            if cos == "dragon":
                op_dragon_wings(sp.s, {"colour": spike, "size": 1.1})
                sp.part(id="hood_horn", rounds=["mr 4", "6", "8", "9", "10"], colour=sp.colour("horn", "#f3c65a"), end="open",
                        stuff="firm", bend={"deg": 40, "at": 3, "over": 3, "toward": [0, 1, 0]})
                sp.place(part="hood_horn", on=host, at={"round": round(N * 0.62, 1) if worn else top + 2.6, "az": 40}, dir=[0.7, 1, 0],
                         mirror=True)
        elif cos == "whale":
            op_spout(sp.s, {"size": 0.85})
            whale_tail(sp.s, "body", cm)
        elif cos == "octopus":
            hood_arms(sp.s, host, cm, cl)
        elif cos == "axolotl":
            op_gills(sp.s, {"colour": "#e87c9f"})
            sp.part(id="costume_tail", rounds=["mr 6", "9", "12", "15", "even 3", "16"], colour=cm, end="open", stuff="light", flatten=0.5)
            sp.place(part="costume_tail", on="body", at={"round": tail_r, "az": 150}, dir=[0.9, 0.25, -0.8], front=[0.5, 0, 0.8])
        elif cos == "turtle":
            op_shell(sp.s, {"colour": "#8a6242", "scute": "#a97c54", "rim": "#d9b98a"})
        elif cos in ("fish", "clownfish"):
            M = max(max(counts(p["rounds"])) for p in sp.s["parts"] if p["id"] == host)
            wide = M * sp.s["yarn"]["stitch_mm"] / math.pi
            dorsal_fin(sp.s, host, "sail", cm, C["edge"], 1.0, wide, M)
            tail_fin(sp.s, "body", "heart", cm, C["edge"], 1.0, 0.8 * wide)
        elif cos == "bunny":
            sp.part(id="hood_ear", preset="ear", kind="long", max=18, length=9, inner=cl, colour=cm, stuff="light")
            ear_at = {"round": round(N * 0.60, 1), "az": 34} if worn else {"round": top + 2, "az": 34}
            sp.place(part="hood_ear", on=host, at=ear_at, dir=[0.3, 1, -0.1], mirror=True, seam="flat")
            sp.part(id="costume_tail", rounds=["mr 6", "12", "15", "even 1", "12", "6"], colour=cl, end="closed",
                    stuff="firm")
            sp.place(part="costume_tail", on="body", at={"round": tail_r, "az": 180}, attach="end",
                     dir=[0, 0.2, -1], sink=3)
