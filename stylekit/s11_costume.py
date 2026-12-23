"""Style 11, In a costume: a chibi animal wearing the hood (and onesie) of ANOTHER animal.

What the references (style-references/11-costume) share: a chibi wearer (head 1.3-1.5x the body's width) whose
face shows in a round opening of a WORN hood about 1.2-1.3x the head's count, standing off the head; the hood
carries the costume animal's cue (shark fin + white teeth round the opening, frog eye bumps, bear ears, dino
spikes, bunny ears); the body and limbs are the costume's onesie colour, often with a light belly and a matching
tail; the wearer's own ears are hidden; big glinting eyes and blush on the wearer's face.
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..pattern_text import TITLE_RU
from .base import Style, register
from ._kit1115 import SPECIES, Look, Spec, animal, m6, n_rounds

COSTUMES = {
    "shark": {"main": "#8b98a6", "light": "#f4f2ee"},
    "frog": {"main": "#8cc36a", "light": "#e6f1c8"},
    "bear": {"main": "#a8774f", "light": "#e9d3b0"},
    "dino": {"main": "#7fc49a", "light": "#f3e9a8", "spike": "#f3b64a"},
    "bunny": {"main": "#f3c6d3", "light": "#fbeef2"},
}
OF_RU = {"shark": "акулы", "frog": "лягушки", "bear": "мишки", "dino": "динозавра", "bunny": "зайки"}
# the wearer's hanging ears that come out through slits in the sides of a hood: (round / head rounds, az, length in
# rounds) - below the hood's own ears, in front of the shoulders
LOP_THROUGH = (0.30, 82.0, 17)
WEARER = {"duck": {"main": "#f7dc62"}, "cat": {"main": "#f0b27a", "light": "#fbf1e4"},      # a ginger kitten face: contrast with white teeth
          "pig": {}, "bear": {"main": "#d9b08a"}, "bunny": {"main": "#fbf6ee", "light": "#ffffff"},
          "dog": {"main": "#e8d2b4"}}


@register
class Costume(Style):
    id = "costume"
    number = 11
    charm = ("tilt",)            # worn hoods and babies are fitted to a level head
    species = ("cat", "pig", "bear", "bunny", "dog", "duck")
    costumes = tuple(COSTUMES)

    def look(self, species: str) -> Look:
        L = Look(
            yarn=self.yarn(), head=54, head_even=5, body=36, body_even=5, body_top=30, sink=11,
            arm=["mr 6", "9", "even 2", "8", "even 3"], arm_round=-1.5, arm_az=78, arm_dir=(0.35, -1.0, 0.45),
            leg=["mr 6", "12", "even 1", "10", "even 3"], leg_round=None, leg_az=30,
            eye_mm=10.5, eye_frac=0.48, eye_az=24, blush=True, muzzle_rel=0.32, muzzle_frac=0.58, pads=False,
            tail=False, ear_rel=0.8)
        if species == "bunny":
            L = replace(L, muzzle_rel=0.0, ear_kind="lop", ear_len=LOP_THROUGH[2], ear_rel=0.95,
                        ear_round_frac=LOP_THROUGH[0], ear_az=LOP_THROUGH[1], ear_toward=(0.35, -1.0, 0.18),
                        ear_relax=5, ear_stuff="light")
        return L

    def build(self, species: str, palette: str | None = None, costume: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        cos = costume or palette or {"cat": "shark", "pig": "bear", "bear": "frog", "bunny": "dino",
                                     "dog": "shark", "duck": "dino"}[sp_]
        if cos not in COSTUMES:
            raise KeyError(f"costume {cos!r}; have: {', '.join(COSTUMES)}")
        C = COSTUMES[cos]
        sp = Spec(self.skeleton(f"costume_{sp_}_{cos}", f"{sp_.title()} in a {cos} costume", sp_, {}))
        sp.s["title_ru"] = f"{TITLE_RU[sp_]} в костюме {OF_RU[cos]}"
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        info = animal(sp, sp_, L, pal=WEARER.get(sp_) or None)
        cm = sp.colour("costume", C["main"])
        cl = sp.colour("costume_light", C["light"])
        # the onesie: body and limbs in the costume colour, a light belly; the wearer's own ears hidden by the hood,
        # unless they come out through it (a hood with no ears of its own, see _ears_through)
        ears_out = self._ears_through(cos, opts, sp)
        if not ears_out:
            sp.s["parts"] = [p for p in sp.s["parts"] if p["id"] not in ("ear",)]
            sp.s["assembly"] = [e for e in sp.s["assembly"] if e["part"] not in ("ear",)]
        for p in sp.s["parts"]:
            if p["id"] in ("body", "arm", "leg"):
                p["colour"] = cm
                p["colours"] = []
        Nb = info["Nb"]
        body = next(p for p in sp.s["parts"] if p["id"] == "body")
        body["colours"] = [{"ellipse": {"center": [Nb * 0.48, 0], "radii": [Nb * 0.36, 44]}, "colour": cl}]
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
            fa = 64.0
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
    def _ears_through(cos, opts, sp=None):
        """Whether the wearer's own ears come out through holes in a snug hood (`ears`: "through" / "hidden").
        By default they do where the hood has no ears of its own and the crown is free (shark: the fin is at the
        back; dino: the spikes run down the middle): with every ear hidden a cat, a dog and a bunny in the same
        shark suit looked alike. A bear or bunny hood brings its own ears and a frog's eye bumps sit where ears
        would, so those keep the wearer's ears hidden; a worn hood stands off the head and covers them."""
        want = opts.get("ears")
        if want in ("through", "hidden"):
            return want == "through" and opts.get("hood", "snug") != "worn"
        ear = next((p for p in (sp.s["parts"] if sp is not None else ()) if p["id"] == "ear"), None)
        if ear is not None and ear.get("kind") == "lop":
            return cos != "bunny" and opts.get("hood", "snug") != "worn"      # hanging ears leave a hood by its sides
        # (soft hanging ears, shortened for the chibi head, stood out sideways like a helicopter's blades)
        upright = ear is not None and not (ear.get("bend") or {}).get("drape")
        return cos in ("shark", "dino") and opts.get("hood", "snug") != "worn" and upright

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
            # (a plump fin: pressed flat it was a rod on the head when seen from the front)
            sp.part(id="fin", rounds=["mr 5", "8", "11", "14", "17", "20", "23", "26"], colour=cm, end="open", stuff="light",
                    flatten=0.5, bend={"deg": 35, "at": 5, "over": 3, "toward": [0, 0, -1]})
            fin_at = {"round": round(N * 0.60, 1), "az": 0} if worn else {"round": top + 3, "az": 180}
            sp.place(part="fin", on=host, at=fin_at, dir=[0, 1, -0.25], front=[1, 0, 0])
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
        elif cos == "dino":
            spike = sp.colour("spike", C["spike"])
            sp.part(id="spike", rounds=["mr 4", "6", "8", "10", "12"], colour=spike, end="open", stuff="firm",
                    squash=0.6)
            if worn:
                pts = [(N - 1.5, 0), (N - 5.0, 0), (N - 8.5, 0), (N - 12.0, 0), (4.0, 0), (2.0, 180)]
            else:
                pts = [(max(2.5, brow - 2.0), 0), (1.2, 0), (2.5, 180), (6, 180), (9.5, 180), (min(N - 5, 13), 180)]
            for i, (r, az) in enumerate(pts):
                sp.place(part="spike", name=f"spike{i}", on=host, at={"round": r, "az": az}, sink=1.5)
            sp.part(id="dino_tail", rounds=["mr 6", "9", "12", "15", "even 2", "18", "even 1"], colour=cm,
                    end="open", stuff="firm")
            sp.place(part="dino_tail", on="body", at={"round": tail_r, "az": 180}, dir=[0, 0.15, -1])
        elif cos == "bunny":
            sp.part(id="hood_ear", preset="ear", kind="long", max=18, length=9, inner=cl, colour=cm, stuff="light")
            ear_at = {"round": round(N * 0.60, 1), "az": 34} if worn else {"round": top + 2, "az": 34}
            sp.place(part="hood_ear", on=host, at=ear_at, dir=[0.3, 1, -0.1], mirror=True, seam="flat")
            sp.part(id="costume_tail", rounds=["mr 6", "12", "15", "even 1", "12", "6"], colour=cl, end="closed",
                    stuff="firm")
            sp.place(part="costume_tail", on="body", at={"round": tail_r, "az": 180}, attach="end",
                     dir=[0, 0.2, -1], sink=3)
