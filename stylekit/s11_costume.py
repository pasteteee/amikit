"""Style 11, In a costume: a chibi animal wearing the hood (and onesie) of ANOTHER animal.

What the references (style-references/11-costume) share: a chibi wearer (head 1.3-1.5x the body's width) whose
face shows in a round opening of a WORN hood about 1.2-1.3x the head's count, standing off the head; the hood
carries the costume animal's cue (shark fin + white teeth round the opening, frog eye bumps, bear ears, dino
spikes, bunny ears); the body and limbs are the costume's onesie colour, often with a light belly and a matching
tail; the wearer's own ears are hidden; big glinting eyes and blush on the wearer's face.
"""
from __future__ import annotations

from dataclasses import replace

from .base import Style, register
from ._kit1115 import SPECIES, Look, Spec, animal, m6, n_rounds

COSTUMES = {
    "shark": {"main": "#8b98a6", "light": "#f4f2ee"},
    "frog": {"main": "#8cc36a", "light": "#e6f1c8"},
    "bear": {"main": "#a8774f", "light": "#e9d3b0"},
    "dino": {"main": "#7fc49a", "light": "#f3e9a8", "spike": "#f3b64a"},
    "bunny": {"main": "#f3c6d3", "light": "#fbeef2"},
}
WEARER = {"cat": {"main": "#f0b27a", "light": "#fbf1e4"},      # a ginger kitten face: contrast with white teeth
          "pig": {}, "bear": {"main": "#d9b08a"}, "bunny": {}, "dog": {"main": "#e8d2b4"}}


@register
class Costume(Style):
    id = "costume"
    number = 11
    species = ("cat", "pig", "bear", "bunny", "dog")
    costumes = tuple(COSTUMES)

    def look(self, species: str) -> Look:
        return Look(
            yarn=self.yarn(), head=54, head_even=4, body=36, body_even=3, body_top=30, sink=13,
            arm=["mr 6", "9", "even 2", "8", "even 3"], arm_round=-1.5, arm_az=76, arm_dir=(0.35, -1, 0.5),
            leg=["mr 6", "12", "even 1", "10", "even 3"], leg_round=3, leg_az=30,
            eye_mm=11, eye_frac=0.56, eye_az=24, blush=True, muzzle_rel=0.34, muzzle_frac=0.68, pads=False,
            tail=False, ear_rel=0.8)

    def build(self, species: str, palette: str | None = None, costume: str | None = None, **opts) -> dict:
        sp_ = self.check_species(species)
        cos = costume or palette or {"cat": "shark", "pig": "bear", "bear": "frog", "bunny": "dino",
                                     "dog": "shark"}[sp_]
        if cos not in COSTUMES:
            raise KeyError(f"costume {cos!r}; have: {', '.join(COSTUMES)}")
        C = COSTUMES[cos]
        sp = Spec(self.skeleton(f"costume_{sp_}_{cos}", f"{sp_.title()} in a {cos} costume", sp_, {}))
        L = self.look(sp_)
        if opts.get("look"):
            L = replace(L, **opts["look"])
        info = animal(sp, sp_, L, pal=WEARER.get(sp_) or None)
        cm = sp.colour("costume", C["main"])
        cl = sp.colour("costume_light", C["light"])
        # the onesie: body and limbs in the costume colour, a light belly; the wearer's own ears hidden by the hood
        sp.s["parts"] = [p for p in sp.s["parts"] if p["id"] not in ("ear",)]
        sp.s["assembly"] = [e for e in sp.s["assembly"] if e["part"] not in ("ear",)]
        for p in sp.s["parts"]:
            if p["id"] in ("body", "arm", "leg"):
                p["colour"] = cm
                p["colours"] = []
        Nb = info["Nb"]
        body = next(p for p in sp.s["parts"] if p["id"] == "body")
        body["colours"] = [{"ellipse": {"center": [Nb * 0.45, 0], "radii": [Nb * 0.4, 46]}, "colour": cl}]
        # paws peek out of the sleeves in the wearer's colour
        for p in sp.s["parts"]:
            if p["id"] in ("arm", "leg"):
                p["colours"] = [{"rounds": [1, 2], "colour": info["main"]}]

        # ---- the hood. Default "snug" (refs 03, 07, 10): the head itself is worked in the costume colour with the
        # wearer's face as an oval colour zone, and a crocheted chain sewn round the face is the hood's rim. A
        # separate worn hood ("worn") cannot narrow under the chin, so it stands off like a bell.
        import math
        head = next(p for p in sp.s["parts"] if p["id"] == "head")
        Nh, er = info["Nh"], info["eye_r"]
        if opts.get("hood", "snug") == "worn":
            M = info["M"]
            H = m6(float(opts.get("hood_rel", 1.3)) * M, 36)
            top = ["mr 6", f"inc 6 to {H - 24}", f"inc 6 to {H} every 2"]
            k = n_rounds(top)
            hood = top + [f"even {max(8, round(Nh * 1.0) - k)}"]
            g = int(round(H * 0.44))
            sp.part(id="hood", rounds=hood, colour=cm, end="open", stuff="none", opening={"from": k, "stitches": g})
            sp.place(part="hood", on="head", at={"round": "start"}, wear=True, dir=[0, -1, 0.06], pad=2)
            host, face = "hood", None
        else:
            fc = er + 1.4                       # face oval: from ~2.6 rounds above the eyes down to the chin
            fr = min(Nh - fc - 1.5, er - fc + 0.36 * Nh)
            fa = 66.0
            head["colour"] = cm
            head["colours"] = [{"ellipse": {"center": [fc, 0], "radii": [fr, fa]}, "colour": info["main"]}]
            pts = []
            for i in range(25):
                t = 2 * math.pi * i / 24
                pts.append([round(fc - (fr + 0.6) * math.cos(t), 2), round((fa + 7) * math.sin(t), 1)])
            sp.face(type="strap", on="head", points=pts, colour=cm, thickness_mm=4.2)
            host, face = "head", (fc, fr, fa)
        self._cue(sp, cos, C, host, face, Nh, cm, cl)
        return sp.s

    def _cue(self, sp, cos, C, host, face, N, cm, cl):
        """The costume animal's cue on the hood (host = the head for a snug hood, the worn hood otherwise)."""
        top = 1.5                                   # crown
        fc, fr, fa = face if face else (N * 0.55, N * 0.3, 60)
        brow = fc - fr                              # the rim's top
        if cos == "shark":
            # white teeth: small cones along the upper rim pointing down into the face, a fin on top, a tail fin
            sp.part(id="tooth", rounds=["mr 3", "5", "7", "9"], colour=cl, end="open", stuff="light", squash=0.5)
            import math
            for i, t in enumerate((-62, -36, -12)):
                tt = math.radians(t)
                r = fc - (fr - 0.3) * math.cos(tt)
                az = abs((fa - 3) * math.sin(tt))
                sp.place(part="tooth", name=f"tooth{i}", on=host, at={"round": round(r, 1), "az": round(az, 1)},
                         dir=[0.1 * (i - 1), -0.8, 1], mirror=True, sink=0.5)
            sp.part(id="fin", rounds=["mr 4", "6", "8", "10", "12", "14", "16", "18", "20", "22", "even 1"], colour=cm,
                    end="open", stuff="light", flatten=0.8, bend={"deg": 35, "at": 6, "over": 3,
                                                                     "toward": [0, 0, -1]})
            sp.place(part="fin", on=host, at={"round": top + 3, "az": 180}, dir=[0, 1, -0.25], front=[1, 0, 0])
            sp.part(id="tailfin", rounds=["mr 4", "8", "12", "16", "even 2", "14", "12"], colour=cm, end="open",
                    stuff="light", flatten=0.7)
            sp.place(part="tailfin", on="body", at={"round": 5, "az": 180}, dir=[0, 0.5, -1], front=[1, 0, 0])
        elif cos == "frog":
            sp.part(id="bump", rounds=["mr 6", "12", "18", "even 3", "15"], colour=cm, end="open", stuff="firm")
            sp.place(part="bump", on=host, at={"round": top + 2.5, "az": 34}, dir=[0.35, 1, 0.3], mirror=True)
            sp.part(id="bump_white", rounds=["mr 6", "12"], colour=sp.colour("white", "#ffffff"), end="open")
            sp.place(part="bump_white", on="bump", at={"round": 1.5, "az": 0}, applique=True, mirror=True)
            sp.face(type="safety_eye", on="bump", at={"round": 1.5, "az": 0}, size_mm=8, mirror=True, highlight=True)
        elif cos == "bear":
            sp.part(id="hood_ear", preset="ear", kind="round", max=18, inner=cl, colour=cm)
            sp.place(part="hood_ear", on=host, at={"round": top + 4, "az": 62}, mirror=True)
        elif cos == "dino":
            spike = sp.colour("spike", C["spike"])
            sp.part(id="spike", rounds=["mr 4", "6", "8", "10", "12"], colour=spike, end="open", stuff="firm",
                    squash=0.6)
            for i, (r, az) in enumerate([(max(2.5, brow - 2.5), 0), (1.2, 0), (2.5, 180), (6, 180), (9.5, 180),
                                         (13, 180)]):
                sp.place(part="spike", name=f"spike{i}", on=host, at={"round": r, "az": az}, sink=1.5)
        elif cos == "bunny":
            sp.part(id="hood_ear", preset="ear", kind="long", max=18, length=9, inner=cl, colour=cm, stuff="light")
            sp.place(part="hood_ear", on=host, at={"round": top + 2, "az": 34}, dir=[0.3, 1, -0.1], mirror=True,
                     seam="flat")
