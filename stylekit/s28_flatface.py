"""28 Flat face: magnet, brooch, bag charm - only the animal's face, a plump disc with a flat back (style library).

What the references share: a round face 5-6 cm across worked from the middle of the front, two or three rounds of
wall, a flat back that takes a pin, a magnet or a loop; ears on the rim, big eyes low on the disc, a tiny nose and
a smile, cheeks. An hour of work and one small ball of yarn: the best first project and craft-fair seller.
"""
from __future__ import annotations

from ..custom import apply_op
from ..farm import pig_ears
from ..rounds import counts
from ..stylegen import species as S
from .base import Style, register

FRONT = ["mr 6", "inc 6 to 42", "even 3", "blo 42", "dec 6 to 6"]      # the back starts at the blo round: flat
EDGE = 8.0                                                            # the round the ears are sewn to
KINDS = ("magnet", "brooch", "charm", "hanger", "bookmark", "pillow")
BACK = {"magnet": ("Glue or sew a 20 mm magnet into the middle of the flat back.", "магнит 20 мм на плоскую спинку"),
        "brooch": ("Sew a 30 mm pin back across the upper third of the flat back.", "булавка-основа 30 мм на спинку"),
        "charm": ("A yarn loop on the crown holds the key ring.", "петелька сверху держит кольцо"),
        "hanger": ("A long crocheted cord through the loop hangs it on a car mirror or a bag.",
                   "длинный шнурок для зеркала в машине или сумки"),
        "bookmark": ("The flat unstuffed body lies between the pages; the head and the feet peek out of the book.",
                     "плоское тельце лежит между страницами"),
        "pillow": ("Worked with chunky plush yarn it is a cushion about 30 cm across; stuff it softly.",
                   "из толстой плюшевой пряжи выходит подушка около 30 см")}
BIG = 13 / 7                                                          # the cushion has 13 rounds to the rim, not 7


def _bigger(rounds: list[str], k: float) -> list[str]:
    """The same small piece worked `k` times larger: more rounds and more stitches, never more than doubled."""
    old = counts(rounds)
    out = [6]
    for i in range(1, round(len(old) * k)):
        x = min(i / k, len(old) - 1)
        a, b = int(x), min(int(x) + 1, len(old) - 1)
        out.append(min(2 * out[-1], round(k * (old[a] + (old[b] - old[a]) * (x - a)))))
    return ["mr 6"] + [str(n) for n in out[1:]]


def _cushion(spec: dict) -> None:
    """Grow the face to a cushion: every round, piece, eye and stitch in proportion."""
    def r(v):
        return round(v * BIG if v <= 7 else v + 7 * (BIG - 1), 2)

    for p in spec["parts"]:
        if p.get("preset") == "ear":
            p["max"] = round(p["max"] * BIG)
        else:
            p["rounds"] = ["mr 6", "inc 6 to 78", "even 4", "blo 78", "dec 6 to 6"] if p["id"] == "body" else \
                _bigger(p["rounds"], BIG)
        for z in p.get("colours", []):
            if "ellipse" in z:
                z["ellipse"] = {"center": [r(z["ellipse"]["center"][0]), z["ellipse"]["center"][1]],
                                "radii": [z["ellipse"]["radii"][0] * BIG, z["ellipse"]["radii"][1]]}
            if "shape" in z:
                z["shape"] = [[r(a), b] for a, b in z["shape"]]
            if "rounds" in z:
                z["rounds"] = [z["rounds"][0], round(z["rounds"][1] * BIG)]
            if "from" in z:
                z["from"] = round(z["from"] * BIG)
    for e in spec["assembly"]:
        if isinstance(e.get("at", {}).get("round"), (int, float)):
            e["at"]["round"] = r(e["at"]["round"]) if e["on"] == "body" else round(e["at"]["round"] * BIG, 2)
    for f in spec["face"]:
        k = r if f["on"] == "body" else (lambda v: round(v * BIG, 2))
        if "at" in f:
            f["at"]["round"] = k(f["at"]["round"])
        if "points" in f:
            f["points"] = [[k(a), b] for a, b in f["points"]]
        for key in ("size_mm", "width_mm", "height_mm", "thickness_mm"):
            if key in f:
                f[key] = round(f[key] * BIG, 1)


@register
class FlatFace(Style):
    id = "flatface"
    number = 28
    species = ("cat", "bunny", "bear", "fox", "panda", "koala", "pig", "frog", "mouse", "capybara")
    charm = None

    def build(self, species: str, palette: str | None = None, colours: dict | None = None, back: str = "magnet",
              **opts) -> dict:
        sp = S.get(self.check_species(species), colours)
        if back not in KINDS:
            raise ValueError(f"flat face back: {', '.join(KINDS)} (got {back!r})")
        spec = self.skeleton(f"flatface_{sp.id}_{back}", f"{sp.title} {back}", sp.subject, sp.colours)
        spec["notes"] += ". " + BACK[back][0]
        spec["colours"].update(blush="#ff9eb5")
        P, A, F = spec["parts"], spec["assembly"], spec["face"]
        zones = []
        body = {"id": "body", "name_en": "face", "name_ru": "мордочка", "rounds": FRONT, "colour": "main",
                "stuff": "light", "colours": zones}
        P.append(body)
        A.append({"part": "body", "axis": [0, 0, -1]})                # round 1 looks forward
        self._ears(sp, P, A, spec)
        # the face: rounds count from the middle of the disc, az 0 is up, 180 down
        if sp.id == "fox":
            zones.append({"shape": [[0.6, 180], [3.4, 62], [5.6, 58], [8.6, 74], [10.4, 96], [10.4, 180], [10.4, 264],
                                    [8.6, 286], [5.6, 302], [3.4, 298]], "colour": "light"})
        if sp.muzzle in ("bear", "cow", "pig"):
            col = "light" if sp.id != "capybara" else "inner"
            P.append({"id": "muzzle", "name_en": "muzzle", "name_ru": "мордашка", "rounds": ["mr 6", "12", "15"],
                      "colour": col, "end": "open", "stuff": "light"})
            A.append({"part": "muzzle", "on": "body", "at": {"round": 1.8, "az": 180}, "dir": [0, -0.1, 1]})
            if sp.muzzle == "bear":
                F.append({"type": "satin", "on": "muzzle", "at": {"round": 1.0, "az": 0}, "width_mm": 5.5, "height_mm": 4,
                          "shape": "oval", "colour": "nose", "strands": 9, "id": "nose"})
                F.append({"type": "stitch", "on": "muzzle", "colour": "dark", "thickness_mm": 1.0, "id": "mouth",
                          "points": [[1.6, 130], [1.7, 160], [1.2, 180], [1.7, 200], [1.6, 230]]})
            else:
                F.append({"type": "satin", "on": "muzzle", "at": {"round": 1.3, "az": 90}, "width_mm": 2, "height_mm": 3,
                          "shape": "oval", "colour": "nose", "strands": 7, "mirror": True, "id": "nostril"})
        else:
            if sp.nose != "none":
                F.append({"type": "satin", "on": "body", "at": {"round": 1.3, "az": 180}, "width_mm": 5, "height_mm": 3.8,
                          "shape": "triangle" if sp.nose == "tri" else "oval", "colour": "nose", "strands": 9,
                          "id": "nose"})
            F.append({"type": "stitch", "on": "body", "colour": "dark", "thickness_mm": 1.1, "id": "mouth",
                      "points": [[2.3, 180], [3.2, 158], [2.9, 132]], "mirror": True})
        eye = {"type": "safety_eye", "on": "body", "at": {"round": 4.4, "az": 86}, "size_mm": 8, "mirror": True,
               "highlight": True, "sink": 0.5, "id": "eye"}
        if sp.ear != "frog":
            F.append(eye)
        else:
            F.append({**eye, "on": "bump", "at": {"round": 1.8, "az": 0}, "size_mm": 7})
        F.append({"type": "blush", "on": "body", "at": {"round": 5.6, "az": 116}, "size_mm": 8, "colour": "blush",
                  "mirror": True, "strength": 0.6})
        if back == "pillow":
            _cushion(spec)
        if back == "bookmark":
            P += [{"id": "strip", "name_en": "flat body", "name_ru": "плоское тельце", "colour": "main",
                   "rounds": ["mr 6", "12", "18", "even 25"], "end": "open", "stuff": "none", "flatten": 0.85},
                  {"id": "foot", "name_en": "foot", "name_ru": "лапка",
                   "colour": "dark" if sp.id in ("fox", "panda") else "main",
                   "rounds": ["mr 6", "10", "even 3", "8"], "end": "open", "stuff": "light"},
                  {"id": "hand", "name_en": "paw", "name_ru": "ручка",
                   "colour": "dark" if sp.id in ("fox", "panda") else "main",
                   "rounds": ["mr 6", "8", "even 5"], "end": "open", "stuff": "none", "flatten": 0.6}]
            A += [{"part": "strip", "on": "body", "at": {"round": EDGE + 1, "az": 180}, "dir": [0, -1, 0], "sink": 6},
                  {"part": "foot", "on": "strip", "at": {"round": 2.2, "az": 90}, "dir": [0.35, -1, 0.15], "mirror": True},
                  {"part": "hand", "on": "strip", "at": {"round": 25, "az": 90}, "dir": [0.75, -1, 0.1],
                   "mirror": True}]
        if back in ("charm", "hanger"):
            if back == "charm":
                spec["colours"].setdefault("metal", "#c9ccd3")
            P.append({"id": "loop", "name_en": "hanging loop", "name_ru": "петелька", "colour": "main",
                      "rounds": ["mr 4", "even 2"], "end": "open", "stuff": "none", "flatten": 0.65})
            A.append({"part": "loop", "on": "body", "at": {"round": EDGE + 1, "az": 0}, "dir": [0, 1, 0]})
            if back == "charm":
                P.append({"id": "key_ring", "name_en": "key ring", "name_ru": "кольцо для ключей", "colour": "metal",
                          "cord": {"length_mm": 60, "thickness_mm": 1.5, "ring": True, "metal": True}})
            else:
                P.append({"id": "key_ring", "name_en": "hanging cord", "name_ru": "шнурок-подвеска", "colour": "main",
                          "cord": {"length_mm": 180, "thickness_mm": 3.0, "ring": True}})
            A.append({"part": "key_ring", "on": "loop", "at": {"round": "start"}, "dir": [0, 1, 0],
                      "toward": [1, 0, 0]})
        if sp.id == "pig":
            pig_ears(spec, "inner")
        if sp.id in ("koala", "panda"):
            apply_op(spec, {"op": "marking", "kind": sp.id, "colour": "dark"})
        return spec

    @staticmethod
    def _ears(sp, P, A, spec):
        ear = {"id": "ear", "name_en": "ear", "name_ru": "ушко", "colour": "main", "end": "open", "stuff": "light"}
        at, d, more = {"round": EDGE, "az": 38}, [0.5, 1, 0], {}
        inner = [{"inner": True, "colour": "inner", "from": 2, "width": 0.5}]
        if sp.ear == "pointed":
            ear.update(preset="ear", kind="pointed", max=15, inner="inner", spoon=0.38, cup=0.55)
            if sp.id == "fox":
                ear["colours"] = [{"rounds": [1, 2], "colour": "dark"}]
        elif sp.ear == "long":
            ear.update(rounds=["mr 6", "10", "12", "even 6", "10", "even 1"], flatten=0.55, colours=inner)
            at, d = {"round": EDGE, "az": 22}, [0.18, 1, 0]
        elif sp.ear == "frog":
            ear.update(id="bump", name_en="eye bump", name_ru="бугорок для глаза", rounds=["mr 6", "12", "even 2", "10"],
                       stuff="firm")
            at, d = {"round": EDGE - 0.5, "az": 36}, [0.35, 0.6, 0.75]
        elif sp.ear == "pig":                                         # (farm.pig_ears folds them)
            ear.update(preset="ear", kind="pointed", max=12, inner="inner")
        elif sp.id == "capybara":
            ear.update(rounds=["mr 6", "9", "even 1", "6"], flatten=0.55)
            at, d = {"round": EDGE, "az": 45}, [0.65, 0.9, 0]
        else:                                                         # open discs, their inside to the front
            big = sp.id in ("koala", "mouse")
            ear.update(rounds=["mr 6", "12", "18", "even 1", "15"] if big else ["mr 6", "12", "15", "12"], stuff="none",
                       dish=0.5, colour="dark" if sp.id == "panda" else "main")
            if sp.id != "panda":
                ear["colours"] = [{"inner": True, "colour": "inner"}]
            at, d = {"round": EDGE, "az": 60 if big else 46}, [0.9, 0.55, 0] if big else [0.7, 0.8, 0]
            more = {"face": [0.15, 0.1, 1], "attach": "edge", "sink": 4.0}
        P.append(ear)
        A.append({"part": ear["id"], "on": "body", "at": at, "dir": d, "mirror": True, **more})
