"""Tests of the 2026-12-23 hats: a beanie is a round, full dome made for the head it is worn on (not a flat lid on a
cylinder), short ears are sewn on it, and the crown of any worn hat has a little stuffing under it. The ready-made hats
(preset `hat`) are worked in one piece and end above the eyes of any head.

Run from amigurumi-lab/:  ../.venv/Scripts/python -m unittest amikit.test_hats
"""
from __future__ import annotations

import functools
import inspect
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import presets
from .pattern_text import write_patterns
from .piece import PieceDef, brim_round, padded_crown
from .profile import solve
from .reverse import to_spec
from .rounds import counts, expand
from .roundtrip import compare
from .toy import DEFAULT_YARN, Toy


def _spec(widest=48, tall=7, eye=11, hat=None, ears=None):
    """A head with bead eyes, a beanie on it and (`ears`: their rounds) a pair of ears."""
    parts = [{"id": "head", "colour": "fur",
              "rounds": ["mr 6", f"inc 6 to {widest}", f"even {tall}", "dec 6 to 12"], "end": "open"},
             dict({"id": "hat", "preset": "beanie", "colour": "hat"}, **(hat or {}))]
    assembly = [{"part": "head", "axis": [0, -1, 0]},
                {"part": "hat", "on": "head", "at": {"round": 1}}]
    if ears:
        parts.append({"id": "ear", "rounds": ears, "colour": "fur", "end": "open"})
        assembly.append({"part": "ear", "on": "head", "at": {"round": 5, "az": 55}, "dir": [0.45, 1, 0], "mirror": True})
    return {"name": "hat_test", "yarn": dict(DEFAULT_YARN), "parts": parts, "assembly": assembly,
            "colours": {"fur": "#e8d5b5", "hat": "#b03a2e"},
            "face": [{"id": "eye", "type": "safety_eye", "on": "head", "at": {"round": eye, "az": 28}, "size_mm": 8,
                      "mirror": True}]}


def _bun(eye=12):
    """A toy in one piece, worked from its base up, with bead eyes `eye` rounds above that and a beanie on it."""
    s = _spec()
    s["parts"][0] = {"id": "head", "colour": "fur", "rounds": ["mr 6", "inc 6 to 48", "even 7", "dec 6 to 6"], "end": "closed"}
    s["assembly"][0] = {"part": "head", "axis": [0, 1, 0]}
    s["face"][0]["at"]["round"] = eye
    return s


def _ready(kind, spec=None, **hat):
    """A toy in the ready-made hat `kind`, put on as it comes."""
    s = spec or _spec()
    s["parts"] = [dict({"id": "hat", "preset": "hat", "kind": kind}, **hat) if q["id"] == "hat" else q for q in s["parts"]]
    s["assembly"] = [{"part": "hat", "on": e["on"]} if e["part"] == "hat" else e for e in s["assembly"]]
    return Toy(s)


@functools.lru_cache(maxsize=None)
def _worn(kind):
    """The ready-made hat `kind` on the plain head: built once, the tests only look at it."""
    return _ready(kind)


def _texts(toy):
    with tempfile.TemporaryDirectory() as d:
        write_patterns(toy, Path(d))
        return [(Path(d) / f"PATTERN_{q}.md").read_text(encoding="utf8") for q in ("EN", "RU")]


def _outline(toy):
    """A worn hat's (radius, height below its top), from its magic ring to its edge (the fold of its cuff)."""
    hat = toy.inst["hat"].p
    fold = next(int(q.get("fold", 0) or 0) for q in toy.spec["parts"] if q["id"] == "hat")
    t = np.linspace(0.0, hat.N - fold, 200)
    return np.asarray(hat.r_t(t), float), np.abs(np.asarray(hat.z_t(t), float) - float(hat.z_t(0.0)))


class TestBeanie(unittest.TestCase):
    HEADS = ((36, 6, 8), (48, 7, 11), (60, 9, 13))       # (widest round, straight rounds, the eyes' round)

    def test_round_and_full_on_any_head(self):
        for widest, tall, eye in self.HEADS:
            toy = Toy(_spec(widest, tall, eye))
            r, z = _outline(toy)
            R, H = float(r.max()), float(z[-1])
            # a ball's crown has come down 0.13 of its height at half its radius and 0.4 at 0.8 of it; a lid's 0, 0
            half, side = (float(np.interp(q * R, r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])) / H
                          for q in (0.5, 0.8))
            self.assertTrue(0.04 < half < 0.25, f"head {widest}: a flat or a pointed top ({half:.2f})")
            self.assertTrue(0.18 < side < 0.5, f"head {widest}: square or sloping shoulders ({side:.2f})")
            self.assertTrue(0.7 < H / R < 1.3, f"head {widest}: neither a saucer nor a sock ({H / R:.2f})")

    def test_stands_over_the_head_with_its_edge_above_the_eyes(self):
        for widest, tall, eye in self.HEADS:
            toy = Toy(_spec(widest, tall, eye))
            hat, head = toy.inst["hat"], toy.inst["head"]
            loft = next(e for e in toy.spec["assembly"] if e["part"] == "hat")["loft"]
            top = hat.base(np.array([0.0]), np.array([0.0])).reshape(-1, 3)
            self.assertAlmostEqual(float(head.signed_distance(top)[0][0]), loft, delta=0.6)
            mesh = {m["name"]: m["V"] for m in toy.build(ku=2, kv=2)}
            V = mesh["hat"]
            front = V[(V[:, 2] > 0) & (np.abs(V[:, 0]) < 0.5 * V[:, 0].max())]
            eyes = np.concatenate([v for k, v in mesh.items() if k.startswith("eye")])
            self.assertGreater(float(front[:, 1].min()), float(eyes[:, 1].max()) - 0.5, f"head {widest}: over the eyes")
            P, _, _ = hat.samples()
            self.assertGreater(float(head.signed_distance(P)[0].min()), 0.3, "nothing of it is inside the head")
            self.assertFalse([f for f in toy.flags if "hat" in f], toy.flags)

    def test_a_written_out_lid_is_made_round(self):
        lid = {"rounds": ["mr 6", "inc 6 to 48", "even 5", "rib 48 x4"], "fold": 2}
        toy = Toy(_spec(hat=lid))
        hat = next(q for q in toy.spec["parts"] if q["id"] == "hat")
        self.assertNotEqual(hat["rounds"], lid["rounds"])
        self.assertEqual(max(counts(hat["rounds"])), 48)
        r, z = _outline(toy)
        self.assertGreater(float(np.interp(0.8 * r.max(), r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])), 0.18 * z[-1])

    def test_short_ears_are_sewn_on_it_long_ones_come_through(self):
        short = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 2"]))
        ear = [e for e in short.spec["assembly"] if e["part"] == "ear"]
        self.assertEqual({e["on"] for e in ear}, {"hat"})
        order = [e["part"] for e in short.spec["assembly"]]
        self.assertLess(order.index("hat"), order.index("ear"), "it is put on before they are sewn on")
        hat = short.inst["hat"]
        tip = max(float(hat.signed_distance(i.samples()[0])[0].max()) for n, i in short.inst.items() if n.startswith("ear"))
        self.assertGreater(tip, 8.0, "they stand on the hat")
        long_ = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 14"]))
        self.assertEqual({e["on"] for e in long_.spec["assembly"] if e["part"] == "ear"}, {"head"})

    def test_its_pompom_nestles_in_the_crown(self):
        """A little under half as wide as the hat, tied down into it: no ball stood on its rim."""
        for widest, tall, eye in self.HEADS:
            toy = Toy(_spec(widest, tall, eye, hat={"pompom": True}))
            f = next(f for f in toy.spec["face"] if f["type"] == "pompom")
            r, _ = _outline(toy)
            self.assertTrue(0.36 < f["size_mm"] / (2.0 * r.max()) < 0.52, f)
            self.assertGreaterEqual(f["sink"], 0.12 * f["size_mm"])
            mesh = {m["name"]: m["V"] for m in toy.build(ku=4, kv=4)}
            ball, hat = mesh["pompom@hat"], cKDTree(mesh["hat"])
            away = np.linalg.norm(ball[:, [0, 2]] - ball[:, [0, 2]].mean(0), axis=1) / (0.5 * f["size_mm"])
            for low, high in ((0.3, 0.5), (0.5, 0.7)):
                under = ball[(away > low) & (away < high) & (ball[:, 1] < ball[:, 1].mean())]
                gap = np.sort(hat.query(under)[0])[:max(20, len(under) // 100)]
                self.assertLess(float(gap.mean()), 1.5, f"head {widest}: it comes down to the hat all round")
        text, _ = _texts(toy)
        back, _ = to_spec(text)
        self.assertEqual([f.get("sink") for f in back["face"] if f["type"] == "pompom"], [f["sink"]])

    def test_its_cuff_is_not_folded_over_a_slice(self):
        """(over the thin sides of a slice of toast a folded cuff stood off in flaps)"""
        slice_, ball = _bun(), _bun()
        slice_["parts"][0]["flatten"] = 0.5
        folds = [next(q for q in Toy(s).spec["parts"] if q["id"] == "hat").get("fold") for s in (slice_, ball)]
        self.assertFalse(folds[0])
        self.assertTrue(folds[1])

    def test_pattern_rebuilds_the_same_hat(self):
        toy = Toy(_spec(ears=["mr 6", "inc 6 to 18", "even 2"]))
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            text = (Path(d) / "PATTERN_EN.md").read_text(encoding="utf8")
        self.assertIn("mm above the base", text)
        back, _ = to_spec(text)
        res, _, _ = compare(toy.spec, back)
        self.assertTrue(res["counts_ok"], res)
        self.assertLess(res["max_mm"], 0.6, res["pieces"])


class TestReadyMadeHats(unittest.TestCase):
    KINDS = tuple(k for k in presets.HAT_KINDS if k != "bonnet")          # (that one is worn on the back of the head)
    # what is sewn on besides the hat itself
    SEWN_ON = {"frog": {"hat_eye_dome"}, "grad": {"hat_board", "hat_tassel"}, "cap": {"hat_peak", "hat_button"},
               "deerstalker": {"hat_peak", "hat_peak_back", "hat_bow"}, "helmet": {"hat_guard", "hat_badge"}}
    BRIMS = ("witch", "bucket", "straw", "cowboy", "helmet")

    def test_a_hat_is_worked_in_one_piece(self):
        for kind in self.KINDS:
            toy = _worn(kind)
            self.assertEqual({q["id"] for q in toy.spec["parts"] if q["id"].startswith("hat_")}, self.SEWN_ON.get(kind, set()),
                             kind)
            self.assertEqual([f for f in toy.flags if "hat" in f], [], kind)
            p = toy.inst["hat"].p
            self.assertEqual(brim_round(p.counts, [r.loop for r in p.rounds]) is not None, kind in self.BRIMS, kind)

    def test_it_ends_above_the_eyes_of_any_head(self):
        heads = [lambda q=q: _spec(*q) for q in TestBeanie.HEADS] + [lambda: _bun(14)]
        for kind in self.KINDS:
            for k, head in enumerate(heads):
                toy = _ready(kind, head())
                mesh = {m["name"]: m["V"] for m in toy.build(ku=2, kv=2)}
                V = np.vstack([v for n, v in mesh.items() if n in ("hat", "hat_peak", "hat_board")])
                front = V[(V[:, 2] > 0) & (np.abs(V[:, 0]) < 0.5 * mesh["hat"][:, 0].max())]
                self.assertGreater(float(front[:, 1].min()), float(mesh["eye@head"][:, 1].max()) - 0.6, f"{kind}, head {k}")

    def test_its_edge_goes_where_it_was_planned(self):
        """The rounds are chosen by where the edge will come to lie (`_hat_on`): that has to be what the toy does."""
        for kind in self.KINDS:
            toy = _worn(kind)
            hat, head = toy.inst["hat"], toy.inst["head"]
            parts = {q["id"]: q for q in toy.spec["parts"]}
            entry = next(e for e in toy.spec["assembly"] if e["part"] == "hat")
            crown = presets._crown_of(toy.spec, {"part": parts["head"], "on": "head"})
            fold = int(parts["hat"].get("fold", 0) or 0)
            brim = brim_round(hat.p.counts, [r.loop for r in hat.p.rounds])
            edge = float(hat.p.N - fold if brim is None else brim)
            t, _, z = presets._hat_on(crown, parts["hat"]["rounds"], toy.spec["yarn"], entry, fold)
            th = np.arange(48) * np.pi / 24
            # (before its lowest rounds are laid out on the head)
            built = head.samples()[0][:, 1].max() - hat.base(np.full(48, edge), th, with_corr=False)[:, 1].mean()
            # (a cowboy's crown is creased and its brim turned up: its edge is not level)
            self.assertAlmostEqual(float(np.interp(edge, t, z)), float(built), delta=4.5 if kind == "cowboy" else 1.6, msg=kind)

    def test_a_cap_is_pushed_back_from_eyes_that_are_high_up(self):
        lean = [next(e["dir"][2] for e in _ready("cap", _spec(48, 7, eye)).spec["assembly"] if e["part"] == "hat")
                for eye in (11, 14)]
        self.assertGreater(lean[0], 0.1)
        self.assertEqual(lean[1], 0.0)

    def test_a_toadstool_has_a_sharp_rim_and_an_underside(self):
        toy = _worn("mushroom")
        hat, spec = toy.inst["hat"], next(q for q in toy.spec["parts"] if q["id"] == "hat")
        rim = next(i for i, r in enumerate(hat.p.rounds) if r.loop == "blo")
        self.assertEqual(hat.p.counts[rim - 1], max(hat.p.counts))
        self.assertLess(hat.p.counts[rim], hat.p.counts[rim - 1])
        self.assertEqual(spec["colours"][0], {"rounds": [rim + 1, hat.p.N], "colour": "cream"})
        self.assertEqual(hat.p.crown, rim, "its cap is stuffed, its underside is not")
        r = np.asarray(hat.p.r_t(np.array([rim, hat.p.N], float)), float)
        self.assertLess(r[1], r[0] - 3.0, "it stands out over the head")

    def test_a_pair_of_ears_stays_together(self):
        """One ear would come through the hat, the other would be sewn on it: a toy has both on its head then."""
        s = _spec()
        s["parts"] += [{"id": "ear_L", "rounds": ["mr 6", "inc 6 to 18", "even 14"], "colour": "fur", "end": "open"},
                       {"id": "ear_R", "rounds": ["mr 6", "inc 6 to 18", "even 1"], "colour": "fur", "end": "open"}]
        s["assembly"] += [{"part": "ear_L", "on": "head", "at": {"round": 5, "az": 55}, "dir": [0.45, 1, 0]},
                          {"part": "ear_R", "on": "head", "at": {"round": 5, "az": -55}, "dir": [-0.45, 1, 0]}]
        toy = _ready("santa", s)
        self.assertEqual([e["on"] for e in toy.spec["assembly"] if e["part"].startswith("ear")], ["head", "head"])

    def test_hanging_ears_come_out_from_under_a_brim(self):
        s = _spec()
        s["parts"].append({"id": "ear", "rounds": ["mr 6", "inc 6 to 18", "even 8"], "colour": "fur", "end": "open"})
        s["assembly"].append({"part": "ear", "on": "head", "at": {"round": 6, "az": 85}, "dir": [0.5, -1, 0], "mirror": True})
        toy = _ready("witch", s)
        ear = next(e for e in toy.spec["assembly"] if e["part"] == "ear")
        self.assertEqual(ear["on"], "head")
        hat = toy.inst["hat"]
        foot = float(brim_round(hat.p.counts, [r.loop for r in hat.p.rounds]))
        seam = toy.inst["ear_L"].base(np.full(24, float(toy.inst["ear_L"].p.M)), np.arange(24) * np.pi / 12)
        edge = hat.base(np.full(24, foot), np.arange(24) * np.pi / 12)
        self.assertLess(float(seam[:, 1].mean()), float(edge[:, 1].mean()) - 1.0)

    def test_a_frogs_eyes_go_on_top_of_its_hat(self):
        """Its eyes are on two bumps on its head: half under a hat they peeped out through slits, and with no eyes on the
        head itself the hat came down over its mouth."""
        s = _spec()
        s["parts"].append({"id": "bump", "rounds": ["mr 6", "inc 6 to 18", "even 2", "15", "12"], "colour": "fur", "end": "open"})
        s["assembly"].append({"part": "bump", "on": "head", "at": {"round": 5, "az": 34}, "dir": [0.32, 1, 0.35], "mirror": True})
        s["face"] = [{"id": "eye", "type": "safety_eye", "on": "bump", "at": {"round": 2.6, "az": 0}, "size_mm": 8},
                     {"id": "mouth", "type": "stitch", "on": "head", "points": [[11.0, -10], [11.5, 0], [11.0, 10]]}]
        toy = _ready("santa", s)
        self.assertEqual([e["on"] for e in toy.spec["assembly"] if e["part"] == "bump"], ["hat"])
        mesh = {m["name"]: m["V"] for m in toy.build(ku=2, kv=2)}
        front = mesh["hat"][(mesh["hat"][:, 2] > 0) & (np.abs(mesh["hat"][:, 0]) < 12.0)]
        mouth = toy.inst["head"].point(11.0, 0.0)[0]
        self.assertGreater(float(front[:, 1].min()), float(mouth[1]) + 1.0)

    def test_a_limb_far_below_a_hat_is_not_in_it(self):
        for kind in ("cowboy", "witch", "santa"):
            hat, head = _worn(kind).inst["hat"], _worn(kind).inst["head"]
            low = float(hat.samples()[0][:, 1].min())
            a = np.arange(24) * np.pi / 12
            below = np.stack([30.0 * np.cos(a), np.full(24, low - 25.0), 30.0 * np.sin(a)], axis=1)
            self.assertTrue(np.isinf(hat.penetration(below)).all(), kind)
            self.assertLess(float(hat.penetration(head.point("start", 0.0)[0][None] + [0.0, 2.0, 0.0])[0]), 0.0, kind)

    def test_the_pattern_rebuilds_every_hat(self):
        for kind in self.KINDS:
            toy = _worn(kind)
            res, _, _ = compare(toy.spec, to_spec(_texts(toy)[0])[0])
            self.assertTrue(res["counts_ok"], (kind, res))
            self.assertLess(res["max_mm"], 1.0, (kind, res["pieces"]))


class TestGraduationCap(unittest.TestCase):
    def setUp(self):
        self.toy = _worn("grad")
        self.board = self.toy.inst["hat_board"]

    def test_its_band_shows_under_the_board(self):
        for spec in [_spec(*q) for q in TestBeanie.HEADS] + [_bun()]:
            toy = _ready("grad", spec)
            hat = toy.inst["hat"]
            side = [float(hat.base(np.full(24, t), np.arange(24) * np.pi / 12)[:, 1].mean())
                    for t in (0.0, float(hat.p.N))]
            wide = float(np.max(toy.inst["head"].p.r_t(np.linspace(0.0, float(toy.inst["head"].p.N), 60))))
            self.assertGreater(side[0] - side[1], 0.3 * wide)
            self.assertGreater(float(hat.p.r_t(np.array([hat.p.N], float))[0]), 0.55 * wide)

    def test_its_board_is_flat_and_tipped_to_the_viewer(self):
        V = next(m["V"] for m in self.toy.build(ku=2, kv=2) if m["name"] == "hat_board")
        face = self.board.edge_face
        self.assertTrue(self.board.board)
        self.assertLess(float(np.ptp((V - V.mean(axis=0)) @ face)), 3.4 * self.board.p.thick)
        self.assertGreater(float(face[2]), 0.1)
        self.assertGreater(float(face[1]), 0.9)
        self.assertGreater(float(self.toy.inst["head"].signed_distance(V)[0].min()), 1.0)

    def test_its_tassel_hangs_over_the_edge(self):
        toy = self.toy
        V = np.vstack([m["V"] for m in toy.cord_meshes if m["name"] == "tassel@hat_tassel"])
        up, face = np.array([0.0, 1.0, 0.0]), self.board.edge_face
        rim = self.board.to_world(self.board.p.outline_local())
        self.assertLess(float(V[:, 1].max()), float(rim[:, 1].max()), "it hangs below the board")
        self.assertGreater(float((V @ up).max() - (V @ up).min()), 8.0)
        mid = rim.mean(axis=0)
        off = (V.mean(axis=0) - mid) - ((V.mean(axis=0) - mid) @ face) * face
        self.assertGreater(float(np.linalg.norm(off)), 0.9 * float(np.linalg.norm(rim - mid, axis=1).min()), "beside it")
        for name in ("head", "hat"):
            self.assertGreater(float(toy.inst[name].kd()[0].query(V)[0].min()), 1.0, name)

    def test_the_pattern_says_how(self):
        en, ru = _texts(self.toy)
        for text, words in ((en, ("Second layer", "Plastic canvas", "Sew it on by its middle only", "tassel")),
                            (ru, ("Пластиковая канва", "Кисточка на конце"))):
            for word in words:
                self.assertIn(word, text)
        back = to_spec(en)[0]
        self.assertEqual([q["motif"].get("layers") for q in back["parts"] if q.get("motif")], [2])
        self.assertEqual([e["part"] for e in back["assembly"] if e.get("stiff")],
                         [q["id"] for q in back["parts"] if q.get("motif")])


class TestPointedHats(unittest.TestCase):
    ROUNDS = ["mr 6", "even 1", "inc 3 to 30", "36", "inc 3 to 48"]
    LOW = ["mr 6", "inc 4 to 42", "48", "even 1"]

    def _toy(self, name, loft=36, **more):
        s = _spec()
        s["parts"][0]["stuff"] = "firm"
        s["parts"][1] = dict({"id": "top", "name_en": name, "rounds": self.ROUNDS, "colour": "hat", "end": "open",
                              "stuff": "none"}, **more)
        s["assembly"][1] = {"part": "top", "on": "head", "at": {"round": "start"}, "wear": True, "dir": [0, -1, 0], "loft": loft}
        return Toy(s)

    def _ends(self, parts):
        """The tip of it and the ring of its edge."""
        m = next(m for m in parts if m["name"] == "top")
        return m["V"][m["T"] < 0.3].mean(axis=0), m["V"][m["T"] > m["T"].max() - 0.3]

    def test_only_a_soft_hats_tip_flops(self):
        """The roof of a house and a steel helmet are cones worn on a piece too, and they stand up."""
        soft, hard = self._toy("Wizard hat"), self._toy("Pointed helmet")
        (a, edge_a), (b, edge_b) = (self._ends(t.settled(4, 4)) for t in (soft, hard))
        self.assertGreater(float(np.linalg.norm(a - b)), 8.0)
        self.assertLess(float(np.linalg.norm(edge_a - edge_b, axis=1).max()), 1.0, "its edge stays round the head")
        (a, _), (b, _) = (self._ends(t.build(4, 4)) for t in (soft, hard))
        self.assertLess(float(np.linalg.norm(a - b)), 1e-6, "the exact toy stays as it is worked")
        low = self._toy("Farmer's hat", loft=14, rounds=self.LOW)
        for toy, en, ru in ((soft, "Leave its pointed top empty", "Острую верхушку не набивайте"),
                            (hard, "Put stuffing under it", "Подложите под деталь набивку"),
                            (low, "Put stuffing under it", "Подложите под деталь набивку")):
            for text, words in zip(_texts(toy), (en, ru)):
                self.assertIn(words, text)

    def test_a_bend_turns_the_tip_and_not_the_edge(self):
        plain = self._toy("Wizard hat")
        bent = self._toy("Wizard hat", bend={"deg": 80, "at": 5, "over": 5, "toward": [1, 0, 0]})
        (a, edge_a), (b, edge_b) = (self._ends(t.build(4, 4)) for t in (plain, bent))
        self.assertGreater(float(b[0] - a[0]), 8.0)
        self.assertLess(float(np.linalg.norm(edge_a - edge_b, axis=1).max()), 1.0)


class TestPaddedCrown(unittest.TestCase):
    def _crown(self, rounds):
        rs = expand(rounds)
        return padded_crown(counts(rounds), [r.loop for r in rs], DEFAULT_YARN["stitch_mm"], DEFAULT_YARN["round_mm"],
                            rs[0].start)

    def test_domes_lids_and_cones(self):
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "even 6"]), 14, "a cap: all of it")
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "even 6", "flo 60", "72"]), 14, "a straw hat: to its brim")
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "blo 48", "even 6"]), 0, "a top hat keeps its flat lid")
        self.assertEqual(self._crown(["mr 6", "inc 6 to 48", "blo 42", "36"]), 8, "a toadstool: to its rim")
        self.assertEqual(self._crown(["mr 6", "inc 2 to 40"]), 0, "a wizard's hat is a cone")

    def test_only_when_worn(self):
        d = {"id": "hat", "rounds": ["mr 6", "inc 6 to 48", "even 6"], "end": "open", "stuff": "none", "colour": "a"}
        cup, hat = PieceDef("hat", d, dict(DEFAULT_YARN)), PieceDef("hat", dict(d, _worn=True), dict(DEFAULT_YARN))
        self.assertEqual((cup.crown, hat.crown), (0, 14))
        # half way out its crown has come down further than the bowl's: a dome
        def down(p):
            t = np.linspace(0.0, float(p.N), 200)
            r, z = np.asarray(p.r_t(t), float), np.abs(np.asarray(p.z_t(t), float) - float(p.z_t(0.0)))
            return float(np.interp(0.5 * r.max(), r[:int(np.argmax(r)) + 1], z[:int(np.argmax(r)) + 1])) / float(z[-1])
        self.assertGreater(down(hat), down(cup))

    def test_the_solver_keeps_its_arguments(self):
        """The site's service remembers the solver's answers by its arguments (engine/service/profile_cache.py): one
        more and no toy can be built there."""
        self.assertEqual(list(inspect.signature(solve).parameters),
                         ["counts", "w", "h", "closed", "stuffing", "oval_len", "loops", "start"])
        a, b = (solve([6, 12, 18, 24, 24, 24], 6.0, 6.0, closed=False, stuffing=s)[1] for s in ("light", "light:6"))
        self.assertTrue(np.allclose(a, b), "the stuffing under every round")


class TestCowboyHat(unittest.TestCase):
    ROUNDS = ["ch 7", "22", "30", "38", "46", "blo 46", "even 5", "flo 46", "inc 10 to 86"]

    def _toy(self, **hat):
        hat = dict({"id": "hat", "name_en": "Cowboy hat", "rounds": self.ROUNDS, "colour": "hat", "end": "open",
                    "stuff": "none"}, **hat)
        return Toy({"name": "western", "yarn": dict(DEFAULT_YARN), "colours": {"fur": "#e8d5b5", "hat": "#8a5a34"},
                    "parts": [{"id": "head", "colour": "fur", "rounds": ["mr 6", "inc 6 to 48", "even 8", "dec 6 to 12"],
                               "end": "open"}, hat],
                    "assembly": [{"part": "head", "axis": [0, -1, 0]},
                                 {"part": "hat", "on": "head", "at": {"round": 1}, "wear": True, "dir": [0, -1, 0],
                                  "pad": 2}]})

    def test_its_brim_turns_up_at_the_sides_and_its_crown_has_a_crease(self):
        toy = self._toy()
        self.assertEqual([f for f in toy.flags if "brim" in f], [])
        p = toy.inst["hat"].p
        k = p.western
        self.assertEqual(p.rounds[k].loop, "flo")

        def up(t, deg):
            """How high over the foot of the brim the hat is there (its opening is down its axis)."""
            foot = p.local_points(np.array([float(k)]), np.radians([90.0]))[0, 2]
            return foot - float(p.local_points(np.array([float(t)]), np.radians([float(deg)]))[0, 2])
        width = float(p.r_t(p.M) - p.r_t(k))
        for side in (90, 270):
            self.assertGreater(up(p.M, side), 0.25 * width)
        for end in (0, 180):
            self.assertLess(up(p.M, end), 0.0)
        # the middle of the crown is lower than its sides half way out
        t = np.linspace(0.0, float(k), 60)
        side = p.local_points(t, np.full(60, np.radians(90.0)))
        height = side[0, 2] - side[:, 2]
        self.assertGreater(float(height.max()), 0.08 * up(0, 0), "two ridges with a crease between them")

    def test_only_a_cowboys_hat_and_only_with_a_brim(self):
        self.assertIsNone(self._toy(name_en="Straw hat").inst["hat"].p.western)
        self.assertIsNone(self._toy(brim="flat").inst["hat"].p.western)
        self.assertIsNotNone(self._toy(name_en="Hat", name_ru="Шляпа шерифа").inst["hat"].p.western)
        self.assertIsNotNone(self._toy(name_en="Hat", brim="western").inst["hat"].p.western)
        cap = {"rounds": ["mr 6", "inc 6 to 54", "even 6"]}
        self.assertEqual([f for f in self._toy(**cap).flags if "brim" in f], [])
        self.assertTrue([f for f in self._toy(brim="western", **cap).flags if "brim" in f])

    def test_the_pattern_shapes_it_and_reads_back(self):
        toy = self._toy()
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy, Path(d))
            en, ru = ((Path(d) / f"PATTERN_{q}.md").read_text(encoding="utf8") for q in ("EN", "RU"))
        self.assertIn("Shape it like a cowboy hat", en)
        self.assertIn("Придайте форму ковбойской шляпы", ru)
        for text in (en, ru):
            back, _ = to_spec(text)
            self.assertEqual([p.get("brim") for p in back["parts"]], [None, "western"])
        res, _, _ = compare(toy.spec, to_spec(en)[0])
        self.assertTrue(res["counts_ok"], res)
        self.assertLess(res["max_mm"], 0.6, res["pieces"])


if __name__ == "__main__":
    unittest.main()
