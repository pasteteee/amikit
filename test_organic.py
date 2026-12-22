"""Organic anatomy and garments: the folded leaf ear, the bat wing, the horn, toes, tail tips, the spike crest and
the bandana that hangs from its band. Every construction is a real crocheted piece: its rows check out, the written
pattern (RU / EN) says how it is made and shaped, the pattern reads back into the same toy, and the model has no
holes, gaps or pieces turned inside out."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import motif as mt
from .library import audit
from .pattern_text import write_patterns
from .presets import expand, horn_rounds
from .reverse import to_spec
from .roundtrip import compare
from .rounds import counts
from .stand import biped, dragon, loaf
from .toy import Toy

_CACHE = {}


def toy_of(name, **kw):
    key = (name, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = Toy({"dragon": dragon, "biped": biped, "loaf": loaf}[name](**kw))
    return _CACHE[key]


def patterns(name):
    key = ("pat", name)
    if key not in _CACHE:
        with tempfile.TemporaryDirectory() as d:
            write_patterns(toy_of(name), d)
            _CACHE[key] = ((Path(d) / "PATTERN_EN.md").read_text(encoding="utf8"),
                           (Path(d) / "PATTERN_RU.md").read_text(encoding="utf8"))
    return _CACHE[key]


def meshes(name):
    key = ("mesh", name)
    if key not in _CACHE:
        toy = toy_of(name)
        out = {}
        for m in toy.build(ku=3, kv=2):
            # (build() stands the toy on the floor: back to the instances' own coordinates)
            out[m["name"]] = dict(m, V=m["V"] - np.array([0.0, float(toy.ground_shift), 0.0]))
        _CACHE[key] = out
    return _CACHE[key]


def part_of(spec, pid):
    return next(p for p in spec["parts"] if p["id"] == pid)


class TestMotifRows(unittest.TestCase):
    def _round_trip(self, m):
        rows = mt.gen_rows(m)
        self.assertEqual(mt.check_rows(rows), [], m)
        ops, phr = [], []
        for r in rows:
            ph, o = mt.parse_row_text(mt.row_text(r, "en"))
            ops.append(o); phr.append(ph)
            self.assertTrue(mt.row_text(r, "ru"))
        back = mt.infer(m["kind"], ops, phr)
        self.assertIsNotNone(back, m)
        return rows, back

    def test_folded_leaf_rows(self):
        for chain in (6, 7, 9, 12):
            for tall in ("hdc", "dc"):
                for border in (1, 2):
                    m = {"kind": "folded_leaf", "chain": chain, "tall": tall, "border": border}
                    rows, back = self._round_trip(m)
                    self.assertEqual(len(rows), 1 + border)
                    self.assertEqual((back["chain"], back["tall"], back["border"]), (chain, tall, border))
                    # a dense sc border with a picot at the tip
                    self.assertIn("picot", rows[-1]["ops"])
                    self.assertTrue(all(o == "picot" or o.startswith(("sc", "inc")) for o in rows[-1]["ops"]))

    def test_bat_wing_rows(self):
        for fingers in (3, 4):
            for rws in (3, 4, 5):
                m = {"kind": "bat_wing", "rows": rws, "fingers": fingers, "stitch": "dc"}
                rows, back = self._round_trip(m)
                self.assertEqual((back["rows"], back["fingers"]), (rws, fingers))
                arch = rows[-1]["ops"]
                self.assertEqual(sum(1 for o in arch if o.startswith("pt:")), fingers)      # the pointed fingers
                self.assertTrue(any(o in ("sl", "sc") for o in arch))                       # hollows between them
                self.assertNotIn("half_circle", str(rows))

    def test_bat_wing_outline_has_fingers_and_hollows(self):
        d = mt.MotifDef("w", {"motif": {"kind": "bat_wing", "rows": 4, "fingers": 3, "stitch": "dc"}},
                        {"stitch_mm": 4.0, "round_mm": 3.6})
        ol = d.outline_local()
        r = np.linalg.norm(ol[:, :2] - ol[:, :2].mean(axis=0), axis=1)
        self.assertTrue(np.isfinite(ol).all())
        # deep scallops: the edge runs well in and out
        self.assertGreater(r.max() / max(r.min(), 1e-6), 1.6)

    def test_fold_is_clamped_and_rolls_the_base(self):
        y = {"stitch_mm": 4.0, "round_mm": 3.6}
        flat = mt.MotifDef("e", {"motif": {"kind": "leaf", "chain": 7, "tall": "dc"}}, y)
        fold = mt.MotifDef("e", {"motif": {"kind": "folded_leaf", "chain": 7, "tall": "dc", "border": 1,
                                           "fold": 5.0, "cup": 0.5}}, y)
        self.assertLessEqual(fold.fold, mt.FOLD_RANGE[1])
        t = np.linspace(0.1, fold.M, 12)
        th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        T, TH = np.meshgrid(t, th, indexing="ij")
        P = fold.local_points(T, TH)
        Pf = flat.local_points(*np.meshgrid(np.linspace(0.1, flat.M, 12), th, indexing="ij"))
        self.assertLess(np.ptp(Pf.reshape(-1, 3)[:, 2]), 0.5)                 # a leaf lies flat
        self.assertGreater(np.ptp(P.reshape(-1, 3)[:, 2]), 3.0)                # the folded one is a cup


class TestPresets(unittest.TestCase):
    def test_folded_ear(self):
        spec = expand(copy.deepcopy(dragon()))
        ear = part_of(spec, "ear")
        self.assertEqual(ear["motif"]["kind"], "folded_leaf")
        self.assertAlmostEqual(ear["motif"]["fold"], 0.78)
        self.assertEqual(ear["motif"]["layers"], 2)
        self.assertEqual(ear["colours"][0]["colour"], "peach")               # the inner colour
        e = next(x for x in spec["assembly"] if x["part"] == "ear")
        self.assertEqual(e.get("attach"), "edge")

    def test_dragon_wing_is_not_a_half_circle(self):
        spec = expand(copy.deepcopy(dragon()))
        wing = part_of(spec, "wing")
        self.assertEqual(wing["motif"]["kind"], "bat_wing")
        self.assertIn(wing["motif"]["fingers"], (3, 4))
        self.assertTrue(wing["ribs"]["edge"] and wing["ribs"]["arm"])
        e = next(x for x in spec["assembly"] if x["part"] == "wing")
        self.assertTrue(130 <= abs(e["at"]["az"]) <= 145, e["at"])
        d = np.array(e["dir"], float) / np.linalg.norm(e["dir"])
        sweep = np.degrees(np.arctan2(-d[2], abs(d[0])))                       # back from straight out sideways
        self.assertTrue(40 <= sweep <= 55, sweep)

    def test_horn_rounds(self):
        r = horn_rounds(12, 9, True)
        c = counts(r)
        self.assertEqual(c[0], 5)                                              # (v6: a round tip, a ring of 5)
        self.assertTrue(all(b - a <= 2 for a, b in zip(c, c[1:])))             # a smooth taper: no steps
        self.assertTrue(all(b >= a for a, b in zip(c, c[1:])))                 # widens to its base
        self.assertEqual(c[-1], 12)
        self.assertGreaterEqual(sum(1 for x in r if str(x).startswith("blo")), 3)
        self.assertFalse(any(str(x).startswith("blo") for x in horn_rounds(12, 9, False)))
        spec = expand(copy.deepcopy(dragon()))
        horn = part_of(spec, "horn")
        self.assertGreater(horn["bend"]["deg"], 0)

    def test_toes_and_tips(self):
        spec = expand(copy.deepcopy(dragon()))
        toe = part_of(spec, "fleg_toe")
        self.assertEqual(counts(toe["rounds"])[0], 5)
        toes = [e for e in spec["assembly"] if e["part"] == "fleg_toe"]
        self.assertEqual(len(toes), 3)
        self.assertTrue(all(e.get("mirror") for e in toes))
        tip = part_of(spec, "tail_tip")
        self.assertEqual((tip["motif"]["kind"], tip["motif"]["sew"]), ("heart", "notch"))
        # stitched toes are embroidery, bobbles are pieces
        sb = expand(copy.deepcopy(biped()))
        self.assertEqual(sum(1 for f in sb["face"] if f.get("type") == "stitch" and "toe" in str(f.get("id"))), 3)
        sl = expand(copy.deepcopy(loaf()))
        self.assertEqual(counts(part_of(sl, "paw_toe")["rounds"])[0], 6)
        for kind in ("heart", "tuft"):
            s = dragon()
            part_of(s, "tail")["tip"] = kind
            t = Toy(s)
            self.assertEqual(t.flags, [], kind)

    def test_spike_crest(self):
        spec = expand(copy.deepcopy(dragon()))
        self.assertEqual(counts(part_of(spec, "spike")["rounds"]), [4, 6, 8])
        self.assertEqual(counts(part_of(spec, "spike_m")["rounds"]), [4, 6])
        sp = [e for e in spec["assembly"] if e["part"].startswith("spike")]
        self.assertEqual(len(sp), 9)
        self.assertTrue(all(e["seat"] == "curve" for e in sp))
        self.assertEqual(len({e["name"] for e in sp}), 9)

    def test_bandana_parts(self):
        for pos in ("back", "side"):
            spec = {"assembly": toy_of("biped", tie_pos=pos).entries}
            names = [e.get("name", e["part"]) for e in spec["assembly"]]
            for n in ("bandana", "bandana_bib", "bandana_tie", "bandana_tie2", "bandana_knot"):
                self.assertIn(n, names)
            bib = next(e for e in spec["assembly"] if e.get("name") == "bandana_bib")
            self.assertEqual(bib["hang"], "bandana")
            self.assertNotIn("drape_over", bib)


class TestPattern(unittest.TestCase):
    def test_folded_ear_text(self):
        en, ru = patterns("dragon")
        self.assertIn("сложите нижние края листа внутрь навстречу друг другу", ru)
        self.assertIn("Прищипните основание", ru)
        self.assertIn("пришивается к голове", ru)
        self.assertIn("fold the lower side edges of the leaf inward toward each other", en)
        self.assertIn("Pinch the base", en)
        self.assertIn("two layers of fabric joined by the border", en)
        self.assertIn("через оба слоя", ru)
        self.assertIn("<!-- fold 0.78 cup 0.5 layers 2 -->", en)
        self.assertIn("picot", en)

    def test_wing_text(self):
        en, ru = patterns("dragon")
        self.assertIn("Flat motif — bat wing", en)
        self.assertNotIn("half circle", en)
        self.assertIn("Ribs (on the finished motif", en)
        self.assertIn("Рёбра (по готовому мотиву", ru)
        self.assertIn("point (ch 3", en)

    def test_horn_toes_tip_spikes_text(self):
        en, ru = patterns("dragon")
        horn = en.split("### Horn")[1].split("###")[0]
        self.assertIn("5 sc in MR", horn)
        self.assertIn("(BLO)", horn)
        self.assertIn("Bend", horn)
        self.assertIn("### Toe — make 6", en)
        self.assertIn("### Tail tip (spade)", en)
        self.assertIn("by its notch", en)
        self.assertIn("выемкой", ru)
        self.assertIn("### Spike — make", en)
        self.assertIn("Spike (no. 1) → body", en)
        self.assertEqual(en.count("**Spike (no. 5)"), 1)                      # every copy has its own number

    def test_bandana_text(self):
        for name in ("dragon", "biped", "loaf"):
            en, ru = patterns(name)
            self.assertIn("sew stitch to stitch along the whole width of the edge — no gap", en, name)
            self.assertIn("петля в петлю по всей ширине края — без зазора", ru, name)
            self.assertIn("### Bandana knot", en)
            self.assertIn("### Bandana tie end — make 2", en)

    def test_round_trip(self):
        """The written pattern alone rebuilds the same toy (within a yarn's thickness)."""
        for name in ("dragon", "biped", "loaf"):
            toy = toy_of(name)
            en, _ = patterns(name)
            spec2, _ = to_spec(en)
            res, _, _ = compare({"dragon": dragon, "biped": biped, "loaf": loaf}[name](), spec2)
            self.assertTrue(res["counts_ok"], name)
            self.assertTrue(res["colours_ok"], name)
            self.assertEqual(res["face"], [], name)                            # (the wings' ribs too)
            self.assertEqual(len(res["pieces"]), len(toy.inst), name)
            self.assertLess(res["max_mm"], 2.0, f"{name}: {res['max_mm']} mm")

    def test_audit_runs(self):
        for name in ("dragon", "biped", "loaf"):
            a = audit(toy_of(name).spec, "dragon")
            self.assertIn("parts", a)


def _edge_max(m):
    V, F = m["V"], m["F"]
    e = np.concatenate([V[F[:, 0]] - V[F[:, 1]], V[F[:, 1]] - V[F[:, 2]], V[F[:, 2]] - V[F[:, 0]]])
    return float(np.linalg.norm(e, axis=1).max())


def _solid_sd(toy, X, names):
    return np.min([toy.inst[n].signed_distance(X)[0] for n in names], axis=0)


class TestGeometry(unittest.TestCase):
    def test_no_flags(self):
        for name in ("dragon", "biped", "loaf"):
            self.assertEqual(toy_of(name).flags, [], name)
        self.assertEqual(toy_of("biped", tie_pos="side").flags, [])

    def test_band_is_an_even_collar(self):
        """Round the neck with no gap and not sunk in: the same all the way round - front, sides and back."""
        for name in ("dragon", "biped", "loaf"):
            toy = toy_of(name)
            band = toy.inst["bandana"]
            ths = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            tg = np.linspace(0, float(band.p.M), 7)
            T, TH = np.meshgrid(tg, ths, indexing="ij")
            P = band.base(T, TH)
            sd = _solid_sd(toy, P.reshape(-1, 3), ("head", "body")).reshape(T.shape)
            self.assertGreater(sd.min(), -0.6, name)                           # never inside the head or body
            mid = sd[1:-1].mean(axis=0)                                        # per direction round the neck
            self.assertLess(np.median(mid), 4.0, name)                         # worn, not a hoop in the air
            self.assertLess(mid.max() - mid.min(), 4.5, name)                  # even all round
            width = np.linalg.norm(P[-1] - P[0], axis=1)
            self.assertGreater(width.min(), 0.6 * float(band.p.M) * float(band.p.h), name)   # a strip everywhere
            self.assertLess(width.max() / width.min(), 1.6, name)

    def test_bib_hangs_from_the_band(self):
        for name in ("dragon", "biped", "loaf"):
            toy = toy_of(name)
            bib = toy.inst["bandana_bib"]
            xg, yg, QG, NG = bib.drape["geo"]
            self.assertTrue(np.isfinite(QG).all(), name)
            # sewn stitch to stitch along the band's lower front edge: a seam as wide as the bib's top, no gap
            from scipy.spatial import cKDTree
            mb, mc = meshes(name)["bandana_bib"], meshes(name)["bandana"]
            d, _ = cKDTree(mc["V"]).query(mb["V"])
            seam = mb["V"][d < 1.2]
            self.assertGreater(len(seam), 20, name)
            width = float(np.abs(bib.p.outline()[:, 1] - bib.p.centre[1]).max()) * 2
            self.assertGreater(np.ptp(seam[:, 0]), 0.6 * width, f"{name}: seam {np.ptp(seam[:, 0])} of {width}")
            # it lies just over the chest, never inside it and never far off
            solids = [n for n, o in toy.inst.items() if o.app is None and getattr(o.p, "motif", None) is None
                      and not n.startswith("bandana")]
            del solids
            m = meshes(name)["bandana_bib"]
            sd = _solid_sd(toy, m["V"], ("head", "body"))
            self.assertGreater(np.percentile(sd, 1), -0.3, name)               # never inside the chest
            self.assertLess(np.median(sd), 4.5, name)                          # (front face + back face of the cloth)
            # one piece of cloth: no stitch stretched into a thread, no hole
            self.assertLess(_edge_max(m), 3.2 * float(bib.p.w), name)
            # (the grid it is laid on is a rectangle: its corners beside the tip are no cloth)
            ol = bib.p.outline() - bib.p.centre
            lo, hi = ol[:, 0].min(), ol[:, 0].max()
            wide = np.abs(ol[:, 1]).max() * np.clip((hi - xg) / (hi - lo), 0.0, 1.0) + 2 * (yg[1] - yg[0])
            on = np.abs(yg)[None, :] <= wide[:, None]
            d0 = np.linalg.norm(np.diff(QG, axis=0), axis=2)[on[1:]]
            d1 = np.linalg.norm(np.diff(QG, axis=1), axis=2)[on[:, 1:] & on[:, :-1]]
            self.assertLess(max(d0.max() / np.median(d0), d1.max() / np.median(d1)), 3.0, name)

    def test_knot_and_tails(self):
        for name in ("dragon", "biped", "loaf"):
            toy = toy_of(name)
            k = toy.inst["bandana_knot"].origin
            a = toy.inst["bandana_tie"]; b = toy.inst["bandana_tie2"]
            ths = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            A = a.base(np.full_like(ths, float(a.p.M)), ths).mean(axis=0)
            B = b.base(np.full_like(ths, float(b.p.M)), ths).mean(axis=0)
            self.assertLess(abs(k[0]), 0.6, name)                              # at the centre back
            band = toy.inst["bandana"]
            c = band.base(np.full_like(ths, 0.5 * float(band.p.M)), ths).mean(axis=0)
            self.assertLess(k[2], c[2], name)
            # two equal tails, mirror images
            self.assertLess(abs(A[0] + B[0]), 0.8, name)
            self.assertLess(np.linalg.norm(A[1:] - B[1:]), 0.8, name)
            self.assertGreater(abs(A[0] - B[0]), 3.0, name)
            for t_ in (a, b):
                P = t_.base(*np.meshgrid(np.linspace(0.2, float(t_.p.M), 4), ths, indexing="ij")).reshape(-1, 3)
                self.assertGreater(np.percentile(_solid_sd(toy, P, ("head", "body")), 10), -1.0, name)
        side = toy_of("biped", tie_pos="side")
        self.assertGreater(abs(side.inst["bandana_knot"].origin[0]), 5.0)

    def test_wings(self):
        toy = toy_of("dragon")
        ms = meshes("dragon")
        body = toy.inst["body"]
        for nm, sx in (("wing_L", 1.0), ("wing_R", -1.0)):
            m = ms[nm]
            V = m["V"]
            self.assertTrue(np.isfinite(V).all())
            self.assertLess(_edge_max(m), 3.5 * float(toy.inst[nm].p.w))       # no stretched or torn membrane
            self.assertLess(float((body.signed_distance(V)[0] < -1.5).mean()), 0.1)    # stands off the body
            root = toy.inst[nm].origin
            tip = V[np.argmax(np.linalg.norm(V - root, axis=1))]
            self.assertLess(tip[2], root[2] - 5.0)                             # swept back along the back
            self.assertGreater((tip[0] - root[0]) * sx, 3.0)                   # and spread out
            self.assertTrue(np.sign(root[0]) == sx or abs(root[0]) < 1e-6)
        self.assertEqual(sum(1 for q in toy.build(ku=2, kv=2) if q["name"] == "rib@wing_L"), 5)   # 3 fingers + 2 edges

    def test_spikes_stand_out_on_the_bent_tail(self):
        toy = toy_of("dragon")
        ms = meshes("dragon")
        for nm, inst in toy.inst.items():
            if not inst.p.id.startswith("spike"):
                continue
            e = next(x for x in toy.entries if x["name"] == nm)
            par = toy.inst[e["on"]]
            apex = inst.base(np.array([0.02]), np.array([0.0]))[0]
            ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            rim = inst.base(np.full_like(ths, float(inst.p.M)), ths)
            # the tip stands off its piece, the open end sits on it all round (no gap, not turned inside out)
            self.assertGreater(float(par.signed_distance(apex[None])[0][0]), 0.45 * float(inst.p.N) * inst.p.h, nm)
            sd = par.signed_distance(rim)[0]
            self.assertLess(sd.max(), 1.6, nm)
            m = ms[nm]
            V, F = m["V"], m["F"]
            c = V.mean(axis=0)
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            out = np.einsum("ij,ij->i", n, V[F].mean(axis=1) - c)
            self.assertGreater(float((out > 0).mean()), 0.85, nm)              # faces look outward

    def test_ribbed_horn_keeps_its_height(self):
        toy = toy_of("dragon")
        h = toy.inst["horn_L"]
        ths = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        tip = h.base(np.array([0.02]), np.array([0.0]))[0]
        base = h.base(np.full_like(ths, float(h.p.M)), ths).mean(axis=0)
        self.assertGreater(np.linalg.norm(tip - base), 0.8 * (h.p.N - 1) * h.p.h)
        self.assertGreater(tip[1], base[1])                                    # up
        self.assertGreater(abs(tip[0]), abs(base[0]) - 0.5)                    # splayed out, not in

    def test_folded_ear_is_an_open_cup(self):
        for name in ("dragon", "loaf"):
            toy = toy_of(name)
            ear = toy.inst["ear_L"]
            m = meshes(name)["ear_L"]
            self.assertTrue(np.isfinite(m["V"]).all())
            self.assertLess(_edge_max(m), 3.5 * float(ear.p.w), name)
            self.assertLess(float((toy.inst["head"].signed_distance(m["V"])[0] < -2.5).mean()), 0.12, name)
            self.assertGreater(m["V"][:, 1].max(), toy.inst["head"].origin[1], name)


if __name__ == "__main__":
    unittest.main()
