"""Coat colours, coat patterns and fur (coats.py, toy._fluff, export.light_fibres).

    python -m unittest amikit.test_coats      (from the folder that holds amikit/)
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import coats, custom, export, starter
from .facemap import Face
from .pattern_text import write_patterns
from .reverse import to_spec
from .toy import Toy


def _make(model="dog", style="chibi", breed=None, ops=None):
    r = starter.make(model, style, breed=breed, ops=ops)
    return r["spec"]


def _apply(spec, *ops):
    spec = copy.deepcopy(spec)
    for op in ops:
        custom.apply_op(spec, op)
    return spec


def _zone_ids(spec, pid):
    return [z.get("id") for z in custom._part(spec, pid).get("colours", [])]


class EyesOnDarkCoats(unittest.TestCase):
    def test_a_dark_bead_on_a_black_coat_gets_a_white_rim(self):
        spec = _apply(_make(), {"op": "colour", "target": "all", "colour": "#1c1a1a"})
        eyes = [f for f in spec["face"] if f.get("type") == "safety_eye"]
        self.assertTrue(eyes)
        for f in eyes:
            self.assertGreater(float(f.get("white_mm", 0)), 0, f)

    def test_a_light_coat_keeps_plain_beads(self):
        spec = _apply(_make(), {"op": "colour", "target": "all", "colour": "#e8dcc8"})
        for f in spec["face"]:
            if f.get("type") == "safety_eye":
                self.assertFalse(f.get("white_mm"), f)

    def test_stitched_eyes_on_a_dark_coat_take_a_pale_thread(self):
        spec = _make("cat", "weighted")
        spec = _apply(spec, {"op": "colour", "target": "all", "colour": "#1c1a1a"})
        stitched = [f for f in spec["face"] if f.get("type") == "stitch" and str(f.get("id", "")).startswith("eye")]
        self.assertTrue(stitched)
        for f in stitched:
            self.assertGreater(coats.lightness(spec, f.get("colour", "black")), coats.DARK_L, f)


class ClosedEyes(unittest.TestCase):
    """The eyes of a sleeper and of a toy for a small child: a line of stitches that hangs in the middle."""

    def test_only_an_eye_is_one(self):
        for name, is_one in (("eye", True), ("eye_l", True), ("sleep_eye_r", True), ("closed_eye", True), ("lid", True),
                             ("eyebrow", False), ("eyelash", False), ("smile", False)):
            self.assertEqual(coats.closed_eye({"type": "stitch", "id": name, "points": [[1, 2], [1, 4]]}), is_one, name)
        self.assertFalse(coats.closed_eye({"type": "safety_eye", "id": "eye", "at": {"round": 3}}))

    def test_a_lid_hangs_and_is_wide_enough_to_be_seen(self):
        """(a sleeping cat's were two short dashes)"""
        for model, style, least in (("cat", "sleepy", 10.0), ("dog", "sleepy", 10.0), ("bunny", "lovey", 14.0)):
            with self.subTest(model=model, style=style):
                toy = Toy(_make(model, style))
                lids = [f for f in coats.eye_items(toy.spec) if coats.closed_eye(f)]
                self.assertEqual(len(lids), 2)
                for f in lids:
                    P = np.array([toy.inst[f["on"]].point(r, az)[0] for r, az in f["points"]])
                    wide = float(np.linalg.norm(P[-1] - P[0]))
                    self.assertGreater(wide, least)
                    self.assertTrue(0.2 < (0.5 * (P[0, 1] + P[-1, 1]) - P[len(P) // 2, 1]) / wide < 0.45)

    def test_their_thread_shows_on_any_coat(self):
        for model, style in (("cat", "sleepy"), ("bunny", "weighted")):
            for colour in ("#1d1b1b", "#8a8784", "#7a5236", "#f4efe6"):
                with self.subTest(style=style, colour=colour):
                    spec = _apply(_make(model, style), {"op": "colour", "target": "all", "colour": colour})
                    for f in filter(coats.closed_eye, spec["face"]):
                        away = coats.lightness(spec, f["colour"]) - coats.lightness({"colours": {"it": colour}}, "it")
                        self.assertGreaterEqual(abs(away), coats.LINE_L)

    def test_on_a_pandas_patches_they_are_pale_lines(self):
        """(they were stitched on the head beside the patches, or in black on black)"""
        marked = _apply(_make("bear", "sleepy"), {"op": "marking", "kind": "panda", "colour": "black"})
        for style, spec in (("lovey", _make("panda", "lovey")), ("sleepy", marked)):
            with self.subTest(style=style):
                toy = Toy(spec)
                (lid,) = coats.eye_items(toy.spec)                                          # (one for the pair)
                self.assertTrue(coats.closed_eye(lid) and lid["mirror"])
                self.assertGreater(coats.lightness(toy.spec, lid["colour"]), 75)
                for side in ("_L", "_R"):
                    patch = toy.inst[lid["on"] + side]
                    P = np.array([patch.point(r, az)[0] for r, az in lid["points"]])
                    self.assertLess(float(P[2, 1]), float(P[[0, -1], 1].mean()) - 1.0)      # it hangs, and is wide
                    self.assertGreater(float(np.ptp(P[:, 0])), 0.35 * float(np.ptp(patch.samples()[0][:, 0])))

    def test_a_frog_has_one_on_each_bump(self):
        """(a comforter's were both on the left one)"""
        for style in ("lovey", "weighted"):
            meshes = Toy(_make("frog", style)).build(ku=1, kv=1)
            on = {m["name"][-2:] for m in meshes if (m.get("face_item") or {}).get("role") == "eye"}
            self.assertEqual(on, {"_L", "_R"}, style)

    def test_a_spot_beside_one_leaves_its_line_clear(self):
        base = _make("cat", "sleepy")
        lid = coats.lid_width(base)
        for place, side in (("outer", 1.0), ("inner", -1.0)):
            spec = _apply(base, {"op": "spot", "near": "eye_L", "place": place, "colour": "#d88a4a", "size_mm": [12, 10]})
            patch = next(z["patch"] for z in custom._part(spec, "head")["colours"] if z.get("id") == "spot1")
            self.assertGreater(side * patch["offset_mm"][0], 0.5 * (lid + patch["size_mm"][0]))

    def test_the_pattern_calls_them_what_they_are(self):
        toy = Toy(_make("cat", "sleepy"))
        with tempfile.TemporaryDirectory() as folder:
            write_patterns(toy, folder)
            en, ru = ((Path(folder) / f"PATTERN_{q}.md").read_text(encoding="utf8") for q in ("EN", "RU"))
        for text, line, order in (
                (en, "- **Closed eye** in", "Order: the closed eyes (an arc of small stitches), then the nose and mouth"),
                (ru, "- **Закрытый глазок** (", "Порядок: сначала закрытые глазки (дуга мелкими стежками), затем носик и ротик")):
            self.assertEqual(text.count(line), 2)
            self.assertIn(order, text)
        lids = [f for f in to_spec(en)[0]["face"] if coats.closed_eye(f)]
        self.assertEqual([len(f["points"]) for f in lids], [5, 5])
        with tempfile.TemporaryDirectory() as folder:
            write_patterns(Toy(_make("bunny", "weighted")), folder)
            pair = [(Path(folder) / f"PATTERN_{q}.md").read_text(encoding="utf8") for q in ("EN", "RU")]
        self.assertIn("- **Closed eyes** in", pair[0])
        self.assertIn("- **Закрытые глазки** (", pair[1])


class Markings(unittest.TestCase):
    def test_muzzle_colour_on_a_face_without_a_muzzle_piece(self):
        # a cat gets the plump muzzle it was made without; a bunny's face stays flat, with a patch round the nose
        for model in ("cat", "bunny"):
            with self.subTest(model=model):
                spec = _make(model, "chibi")
                self.assertNotIn("muzzle", custom.roles(spec))
                spec = _apply(spec, {"op": "colour", "target": "muzzle", "colour": "white"})
                host = coats.face_frame(spec)[0]
                if model == "cat":
                    (pid,) = custom.roles(spec)["muzzle"]
                    self.assertGreater(coats.lightness(spec, custom._part(spec, pid)["colour"]), 90)
                    self.assertNotIn("muzzle", _zone_ids(spec, host))
                else:
                    self.assertIn("muzzle", _zone_ids(spec, host))

    def test_bib_cap_and_cheek_patch(self):
        spec = _apply(_make("bear", "chibi"), {"op": "marking", "kind": "bib", "colour": "white"},
                      {"op": "marking", "kind": "cap", "colour": "#3a2a20"},
                      {"op": "marking", "kind": "cheek_patch", "colour": "white"})
        all_ids = [z.get("id") for p in spec["parts"] for z in p.get("colours", [])]
        for want in ("bib", "cap"):
            self.assertTrue(any(want in str(i) for i in all_ids), (want, all_ids))
        Toy(spec).build(ku=2, kv=2)

    def test_wrinkles_sit_above_the_eyes(self):
        spec = _apply(_make("cat", "chibi", breed="sphynx"), {"op": "marking", "kind": "wrinkles"})
        host, er, _eaz, down, _nr, _low = coats.face_frame(spec)
        lines = [f for f in spec["face"] if str(f.get("id", "")).startswith("wrinkle")]
        self.assertEqual(len(lines), 3)
        for f in lines:
            self.assertEqual(f["on"], host)
            self.assertTrue(all((r - er) * down < 0 for r, _ in f["points"]), f["points"])
        again = _apply(spec, {"op": "marking", "kind": "wrinkles", "count": 2})
        self.assertEqual(len([f for f in again["face"] if str(f.get("id", "")).startswith("wrinkle")]), 2)


class SewnOn(unittest.TestCase):
    """A narrow or a round mark is a piece of its own: worked in as a colour change its edge is a flight of steps."""

    def test_a_blaze_runs_up_between_the_eyes_and_never_over_a_stitched_nose(self):
        for model, style in (("dog", "chibi"), ("dog", "mochi"), ("horse", "realistic"), ("cat", "loaf")):
            with self.subTest(model=model, style=style):
                spec = _apply(_make(model, style), {"op": "marking", "kind": "blaze", "colour": "white"})
                toy = Toy(spec)
                drop, host = toy.inst["blaze"].samples()[0], toy.inst[coats.face_frame(spec)[0]]
                r, az = coats._at(coats.eye_items(spec)[0])
                left, right = (host.point(r, a)[0] for a in (az, -az))
                side = (drop - 0.5 * (left + right)) @ (left - right) / np.linalg.norm(left - right)   # (a head leans)
                self.assertLess(abs(float(side.mean())), 0.5)
                self.assertLess(float(np.abs(side).max()), 0.5 * float(np.linalg.norm(left - right)))
                nose = next((f for f in spec["face"] if f.get("id") == "nose" and f["on"] == host.p.id and "at" in f), None)
                if nose:
                    P = host.point(nose["at"]["round"], nose["at"].get("az", 0.0))[0]
                    self.assertGreater(float(np.linalg.norm(drop - P, axis=1).min()), 0.3 * nose["height_mm"])

    def test_its_length_and_its_method(self):
        dog, tall = _make(), []
        for length in (0.4, 1.0):
            spec = _apply(dog, {"op": "marking", "kind": "blaze", "colour": "white", "length": length})
            tall.append(custom._part(spec, "blaze")["motif"]["chain"])
        self.assertLess(*tall)
        yarn = _apply(spec, {"op": "marking", "kind": "blaze", "colour": "white", "method": "yarn"})
        self.assertNotIn("blaze", {p["id"] for p in yarn["parts"]})                # one takes the other's place
        self.assertIn("blaze", _zone_ids(yarn, "head"))
        with self.assertRaises(ValueError):
            _apply(dog, {"op": "marking", "kind": "blaze", "colour": "white", "method": "painted"})

    def test_few_spots_are_patches_and_many_are_dots_off_the_face(self):
        """Few are large patches worked in the other yarn, or sewn on where that is asked; many are embroidered dots."""
        for style in ("chibi", "mochi", "loaf"):
            for count, method in ((4, "auto"), (4, "sewn"), (18, "auto")):
                with self.subTest(style=style, count=count, method=method):
                    op = {"op": "marking", "kind": "spots", "colour": "black", "count": count, "method": method}
                    spec = _apply(_make("dog", style), op)
                    worked = [z for p in spec["parts"] for z in p.get("colours", []) if z.get("id") == "spots"]
                    sewn = [e for e in spec["assembly"] if e["part"].startswith("coat_patch")]
                    dots = [f for f in spec["face"] if str(f.get("id", "")).startswith("spot")]
                    self.assertEqual((bool(worked), bool(sewn), bool(dots)),
                                     (count < coats.DOTS and method == "auto", method == "sewn", count >= coats.DOTS))
                    toy = custom._toy(spec)
                    host = next(i for i in toy.inst.values() if i.p.id == coats.face_frame(spec)[0])
                    eye = host.point(*coats._at(coats.eye_items(spec)[0]))[0]
                    for item in [e for e in sewn + dots if e["on"] == host.p.id]:
                        P = host.point(item["at"]["round"], item["at"]["az"])[0]
                        self.assertGreater(float(np.linalg.norm(P - eye)), 0.6 * custom._eye_d(spec))
                    again = _apply(spec, op)                              # (they take the place of the old ones)
                    self.assertEqual((len(again["face"]), len(again["assembly"])), (len(spec["face"]), len(spec["assembly"])))
                    self.assertEqual(sum(len(p.get("colours", [])) for p in again["parts"]),
                                     sum(len(p.get("colours", [])) for p in spec["parts"]))

    def test_new_patches_do_not_keep_clear_of_the_old_ones(self):
        """(the toy kept between two questions of an op still wore the patches that had just been taken off)"""
        cow = _make("cow", breed="holstein_friesian")
        sewn = {"op": "marking", "kind": "spots", "colour": "black", "count": 4, "method": "sewn"}
        with_old_ones_seen = _apply(cow, sewn)
        custom._TOY.clear()
        self.assertEqual(_apply(cow, sewn)["assembly"], with_old_ones_seen["assembly"])

    def test_a_patch_on_the_body_is_no_button(self):
        """Large, and off the middle of the belly of a toy that sits up."""
        for style in ("chibi", "classic", "realistic"):
            with self.subTest(style=style):
                spec = _apply(_make("dog", style), {"op": "marking", "kind": "spots", "colour": "black", "count": 3})
                body = custom._toy(spec).inst["body"]
                patches = [z["shape"] for z in custom._part(spec, "body")["colours"] if z.get("id") == "spots"]
                self.assertTrue(patches)
                for shape in patches:
                    P, N = (np.array(x) for x in zip(*(body.point(r, az)[:2] for r, az in shape)))
                    self.assertGreater(np.ptp(P, axis=0).max(), 0.25 * np.ptp(body.samples()[0], axis=0)[0])
                    if N[:, 2].mean() > 0.5:
                        self.assertGreater(abs(P[:, 0].mean() - body.origin[0]), 0.1 * np.ptp(body.samples()[0], axis=0)[0])

    def test_long_hair_takes_the_patches_into_its_fabric(self):
        spec = _apply(_make(), {"op": "marking", "kind": "spots", "colour": "black", "count": 5, "method": "sewn"},
                      {"op": "coat", "kind": "silky"})
        self.assertFalse([p["id"] for p in spec["parts"] if p["id"].startswith("coat_patch")])
        self.assertIn("spots", _zone_ids(spec, "body") + _zone_ids(spec, "head"))


class OneSide(unittest.TestCase):
    @staticmethod
    def shades(spec):
        """How light the coat is under the eye at the toy's left and under the one at its right."""
        face = Face(spec)
        places = face.places([(face.u, 0.0), (-face.u, 0.0)])
        return [coats.lightness(spec, coats._zone_colour_at(spec, face.host, r, az)) for r, az in places]

    def test_half_a_face_and_a_patch_colour_one_eye(self):
        for style in ("chibi", "mochi", "loaf", "flatface"):
            for kind in ("half_face", "eye_patch"):
                with self.subTest(style=style, kind=kind):
                    cat = _make("cat", style)
                    left, right = self.shades(
                        _apply(cat, {"op": "marking", "kind": kind, "colour": "#5a3a28", "side": "L"}))
                    self.assertLess(left, 45)
                    self.assertEqual(right, self.shades(cat)[1])

    def test_an_embroidered_eye_on_a_dark_patch_gets_a_ring_and_loses_it_again(self):
        spec = _apply(_make("dog", "weighted"), {"op": "colour", "target": "all", "colour": "#1c1a1a"})
        satin = [f for f in coats.eye_items(spec) if f.get("type") == "satin"]
        self.assertTrue(satin)
        self.assertIn("eye_ring", [f.get("id") for f in spec["face"]])
        pale = _apply(spec, {"op": "colour", "target": "all", "colour": "#e8dcc8"})
        self.assertNotIn("eye_ring", [f.get("id") for f in pale["face"]])


class FeltUnderAnEye(unittest.TestCase):
    def test_its_ring_lies_on_the_loops_round_the_socket(self):
        for style in ("mini", "mochi"):                                     # (a small eye's was lost between them)
            with self.subTest(style=style):
                spec = _apply(_make("cat", style), {"op": "colour", "target": "all", "colour": "#1c1a1a"})
                toy = Toy(spec)
                meshes = toy.build(ku=6, kv=5)
                f = next(f for f in coats.eye_items(spec) if f.get("white_mm"))
                P, N = toy.inst[f["on"]].point(*coats._at(f))
                P = P + [0, toy.ground_shift, 0]

                def off(V):                                                 # how far from the axis of the eye
                    return np.linalg.norm(np.cross(V - P, N), axis=1)

                felt = min((m["V"] for m in meshes if m["name"].startswith("felt@")), key=lambda V: off(V).max())
                fabric = next(m["V"] for m in meshes if m["name"] == f["on"])
                fabric = fabric[off(fabric) < f["white_mm"]]
                rim = felt[(off(felt) > 0.44 * f["white_mm"]) & (felt @ N > np.median(felt @ N))]
                over = []
                for q in rim[::5]:
                    loops = fabric[np.linalg.norm(np.cross(fabric - q, N), axis=1) < 0.8]
                    if len(loops):
                        over.append(float((q @ N) - (loops @ N).max()))
                self.assertGreater(float(np.mean(over)), 0.0)


class Patterns(unittest.TestCase):
    CASES = {"merle": ("dog", {"colour": "#5a5a62"}), "brindle": ("dog", {"colour": "#2b2018"}),
             "tortie": ("cat", {"colours": ["#2b2018", "#c8742c"]}), "roan": ("dog", {"colour": "#5a3a28"}),
             "leopard": ("cat", {"colour": "#2b2018"}), "cheetah": ("cat", {"colour": "#2b2018"})}

    def test_each_pattern_marks_the_coat_and_builds(self):
        for kind, (model, extra) in self.CASES.items():
            with self.subTest(kind=kind):
                base = _make(model, "chibi")
                spec = _apply(base, dict({"op": "marking", "kind": kind}, **extra))
                # colour changes in the rounds, or marks embroidered on them (leopard, cheetah)
                added = sum(len(p.get("colours", [])) for p in spec["parts"]) - sum(
                    len(p.get("colours", [])) for p in base["parts"]) + len(spec["face"]) - len(base["face"])
                self.assertGreater(added, 0)
                Toy(spec).build(ku=2, kv=2)

    def test_patterns_are_repeatable(self):
        base = _make("dog", "chibi")
        a = _apply(base, {"op": "marking", "kind": "merle", "colour": "#5a5a62"})
        b = _apply(base, {"op": "marking", "kind": "merle", "colour": "#5a5a62"})
        self.assertEqual(json.dumps(a["parts"], sort_keys=True), json.dumps(b["parts"], sort_keys=True))


class Fur(unittest.TestCase):
    def test_brushed_coat_marks_the_coat_pieces_only(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        fl = {p["id"]: p.get("fluff") for p in spec["parts"]}
        self.assertTrue(fl.get("head") and fl.get("body"))
        for pid, v in fl.items():
            if custom.role_of(pid) not in coats.FUR_ROLE:
                self.assertIsNone(v, pid)
        off = _apply(spec, {"op": "coat", "kind": "brushed", "amount": 0})
        self.assertFalse(any(p.get("fluff") for p in off["parts"]))

    def test_kinds_and_bounds(self):
        spec = _make("dog", "chibi")
        self.assertTrue(_apply(spec, {"op": "coat", "kind": "boucle"})["parts"][0].get("fluff", {}) is not None)
        with self.assertRaises(ValueError):
            _apply(spec, {"op": "coat", "kind": "brushed", "amount": 2})
        with self.assertRaises(ValueError):
            _apply(spec, {"op": "coat", "kind": "brushed", "length": 9})

    def test_halo_builds_off_the_face_and_is_known(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        toy = Toy(spec)
        parts = toy.build(ku=2, kv=2)
        self.assertFalse([f for f in toy.flags if "fluff" in f and "unknown" in f])
        halo = [m for m in parts if m.get("fluff")]
        self.assertTrue(halo)
        self.assertTrue(all(m["name"].startswith("fringe@") and len(m["FIBRES"]) for m in halo))
        eyes = [m for m in parts if (m.get("face_item") or {}).get("type") == "safety_eye"]
        self.assertTrue(eyes)
        from scipy.spatial import cKDTree
        kd = cKDTree(np.vstack([m["V"] for m in eyes]))
        roots = np.vstack([m["V"][m["FIBRES"][:, 0]] for m in halo])
        self.assertGreater(float(kd.query(roots)[0].min()), 0.5)       # no fibre grows out of an eye

    def test_brushing_round_trips_through_the_written_pattern(self):
        for kind in ("brushed", "boucle", "silky"):
            with self.subTest(kind=kind):
                spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": kind})
                d = Path(tempfile.mkdtemp())
                write_patterns(Toy(spec), d)
                text = (d / "PATTERN_EN.md").read_text(encoding="utf8")
                self.assertIn("<!-- fluff ", text)
                back, _log = to_spec(text, name=spec.get("name"))
                a = {p["id"]: p["fluff"] for p in spec["parts"] if p.get("fluff")}
                b = {p["id"]: p["fluff"] for p in back["parts"] if p.get("fluff")}
                self.assertEqual(a, b)


class LightFibres(unittest.TestCase):
    def test_export_thins_fibres_and_keeps_ao_aligned(self):
        spec = _apply(_make("dog", "chibi", breed="pomeranian"), {"op": "coat", "kind": "brushed"})
        parts = Toy(spec).build(ku=2, kv=2)
        n = sum(len(p["V"]) for p in parts)
        ao = np.linspace(0, 1, n + 7)                  # 7 floor vertices after the last part
        light, ao2, _ = export.light_fibres(parts, ao)
        fib_before = sum(len(p["V"]) for p in parts if p.get("FIBRES") is not None)
        fib_after = sum(len(p["V"]) for p in light if p.get("fluff") or p["name"].startswith("fringe@"))
        self.assertLess(fib_after, fib_before / 3)
        self.assertLess(fib_after, export.FIBRE_BUDGET * 1.6)
        self.assertEqual(len(ao2), sum(len(p["V"]) for p in light) + 7)
        solid = [p for p in parts if p.get("FIBRES") is None]
        self.assertTrue(all(any(q is p for q in light) for p in solid))   # other meshes pass through untouched

    def test_curls_stay_curls(self):
        """A curly lock keeps enough rings to follow its bends, a straight one keeps few; every tube is closed."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        import trimesh
        rings = {}
        for curl in (0.0, 240.0):
            spec = _make("dog", "chibi")
            spec["face"] = [{"type": "fringe", "on": "head", "points": [[4, -40], [4, 0], [4, 40]], "count": 6,
                             "seed": 3, "length_mm": 20, "thickness_mm": 3, "colours": [spec["parts"][0]["colour"]],
                             "curl": curl, "droop": 0.0, "brushed": 0.7}]
            light, _, _ = export.light_fibres(Toy(spec).build(ku=2, kv=2))
            locks = [p for p in light if p["name"].startswith("fringe@")]
            self.assertTrue(locks)
            sizes = []
            for p in locks:
                self.assertTrue(trimesh.Trimesh(p["V"], p["F"], process=False).is_watertight)
                a, b, c = np.transpose(p["F"])
                edges = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, c])), shape=(len(p["V"]),) * 2)
                sizes += [np.bincount(connected_components(edges, directed=False)[1]) // 3]
            rings[curl] = float(np.median(np.concatenate(sizes)))
        self.assertLessEqual(rings[0.0], 6)
        self.assertGreaterEqual(rings[240.0], 8)

    def test_parts_without_fibres_are_unchanged(self):
        parts = Toy(_make("cat", "chibi")).build(ku=2, kv=2)
        parts = [p for p in parts if p.get("FIBRES") is None]
        light, ao, asp = export.light_fibres(parts)
        self.assertIs(light, parts)
        self.assertIsNone(ao)


if __name__ == "__main__":
    unittest.main()
