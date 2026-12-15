"""Measure genuine geometry changes and guard the GLB-only compiler route."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from . import api, scan
from .core import validate


class GeometryTests(unittest.TestCase):
    def test_visible_relief_survives_course_sampling(self):
        def sampled(amount):
            v = np.asarray(trimesh.creation.icosphere(subdivisions=5).vertices)
            v = v * (3 + amount * np.maximum(0, v[:, 0]) ** 10)[:, None]
            patch = scan.Patch("Body", [0, 4, 0], [3, 3, 3])
            patch.measure(v + patch.c)
            plan = {"pieces": [], "gauge": [0.36, 0.32]}
            part = scan.courses(plan, patch, None, 1, 8)
            return np.vstack(part["surface_cm"]), [
                len(r["colors"]) for r in part["rows"]
            ]

        a, b = sampled(0)
        c, d = sampled(0.6)
        self.assertGreater(c[:, 0].max() - a[:, 0].max(), 0.45)
        self.assertAlmostEqual(a[:, 0].min(), c[:, 0].min(), delta=0.05)
        self.assertNotEqual(b, d)

    def test_wrong_shape_is_not_replaced_by_an_animal(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "sphere.glb"
            trimesh.creation.icosphere(subdivisions=5).export(p)
            with self.assertRaisesRegex(ValueError, "seated animal"):
                api.generate(p, temp, anatomy="seated-scarf")
            self.assertFalse((Path(temp) / "plan.json").exists())

    def test_round_ears_below_the_crown_are_found(self):
        def blob(c, r):
            v = np.asarray(trimesh.creation.icosphere(subdivisions=5).vertices)
            return v * r + c

        v = np.vstack(
            [
                blob([0, 3.6, 0], [3.3, 3.6, 3.0]),
                blob([0, 11.2, 0.4], [4.0, 4.8, 3.6]),
                *(blob([s * 3.2, 13.4, 0], [1.4, 1.4, 0.9]) for s in (-1, 1)),
                *(blob([s * 1.7, 0.9, 2.6], [1.1, 0.9, 1.4]) for s in (-1, 1)),
                *(blob([s * 3.0, 4.8, 1.6], [0.9, 1.6, 0.9]) for s in (-1, 1)),
            ]
        )
        v[:, 1] -= v[:, 1].min()
        v *= 16 / v[:, 1].max()
        patches, throat = scan._seeds(v)
        ears = {p.name: p.c for p in patches if p.name.startswith("Ear")}
        self.assertEqual(set(ears), {"Ear L", "Ear R"})
        self.assertLess(ears["Ear L"][0], -2)
        self.assertGreater(ears["Ear R"][0], 2)
        self.assertLess(ears["Ear R"][1], 15.5)
        self.assertLess(throat, 9)

    def test_require_direct_glb(self):
        with self.assertRaisesRegex(ValueError, "requires a GLB"):
            api.generate("x.json", "unused", anatomy="seated-scarf")


@unittest.skipUnless(
    os.environ.get("SEATED_SCAN"), "Set SEATED_SCAN to the upright Hunyuan fox"
)
class ScanTests(unittest.TestCase):
    def test_image_independence_and_actual_depth(self):
        source = Path(os.environ["SEATED_SCAN"])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            options = {"size": 16, "gauge": (0.36, 0.366)}
            base = api.generate(source, out / "raw", **options)
            self.assertEqual(
                base["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertEqual(
                len(np.load(out / "raw" / "segments.npy")), base["scan"]["vertices"]
            )
            colored = api.generate(
                source,
                out / "paint",
                concept=source.with_name("fox.png"),
                anatomy="seated-scarf",
                **options,
            )
            self.assertEqual(validate(base), validate(colored))
            self.assertEqual(len(colored["pieces"]), 13)
            self.assertEqual(len(colored["eyes"]["refs"]), 2)
            self.assertGreaterEqual(len(colored["embroidery"]), 3)
            for p, q in zip(base["pieces"], colored["pieces"], strict=True):
                self.assertEqual(p["surface_cm"], q["surface_cm"])
                self.assertEqual(
                    [r["ops"] for r in p["rows"]], [r["ops"] for r in q["rows"]]
                )
            self.assertEqual(base["joins"], colored["joins"])
            from .test_integration import _read_rows

            human = _read_rows(
                (out / "paint" / "pattern.ru.md").read_text("utf8"), True
            )
            editor = _read_rows((out / "paint" / "full.yarnify.txt").read_text("utf8"))
            for part in colored["pieces"]:
                ops = [r["ops"] for r in part["rows"]]
                self.assertEqual(ops, [r[0] for r in human[part["ru"]]])
                self.assertEqual(ops, [r[0] for r in editor[part["name"]]])
                if part["name"].startswith("Foot"):
                    self.assertEqual(part["kind"], "closed")
            self.assertFalse(
                any(s["preview"] for s in api.subset(colored, True)["joins"])
            )
            self.assertTrue(
                all(p["group"] == "wear" for p in api.subset(colored, True)["pieces"])
            )
            _, mesh = scan.shell.load(source, 16)
            mesh.apply_scale([1, 1, 1.05])
            new = out / "deeper.glb"
            mesh.export(new)
            stretched = api.generate(new, out / "deeper", **options)

            def depth(plan):
                return np.ptp(np.vstack(plan["pieces"][1]["surface_cm"])[:, 2])

            self.assertGreater(depth(stretched), depth(base) + 0.18)
            self.assertNotEqual(validate(stretched), validate(base))


@unittest.skipUnless(
    os.environ.get("SEATED_BEAR"), "Set SEATED_BEAR to the painted bear GLB"
)
class BareBearTests(unittest.TestCase):
    def test_auto_segments_and_finds_embroidery_without_a_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(os.environ["SEATED_BEAR"])
            out = Path(folder)
            p = api.generate(source, out, size=16, gauge=(0.36, 0.366))
            self.assertEqual(p["scan"]["method"], "seated")
            self.assertEqual(p["scan"]["colour_source"], "vertex")
            self.assertEqual(len(p["pieces"]), 10)
            self.assertNotIn("Tail", p["scan"]["vertex_labels"].values())
            self.assertTrue(all(part["group"] == "toy" for part in p["pieces"]))
            self.assertFalse((out / "wear.yarnify.txt").exists())
            self.assertNotIn("шарф", (out / "pattern.ru.md").read_text("utf8").lower())
            self.assertEqual(len(p["eyes"]["refs"]), 2)
            self.assertEqual(len(p["embroidery"]), 3)
            start, left, right = p["embroidery"]
            self.assertEqual(left["refs"][0], right["refs"][0])
            self.assertEqual(start["refs"][-1], right["refs"][0])
            self.assertTrue(
                all(
                    name == "Muzzle"
                    for item in p["embroidery"]
                    for name, r, n in item["refs"]
                )
            )
            self.assertGreater(validate(p), 1000)
            with self.assertRaisesRegex(ValueError, "scarf"):
                api.generate(source, out / "rejected", anatomy="seated-scarf")
