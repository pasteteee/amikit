"""Shape transfer and topology checks for unlabelled GLB input."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from . import generate
from .__main__ import main
from .core import validate
from .shell import match
from .silhouette import _profiles, _sample_edges


class TestShell(unittest.TestCase):
    def test_taper_and_palette(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "test.glb"
            out = Path(work) / "result"
            mesh = trimesh.creation.icosphere(subdivisions=2)
            mesh.vertices[:, 0] *= 1 - 0.26 * mesh.vertices[:, 1]
            mesh.vertices[:, 2] *= 0.7
            mesh.visual.vertex_colors = np.where(
                mesh.vertices[:, 1, None] > 0.1, [220, 51, 33, 255], [31, 146, 37, 255]
            ).astype(np.uint8)
            mesh.export(path)
            main([str(path), str(out), "--size", "10"])
            read = lambda f: json.loads((out / f).read_text(encoding="utf8"))
            plan = read("plan.json")
            report = read("elastic.json")
            self.assertEqual(validate(plan), report["stitches"])
            self.assertLess(report["mean_after"], report["mean_before"])
            self.assertGreaterEqual(len(plan["palette"]), 2)
            self.assertGreater(read("formed.json")["front_iou"], 0.86)
            self.assertFalse((out / "wear.yarnify.txt").exists())
            self.assertTrue((out / "formed.glb").is_file())

    def test_edges_not_just_sparse_vertices(self):
        mesh = trimesh.creation.box(extents=[4, 8, 5])
        _, views = _profiles(_sample_edges(mesh.vertices, mesh.faces))
        self.assertTrue(np.allclose(np.diff(views[0], axis=1), 4))

    def test_oversize_editor_result_changes_counts_only_for_same_input(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            path = folder / "sample.glb"
            trimesh.creation.icosphere(subdivisions=2).export(path)
            original = generate(path, folder / "first")
            src = {"width_cm": 14, "height_cm": 14, "depth_cm": 14}
            actual = {k: v * 1.14 for k, v in src.items()}
            (folder / "first/silhouette.json").write_text(
                json.dumps({"source": src, "model": actual}), encoding="utf8"
            )
            tuned = generate(path, folder / "second", calibrate_from=folder / "first")
            self.assertLess(validate(tuned), validate(original))
            self.assertLess(
                len(tuned["pieces"][0]["rows"]), len(original["pieces"][0]["rows"])
            )
            with self.assertRaisesRegex(ValueError, "same GLB"):
                generate(
                    path, folder / "third", size=10, calibrate_from=folder / "first"
                )
            trimesh.creation.box().export(path)
            with self.assertRaisesRegex(ValueError, "same GLB"):
                generate(path, folder / "fourth", calibrate_from=folder / "first")

    def test_periodic_grooves(self):
        from .shell import _forming_notes

        a = np.arange(80) * 2 * np.pi / 80
        radius = 4 - 0.3 * np.cos(8 * a)
        ring = np.c_[radius * np.sin(a), np.zeros(80), radius * np.cos(a)]
        plan = {"pieces": [{"note": ""}], "finish": [], "gauge": [0.5, 0.445]}
        _forming_notes(plan, [ring] * 9, np.stack([ring[:, [0, 2]]] * 10))
        self.assertEqual(len(set(plan["grooves"]["stitches"])), 8)

    def test_gap_is_not_bridged(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "gap.glb"
            a = trimesh.creation.box()
            b = a.copy().apply_translation([0, 2, 0])
            (a + b).export(path)
            with self.assertRaisesRegex(ValueError, "Empty section"):
                generate(path, Path(work) / "out")

    def test_local_changes_follow_parent_posts(self):
        a = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]])
        b = np.insert(a, 2, [[2, 0]], axis=0)
        self.assertEqual(match(a, b), ["sc", "sc", "inc", "sc", "sc", "sc"])
        self.assertEqual(match(b, a), ["sc", "sc", "dec", "sc", "sc", "sc"])
