"""Regressions for the independent physical reference asset."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from .__main__ import main
from .silhouette import _assembled
from .surface_yarn import _anchors, build


class YarnTests(unittest.TestCase):
    def test_exact_size_and_reference_without_pattern(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.glb"
            obj = trimesh.creation.icosphere(subdivisions=3)
            obj.apply_scale([1.2, 1, 0.65])
            obj.export(source)
            raw = source.read_bytes()
            with patch("amikit.mesh.__main__.generate") as generate:
                self.assertEqual(
                    main([str(source), folder, "--size", "6", "--target-only"]), 0
                )
                generate.assert_not_called()
            coords = _assembled(Path(folder) / "target.glb")
            np.testing.assert_allclose(
                np.ptp(coords, axis=0), [7.2, 6.0, 3.9], atol=1e-5
            )
            self.assertFalse((Path(folder) / "plan.json").exists())
            self.assertEqual(raw, source.read_bytes())

    def test_holes_and_caps(self):
        m = trimesh.creation.annulus(1.25, 2.0, 0.7, sections=32)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        p, n, _, _ = _anchors(m.vertices, m.faces, m.vertex_normals, 0.25, 0.2)
        self.assertGreater(np.linalg.norm(p[:, [0, 2]], axis=1).min(), 1.2)
        self.assertGreater((abs(n[:, 1]) > 0.7).sum(), 30)

    def test_real_glb_is_unaffected_by_existing_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.glb"
            trimesh.creation.icosphere(subdivisions=2).export(source)
            (Path(folder) / "plan.json").write_text("not a valid plan")
            result = build(source, folder, 4)
            self.assertEqual(
                result["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertGreater(min(result["silhouette_iou"].values()), 0.90)
            self.assertGreater(result["posts"], 1000)
