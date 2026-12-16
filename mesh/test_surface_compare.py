import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .surface_compare import compare_editor
from .verify import numbering


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.points = self.folder / "check.pts.json"
        pieces = {
            "Body": [[[0.0, i, 0.0]] for i in range(5)],
            "Foot L": [[[-1.0, 0.0, 2.0]]],
            "Foot R": [[[1.0, 0.0, 2.0]]],
            "Head": [[[0.6, 5.0, 1.0]]],
            "Scarf": [[[0.5, 3.0, 1.0], [0.5, 3.0, -1.0]]] * 3,
        }
        self.plan = {
            "gauge": [0.4, 0.4],
            "source_sha256": "a" * 64,
            "pieces": [
                {
                    "name": k,
                    "kind": "strip" if k == "Scarf" else "closed",
                    "rows": [{"colors": ["a"] * len(r)} for r in rows],
                }
                for k, rows in pieces.items()
            ],
        }
        self.xyz = np.vstack([np.vstack(r) for r in pieces.values()])
        rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        self.cloud = {}
        for k, rows in numbering(self.plan).items():
            for ids, xyz in zip(rows, pieces[k], strict=True):
                for n in ids[: -len(xyz)]:
                    self.cloud[str(n)] = [99.0, 99.0, 99.0]
                for n, p in zip(ids[-len(xyz) :], xyz, strict=True):
                    self.cloud[str(n)] = (
                        (np.asarray(p) @ rotation + 9) * (0.5 * 1.305 / 0.4)
                    ).tolist()
        self.points.write_text(json.dumps(self.cloud), encoding="utf8")
        (self.folder / "plan.json").write_text(json.dumps(self.plan), encoding="utf8")
        (self.folder / "target.json").write_text(
            json.dumps({"source_sha256": "a" * 64}), encoding="utf8"
        )
        self.radius = 0.5 * np.hypot(0.4, 0.4)
        np.savez(
            self.folder / "target.npz", centers=self.xyz + 7, radius_cm=self.radius
        )

    def test_orient_site_once_and_exclude_turning_chains(self):
        result = compare_editor(self.folder, self.points)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["bounds_mm"]["delta"], [0.0, 0.0, 0.0])
        self.assertEqual(len(result["views"]), 10)
        self.assertGreater(result["min_iou"], 0.99)
        for view in result["views"].values():
            self.assertAlmostEqual(
                view["iou"], view["intersection_px"] / view["union_px"], places=5
            )

    def test_no_refitting_target_axis_or_size(self):
        np.savez(
            self.folder / "target.npz",
            yarn_xyz=self.xyz * [1.0, 1.0, 2.0],
            radius_cm=self.radius,
        )
        result = compare_editor(self.folder, self.points)
        self.assertEqual(result["bounds_mm"]["delta"], [0.0, 0.0, -30.0])
        self.assertLess(result["silhouette_iou"]["90"], 0.8)
        self.assertGreater(result["silhouette_iou"]["0"], 0.99)
        np.savez(
            self.folder / "target.npz",
            yarn_xyz=self.xyz[:, [2, 1, 0]],
            radius_cm=self.radius,
        )
        self.assertLess(compare_editor(self.folder, self.points)["min_iou"], 0.8)

    def test_reject_mismatched_source_and_missing_stitches(self):
        (self.folder / "target.json").write_text(
            json.dumps({"source_sha256": "b" * 64}), encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "hashes"):
            compare_editor(self.folder, self.points)
        (self.folder / "target.json").write_text(
            json.dumps({"source_sha256": "a" * 64}), encoding="utf8"
        )
        self.cloud.pop(next(iter(self.cloud)))
        self.points.write_text(json.dumps(self.cloud), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "IDs"):
            compare_editor(self.folder, self.points)
