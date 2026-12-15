"""Independent fixtures for the orthographic row audit."""

import json
import tempfile
import unittest
from pathlib import Path

import trimesh
from PIL import Image

from .scan_audit import audit


def _box(depth):
    rings = [
        [
            [x + 3, y + 5, z * depth / 2 - 2]
            for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        for y in (-2, 2)
    ]
    piece = {
        "name": "Box",
        "kind": "closed",
        "surface_cm": rings,
        "rows": [{"colors": ["a"] * 4} for _ in rings],
    }
    return {"palette": {"a": "#ff00ff"}, "pieces": [piece]}


class ScanAuditTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "input.glb"
        trimesh.creation.box(extents=(1, 2, 1)).export(self.path)

    def run_audit(self, plan):
        data = self.folder / "plan.json"
        data.write_text(json.dumps(plan), encoding="utf8")
        return audit(self.path, data, self.folder)["views"]

    def test_translation_and_scale_are_normalized(self):
        views = self.run_audit(_box(2))
        for item in views.values():
            self.assertEqual(item["iou"], 1.0)
            self.assertEqual(item["only_rows_px"], 0)
        with Image.open(self.folder / "scan-audit.png") as png:
            png.verify()
        saved = json.loads((self.folder / "scan-audit.json").read_text(encoding="utf8"))
        self.assertEqual(saved["views"], views)

    def test_depth_mismatch_is_not_rescaled_away(self):
        views = self.run_audit(_box(1))
        self.assertEqual(views["front"]["iou"], 1.0)
        for name in ("side", "top"):
            self.assertAlmostEqual(views[name]["iou"], 0.5, delta=0.004)
            self.assertGreater(views[name]["only_source_px"], 0)
            self.assertEqual(views[name]["only_rows_px"], 0)

    def test_disconnected_pieces_leave_a_gap(self):
        plan = _box(2)
        plan["pieces"].append(_box(2)["pieces"][0])
        plan["pieces"][1]["name"] = "Other"
        for i, piece in enumerate(plan["pieces"]):
            for ring in piece["surface_cm"]:
                for p in ring:
                    p[0] = (p[0] - 3) * 0.25 + i * 1.5
        views = self.run_audit(plan)
        self.assertAlmostEqual(views["front"]["iou"], 0.5, delta=0.008)
        self.assertEqual(views["side"]["iou"], 1.0)

    def test_missing_surfaces_are_rejected(self):
        plan = _box(2)
        plan["pieces"][0].pop("surface_cm")
        with self.assertRaisesRegex(ValueError, "Box"):
            self.run_audit(plan)
