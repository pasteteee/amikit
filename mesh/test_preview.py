"""Check simulated point order, stale patterns and GLB export without a browser."""

import json
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .chart import chart
from .core import piece
from .export import yarnify
from .model import generate
from .verify import audit, check, numbering


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "palette": {"ink": "#342323", "fur": "#dd9944"},
            "pieces": [],
            "gauge": [0.5, 0.445],
            "title": "Test & chart",
            "joins": [],
            "eyes": {"refs": [["Body", 2, 3], ["Body", 2, 4]], "mm": 6},
        }
        body = piece(self.plan, "Body", "Туловище", [6, 6, 6], "fur", "closed")
        body.update(y=[0, 1, 2], target_counts=[6, 6, 6])
        indices = numbering(self.plan)["Body"]
        self.points = {}
        for r, row in enumerate(indices):
            for j, i in enumerate(row):
                a = 2 * np.pi * ((j + 0.5) / len(row) - 0.5)
                self.points[str(i)] = [float(-np.sin(a)), r, float(np.cos(a))]

    def test_chain_first_starts_at_zero(self):
        plan = {"pieces": [], "eyes": None}
        piece(plan, "Scarf", "Шарф", [5, 4, 4], "ink", "strip")
        self.assertEqual(
            numbering(plan)["Scarf"],
            [list(range(5)), list(range(5, 9)), list(range(9, 14))],
        )
        points = {str(i): [i, 0, 0] for i in range(14)}
        self.assertEqual(audit(plan, points), {"stitches": 14, "pieces": 1})
        points["14"] = points.pop("0")
        with self.assertRaisesRegex(ValueError, "missing"):
            audit(plan, points)

    def test_rendered_ids_and_chart(self):
        result = audit(self.plan, self.points)
        self.assertEqual(result["stitches"], 18)
        self.assertEqual(result["eye_level_difference_mm"], 0)
        root = ET.fromstring(chart(self.plan))
        self.assertEqual(len(root.findall(".//{*}circle")), 2)
        self.assertEqual(len(root.findall(".//{*}rect")), 19)
        self.points["99"] = self.points.pop("18")
        with self.assertRaisesRegex(ValueError, "missing"):
            audit(self.plan, self.points)

    def test_capture_from_different_pattern_with_same_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, data in (
                ("plan.json", json.dumps(self.plan)),
                ("full.yarnify.txt", yarnify(self.plan)),
                ("check.pts.json", json.dumps(self.points)),
                ("check.capture.json", json.dumps({"patternSha256": "0" * 64})),
            ):
                (folder / name).write_text(data, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "different pattern"):
                check(folder, folder / "check", existing=True)

    def test_glb_and_stale_pattern(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pattern = folder / "full.yarnify.txt"
            pattern.write_text(yarnify(self.plan), encoding="utf8")
            (folder / "plan.json").write_text(json.dumps(self.plan), encoding="utf8")
            pts = folder / "points.json"
            pts.write_text(json.dumps(self.points), encoding="utf8")
            dest = folder / "model.glb"
            generate(folder, pts, dest)
            data = dest.read_bytes()
            magic, version, size, n, kind = struct.unpack_from("<4sIII4s", data)
            self.assertEqual(
                (magic, version, size, kind), (b"glTF", 2, len(data), b"JSON")
            )
            doc = json.loads(data[20 : 20 + n])
            self.assertEqual(len(doc["nodes"]), 3)
            pattern.write_text("# Wrong", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                generate(folder, pts, dest)
