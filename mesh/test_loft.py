"""Exercise a complete multi-part pattern and independent garment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .api import subset, write
from .core import validate
from .ears import winding
from .fox import build
from .loft import proxy


class LoftTests(unittest.TestCase):
    def test_multipart(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            path = folder / "guide.png"
            Image.new("RGB", (1254, 1254), (244, 140, 32)).save(path)
            plan = build(path)
            write(plan, folder)
            proxy(plan, folder / "source.glb")
            self.assertEqual((folder / "source.glb").read_bytes()[:4], b"glTF")
            wear = subset(plan, True)
            self.assertEqual(len(wear["pieces"]), 2)
            pins = [s for s in plan["joins"] if s.get("preview")]
            self.assertGreater(sum(len(s["pairs"]) for s in pins), 20)
            self.assertEqual({s["pairs"][0][1][0] for s in pins}, {"Body"})
            for motif in plan["embroidery"]:
                if motif["feature"] == "satin_pad":
                    self.assertTrue(all(r <= 10 for _, r, _ in motif["refs"]))
            self.assertEqual(
                validate(plan), validate(wear) + validate(subset(plan, False))
            )
            self.assertNotIn(
                "# Body", (folder / "wear.yarnify.txt").read_text(encoding="utf8")
            )
            self.assertEqual(
                len([s for s in plan["embroidery"] if s["feature"] == "satin_pad"]), 8
            )
            positions = {}
            for p in plan["pieces"]:
                positions[p["name"]] = list(map(np.asarray, p["surface_cm"]))
                for row, r in zip(p["rows"], positions[p["name"]], strict=True):
                    self.assertEqual(len(row["colors"]), len(r))
                    self.assertTrue(np.isfinite(r).all())
            for report in winding(positions, plan).values():
                self.assertFalse(report["possible_reversals"])
                self.assertFalse(report["degenerate_rounds"])
