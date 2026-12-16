import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .scan_materials import apply


class GuideTests(unittest.TestCase):
    def test_guide_assigns_materials_without_changing_shaping(self):
        piece = {
            "name": "Head",
            "kind": "closed",
            "rows": [{"ops": ["sc"] * 6, "colors": ["fur"] * 6} for _ in range(3)],
            "surface_cm": [[[x, y, 2] for x in range(-3, 3)] for y in (2, 3, 4)],
        }
        arm = copy.deepcopy(piece)
        arm["name"] = "Arm R"
        plan = {"size": 8, "scan": {}, "pieces": [piece, arm], "palette": {}}
        guide = {
            "yarn": {"f": ["#cc6622", "рыжий"], "w": ["#ffefcc", "молочный"]},
            "parts": {"default": "f", "Arm": {"base": "f", "end": ["w", 0.25]}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cut.png"
            a = np.zeros((50, 50, 4), dtype=np.uint8)
            a[5:45, 5:45] = [210, 68, 17, 255]
            Image.fromarray(a).save(src)
            before = copy.deepcopy(plan["pieces"])
            apply(plan, guide, src)
            self.assertEqual(piece["rows"][0]["colors"], ["dye_f"] * 6)
            self.assertEqual(arm["rows"][0]["colors"], ["dye_w"] * 6)
            self.assertEqual(arm["rows"][2]["colors"], ["dye_f"] * 6)
            for prev, new in zip(before, plan["pieces"], strict=True):
                self.assertEqual(prev["surface_cm"], new["surface_cm"])
                self.assertEqual(
                    [r["ops"] for r in prev["rows"]], [r["ops"] for r in new["rows"]]
                )
