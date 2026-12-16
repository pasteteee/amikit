"""Regression tests for automatic, registered photo motifs."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .scan_motif import _clean_cheeks, _match, _pad_spots, _visible, apply


def _tube(name, cx, cy, width, height):
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    return {
        "name": name,
        "kind": "closed",
        "surface_cm": [
            np.column_stack(
                (cx + width * np.sin(t), y + np.zeros_like(t), width * np.cos(t))
            ).tolist()
            for y in np.linspace(cy - height / 2, cy + height / 2, 16)
        ],
        "rows": [
            {"colors": ["old"] * len(t), "ops": ["sc"] * len(t)} for _ in range(16)
        ],
    }


class MotifTests(unittest.TestCase):
    def test_only_unsupported_cheek_flecks_and_false_depth_gaps_change(self):
        dyes = np.array(
            [[153.0, 101.0, 63.0], [234.0, 212.0, 188.0], [42.0, 30.0, 23.0]]
        )

        class Photo:
            mid = (0.0, 1.0, 0.0)
            height = 3.0

            def patch(self, x, y, w, h, n):
                if x == 1:  # Bright eye reflection surrounded by dark hardware
                    return np.array([[65, 65, 65]] * 22 + [[230, 230, 230]] * 3)
                if x == 3:  # A real small cream dot
                    return np.tile(dyes[1], (n * n, 1))
                if x == 5:  # Incomplete coverage at the silhouette
                    return np.array([[155, 110, 75]] * 10 + [[191, 155, 129]] * 6)
                return np.tile(dyes[1], (n * n, 1))

        ids = np.array([0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        xyz = np.column_stack([np.arange(len(ids)), np.zeros((len(ids), 2))])
        visible = np.ones(len(ids), bool)
        visible[10] = False
        xyz[15, 1] = 2
        _clean_cheeks(ids, [xyz], xyz, Photo(), [0.4, 0.4], 1, dyes, visible)
        self.assertEqual(
            ids.tolist(), [0, 0, 0, 1, 0, 0, 0, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0]
        )

    def test_sub_stitch_toes_become_individual_satin_dots(self):
        class Footprint:
            def sample(self, x, y):
                marks = np.hypot(x, y) < 0.48
                for a, b in [(-0.65, 0.58), (0, 0.8), (0.65, 0.58)]:
                    marks |= np.hypot(x - a, y - b) < 0.16
                return np.where(marks[..., None], spot, ground), np.ones_like(marks)

        ground = np.array([238, 230, 220])
        spot = np.array([45, 32, 19])
        foot = _tube("Foot L", 0, 0, 1, 3)
        t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        foot["surface_cm"] = [
            np.column_stack(
                (r * np.cos(t), r * np.sin(t), np.full_like(t, -r))
            ).tolist()
            for r in np.linspace(0.25, 1.5, 16)
        ]
        labels = np.zeros(16 * 32, int)
        stitches = []
        self.assertTrue(
            _pad_spots(Footprint(), foot, ground, spot, labels, 1, [0.4, 0.4], stitches)
        )
        self.assertTrue(np.all(labels[:32] == 1))
        self.assertEqual(len(stitches), 3)
        self.assertEqual(len({tuple(s["refs"][1]) for s in stitches}), 3)
        self.assertTrue(all(s["feature"] == "satin_pad" for s in stitches))

    def test_dye_choice_discounts_shadows(self):
        ref = [[196, 120, 42], [56, 54, 52], [235, 224, 201]]
        px = [[137, 84, 29], [53, 51, 50], [160, 151, 134]]
        self.assertEqual(_match(px, ref).tolist(), [0, 1, 2])

    def test_front_blocks_rear_colour(self):
        xyz = {
            "head": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.2]]),
            "nose": np.array([[0.0, 0.0, 1.0]]),
        }
        result = _visible(xyz, 0.4)
        self.assertEqual(result["head"].tolist(), [False, True])
        self.assertTrue(result["nose"][0])

    def test_bib_is_measured_and_stays_in_front(self):
        plan = {
            "size": 16,
            "gauge": [0.4, 0.4],
            "pieces": [_tube("Head", 0, 12, 4, 8), _tube("Body", 0, 4, 4, 8)],
            "palette": {},
            "scan": {},
        }
        before = copy.deepcopy(plan)
        rgba = np.zeros((280, 280, 4), np.uint8)
        rgba[12:268, 76:204] = [196, 95, 40, 255]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.png"
            Image.fromarray(rgba).save(src)
            self.assertTrue(apply(plan, src))
            self.assertEqual(
                {c for r in plan["pieces"][1]["rows"] for c in r["colors"]}, {"photo0"}
            )
            rgba[156:220, 112:168] = [245, 237, 220, 255]
            Image.fromarray(rgba).save(src)
            self.assertTrue(apply(plan, src))
            row = plan["pieces"][1]["rows"][8]
            self.assertNotEqual(row["colors"][0], "photo0")
            self.assertEqual(row["colors"][16], "photo0")
            for old, new in zip(before["pieces"], plan["pieces"], strict=True):
                self.assertEqual(old["surface_cm"], new["surface_cm"])
                self.assertEqual(
                    [r["ops"] for r in old["rows"]], [r["ops"] for r in new["rows"]]
                )
            Image.fromarray(rgba[:, :, :3]).save(src)
            snapshot = copy.deepcopy(plan)
            self.assertFalse(apply(plan, src))
            self.assertEqual(plan, snapshot)
