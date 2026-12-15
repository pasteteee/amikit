"""Physical-scale comparisons, independent of the editor and sample assets."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from .model import UNITS_PER_CM, Model
from .silhouette import _iou, _profiles, _zones, compare


def box(width, height, depth):
    return np.array(list(product([0, width], [0, height], [0, depth])), dtype=float)


class SilhouetteTests(unittest.TestCase):
    def test_translation_and_physical_scale(self):
        xyz = box(4, 8, 2)
        _, source = _profiles(xyz)
        _, shifted = _profiles(xyz + [7, -5, 14])
        _, wider = _profiles(box(8, 8, 2))
        _, taller = _profiles(box(4, 16, 2))
        for a, b, c in zip(source, shifted, taller):
            self.assertEqual(_iou(a, b), 1)
            self.assertEqual(_iou(a, c), 0.5)
        self.assertEqual(_iou(source[0], wider[0]), 0.5)
        self.assertEqual(_iou(source[1], wider[1]), 1)

    def test_intersection_respects_off_axis_features(self):
        a = np.array([[-2.0, 0.0], [-1.0, 1.0]])
        b = np.array([[0.0, 2.0], [-1.0, 1.0]])
        self.assertAlmostEqual(_iou(a, b), 1 / 3, places=5)

    def test_diagonals_detect_mirrored_shape(self):
        cloud = np.array([[x, y, x / 2] for x, y in product([-2, 2], [0, 8])])
        _, source = _profiles(cloud)
        _, mirror = _profiles(cloud * [1, 1, -1])
        self.assertEqual(_iou(source[0], mirror[0]), 1)
        self.assertEqual(_iou(source[1], mirror[1]), 1)
        self.assertAlmostEqual(_iou(source[2], mirror[2]), 1 / 3, places=5)
        self.assertAlmostEqual(_iou(source[3], mirror[3]), 1 / 3, places=5)
        band = _zones(source, mirror)[0]
        self.assertGreater(band["views_deg"]["45"]["missing_cm2"], 0)
        self.assertGreater(band["views_deg"]["135"]["extra_cm2"], 0)

    def test_missing_area_above_short_assembly(self):
        _, source = _profiles(box(4, 8, 2))
        _, short = _profiles(box(4, 6, 2))
        zones = _zones(source, short)
        self.assertEqual(len(zones), 4)
        self.assertEqual(zones[0]["mean_difference_cm2"], 0)
        self.assertIsNone(zones[0]["worst_angle_deg"])
        self.assertEqual(zones[-1]["views_deg"]["0"]["missing_cm2"], 8)
        self.assertEqual(zones[-1]["views_deg"]["90"]["missing_cm2"], 4)

    def test_accessories_count_and_svg_is_valid(self):
        assembly = Model()
        xyz = box(4, 8, 2)
        for name, offset in [("Body", 0), ("Hat", 8)]:
            v = (xyz + [0, offset, 0]) * UNITS_PER_CM
            assembly.mesh(
                name, [(v, np.ones_like(v), np.ones_like(v), np.array([[0, 1, 2]]))]
            )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "plan.json").write_text('{"size":8}', encoding="utf-8")
            assembly.write(folder / "model.glb")
            with patch(
                "amikit.mesh.silhouette.surface.load", return_value=(xyz, None, None)
            ) as load:
                report = compare("job.json", folder)
                load.assert_called_once_with("job.json", size=8)
            self.assertEqual(report["model"]["height_cm"], 16)
            self.assertEqual(report["side_iou"], 0.5)
            self.assertEqual(report["angle_45_iou"], 0.5)
            self.assertEqual(report["angle_135_iou"], 0.5)
            self.assertEqual(report["worst_zone_cm"], [8, 16])
            self.assertEqual(
                report["height_zones"][-1]["views_deg"]["0"]["extra_cm2"], 32
            )
            self.assertEqual(
                report, json.loads((folder / "silhouette.json").read_text())
            )
            svg = ElementTree.parse(folder / "silhouette.svg")
            self.assertEqual(len(svg.findall(".//{*}polygon")), 4)
