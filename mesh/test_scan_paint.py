"""The source view supplies only markings on registered stitch positions."""

import unittest
from unittest.mock import patch

import numpy as np

from .core import piece, validate
from .scan_paint import apply


def _plan():
    return {
        "gauge": [0.36, 0.32],
        "pieces": [],
        "joins": [],
        "palette": {
            "fur": "#ea7a31",
            "dark": "#60341e",
            "cream": "#ffe9cc",
            "teal": "#137f80",
            "yellow": "#ffda74",
            "blush": "#fc9489",
        },
    }


def _run(plan, rgba):
    with patch("PIL.Image.open") as source:
        source.return_value.__enter__.return_value.convert.return_value = rgba
        apply(plan, "concept.png", lambda pts: pts[:, :2])


class ScanPaintTests(unittest.TestCase):
    def test_mask_continues_under_eyes_without_painting_back(self):
        plan = _plan()
        head = piece(plan, "Head", "Head", [6, 12], "fur")
        xs = [18, 36, 52, 72, 88, 112]
        head["surface_cm"] = [
            [[x, 15, 1] for x in xs],
            [[x, 50, 1] for x in xs] + [[x, 50, -1] for x in xs[::-1]],
        ]
        image = np.full((100, 128, 4), [234, 122, 49, 255], dtype=np.uint8)
        image[26:75, 8:105] = [255, 233, 204, 255]
        image[40:60, 28:45] = [8, 6, 3, 255]
        image[35:65, 64:80] = [252, 148, 137, 255]
        _run(plan, image)
        self.assertEqual(validate(plan), 18)
        colors = head["rows"][1]["colors"]
        self.assertEqual(colors[:2], ["cream", "cream"])
        self.assertIn("blush", colors)
        self.assertEqual(colors[6:], ["fur"] * 6)

    def test_stripes_follow_the_tab_even_on_reversed_rows(self):
        plan = _plan()
        tab = piece(
            plan, "Scarf End", "Tab", [6] + [5] * 8, "teal", kind="strip", group="wear"
        )
        tab["surface_cm"] = [
            [[30 + 8 * x, 10 + 10 * i, 1] for x in range(len(row["colors"]))][
                :: -1 if i % 2 else 1
            ]
            for i, row in enumerate(tab["rows"])
        ]
        image = np.full((100, 128, 4), [16, 126, 125, 255], dtype=np.uint8)
        for y in (30, 60):
            image[y - 5 : y + 5, 25:66] = [255, 218, 116, 255]
        _run(plan, image)
        validate(plan)
        for i, row in enumerate(tab["rows"]):
            self.assertEqual(set(row["colors"]), {"yellow" if i in (2, 5) else "teal"})

    def test_concentric_sole_does_not_paint_hidden_rounds(self):
        plan = _plan()
        foot = piece(plan, "Foot R", "Foot", [6, 12, 18, 12], "fur")
        foot["surface_cm"] = []
        for z, radius, row in zip([4, 3, 2, 1], [6, 12, 32, 10], foot["rows"]):
            theta = np.arange(len(row["colors"])) * (2 * np.pi / len(row["colors"]))
            x = 60 + radius * np.cos(theta)
            y = 60 + radius * np.sin(theta)
            foot["surface_cm"].append(np.c_[x, y, np.full(len(x), z)].tolist())
        image = np.full((120, 120, 4), [96, 52, 30, 255], dtype=np.uint8)
        image[40:80, 40:80] = [255, 233, 204, 255]
        _run(plan, image)
        validate(plan)
        self.assertEqual(
            [set(row["colors"]) for row in foot["rows"]],
            [{"cream"}, {"cream"}, {"dark"}, {"fur"}],
        )

    def test_forepaw_occlusion_does_not_dye_the_shoulder(self):
        plan = _plan()
        arm = piece(plan, "Arm L", "Arm", [6, 6, 6], "fur")
        arm["surface_cm"] = [
            [[x, 20, 3] for x in range(30, 60, 5)],
            [[x, 32, 2] for x in range(30, 60, 5)],
            [[x, y, 1] for x, y in zip(range(30, 60, 5), [40, 40, 40, 70, 70, 70])],
        ]
        image = np.full((96, 96, 4), [234, 122, 49, 255], dtype=np.uint8)
        image[:50] = [96, 52, 30, 255]
        _run(plan, image)
        self.assertEqual(
            [set(row["colors"]) for row in arm["rows"]],
            [{"dark"}, {"dark"}, {"fur"}],
        )

    def test_transparent_background_and_offscreen_geometry(self):
        plan = _plan()
        ear = piece(plan, "Ear R", "Ear", [6, 6], "fur")
        ear["surface_cm"] = [[[x - 1, 2, 1] for x in range(6)]] * 2
        _run(plan, np.zeros((32, 30, 4), dtype=np.uint8))
        self.assertTrue(all(set(r["colors"]) == {"fur"} for r in ear["rows"]))
