"""Rigid-frame diagnostics and conservative repeat checks."""

import unittest
from copy import deepcopy

import numpy as np

from .scan_feedback import _frame, _views, compare_eyes, fit_eyes, measure


class FeedbackTests(unittest.TestCase):
    def test_orientation(self):
        points = {
            "Body": [np.array([[0.0, i, 0.0]]) for i in range(6)],
            "Foot L": [np.array([[-1.0, 0, 2]])],
            "Foot R": [np.array([[1.0, 0, 2]])],
        }
        rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        moved = {k: [row @ rotation + 7 for row in rows] for k, rows in points.items()}
        for key in points:
            np.testing.assert_allclose(_frame(points)[key], _frame(moved)[key])

    def test_view_scores(self):
        xyz = np.array([[2.0, 1, 4], [1.0, 1, 1], [3.0, 2, 3]])
        scores = _views(xyz, xyz, 0.4)
        self.assertEqual(len(scores), 10)
        self.assertEqual(min(scores.values()), 1.0)
        self.assertLess(_views(xyz, xyz + [0.5, 0, 0], 0.4)["0"], 1.0)

    def test_no_automatic_acceptance_of_moving_geometry(self):
        old = {
            "capture": {"settled": True},
            "pose": {
                "eye_height_delta_mm": 3,
                "eye_pair_rms_mm": 2,
                "eye_spacing_delta_mm": 0,
                "nose_drop_delta_mm": -1,
                "wrist_L_mm": 1,
                "wrist_R_mm": 1,
                "foot_L_deg": 4,
                "foot_R_deg": 4,
                "pitch_delta_deg": 2,
                "projected_stitch_iou": {"0": 0.95},
                "colours": {"view_iou": {"0": 0.75}},
            },
        }
        candidate = deepcopy(old)
        candidate["pose"]["eye_height_delta_mm"] = 1
        self.assertTrue(compare_eyes(old, candidate))
        shifted = deepcopy(candidate)
        shifted["pose"]["colours"]["view_iou"]["0"] = 0.6
        self.assertFalse(compare_eyes(old, shifted))
        for metric in (
            "eye_pair_rms_mm",
            "eye_spacing_delta_mm",
            "nose_drop_delta_mm",
            "wrist_L_mm",
            "wrist_R_mm",
            "foot_L_deg",
            "foot_R_deg",
        ):
            with self.subTest(metric=metric):
                regression = deepcopy(candidate)
                regression["pose"][metric] = -10
                self.assertFalse(compare_eyes(old, regression))
                del regression["pose"][metric]
                self.assertFalse(compare_eyes(old, regression))
        incomplete = deepcopy(candidate)
        incomplete["pose"]["projected_stitch_iou"] = {}
        self.assertFalse(compare_eyes(old, incomplete))
        candidate["capture"]["settled"] = False
        self.assertFalse(compare_eyes(old, candidate))
        candidate["capture"]["settled"] = True
        candidate["pose"]["projected_stitch_iou"]["0"] = 0.8
        self.assertFalse(compare_eyes(old, candidate))

    def test_adjustment_retains_reference_and_is_not_in_place(self):
        body = [[[0.0, i, 0.0]] for i in range(5)]
        head = [
            [[-1.0, i, 1.0], [1.0, i, 1.0], [-1.0, i, -1.0], [1.0, i, -1.0]]
            for i in (4.6, 5.0, 5.4)
        ]
        model = {
            "Body": body,
            "Foot L": [[[-1.0, 0, i]] for i in range(1, 4)],
            "Foot R": [[[1.0, 0, i]] for i in range(1, 4)],
            "Arm L": [[[-1.0, 3, 1]]],
            "Arm R": [[[1.0, 3, 1]]],
            "Head": head,
        }
        ids = {}
        cloud = {}
        for name, rings in model.items():
            ids[name] = []
            for row in rings:
                nums = []
                for v in row:
                    k = len(cloud)
                    nums.append(k)
                    point = np.asarray(v)
                    if name == "Head" and v[0] < 0 and v[2] > 0:
                        point = point + [0, 0.4, 0]
                    cloud[str(k)] = (point * 0.5 * 1.305 / 0.4).tolist()
                ids[name].append(nums)
        plan = {
            "eyes": {"mm": 9, "refs": [["Head", 2, 1], ["Head", 2, 2]]},
            "gauge": [0.4, 0.4],
            "pieces": [{"name": k, "surface_cm": v} for k, v in model.items()],
        }
        trial = fit_eyes(plan, cloud, ids)
        self.assertEqual(trial["scan"]["eye_target_refs"], plan["eyes"]["refs"])
        self.assertEqual(trial["eyes"]["refs"][0][1], 1)
        self.assertEqual(plan["eyes"]["refs"][0][1], 2)
        # A repeated calibration must keep aiming at the original landmarks.
        self.assertIsNone(fit_eyes(trial, cloud, ids))
        before = measure(plan, cloud, ids)
        after = measure(trial, cloud, ids)
        self.assertLess(after["eye_pair_rms_mm"], before["eye_pair_rms_mm"])
        self.assertEqual(after["eye_spacing_delta_mm"], 0)

        # Independently rotate and translate the reference, leaving the site
        # unchanged. Physical anchors must match, but xy_cm stays in model space.
        rotated = deepcopy(plan)
        rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        for piece in rotated["pieces"]:
            piece["surface_cm"] = [
                (np.asarray(row) @ rotation + 7).tolist() for row in piece["surface_cm"]
            ]
        adjusted = fit_eyes(rotated, cloud, ids)
        self.assertEqual(adjusted["eyes"]["refs"], trial["eyes"]["refs"])
        np.testing.assert_allclose(adjusted["eyes"]["xy_cm"], [[2.4, 6], [2, 8]])
        self.assertEqual(
            measure(adjusted, cloud, ids)["eye_pair_rms_mm"], after["eye_pair_rms_mm"]
        )
