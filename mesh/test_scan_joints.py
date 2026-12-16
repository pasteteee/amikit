"""Regression tests for seam placement, independent of specific toy files."""

import copy
import unittest

import numpy as np

from .loft import attach
from .scan_joints import _arm, _cycle, _raise_low_shoulders, _rounded, refine


def circle(n, radius, y, z=0):
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    return np.column_stack([radius * np.sin(a), np.full(n, y), z - radius * np.cos(a)])


def tube(n, x, y, z, count, radius):
    rings = []
    for j in range(n):
        ring = circle(count, radius, z - 0.35 * j)
        rings.append(ring[:, [0, 2, 1]] + [x, y, 0])
    return rings


def part(name, rings):
    return {
        "name": name,
        "kind": "closed",
        "surface_cm": [x.tolist() for x in rings],
        "rows": [{"colors": ["fur"] * len(r)} for r in rings],
        "y": [float(np.mean(r[:, 1])) for r in rings],
    }


def seated():
    body = part(
        "Body",
        [
            circle(k, k * 0.4 / (2 * np.pi), i * 0.35)
            for i, k in enumerate(
                [6, 12, 18, 24, 30, 36, 40, 40, 36, 30, 24, 18, 12, 6]
            )
        ],
    )
    head = part(
        "Head",
        [
            circle(k, k * 0.4 / (2 * np.pi), 3.2 + 0.2 * i, 1.6)
            for i, k in enumerate(
                [6, 12, 18, 24, 30, 36, 42, 46, 42, 36, 30, 24, 18, 12, 6]
            )
        ],
    )
    ears = [part("Ear " + side, [circle(6, 0.3, 6.2, 1.6)]) for side in "LR"]
    legs = [
        part("Foot " + side, tube(12, sign * 2.1, 1.15, 4.0, 18, 1.1))
        for sign, side in zip((-1, 1), "LR", strict=True)
    ]
    arms = [
        part("Arm " + side, tube(7, sign * 2.3, 2.65, 3.5, 10, 0.62))
        for sign, side in zip((-1, 1), "LR", strict=True)
    ]
    scarf = part("Scarf", [circle(32, 2, 3.4 + 0.3 * i) for i in range(5)])
    scarf["kind"] = "strip"
    return {
        "pieces": [body, head, *ears, *legs, *arms, scarf],
        "gauge": [0.4, 0.4],
        "joins": [
            {
                "mode": "GLUE",
                "pairs": [[["Body", 12, 1], ["Head", 7, 1]]],
                "note": "neck",
                "preview": False,
            }
        ],
    }


class JointTests(unittest.TestCase):
    def test_stale_wrist_tack_requires_a_sewn_shoulder_to_drop(self):
        for shoulder in ("full", "partial", "preview", "absent"):
            with self.subTest(shoulder=shoulder):
                plan = seated()
                parts = {p["name"]: p for p in plan["pieces"]}
                arm, leg = parts["Arm L"], parts["Foot L"]
                if shoulder != "absent":
                    attach(
                        plan,
                        arm,
                        parts["Body"],
                        "shoulder",
                        indices=[0] if shoulder == "partial" else None,
                    )
                    plan["joins"][-1]["preview"] = shoulder == "preview"
                attach(plan, arm, leg, "wrist", source=0, indices=[0], mode="GLUE")
                leg["surface_cm"] = (
                    np.asarray(leg["surface_cm"]) + [0, 0, 10]
                ).tolist()
                _arm(plan, parts, "L", None)
                notes = [edge["note"] for edge in plan["joins"]]
                self.assertEqual("wrist" in notes, shoulder != "full")
                self.assertEqual("shoulder" in notes, shoulder != "absent")

    def test_low_shoulders_raise_both_arms_without_changing_girth(self):
        plan = seated()
        plan["pieces"] = [p for p in plan["pieces"] if p["name"] != "Scarf"]
        arms = [p for p in plan["pieces"] if p["name"].startswith("Arm ")]
        for arm in arms:
            for i, row in enumerate(arm["surface_cm"]):
                arm["surface_cm"][i] = (
                    np.asarray(row) + [0, -1.1 + 0.05 * i, 0]
                ).tolist()
            arm["target_counts"] = [len(row) for row in arm["surface_cm"]]
        originals = copy.deepcopy(plan["pieces"])
        _raise_low_shoulders(plan)
        self.assertEqual(len(arms[0]["rows"]), len(arms[1]["rows"]))
        for old, new in zip(originals, plan["pieces"], strict=True):
            if new["name"].startswith("Arm "):
                self.assertEqual(len(new["target_counts"]), len(new["rows"]))
                self.assertEqual(len(new["surface_cm"]), len(new["rows"]))
                self.assertEqual(
                    max(map(len, new["surface_cm"])), max(map(len, old["surface_cm"]))
                )
                self.assertGreater(new["y"][-1] - new["y"][0], 1)
                self.assertTrue(
                    any(
                        e["mode"] == "SEW"
                        and e["pairs"][0][0][:2] == [new["name"], len(new["rows"])]
                        for e in plan["joins"]
                    )
                )
            else:
                self.assertEqual(old, new)

    def test_low_shoulders_clear_the_scarf_band(self):
        plan = seated()
        pieces = {p["name"]: p for p in plan["pieces"]}
        scarf = copy.deepcopy(pieces["Scarf"])
        lower = np.vstack(scarf["surface_cm"])[:, 1].min()
        arms = [pieces["Arm " + side] for side in "LR"]
        for arm in arms:
            rings = [np.asarray(row) - [0, 1.3, 0] for row in arm["surface_cm"]]
            arm.update(part(arm["name"], rings))
        _raise_low_shoulders(plan)
        self.assertEqual(scarf, pieces["Scarf"])
        w, h = plan["gauge"]
        for arm in arms:
            self.assertGreater(arm["y"][-1] - arm["y"][0], h)
            self.assertLess(np.vstack(arm["surface_cm"])[:, 1].max(), lower - w)

    def test_low_shoulders_leave_embroidery_references_untouched(self):
        plan = seated()
        plan["embroidery"] = [{"refs": [["Arm L", 5, 3], ["Arm L", 6, 4]]}]
        original = copy.deepcopy(plan)
        self.assertEqual(_raise_low_shoulders(plan), original)

    def test_bending_wrist_preserves_round_palm_and_shoulder_rim(self):
        arm = tube(10, -2.4, 2.8, 4.1, 12, 0.72)
        for i, row in enumerate(arm):
            row[:, 0] += 1.3 * (1 - i / 9) ** 2
            row[:, 1] += i * 0.18
        body = [circle(36, 2.2, y) for y in np.linspace(0, 5, 20)]
        bent = _rounded(arm, body, 0.4)
        np.testing.assert_allclose(bent[-1], arm[-1])
        for ring in bent[:5]:
            axes = np.linalg.svd(ring - ring.mean(0), compute_uv=False)
            self.assertGreater(axes[1] / axes[0], 0.9)
            self.assertLess(axes[2] / axes[0], 0.1)

    def test_cycle_handles_unequal_rounds_and_reversed_markers(self):
        a = circle(24, 2, 0)
        b = np.roll(circle(28, 2, 0)[::-1], 5, axis=0)
        i, j = _cycle(a, b)
        self.assertEqual(len(set(i)), 24)
        self.assertEqual(len(set(j)), 24)
        self.assertEqual(sum((j - np.roll(j, -1)) % 28), 28)
        self.assertLess(np.max(np.linalg.norm(a[i] - b[j], axis=1)), 0.5)

    def test_seating_centres_neck_and_preserves_stitch_counts(self):
        plan = seated()
        before = [[len(r) for r in p["surface_cm"]] for p in plan["pieces"]]
        self.assertIs(refine(plan), plan)
        pieces = {p["name"]: p for p in plan["pieces"]}
        for key in ("Head", "Ear L", "Ear R"):
            self.assertAlmostEqual(
                np.vstack(pieces[key]["surface_cm"])[:, 2].mean(), 0.0, places=4
            )
        self.assertEqual(
            before, [[len(r) for r in p["surface_cm"]] for p in plan["pieces"]]
        )
        neck = plan["joins"][0]["pairs"]
        self.assertGreaterEqual(len(neck), 16)
        self.assertEqual(len({r for _, (_, r, _) in neck}), 1)
        self.assertEqual(len({tuple(b) for _, b in neck}), len(neck))

    def test_leg_tacks_face_inward_and_wrist_stays_on_own_side(self):
        plan = refine(seated())
        for side, toward in (("L", 1), ("R", -1)):
            pairs = next(
                j["pairs"]
                for j in plan["joins"]
                if j["pairs"][0][0][0] == "Foot " + side
            )
            self.assertGreaterEqual(len(pairs), 6)
            self.assertEqual(len({tuple(a) for a, _ in pairs}), len(pairs))
            self.assertEqual(len({tuple(b) for _, b in pairs}), len(pairs))
            self.assertTrue(all((a[2] - 9.5) * toward < 0 for a, _ in pairs))
            self.assertTrue(all(a[1] < 12 for a, _ in pairs))
            hand = [
                b for j in plan["joins"] for a, b in j["pairs"] if a[0] == "Arm " + side
            ]
            self.assertEqual({b[0] for b in hand}, {"Body", "Foot " + side})

    def test_scarf_ties_are_preview_only(self):
        plan = refine(seated())
        ties = [j for j in plan["joins"] if j["pairs"][0][0][0] == "Scarf"]
        self.assertEqual(len(ties), 1)
        self.assertTrue(ties[0]["preview"])
        self.assertEqual(len(ties[0]["pairs"]), 2)
        for a, b in ties[0]["pairs"]:
            self.assertEqual(a[:2], b[:2])
            self.assertEqual((a[2], b[2]), (1, 32))
