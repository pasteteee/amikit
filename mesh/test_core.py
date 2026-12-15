"""Local invariants, independent of the external editor and supplied assets."""

import unittest
from copy import deepcopy

import numpy as np

from .core import join, paint, piece, round_ops, validate
from .surface import optimize
from .verify import numbering


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "palette": {"a": "#112233", "b": "#ffffff"},
            "gauge": [0.5, 0.445],
            "pieces": [],
            "joins": [],
        }
        self.body = piece(
            self.plan, "Body", "Корпус", [6, 12, 18, 12, 6], "a", kind="closed"
        )

    def test_all_even_changes(self):
        for before in range(6, 110, 2):
            for after in range(max(6, before - 6), before + 7, 2):
                for phase in (0, 1):
                    ops = round_ops(before, after, phase)
                    self.assertEqual(len(ops) + ops.count("inc"), after)
                    self.assertEqual(len(ops) + ops.count("dec"), before)
                    self.assertEqual(ops, ops[::-1])
        with self.assertRaises(ValueError):
            round_ops(6, 13, 0)

    def test_optimise_closure(self):
        ns = optimize([5, 14, 19, 24, 25, 21, 15, 5])
        self.assertEqual((ns[0], ns[-1]), (6, 6))
        self.assertLessEqual(max(abs(np.diff(ns))), 6)
        self.assertTrue(all(n % 2 == 0 for n in ns))

    def test_increase_atomic(self):
        row = self.body["rows"][1]
        row["colors"][1] = "b"
        with self.assertRaises(ValueError):
            validate(self.plan)
        paint(row, row["colors"])
        self.assertEqual(validate(self.plan), 54)

    def test_rejects_wrong_consumption_and_orphan_refs(self):
        plan = deepcopy(self.plan)
        plan["pieces"][0]["rows"][2]["ops"][0] = "dec"
        with self.assertRaises(ValueError):
            validate(plan)
        self.plan["embroidery"] = [
            {"color": "a", "refs": [["Body", 1, 7], ["Body", 1, 1]]}
        ]
        with self.assertRaises(ValueError):
            validate(self.plan)

    def test_removable_and_numbering(self):
        piece(self.plan, "Patch", "Знак", [6], "a")
        piece(self.plan, "Strip", "Лента", [5, 4, 4], "a", kind="strip", group="wear")
        join(self.plan, "GLUE", [[["Strip", 2, 1], ["Body", 2, 1]]], "", preview=True)
        self.assertEqual(validate(self.plan), 73)
        rows = numbering(self.plan)
        self.assertEqual(rows["Patch"][0][0], 56)
        self.assertEqual(rows["Strip"][-1][-1], 75)
        self.plan["joins"][0]["preview"] = False
        with self.assertRaises(ValueError):
            validate(self.plan)
