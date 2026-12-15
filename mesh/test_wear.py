"""Check the garment dimensions, removable fit and permanent trim seams."""

import unittest

import numpy as np

if __package__:
    from .core import piece, validate
    from .wear import add_wear
else:
    from core import piece, validate
    from wear import add_wear


def _dress(panda, scale=1.0):
    plan = {
        "gauge": [0.5, 0.43],
        "palette": {"fur": "#ffa845"},
        "pieces": [],
        "joins": [],
        "finish": [],
    }
    counts = [6, 12, 18, 24, 30, 36, 40, 42, 44, 46, 46, 46, 46, 46, 46, 46]
    host = piece(plan, "Head" if panda else "Body", "Основа", counts, "fur")
    host["y"] = np.linspace(13, 7, len(counts)).tolist()
    if not panda:
        host["y"].reverse()
    theta, levels = np.meshgrid(
        np.linspace(0, 2 * np.pi, 96, endpoint=False), np.linspace(-0.75, 0.75, 10)
    )
    x = 3.5 * np.cos(theta.ravel())
    z = 3.2 * np.sin(theta.ravel())
    y = 11.5 + levels.ravel() - x * 0.18 if panda else 9 + levels.ravel()
    garment = np.column_stack((scale * x, y, scale * z))
    if not panda:
        tail = np.column_stack((np.full(70, 2), np.linspace(6, 8, 70), np.full(70, 3)))
        garment = np.vstack((garment, tail))
    xyz = np.vstack((garment, [[-2, 12.5, -2], [2, 13.8, 2]]))
    labels = np.array([200] * len(garment) + [201] * 2)
    add_wear(plan, xyz, labels, panda)
    validate(plan)
    return plan


class WearTests(unittest.TestCase):
    def test_strip_has_a_knot_allowance_and_two_free_ends(self):
        plan = _dress(False)
        body, scarf = plan["pieces"]
        self.assertEqual(scarf["kind"], "strip")
        rows = scarf["rows"]
        length = len(rows[1]["ops"])
        self.assertEqual(len(rows[0]["ops"]), length + 1)
        self.assertTrue(all(len(r["ops"]) == length for r in rows[1:]))
        (pose,) = plan["joins"]
        self.assertTrue(pose["preview"])
        self.assertIn("справа", plan["finish"][0])
        placements = []
        for (_, r, s), (host, br, _) in pose["pairs"]:
            self.assertEqual(host, body["name"])
            self.assertGreater(length, len(body["rows"][br - 1]["colors"]))
            placements.append(s if r % 2 == 0 else length + 1 - s)
        self.assertEqual(placements[::2], placements[1::2])
        self.assertGreater(min(placements), 3)
        self.assertGreater(length - max(placements), 3)

    def test_beret_retains_its_trim_when_removed(self):
        plan = _dress(True)
        hat = plan["pieces"][1]
        self.assertFalse(hat["stuff"])
        self.assertEqual(hat["kind"], "open")
        self.assertTrue(all(p["group"] == "wear" for p in plan["pieces"][1:]))
        counts = [len(row["colors"]) for row in hat["rows"]]
        self.assertLess(counts[-1], max(counts))
        self.assertEqual(counts[-1], counts[-2])
        self.assertGreater(sum(r["colors"].count("pip") for r in hat["rows"]), 0)
        trim = set()
        for seam in plan["joins"]:
            if seam["preview"]:
                continue
            for a, b in seam["pairs"]:
                trim.add(a[0])
                self.assertEqual(b[0], "Beret")
                self.assertNotEqual(hat["rows"][b[1] - 1]["colors"][b[2] - 1], "pip")
        self.assertEqual(trim, {"Stem", *(f"Leaf {i}" for i in range(1, 6))})
        self.assertIn("вправо", plan["finish"][0])

    def test_wider_crown_uses_more_stitches(self):
        def peak(scale):
            hat = _dress(True, scale)["pieces"][1]
            return max(len(r["colors"]) for r in hat["rows"])

        self.assertGreater(peak(1.2), peak(0.8))

    def test_no_garment_label(self):
        plan = {"pieces": []}
        add_wear(plan, np.zeros((5, 3)), np.ones(5), False)
        self.assertEqual(plan, {"pieces": []})


if __name__ == "__main__":
    unittest.main()
