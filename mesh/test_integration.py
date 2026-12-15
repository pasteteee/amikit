"""Set FIDELITY_INPUTS to a folder holding both original jobs, meshes and labels."""

import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amikit.mesh import generate

_INPUTS = os.environ.get("FIDELITY_INPUTS")
_ROW = re.compile(r"^(\d+)(?:[-–](\d+))?(?: \[([^\]]+)\])?(?::|\*\* —) (.+)$")
_REF = re.compile(r"#([A-Za-z][ A-Za-z0-9]*):(\d+):(\d+)")
_RU = {"сбн": "sc", "пр": "inc", "уб": "dec", "вп": "ch"}


def _read_rows(text, ru=False):
    """Read the exported instructions, independently expanding row ranges and repeats."""
    parts = {}
    for line in text.splitlines():
        if line.startswith("### " if ru else "# "):
            name = line.split(" ", 1)[1]
            rows = parts.setdefault(name, [])
            continue
        match = _ROW.fullmatch(line.removeprefix("- **") if ru else line)
        if not match:
            continue
        start, end, color, body = match.groups()
        if int(start) != len(rows) + 1:
            raise AssertionError(f"{name} row numbering skips or repeats at {start}")
        total = re.search(r"\((\d+)\)$", body)
        repeat = r"\(([^()]+)\) × (\d+)" if ru else r"\[([^\]]+)\] rep (\d+) times"
        body = re.sub(repeat, lambda m: ", ".join([m[1]] * int(m[2])), body)
        runs = re.findall(
            r"(\d+) (sc|ch|inc|dec|сбн|вп|пр|уб)\b(?: in BLO)?(?: \[(#\w+)\])?", body
        )
        ops, colors = [], []
        for count, tok, override in runs:
            op = _RU.get(tok, tok)
            if op == "ch" and int(start) > 1:
                continue
            ops.extend([op] * int(count))
            colors.extend(
                [override or color] * (int(count) * (2 if op == "inc" else 1))
            )
        rows.extend(
            [(ops, colors, int(total[1]) if total else None)]
            * (int(end or start) - int(start) + 1)
        )
    return parts


@unittest.skipUnless(_INPUTS, "Set FIDELITY_INPUTS to run the two original GLB jobs")
class ModelIntegrationTest(unittest.TestCase):
    def check_fitted_courses(self, parts, plan):
        width, height = plan["gauge"]
        step = max(4, 2 * round(np.pi * height / width))
        for name in ("Body", "Head") if "Head" in parts else ("Body",):
            part = parts[name]
            rings = part["surface_cm"]
            counts = [len(row["colors"]) for row in part["rows"]]
            self.assertEqual(len(rings), len(counts))
            self.assertEqual(len(part["target_counts"]), len(counts))
            self.assertEqual(len(part["y"]), len(counts))
            self.assertEqual(counts[0], 6)
            self.assertTrue(all(n >= 6 and n % 2 == 0 for n in counts))
            self.assertTrue(np.all(np.abs(np.diff(counts)) <= step), name)
            direction = -1 if name == "Head" else 1
            self.assertTrue(np.all(direction * np.diff(part["y"]) >= 0), name)
            for i, (points, n) in enumerate(zip(rings, counts, strict=True)):
                where = f"{name} R{i + 1}"
                xyz = np.asarray(points)
                self.assertEqual(xyz.shape, (n, 3), where)
                self.assertTrue(np.isfinite(xyz).all(), where)
                self.assertTrue(
                    np.all(np.abs(xyz[:, 1] - part["y"][i]) <= 0.0001), where
                )
                self.assertTrue(np.all(np.ptp(xyz[:, [0, 2]], axis=0) > 0), where)
                self.assertEqual(len(set(map(tuple, points))), n, where)
                if i:
                    before = counts[i - 1]
                    self.assertLessEqual(max(before, n), 2 * min(before, n), where)
                    ops = part["rows"][i]["ops"]
                    self.assertEqual(ops.count("inc"), max(0, n - before), where)
                    self.assertEqual(ops.count("dec"), max(0, before - n), where)
        if "Head" in parts:
            self.assertEqual(
                len(parts["Head"]["rows"][-1]["colors"]),
                len(parts["Body"]["rows"][-1]["colors"]),
            )
        else:
            self.assertEqual(counts[-1], 6)

    def check_rim_points(self, parts, plan):
        expected = {"Ear L", "Ear R", "Foot L", "Foot R"}
        reserved = set()
        seen = set()
        for seam in plan["joins"]:
            name = seam["pairs"][0][0][0]
            if name not in expected or seam["mode"] != "SEW":
                continue
            self.assertNotIn(name, seen)
            seen.add(name)
            end = len(parts[name]["rows"])
            count = len(parts[name]["rows"][-1]["colors"])
            src, dst = zip(*seam["pairs"])
            self.assertCountEqual(src, [[name, end, s] for s in range(1, count + 1)])
            holes = set(map(tuple, dst))
            self.assertEqual(len(holes), count, f"{name} repeats a stitch on the host")
            self.assertFalse(holes & reserved, f"{name} overlaps another seam")
            reserved.update(holes)
            actual = np.array([parts[k]["surface_cm"][r - 1][s - 1] for k, r, s in dst])
            self.assertEqual(len(np.unique(actual, axis=0)), count, name)
            if name.startswith("Ear") or "Head" not in parts:
                trace = seam["trace"]
                self.assertEqual(trace["method"], "boundary")
                target = np.array(trace["target_cm"])
                self.assertEqual(target.shape, actual.shape)
                self.assertTrue(np.isfinite(target).all(), name)
                error = np.linalg.norm(actual - target, axis=1).mean() * 10
                self.assertAlmostEqual(error, trace["after_mm"], delta=0.01)
        self.assertEqual(seen, expected)

    def check_files(self, path, job, size):
        plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(plan["size"], size, places=2)
        parts = {p["name"]: p for p in plan["pieces"]}
        self.check_fitted_courses(parts, plan)
        self.check_rim_points(parts, plan)
        wear = {k for k, p in parts.items() if p["group"] == "wear"}
        if job == "panda":
            self.assertTrue({"Head", "Tail", "Muzzle"} <= parts.keys())
            self.assertTrue({"Beret", "Stem"} <= wear)
        else:
            self.assertIn("Seed", parts)
            self.assertFalse({"Cheek L", "Cheek R"} & parts.keys())
            self.assertIn("Scarf", wear)
        self.assertEqual(len(set(map(tuple, plan["eyes"]["refs"]))), 2)
        if job == "hamster":
            self.assertEqual(len(plan["sculpting"]), 2)
            self.assertIn("Утяжка", parts["Body"]["note"])
            for tuck in plan["sculpting"]:
                self.assertEqual(len(tuck["refs"]), 4)
                for nm, r, s in tuck["refs"]:
                    self.assertTrue(1 <= s <= len(parts[nm]["rows"][r - 1]["colors"]))
            blush = [
                r["colors"] for r in parts["Body"]["rows"] if "blush" in r["colors"]
            ]
            self.assertTrue(blush)
            for colors in blush:
                n = len(colors)
                self.assertGreaterEqual(colors[: n // 2].count("blush"), 2)
                self.assertEqual(
                    colors[: n // 2].count("blush"), colors[n // 2 :].count("blush")
                )
            smile = plan["embroidery"][3]["refs"]
            self.assertGreater(smile[2][1], smile[1][1])
        human = _read_rows((path / "pattern.ru.md").read_text(encoding="utf-8"), True)
        for which, expected in (
            ("full", set(parts)),
            ("toy", set(parts) - wear),
            ("wear", wear),
        ):
            text = (path / (which + ".yarnify.txt")).read_text(encoding="utf-8")
            parsed = _read_rows(text)
            self.assertEqual(set(parsed), expected)
            for name, r, s in _REF.findall(text):
                self.assertIn(name, expected)
                self.assertTrue(1 <= int(r) <= len(parsed[name]))
                self.assertTrue(1 <= int(s) <= len(parsed[name][int(r) - 1][1]))
            for name in expected:
                part = parts[name]
                rows = part["rows"]
                self.assertEqual(len(rows), len(parsed[name]), name)
                self.assertEqual(len(rows), len(human[part["ru"]]), name)
                for i, row in enumerate(rows):
                    ops, colors, total = parsed[name][i]
                    ru_ops, _, ru_total = human[part["ru"]][i]
                    self.assertEqual(ops, row["ops"], f"{name} R{i + 1}")
                    self.assertEqual(ops, ru_ops, f"RU {name} R{i + 1}")
                    self.assertEqual(
                        colors, [plan["palette"][key] for key in row["colors"]]
                    )
                    if ops[0] != "ch":
                        self.assertEqual(total, len(colors))
                        self.assertEqual(ru_total, total)
                    if i and part["kind"] != "strip":
                        self.assertEqual(
                            len(ops) + ops.count("dec"), len(parsed[name][i - 1][1])
                        )

    def test_real_models_gauge_and_height_boundaries(self):
        for job in ("hamster", "panda"):
            for size in (9, 14, 20, 35):
                for w, ratio in (
                    (0.35, 0.70),
                    (0.35, 1.05),
                    (0.5, 0.89),
                    (0.65, 0.70),
                    (0.65, 1.05),
                ):
                    with (
                        self.subTest(job=job, size=size, width=w, ratio=ratio),
                        tempfile.TemporaryDirectory(prefix="fidelity-") as tmp,
                    ):
                        generate(
                            Path(_INPUTS) / (job + ".json"),
                            tmp,
                            size,
                            (w, w * ratio),
                            Path(os.environ["FIDELITY_CONCEPTS"])
                            / ("hamster.png" if job == "hamster" else "red_panda.png")
                            if "FIDELITY_CONCEPTS" in os.environ
                            else None,
                        )
                        self.check_files(Path(tmp), job, size)


if __name__ == "__main__":
    unittest.main()
