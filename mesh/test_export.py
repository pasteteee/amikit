"""Golden fragments for the shared human/editor stitch plan."""

import copy
import re
import unittest

if __package__:
    from .export import _ru_segment, russian, yarnify
else:
    from export import _ru_segment, russian, yarnify


def _row(*ops, color="fur", **fields):
    return {
        "ops": list(ops),
        "colors": [color] * (len(ops) + ops.count("inc")),
        **fields,
    }


def sample():
    strip = [_row(*(["ch"] * 4), color="red")] + [
        _row("sc", "sc", "sc", color="red") for _ in range(8)
    ]
    body = [
        _row(*(["sc"] * 6)),
        _row(*(["inc"] * 6)),
        _row(*(["sc", "inc"] * 6)),
        _row(*(["sc"] * 18), blo=True),
        _row(*(["sc"] * 18)),
        _row(*(["sc"] * 18)),
        _row(*(["sc", "dec"] * 6)),
        _row(*(["dec"] * 6)),
    ]
    return {
        "title": "Тестовая игрушка",
        "gauge": [0.5, 0.43],
        "size": 14,
        "palette": {"fur": "#ffaa33", "red": "#da283e"},
        "color_names": {"fur": "песочный", "red": "красный"},
        "pieces": [
            {
                "name": "Body",
                "ru": "Туловище",
                "rows": body,
                "kind": "closed",
                "group": "toy",
                "stuff": True,
                "stuff_pct": 100,
            },
            {
                "name": "Ear",
                "ru": "Ушко",
                "rows": body[:2],
                "kind": "open",
                "group": "toy",
                "stuff": False,
                "note": "Сложите пополам.",
            },
            {
                "name": "Scarf",
                "ru": "Шарф",
                "rows": strip,
                "kind": "strip",
                "group": "wear",
                "stuff": False,
            },
        ],
        "eyes": {"mm": 8, "refs": [["Body", 4, 6], ["Body", 4, 13]]},
        "joins": [
            {
                "mode": "SEW",
                "pairs": [[["Ear", 2, j], ["Body", 6, 9 - j]] for j in range(1, 4)],
                "note": "Пришейте по сгибу.",
                "preview": False,
            },
            {
                "mode": "GLUE",
                "pairs": [[["Scarf", 2, 1], ["Body", 3, 8]]],
                "preview": True,
                "note": "Только для симуляции.",
            },
        ],
        "finish": ["Повяжите шарф."],
    }


class ExportTest(unittest.TestCase):
    def test_similar_yarns_show_each_code_once_in_materials(self):
        plan = sample()
        plan["color_names"]["red"] = "песочный"
        text = russian(plan)
        for code in plan["palette"].values():
            self.assertIn(f"| песочный | {code} |", text)

    def test_mirrored_repeats_preserve_the_operation_order(self):
        for delta in ("inc", "dec"):
            for width in range(2, 11):
                for offset in range(width):
                    half = ["sc"] * width
                    half[offset] = delta
                    half *= 3
                    ops = half + half[::-1]
                    text = _ru_segment(ops)
                    expanded = re.sub(
                        r"\(([^()]+)\) × (\d+)",
                        lambda m: ", ".join([m[1]] * int(m[2])),
                        text,
                    )
                    codes = {"сбн": "sc", "пр": "inc", "уб": "dec"}
                    actual = [
                        codes[word]
                        for n, word in re.findall(r"(\d+) (\w+)", expanded)
                        for _ in range(int(n))
                    ]
                    self.assertEqual(actual, ops, text)

    def test_editor_numbering_and_joins(self):
        text = yarnify(sample())
        for s in [
            "# Body\n1 [#ffaa33]: 6 sc in mc (6)",
            "3 [#ffaa33]: [1 sc, 1 inc] rep 6 times (18)",
            "4 [#ffaa33]: 18 sc in BLO (18)",
            "5-6 [#ffaa33]: 18 sc (18)",
            "7 [#ffaa33]: [1 sc, 1 dec] rep 6 times (12)\nstuff 100%\n8 ",
            "fo\nadd eye[8] back at #Body:4:6, #Body:4:13",
            "# Scarf\n1 [#da283e]: 4 ch\n2 [#da283e]: 1 sc in 2nd ch from hook, 2 sc (3)",
            "3-9 [#da283e]: 1 ch, 3 sc (3)",
            "SEW: #Ear:2:1 -> #Body:6:8, #Ear:2:2 -> #Body:6:7, #Ear:2:3 -> #Body:6:6",
            "GLUE: #Scarf:2:1 -> #Body:3:8",
        ]:
            self.assertIn(s, text)
        self.assertEqual(1, text.splitlines().count("fo"))
        self.assertEqual(1, text.count("stuff "))

    def test_russian_positions_and_preview(self):
        text = russian(sample())
        self.assertIn("5 × 4,3 см", text)
        self.assertIn("(1 сбн, 1 пр) × 6 (18)", text)
        self.assertIn("р. 2, п. 1–3 → р. 6, п. 8–6", text)
        self.assertIn("р. 4, п. 6 и р. 4, п. 13", text)
        self.assertLess(text.index("**Глаза."), text.index("**Набивка."))
        self.assertIn("Съёмная одежда", text)
        self.assertIn("Повяжите шарф.", text)
        self.assertNotIn("Только для симуляции.", text)
        self.assertNotIn("Шарф →", text)

    def test_color_runs_count_outputs_not_ops(self):
        plan = sample()
        row = plan["pieces"][0]["rows"][1]
        row["colors"] = ["fur"] * 4 + ["red"] * 8
        self.assertIn("2: 2 inc [#ffaa33], 4 inc [#da283e] (12)", yarnify(plan))
        self.assertIn("[песочный] 2 пр, [красный] 4 пр (12)", russian(plan))
        row["colors"][4] = "fur"
        for renderer in (russian, yarnify):
            with self.assertRaisesRegex(ValueError, "increase"):
                renderer(plan)

    def test_no_mutation_or_stuffing_flat_discs(self):
        plan = sample()
        plan["pieces"][1].update(kind="flat", stuff=True)
        plan.pop("eyes")
        baseline = copy.deepcopy(plan)
        text = yarnify(plan)
        self.assertEqual(text.count("stuff "), 1)
        self.assertNotIn("add eye", text)
        self.assertNotIn("**Глаза.", russian(plan))
        self.assertEqual(baseline, plan)

    def test_single_stitch_strip_and_gap_in_seam(self):
        plan = sample()
        plan["pieces"][-1]["rows"] = [_row("ch", "ch"), _row("sc"), _row("sc")]
        plan["joins"][0]["pairs"][2][1][2] = 5
        self.assertIn("1 sc in 2nd ch from hook (1)", yarnify(plan))
        self.assertNotIn("0 sc", yarnify(plan))
        self.assertIn("р. 2, п. 1–2 → р. 6, п. 8–7", russian(plan))
        self.assertIn("р. 2, п. 3 → р. 6, п. 5", russian(plan))

    def test_embroidery_has_its_own_material_and_no_simulated_seam(self):
        plan = sample()
        plan["palette"]["black"] = "#17161a"
        plan["embroidery"] = [
            {"ru": "Улыбка", "color": "black", "refs": [["Body", 3, 8], ["Body", 2, 6]]}
        ]
        self.assertIn("// Улыбка [#17161a] #Body:3:8 -> #Body:2:6", yarnify(plan))
        self.assertIn("- чёрный (#17161a)", russian(plan))
        self.assertIn(
            "**Улыбка** [чёрный] — Туловище (р. 3, п. 8) → Туловище (р. 2, п. 6)",
            russian(plan),
        )
        self.assertNotIn("| чёрный |", russian(plan))

    @unittest.skipUnless(__package__, "needs the package for api")
    def test_multicolour_foundation_is_worked_in_its_main_yarn(self):
        from .api import solid_foundation

        plan = sample()
        plan["palette"]["fur"] = plan["palette"].get("fur", "#ffaa33")
        scarf = plan["pieces"][-1]["rows"]
        scarf[0]["colors"] = ["red", "fur", "red", "red"]
        scarf[1]["colors"] = ["fur", "red", "red"]
        plan["pieces"][0]["rows"][0]["colors"][2] = "red"
        with self.assertRaisesRegex(ValueError, "one color for the foundation"):
            yarnify(plan)
        self.assertEqual(solid_foundation(plan), 3)
        self.assertEqual(set(scarf[0]["colors"]), {"red"})
        self.assertEqual(set(scarf[1]["colors"]), {"red"})
        self.assertIn("4 ch", yarnify(plan))
        self.assertEqual(solid_foundation(plan), 0)


if __name__ == "__main__":
    unittest.main()
