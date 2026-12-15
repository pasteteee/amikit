"""Dimension and registration checks without a browser or a mesh fixture."""

import unittest
from xml.etree import ElementTree

from .blocking import chart


def sample(size):
    def piece(name, ys):
        rings = [[[0, y, -2], [3, y, 0], [0, y, 2], [-3, y, 0]] for y in ys]
        return {"name": name, "ru": name, "surface_cm": rings, "y": ys}

    return {
        "title": "Тест <1> & 2",
        "pieces": [
            piece("Body", [0, size / 2]),
            piece("Head", [size, size / 2]),
            {"name": "Ear", "ru": "Ушко"},
        ],
        "joins": [
            {"pairs": [[["Ear", 2, 1], ["Head", 1, 2]]]},
            {"pairs": [[["Head", 2, 1], ["Body", 2, 2]]], "preview": True},
        ],
    }


class BlockingTests(unittest.TestCase):
    def test_print_size_and_projected_seam(self):
        svg = chart(sample(14))
        node = ElementTree.fromstring(svg)
        self.assertEqual((node.get("width"), node.get("height")), ("210mm", "297mm"))
        self.assertIn("Масштаб 1:1", svg)
        self.assertIn("Тест &lt;1&gt; &amp; 2", svg)
        self.assertIn("Стык шеи", svg)
        front, side = node.findall(".//{*}circle")
        self.assertEqual(float(front.get("cy")), 42)
        self.assertEqual(float(side.get("cy")), 42)
        self.assertEqual(float(front.get("cx")), 110)
        self.assertEqual(float(side.get("cx")), 140)
        self.assertIn("Ушко", front.find("{*}title").text)

    def test_reduced_page_retains_real_dimensions_and_ruler(self):
        svg = chart(sample(35))
        self.assertIn("Масштаб 40 %", svg)
        self.assertIn("35,00", svg)
        node = ElementTree.fromstring(svg)
        self.assertTrue(
            any(
                abs(float(line.get("x2")) - float(line.get("x1"))) == 50
                for line in node.findall(".//{*}line")
            )
        )

    def test_rejects_empty_plan(self):
        with self.assertRaises(ValueError):
            chart({"pieces": []})
