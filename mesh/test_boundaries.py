"""Synthetic topology fixtures. No model files or external services needed."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .boundaries import interfaces


class BoundaryTests(unittest.TestCase):
    def trace(self, vertices, labels, triangles):
        # Both offsets are intentional. Vertex data is supplied by surface.load.
        payload = b"abcdefgh" + np.asarray(triangles, dtype="<u2").tobytes()
        data = payload + bytes(-len(payload) % 4)
        meta = {
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"indices": 0}]}],
            "accessors": [
                {
                    "bufferView": 0,
                    "byteOffset": 4,
                    "componentType": 5123,
                    "type": "SCALAR",
                    "count": 3 * len(triangles),
                }
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 4, "byteLength": len(payload) - 4}
            ],
            "buffers": [{"byteLength": len(payload)}],
        }
        header = json.dumps(meta).encode()
        header += b" " * (-len(header) % 4)
        total = 28 + len(header) + len(data)
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "test.json"
            job.write_text('{"glb":"/old/location/test.glb"}', encoding="utf8")
            job.with_suffix(".glb").write_bytes(
                struct.pack("<4sIII4s", b"glTF", 2, total, len(header), b"JSON")
                + header
                + struct.pack("<I4s", len(data), b"BIN\0")
                + data
            )
            return interfaces(job, vertices, labels)

    def test_two_triangles_join_at_shared_edge(self):
        v = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
        result = self.trace(v, [9, 1, 1, 9], [(0, 1, 2), (0, 2, 3)])
        self.assertEqual(set(result), {(1, 9)})
        (line,) = result[1, 9]
        np.testing.assert_allclose(line, [[1, 0, 0], [1, 1, 0], [1, 2, 0]])

    def test_disconnected_cycles_sorted_by_length(self):
        v = np.array([[0, 0, 2], [0, 0, 0], [2, 0, 0], [0, 2, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]])
        # The meshes touch, but no edge indices are shared.
        paths = self.trace(
            np.vstack([v, 2 * v]), [7, 2, 2, 2] * 2, np.vstack([faces, faces + 4])
        )[2, 7]
        self.assertEqual(len(paths), 2)
        for path in paths:
            self.assertEqual(path.shape, (4, 3))
            np.testing.assert_allclose(path[0], path[-1])
        np.testing.assert_allclose(paths[0], 2 * paths[1])

    def test_three_regions_touch_at_barycentre(self):
        v = [[0, 0, 0], [3, 0, 0], [0, 3, 0]]
        result = self.trace(v, [20, 1, 5], [(0, 1, 2)])
        self.assertEqual(set(result), {(1, 5), (1, 20), (5, 20)})
        for (line,) in result.values():
            self.assertTrue(np.any(np.all(line == [1, 1, 0], axis=1)))
        self.assertEqual(self.trace(v, [5, 5, 5], [(0, 1, 2)]), {})
        with self.assertRaisesRegex(ValueError, "outside"):
            self.trace(v, [1, 1, 5], [(0, 1, 3)])
