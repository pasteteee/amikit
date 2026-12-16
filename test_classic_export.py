"""Check the portable GLB independently of studio shading and the neural pipeline."""
import json
import struct
import unittest
import tempfile
from pathlib import Path

import numpy as np

from .export import to_glb


class ClassicExportTests(unittest.TestCase):
    def test_site_chenille_uses_srgb_and_preserves_mesh_name(self):
        part = dict(V=np.eye(3), N=np.eye(3), NB=np.eye(3), H=np.ones(3), AMP=np.ones(3),
                    UV=np.zeros((3, 2)), F=np.array([[0, 1, 2]]), mat=0, name="head",
                    chenille=True, C=np.full((3, 3), .5))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "site.glb"
            to_glb([part], out, high_quality=True, site_srgb=True, stitch_aspect=np.ones(3))
            data = out.read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + length])
        mesh, = doc["meshes"]
        self.assertEqual(mesh["name"], "head")
        p, = mesh["primitives"]
        self.assertEqual(doc["materials"][p["material"]]["name"], "Chenille")
        c = doc["accessors"][p["attributes"]["COLOR_0"]]
        self.assertEqual(c["componentType"], 5121)
        pos = length + 28 + doc["bufferViews"][c["bufferView"]].get("byteOffset", 0) + c.get("byteOffset", 0)
        self.assertAlmostEqual(data[pos], 128, delta=1)

    def test_optional_stitch_attributes_and_linear_colour(self):
        part = dict(V=np.eye(3), N=np.eye(3), NB=np.eye(3), H=np.ones(3), AMP=np.ones(3),
                    UV=np.zeros((3, 2)), F=np.array([[0, 1, 2]]), mat=0, name="yarn",
                    C=np.full((3, 3), .5))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mesh.glb"
            with self.assertRaises(ValueError):
                to_glb([part], out, ao=[1.], high_quality=True)
            to_glb([part], out, ao=np.ones(6), high_quality=True, stitch_aspect=np.ones(6))
            data = out.read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + length])
        prim = doc["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]
        self.assertIn("_STITCH", attrs)
        self.assertTrue(doc["accessors"][attrs["_BASE"]]["normalized"])
        material = doc["materials"][prim["material"]]
        self.assertEqual(material["pbrMetallicRoughness"]["metallicFactor"], 0)
        c = doc["accessors"][attrs["COLOR_0"]]
        self.assertTrue(c["normalized"])
        self.assertEqual(c["componentType"], 5123)
        view = doc["bufferViews"][c["bufferView"]]
        pos = length + 28 + view.get("byteOffset", 0) + c.get("byteOffset", 0)
        rgb = np.frombuffer(data, "<u2", 4, pos)
        np.testing.assert_allclose(rgb[:3] / 65535., ((.5 + .055) / 1.055) ** 2.4, atol=1/65535.)
        self.assertEqual(rgb[3], 65535)
