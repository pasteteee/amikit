"""Check the portable GLB independently of studio shading and the neural pipeline."""
import json
import struct
import unittest
import tempfile
from pathlib import Path

import numpy as np

from .export import YARN_ROWS, YARN_STRAND, YARN_TURNED, to_glb, yarn_coords


def _strip(**kw):
    """A flat strip of 3 x 2 crossings, 2 x 1 stitches or 2 x 1 mm."""
    uv = np.array([(u, v) for v in (0, 1) for u in (0, 1, 2)], float)
    part = dict(V=np.column_stack([uv, np.zeros(6)]), N=np.tile([0., 0, 1], (6, 1)), H=np.zeros(6), UV=uv,
                AMP=np.ones(6), F=np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]), mat=0, name="strap",
                C=np.full((6, 3), .5))
    return {**part, **kw}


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

    def test_yarn_coordinates_of_cords_and_floss(self):
        # a chain: its stitches as they are, a stitch as wide as tall; what they are, and the shade in the colour
        np.testing.assert_allclose(yarn_coords(_strip()), np.column_stack(
            [_strip()["UV"], np.ones(6), np.full(6, YARN_ROWS + .36)]), atol=1e-6)
        self.assertEqual(int(yarn_coords(_strip(TURNED=True))[0, 3]), YARN_TURNED)
        # a strand: a turn of its plies for every third of the way round it, and as it runs on
        for part in (_strip(mat=2), _strip(AMP=np.full(6, -.8))):
            phase, mm, _, kind = yarn_coords(part).T
            np.testing.assert_allclose(phase[3:] - phase[:3], 3 / (2 * np.pi), rtol=1e-6)
            self.assertTrue((np.diff(phase[:3]) > .2).all())
            np.testing.assert_allclose(mm, part["UV"][:, 0])
            # (floss is drawn in its card's colour, without grooves)
            np.testing.assert_allclose(kind, YARN_STRAND + (.5 if part["mat"] == 2 else .36), rtol=1e-6)
        # crocheted rounds are read from the mesh; plush yarn, felt and eyes have no plies to draw
        for kw in (dict(CHART=np.zeros((1, 2, 3))), dict(chenille=True), dict(mat=3), dict(mat=1)):
            self.assertIsNone(yarn_coords(_strip(**kw)))

    def test_yarn_coordinates_travel_in_the_glb(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mesh.glb"
            to_glb([_strip(), _strip(name="head", CHART=np.zeros((1, 2, 3)))], out)
            data = out.read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + length])
        prims = {m["name"]: m["primitives"][0]["attributes"] for m in doc["meshes"]}
        self.assertEqual({n for n, a in prims.items() if "_YARN" in a}, {"strap"})

        def first(accessor, dtype, n):
            acc = doc["accessors"][accessor]
            view = doc["bufferViews"][acc["bufferView"]]
            pos = length + 28 + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            return np.frombuffer(data, dtype, n, pos)
        # a plain viewer shows the grooves in the colours; ours takes them out with the shade in _YARN
        shade = 2 * (first(prims["strap"]["_YARN"], "<f4", 4)[3] - YARN_ROWS)
        self.assertAlmostEqual(first(prims["strap"]["COLOR_0"], "u1", 1)[0] / shade, 127.5, delta=1.5)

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


class CuffNormals(unittest.TestCase):
    def test_a_turned_up_cuff_has_the_normals_of_its_faces(self):
        """A viewer turns the normals of a face seen from behind: a cuff whose normals were turned already was lit from
        inside the hat."""
        import trimesh
        from .toy import Toy, vertex_normals
        toy = Toy({
            "name": "hat", "yarn": {"weight": "DK", "hook_mm": 2.5, "stitch_mm": 4.0, "round_mm": 3.6,
                                    "thickness_mm": 1.9}, "colours": {"main": "#e8a020"},
            "parts": [{"id": "head", "rounds": ["mr 6", "inc 6 to 48", "even 9", "dec 6 to 12"], "colour": "main",
                       "end": "closed", "stuff": "firm"},
                      {"id": "hat", "preset": "beanie", "max": 54, "cuff": 2, "colour": "main"}],
            "assembly": [{"part": "head", "axis": [0, 1, 0]}, {"part": "hat", "on": "head", "at": {"round": 1}}]})
        parts = toy.build(ku=2, kv=2)
        hat = next(p for p in parts if p["name"] == "hat")
        against = np.einsum("ij,ij->i", vertex_normals(hat["V"], hat["F"]), hat["N"]) < -0.5
        self.assertGreater(against.mean(), 0.05, "in the studio the cuff looks at the viewer")
        for high in (False, True):
            with tempfile.TemporaryDirectory() as d:
                to_glb(parts, Path(d) / "hat.glb", high_quality=high, site_srgb=high)
                mesh = trimesh.load(Path(d) / "hat.glb", process=False).geometry["hat"]
            wound = vertex_normals(np.asarray(mesh.vertices), np.asarray(mesh.faces))
            self.assertGreater(float(np.einsum("ij,ij->i", wound, mesh.vertex_normals).min()), -0.2)
