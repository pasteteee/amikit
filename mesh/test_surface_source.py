"""Independent checks on in-memory GLB fixtures at source surface precision."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from PIL import Image

from .surface_source import clean_texture, load_surface

_TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _load(mesh, height=1.0, **kwargs):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "toy.glb"
        path.write_bytes(trimesh.exchange.gltf.export_glb(mesh, **kwargs))
        return load_surface(path, height)


class SourceTests(unittest.TestCase):
    def test_barycentric_linear_light_and_degenerate(self):
        mesh = trimesh.Trimesh(
            _TRI, [[0, 1, 2], [1, 1, 0]], vertex_colors=np.eye(3), process=False
        )
        v, f, n, read = _load(mesh, 10)
        np.testing.assert_array_equal(v, [[-5, 0, 0], [5, 0, 0], [-5, 10, 0]])
        np.testing.assert_array_equal(f, mesh.faces)
        np.testing.assert_allclose(n, [[0, 0, 1]] * 3)
        rgb = read([v.mean(0), v[0], v[1]], [0, 0, 1])
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, [[156, 156, 156], [255, 0, 0], [0, 255, 0]])
        self.assertEqual(read(np.empty((0, 3)), []).shape, (0, 3))
        with self.assertRaises(ValueError):
            read(v[:1], [-1])
        with self.assertRaises(ValueError):
            read(v[:1], [len(f)])

    def test_instance_hierarchy_and_mirrored_nonuniform_normal(self):
        scene = trimesh.Scene()
        tri = _TRI.copy()
        tri[2, 2] = 1
        mesh = trimesh.Trimesh(tri, [[0, 1, 2]], process=False)
        _ = mesh.vertex_normals
        scene.add_geometry(mesh, geom_name="one", node_name="left")
        frame = np.eye(4)
        frame[:3, 3] = [3.0, 2.0, 1.0]
        scene.graph.update(frame_to="parent", matrix=frame)
        scene.graph.update(
            frame_from="parent",
            frame_to="right",
            geometry="one",
            matrix=np.diag([-1.0, 2.0, 0.5, 1.0]),
        )
        v, f, n, read = _load(scene, 8.0, include_normals=True)
        self.assertEqual((len(v), len(f)), (6, 2))
        np.testing.assert_allclose(v.min(0), [-3, 0, -1.5])
        np.testing.assert_allclose(v.max(0), [3, 8, 1.5])
        a, b, c = v[f].transpose(1, 0, 2)
        expected = np.cross(b - a, c - a)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(n[f[:, 0]], expected)
        np.testing.assert_array_equal(read(v[f[:, 0]], [0, 1]), np.full((2, 3), 255))

    def test_uv_seam_and_texture_times_vertex_paint(self):
        image = Image.fromarray(
            np.array(
                [[[255, 0, 0], [0, 0, 255]], [[0, 255, 0], [255, 255, 255]]], np.uint8
            )
        )
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=image, baseColorFactor=[1.0, 0.5, 1.0, 1.0]
        )
        visual = trimesh.visual.TextureVisuals(
            material=mat,
            uv=[[0.25, 0.75], [0.75, 0.75], [0.25, 0.25]] + [[0.25, 0.25]] * 3,
        )
        visual.vertex_attributes["color"] = np.tile(
            np.array([255, 255, 128, 255], np.uint8), (6, 1)
        )
        mesh = trimesh.Trimesh(
            np.vstack((_TRI, _TRI)),
            [[0, 1, 2], [3, 4, 5]],
            visual=visual,
            process=False,
        )
        v, f, _, read = _load(mesh)
        self.assertEqual(len(v), 6)
        p = v[f[0, 0]]
        # Same position on different islands, plus sub-texel interpolation.
        rgb = read([p, p, v[f[0, 1]], v[f[0, :2]].mean(0)], [0, 1, 0, 0])
        np.testing.assert_array_equal(
            rgb, [[255, 0, 0], [0, 188, 0], [0, 0, 188], [188, 0, 137]]
        )

    def test_multi_material_out_of_order(self):
        scene = trimesh.Scene()
        for i, c in enumerate(([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0])):
            mat = trimesh.visual.material.PBRMaterial(baseColorFactor=c)
            visual = trimesh.visual.TextureVisuals(material=mat)
            mesh = trimesh.Trimesh(
                _TRI + [i * 2, 0, 0], [[0, 1, 2]], visual=visual, process=False
            )
            scene.add_geometry(mesh)
        v, f, _, read = _load(scene)
        ids = np.argsort(v[f[:, 0], 0])[[1, 0, 1]]
        np.testing.assert_array_equal(
            read(v[f[ids, 0]], ids), [[0, 0, 255], [255, 0, 0], [0, 0, 255]]
        )

    def test_optional_impulse_filter_keeps_edges(self):
        pixels = np.full((260, 10, 3), 120, np.uint8)
        pixels[:, 6] = 255
        pixels[129, 2] = 0
        expected = pixels.copy()
        expected[129, 2] = 120
        np.testing.assert_array_equal(clean_texture(pixels), expected)
        self.assertEqual(pixels[129, 2, 0], 0)

    def test_invalid_height_and_flat_input(self):
        mesh = trimesh.Trimesh(_TRI[:, [0, 2, 1]], [[0, 1, 2]], process=False)
        with self.assertRaisesRegex(ValueError, "zero Y"):
            _load(mesh)
        with self.assertRaisesRegex(ValueError, "positive"):
            _load(mesh, 0)
