"""Tests for stitch centres on original, potentially UV-split triangles."""

import unittest

import numpy as np

from .surface_courses import courses


def wall(outline, *, close=True):
    """Build a Y extrusion with duplicated vertices on all face boundaries."""
    q = np.asarray([[x, -1, z] for x, z in outline], dtype=float)
    corners = []
    for i in range(len(q) if close else len(q) - 1):
        a, b = q[i], q[(i + 1) % len(q)]
        c, d = b + [0, 2, 0], a + [0, 2, 0]
        corners.extend([a, b, c, c, d, a])
    return np.asarray(corners)


def cut(vertices, pitch=0.25, step=2, normals=None):
    faces = np.arange(len(vertices)).reshape(-1, 3)
    return list(courses(vertices, faces, normals, pitch, step))


SQUARE = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])


class CourseTests(unittest.TestCase):
    def test_inner_and_outer_contours_keep_their_winding_and_face_ids(self):
        v = np.vstack((wall(SQUARE), wall(SQUARE[::-1] * 0.5)))
        rows = cut(v)
        self.assertEqual(len(rows), 2)
        for i, (points, normals, ids, closed) in enumerate(rows):
            self.assertTrue(closed)
            self.assertEqual(len(points), 32 // (i + 1))
            self.assertTrue(np.all(ids // 8 == i))
            self.assertEqual(len(np.unique(points, axis=0)), len(points))
            delta = np.roll(points, -1, axis=0) - points
            np.testing.assert_allclose(np.linalg.norm(delta, axis=1), 0.25)
            np.testing.assert_allclose(np.cross(delta, [0, 1, 0]), 0.25 * normals)
            np.testing.assert_allclose(np.sum(points * normals, axis=1), (1, -0.5)[i])

    def test_open_uv_seams_weld_but_a_real_gap_is_preserved(self):
        left = wall([[-2, 0], [-1, 0], [0, 0]], close=False)
        left[6:, 0] += 1e-8
        right = wall([[0.01, 0], [1.01, 0]], close=False)
        rows = cut(np.vstack((left, right)))
        self.assertEqual(len(rows), 2)
        for (p, n, ids, closed), low, high in zip(
            rows, (-2, 0.01), (0, 1.01), strict=True
        ):
            self.assertFalse(closed)
            np.testing.assert_allclose(
                p[:, 0], np.arange(low, high + 0.1, 0.25), atol=1e-7
            )
            np.testing.assert_allclose(n[:, 2], 1)
            self.assertTrue(np.all((ids < 4) == (low < 0)))

    def test_small_components_and_degenerate_triangles(self):
        # Two very short ears, each shorter around than one stitch.
        v = np.vstack(
            (np.zeros((3, 3)), wall(SQUARE * 0.01 - 1), wall(SQUARE * 0.01 + 1))
        )
        rows = cut(v, pitch=1)
        self.assertEqual(len(rows), 2)
        for points, _, ids, closed in rows:
            self.assertTrue(closed)
            self.assertEqual(len(points), 3)
            self.assertTrue(np.all(ids > 0))
            self.assertLess(np.ptp(points[:, 0]), 0.03)

    def test_vertex_normals_interpolate_on_actual_triangle(self):
        # The slice passes exactly through the second vertex.
        vertices = np.array([[0, -1, 0], [1, 0, 0], [0, 1, 0]])
        normals = np.array([[0, 0, 1], [0.6, 0, 0.8], [0, 0, 1]])
        ((points, ns, ids, closed),) = cut(vertices, normals=normals)
        self.assertFalse(closed)
        self.assertEqual(len(points), 5)
        np.testing.assert_allclose(points[:, 0], np.linspace(0, 1, 5))
        expected = np.linspace(normals[0], normals[1], 5)
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        np.testing.assert_allclose(ns, expected)
        np.testing.assert_array_equal(ids, 0)

    def test_preserve_concavity_without_bridging_a_notch(self):
        outline = [
            [-1, -1],
            [-1, 1],
            [-0.5, 1],
            [-0.5, 0],
            [0.5, 0],
            [0.5, 1],
            [1, 1],
            [1, -1],
        ]
        ((points, _, _, closed),) = cut(wall(outline))
        self.assertTrue(closed)
        self.assertEqual(len(points), 40)
        self.assertTrue(np.any(np.all(points == [0, 0, 0], axis=1)))
        self.assertFalse(np.any((abs(points[:, 0]) < 0.5) & (points[:, 2] > 0)))

    def test_rows_keep_world_coordinates_and_exact_vertical_step(self):
        v = wall(SQUARE) + [20, -7, 12]
        rows = cut(v, step=0.65)
        np.testing.assert_allclose([r[0][0, 1] for r in rows], [-7.65, -7, -6.35])
        for p, n, ids, _ in rows:
            triangles = v.reshape(-1, 3, 3)[ids]
            np.testing.assert_allclose(np.sum((triangles[:, 0] - p) * n, axis=1), 0)
            self.assertTrue(np.all(p >= triangles.min(axis=1) - 1e-12))
            self.assertTrue(np.all(p <= triangles.max(axis=1) + 1e-12))

    def test_empty_mesh_invalid_spacing_and_flat_patches(self):
        self.assertEqual(cut(np.empty((0, 3))), [])
        self.assertEqual(cut(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]])), [])
        for step in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                cut(wall(SQUARE), step=step)
