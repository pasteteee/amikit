import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .scan_fit import register


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.photo = Path(tmp.name) / "reference.png"
        im = Image.new("RGBA", (240, 360))
        im.paste((180, 100, 40, 255), (44, 20, 196, 340))
        im.save(self.photo)
        y, x = np.mgrid[0:16:400j, -4.35:4.35:16j]
        self.v = np.column_stack([x.ravel(), y.ravel(), np.sin(x.ravel())])
        self.normal = np.tile([1.0, 0.0, 0.0], (len(self.v), 1))

    def test_fit_reduces_error_without_touching_profile_or_input(self):
        original = self.v.copy()
        v, n, stats = register(self.v, self.normal, self.photo)
        self.assertLess(stats["after_fraction"], stats["before_fraction"] * 0.15)
        np.testing.assert_array_equal(self.v, original)
        np.testing.assert_array_equal(v[:, 1:], original[:, 1:])
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        self.assertTrue((np.diff(v[:, 0].reshape(-1, 16), axis=1) > 0).all())

    def test_mismatched_or_opaque_photo_keeps_scan(self):
        self.assertIsNone(register(self.v * 0.5, self.normal, self.photo)[2])
        Image.new("RGB", (240, 360)).save(self.photo)
        self.assertIsNone(register(self.v, self.normal, self.photo)[2])
