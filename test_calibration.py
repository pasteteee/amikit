"""Colour calibration of the renderer: a yarn's hue survives the inverse of the measured curve, and a yarn ball
renders as the colour its spec names.

    python -m unittest amikit.test_calibration
"""
from __future__ import annotations
import colorsys
import unittest

import numpy as np

from . import calibrate
from .render import CAL_OUT, CAL_SAT, calibrated


def _hue_sat(rgb):
    h, s, _ = colorsys.rgb_to_hsv(*[float(v) for v in rgb])
    return h, s


class TestCalibrated(unittest.TestCase):
    def test_grey_follows_the_curve(self):
        from .render import CAL_IN
        for g_in, g_out in zip(CAL_IN[1:-1], CAL_OUT[1:-1]):
            np.testing.assert_allclose(calibrated(np.full((1, 3), g_out)), np.full((1, 3), g_in), atol=1e-6)

    def test_pale_warm_yarns_keep_their_hue(self):
        """A channel above the curve's top was clipped alone: cream #f5e6cc went yellow-green."""
        for rgb in ((245, 230, 204), (247, 208, 44), (240, 138, 28), (244, 180, 174), (255, 255, 255), (248, 241, 227)):
            c = np.array(rgb, float) / 255.0
            out = calibrated(c[None])[0]
            self.assertLessEqual(out.max(), 1.0)
            # the albedo is the yarn's own hue, its saturation taken down by CAL_SAT and by nothing else: no
            # channel is clipped alone
            h0, s0 = _hue_sat(c)
            h1, s1 = _hue_sat(out)
            self.assertAlmostEqual(h0, h1, places=5, msg=str(rgb))
            self.assertAlmostEqual(s0 * CAL_SAT, s1, places=5, msg=str(rgb))

    def test_shapes(self):
        self.assertEqual(calibrated(np.array([0.5, 0.4, 0.3])).shape, (3,))
        self.assertEqual(calibrated(np.zeros((4, 3))).shape, (4, 3))
        self.assertTrue(np.all(calibrated(np.zeros((2, 3))) < 1e-3))


class TestSwatchRender(unittest.TestCase):
    def test_a_yarn_ball_renders_as_its_colour(self):
        """The lit front of a ball: within 6/255 per channel for yarns under the white point, and in the yarn's own
        hue for a cream above it."""
        try:
            from .render import Renderer
            r = Renderer(300, 1)
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            self.skipTest(f"no OpenGL: {ex}")
        try:
            for rgb in ((128, 128, 128), (217, 130, 47), (127, 174, 221), (159, 211, 191), (227, 168, 181)):
                got = calibrate.measure(np.array(rgb) / 255.0, r) * 255.0
                np.testing.assert_allclose(got, rgb, atol=6.0, err_msg=str(rgb))
            cream = np.array((245, 230, 199), float)
            got = calibrate.measure(cream / 255.0, r) * 255.0
            # (the old per-channel inverse: 234/228/188, red 11 down and green 2 down)
            np.testing.assert_allclose(got / got.max(), cream / cream.max(), atol=0.045)
            self.assertGreater(got.max(), 240.0, "a lit cream is within the renderer's reach")
        finally:
            r.release()


if __name__ == "__main__":
    unittest.main()
