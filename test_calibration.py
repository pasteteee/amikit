"""Colour calibration of the renderer: a yarn's hue survives the inverse of the measured curve, and a yarn ball
renders as the colour its spec names.

    python -m unittest amikit.test_calibration
"""
from __future__ import annotations
import colorsys
import unittest

import numpy as np

from . import calibrate
from .render import CAL_OUT, calibrated


def _hue_sat(rgb):
    h, s, _ = colorsys.rgb_to_hsv(*[float(v) for v in rgb])
    return h, s


class TestCalibrated(unittest.TestCase):
    def test_grey_follows_the_curve(self):
        from .render import CAL_IN
        for g_in, g_out in zip(CAL_IN[1:-1], CAL_OUT[1:-1]):
            got = calibrated(np.full((1, 3), g_out))
            if g_out <= 0.88:
                np.testing.assert_allclose(got, np.full((1, 3), g_in), atol=1e-6)
            else:
                # white yarn stays a little under paper white, or its stitches drown in the light (CAL_WHITE)
                self.assertTrue(g_in - 0.03 < got[0, 0] < g_in, (g_in, got))

    def test_a_paler_grey_is_a_paler_yarn(self):
        g = calibrated(np.repeat(np.linspace(0.05, 0.97, 60)[:, None], 3, axis=1))[:, 0]
        self.assertTrue((np.diff(g) > 0).all())

    def test_pale_warm_yarns_keep_their_hue(self):
        """A channel above the curve's top was clipped alone: cream #f5e6cc went yellow-green. Now no channel is
        clipped, the order of the channels is the yarn's, and their ratios move only by the small richness
        correction (CAL_SAT, CAL_K)."""
        for rgb in ((245, 230, 204), (247, 208, 44), (240, 138, 28), (244, 180, 174), (255, 255, 255), (248, 241, 227)):
            c = np.array(rgb, float) / 255.0
            out = calibrated(c[None])[0]
            self.assertLessEqual(out.max(), 1.0)
            self.assertEqual(list(np.argsort(out, kind="stable")), list(np.argsort(c, kind="stable")), str(rgb))
            # (0.073 for the bright orange, whose grooves glow the most; the ball below still renders as its colour)
            np.testing.assert_allclose(out / out.max(), c / c.max(), atol=0.08, err_msg=str(rgb))
            if len(set(rgb)) > 1:
                self.assertLess(float((out / out.max()).min()), 0.999, "the red is not clipped up to the others")

    def test_shapes(self):
        self.assertEqual(calibrated(np.array([0.5, 0.4, 0.3])).shape, (3,))
        self.assertEqual(calibrated(np.zeros((4, 3))).shape, (4, 3))
        self.assertTrue(np.all(calibrated(np.zeros((2, 3))) < 1e-3))


class TestSwatchRender(unittest.TestCase):
    def test_a_yarn_ball_renders_as_its_colour(self):
        """The lit front of a ball: within 6/255 per channel for every check yarn, the pale warm ones too."""
        try:
            from .render import Renderer
            r = Renderer(300, 1)
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            self.skipTest(f"no OpenGL: {ex}")
        try:
            for name, rgb in calibrate.CHECK.items():
                got = calibrate.measure(np.array(rgb) / 255.0, r) * 255.0
                # (the old per-channel inverse rendered cream 245/230/199 as 234/228/188)
                np.testing.assert_allclose(got, rgb, atol=6.5, err_msg=name)
        finally:
            r.release()


if __name__ == "__main__":
    unittest.main()
