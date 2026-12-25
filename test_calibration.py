"""Colour calibration of the renderer: a yarn's hue survives the inverse of the measured curve, and a yarn ball
renders as the colour its spec names.

    python -m unittest amikit.test_calibration
"""
from __future__ import annotations
import colorsys
import unittest

import numpy as np

from . import calibrate
from .render import CAL_IN, CAL_OUT, CAL_SMOOTH, calibrated, yarn_seen


def _hue_sat(rgb):
    h, s, _ = colorsys.rgb_to_hsv(*[float(v) for v in rgb])
    return h, s


class TestCalibrated(unittest.TestCase):
    def test_grey_follows_the_curve(self):
        for smooth, curve, top in ((False, CAL_OUT, 0.75), (True, CAL_SMOOTH[0], 0.88)):
            for g_in, g_out in zip(CAL_IN[1:-1], curve[1:-1]):
                got = calibrated(np.full((1, 3), g_out), smooth=smooth)
                if g_out > top:
                    # white stays a little under paper white, or its stitches drown in the light (CAL_LIT, CAL_WHITE)
                    self.assertTrue(g_in - 0.05 < got[0, 0] < g_in, (smooth, g_in, got))
                elif smooth or g_out > 0.30:
                    np.testing.assert_allclose(got, np.full((1, 3), g_in), atol=1e-6)
                else:
                    self.assertTrue(got[0, 0] < g_in, "black yarn is darker than its card")

    def test_black_yarn_is_black(self):
        """The palettes' black is a violet grey, to be seen on a screen: a panda's ears in it look washed out. On a toy
        it is under a tenth of white and all but neutral; a dark colour stays that colour, and a grey a grey."""
        black = np.array([0x2f, 0x2c, 0x34]) / 255.0
        seen = yarn_seen(black)
        self.assertLess(seen.max(), 0.1)
        self.assertLess(np.ptp(seen) / seen.max(), 0.5 * np.ptp(black) / black.max())
        for card in ("283c6e", "1f3d2b", "6d4c3d", "555555"):
            c = np.array([int(card[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
            np.testing.assert_allclose(yarn_seen(c), c, atol=0.01, err_msg=card)

    def test_another_backend_moves_every_material(self):
        """A GPU's own curve is measured on yarn: what it draws brighter there, it draws brighter on felt too."""
        c = np.array([0.5, 0.4, 0.3])
        for smooth in (False, True):
            self.assertTrue((calibrated(c, CAL_OUT * 1.05, smooth) < calibrated(c, None, smooth)).all())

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
        """The lit front of a ball: within 5.5/255 per channel for every check yarn, the pale warm ones too."""
        try:
            from .render import Renderer
            r = Renderer(300, 1)
        except Exception as ex:  # noqa: BLE001 - no OpenGL on this machine
            self.skipTest(f"no OpenGL: {ex}")
        try:
            for name, rgb in calibrate.CHECK.items():
                card = np.array(rgb) / 255.0
                # (the old per-channel inverse rendered cream 245/230/199 as 234/228/188)
                np.testing.assert_allclose(calibrate.measure(card, r) * 255.0, yarn_seen(card) * 255.0, atol=5.5, err_msg=name)
        finally:
            r.release()


if __name__ == "__main__":
    unittest.main()
