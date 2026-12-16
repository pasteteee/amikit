"""Shape, count and material isolation of the optional chenille surface."""
import unittest
import numpy as np
from .toy import Toy
from .chenille import loop_height


class ChenilleTest(unittest.TestCase):
    def test_row_and_angular_seams(self):
        v = np.linspace(0., 1., 64)
        for n in (6, 13, 30, 55):
            a = loop_height(.1 * v, v, n, 7)
            b = loop_height(n + .1 * v, v, n, 7)
            np.testing.assert_allclose(a, b, atol=1e-8)
            np.testing.assert_allclose(loop_height(v, np.zeros_like(v), n, 3),
                                       loop_height(v, np.ones_like(v), n+6, 2), atol=1e-5)
            self.assertTrue(np.all((a >= 0.) & (a <= 1.)))

    def test_build_cache(self):
        spec = dict(name='dome', colours={'coat':'#aa6633'},
                    parts=[dict(id='body', rounds=['mr 6','inc 6 to 24','even 4','dec 6 to 6'], colour='coat')],
                    assembly=[dict(part='body')])
        a = Toy.cached(spec).build()[0]
        b = Toy.cached(spec).build(chenille=True)[0]
        c = Toy.cached(spec).build()[0]
        np.testing.assert_array_equal(a['V'], c['V'])
        np.testing.assert_array_equal(a['F'], b['F'])
        self.assertTrue(b['chenille'])
        self.assertNotIn('chenille', a)
        self.assertGreater(np.max(np.abs(a['V'] - b['V'])), .1)
        self.assertTrue(np.isfinite(b['N']).all())
