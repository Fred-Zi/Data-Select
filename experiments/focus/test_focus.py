import unittest
import numpy as np
from focus import image_mapping, layer_focus, project_area, target_area


class FocusInvariants(unittest.TestCase):
    def test_uniform_is_one_despite_clipping(self):
        r = np.arange(77).reshape(7, 11).astype(float)
        v = np.ones_like(r)
        v[:, :3] = 0
        t = target_area(r, v)
        vg, tg = project_area(v, (3, 5)), project_area(t, (3, 5))
        self.assertAlmostEqual(float(layer_focus(np.ones(15), vg, tg)), 1., places=12)
        self.assertAlmostEqual(t.sum(), .1*v.sum(), places=12)

    def test_boundary_ties_are_fractional(self):
        r = np.zeros((10, 10))
        r[:2] = 1
        t = target_area(r)
        np.testing.assert_array_equal(t[:2], .5)
        self.assertEqual(t[2:].sum(), 0)

    def test_positive_region_not_padded_with_background(self):
        r = np.zeros((10, 10)); r[0, 0] = 3
        t = target_area(r)
        self.assertEqual(t.sum(), 1)
        self.assertIsNone(target_area(np.zeros((3, 4))))
        self.assertIsNone(target_area(np.ones((3, 4))))

    def test_resampling_area_conserved(self):
        r = np.random.default_rng(42).uniform(size=(71, 133))
        for grid in [(3, 5), (8, 7), (72, 145)]:
            self.assertAlmostEqual(project_area(r, grid).mean(), r.mean(), places=12)

    def test_attention_uses_actual_multimage_positions(self):
        ids = [8, 9, 99, 99, 99, 99, 7, 99, 99, 3]
        maps = image_mapping(ids, [[1, 4, 4], [1, 2, 4]], 99, 2)
        self.assertEqual(maps[0]['positions'].tolist(), [2, 3, 4, 5])
        self.assertEqual(maps[1]['grid'], (1, 2))
        with self.assertRaises(ValueError):
            image_mapping(ids, [[1, 4, 4]], 99, 2)

    def test_failures_do_not_become_bottom_zero(self):
        self.assertIsNone(layer_focus(np.zeros(6), np.ones(6), np.ones(6)))
        with self.assertRaises(ValueError):
            layer_focus([np.nan]*6, np.ones(6), np.ones(6))


if __name__ == '__main__':
    unittest.main()
