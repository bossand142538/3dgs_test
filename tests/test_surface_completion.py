"""A local tangent must never supply a missing or altered stereo range."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from complete_surfaces import plane_samples


class PlaneCompletionTest(unittest.TestCase):
    def test_sloped_plane_with_a_small_hole(self):
        y, x = np.mgrid[:100, :100]
        actual = 1 / (.25 + .0002*x + .00035*y)
        depth = actual.copy()
        depth[43:55, 43:55] = 0
        x, y, estimate, _ = plane_samples(depth)
        gap = depth[y, x] == 0
        self.assertGreater(len(estimate), 0)
        self.assertFalse(gap.any())
        np.testing.assert_array_equal(estimate, actual[y, x])

    def test_orientation_fit_does_not_change_measured_range(self):
        depth = np.ones((100,100))
        depth[8::9,8::9] += .012
        depth[20,20] = np.nan
        x,y,z,_ = plane_samples(depth)
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(np.any(z>1))
        np.testing.assert_array_equal(z,depth[y,x])

    def test_depth_step_and_unbounded_region(self):
        depth = np.ones((100, 100))
        depth[:, 49:52] = 0
        depth[:, 52:72] = 2
        depth[:, 72:] = 0
        x, y, _, _ = plane_samples(depth)
        self.assertTrue(np.all(depth[y, x] > 0))


if __name__ == "__main__":
    unittest.main()
