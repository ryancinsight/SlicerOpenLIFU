"""Synthetic paired volumes. No case data or IO."""
from types import SimpleNamespace
import unittest

import numpy as np

from OpenLIFULib.orbit_regions import segment_orbits


class OrbitTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.eye(4)
        self.grid[:3, 3] = [-68, 25, -5]
        self.pair = [SimpleNamespace(inner=np.array([x, 0., 0.])) for x in (-38, 38)]
        self.ct = np.full((137, 105, 91), 35., np.float32)
        self.mr = np.full_like(self.ct, 650.)
        x, y, z = np.ogrid[:137, :105, :91]
        for center in (36, 100):
            self.mr[(x - center)**2 + (y - 51)**2 + (z - 47)**2 < 11**2] = 110
        self.ct[:, 58:] = -1024  # MR shows the front of both globes.
        self.ct[31:50, 29:32, 38:54] = 920  # limited posterior wall

    def test_drafts_include_mr_and_stop_at_wall(self):
        ct, mr = self.ct.copy(), self.mr.copy()
        mask, axis = segment_orbits(ct, mr, self.grid, self.pair)
        np.testing.assert_array_equal(axis, [0, 1, 0])
        for code, i in enumerate((36, 100), 1):
            self.assertEqual(mask[i, 51, 47], code)
            self.assertEqual(mask[i, 60, 47], code)
        self.assertEqual(mask[40, 30, 47], 0)
        self.assertEqual(mask[40, 23, 47], 0)
        self.assertFalse(mask[68].any())
        np.testing.assert_array_equal(ct, self.ct)
        np.testing.assert_array_equal(mr, self.mr)

    def test_ras_laterality_is_independent_of_storage(self):
        mask, _ = segment_orbits(self.ct, self.mr, self.grid, self.pair)
        self.grid[0, 0] = -1
        self.grid[0, 3] = 68
        other, _ = segment_orbits(self.ct[::-1], self.mr[::-1], self.grid, self.pair)
        np.testing.assert_array_equal(other[::-1], mask)

    def test_missing_or_mismatched_inputs_block(self):
        for bad in (self.mr[:-1], np.zeros_like(self.mr)):
            with self.assertRaises(ValueError):
                segment_orbits(self.ct, bad, self.grid, self.pair)
        self.mr[:68] = 650
        with self.assertRaisesRegex(ValueError, "Both globes"):
            segment_orbits(self.ct, self.mr, self.grid, self.pair)
        with self.assertRaises(ValueError):
            segment_orbits(self.ct, self.mr, self.grid, self.pair[::-1])
