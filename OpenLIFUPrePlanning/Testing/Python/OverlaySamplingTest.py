"""Synthetic geometry tests for automatic overlay distribution."""
import unittest
from unittest.mock import patch

import numpy as np

from OpenLIFULib.overlay_sampling import MAX_POINTS, distribute_points


class OverlaySamplingTest(unittest.TestCase):
    def test_oblique_mask_with_holes(self):
        mask = np.ones((6, 9, 13), dtype=np.uint8)
        mask[:, 2:6, 1:11] = 0
        mask[3] = 0
        before = mask.copy()
        affine = np.array([[0, -2, 0.5, 50], [1, 0, 0, -7], [0, 0, 4, 9], [0, 0, 0, 1]])
        for count in (1, 2, 7, MAX_POINTS):
            ras = distribute_points(mask, affine, count)
            np.testing.assert_array_equal(ras, distribute_points(mask, affine, count))
            self.assertEqual(np.unique(ras, axis=0).shape, (count, 3))
            ijk = (ras - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T
            np.testing.assert_allclose(ijk, ijk.round())
            self.assertTrue(mask[tuple(ijk.round().astype(int).T[::-1])].all())
        np.testing.assert_array_equal(mask, before)

    def test_spacing_and_axis_order(self):
        mask = np.ones((2, 3, 5), dtype=bool)
        affine = np.diag([1, 1, 10, 1])
        np.testing.assert_array_equal(distribute_points(mask, affine, 2), [[2, 1, 0], [2, 1, 10]])
        mask[:] = False
        mask[1, 0, 3] = True
        np.testing.assert_array_equal(distribute_points(mask, affine, 1), [[3, 0, 10]])

    def test_reject_invalid_inputs(self):
        valid = np.ones((2, 3, 4), dtype=np.uint8)
        for count in (True, 1.5, -1, 0, 25, MAX_POINTS + 1):
            with self.assertRaises(ValueError):
                distribute_points(valid, np.eye(4), count)
        for mask in (valid[0], valid * 0, valid * 2, valid.astype(float), valid[:0]):
            with self.assertRaises(ValueError):
                distribute_points(mask, np.eye(4), 1)
        for geometry in (np.eye(3), np.zeros((4, 4)), np.eye(4) * np.nan, np.diag([0, 1, 1, 1])):
            with self.assertRaises(ValueError):
                distribute_points(valid, geometry, 1)
        with patch("OpenLIFULib.overlay_sampling.MAX_VOXELS", 23), self.assertRaises(ValueError):
            distribute_points(valid, np.eye(4), 1)
