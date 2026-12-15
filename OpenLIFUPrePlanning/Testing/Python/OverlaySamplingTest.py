"""Synthetic geometry tests for automatic overlay distribution."""
import unittest
from unittest.mock import patch

import numpy as np

from OpenLIFULib.overlay_sampling import MAX_POINTS, distribute_points, ellipsoid_fill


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

    def test_linear_overlap_and_diameters(self):
        line = np.ones((1, 1, 21), dtype=np.uint8)
        for overlap, expected in ((0, [5, 15]), (50, [5, 10, 15]), (60, [4, 8, 12, 16])):
            points, extra = ellipsoid_fill(line, np.eye(4), [10, 2, 2], overlap)
            self.assertEqual(extra, 0)
            np.testing.assert_allclose(points[:, 0], expected)
            np.testing.assert_array_equal(points[:, 1:], 0)
        points, extra = ellipsoid_fill(line, np.eye(4), [30, 2, 2], 60)
        np.testing.assert_array_equal(points, [[10, 0, 0]])
        self.assertEqual(extra, 0)

    def test_fill_oblique_disconnected_and_hollow(self):
        mask = np.zeros((10, 14, 25), dtype=np.uint8)
        mask[:7, 1:12, :15] = 1
        mask[:, 4:10, 2:12] = 0
        mask[-1, -1, -1] = 1
        before = mask.copy()
        matrix = np.array([[0, -1, 0.4, 30], [0.6, 0, 0, 10], [0, 0, -2, -1], [0, 0, 0, 1]])
        voxels = np.argwhere(mask)[:, ::-1] @ matrix[:3, :3].T + matrix[:3, 3]
        for widths in ([11, 5, 4], [4, 5, 11]):
            for overlap in (0, 60):
                points, extra = ellipsoid_fill(mask, matrix, widths, overlap)
                self.assertGreater(extra, 0)
                self.assertEqual(len(points), len(np.unique(points, axis=0)))
                np.testing.assert_array_equal(points, ellipsoid_fill(mask, matrix, widths, overlap)[0])
                ijk = (points - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
                self.assertTrue(mask[tuple(ijk.round().astype(int).T[::-1])].all())
                # Independent exhaustive check in physical coordinates.
                distance = np.linalg.norm((voxels[:, None] - points) * 2 / widths, axis=2)
                self.assertLessEqual(distance.min(axis=1).max(), 1 + 1e-9)
        np.testing.assert_array_equal(mask, before)

    def test_empty_lattice_and_limits(self):
        mask = np.zeros((1, 1, 7), dtype=bool)
        mask[0, 0, [0, 6]] = True
        points, extra = ellipsoid_fill(mask, np.eye(4), [7, 2, 2], 60)
        self.assertEqual(extra, 2)
        np.testing.assert_array_equal(points[:, 0], [0, 6])
        for overlap in (True, np.nan, -1, 100, 110):
            with self.assertRaises(ValueError):
                ellipsoid_fill(mask, np.eye(4), [7, 2, 2], overlap)
        for widths in ([0, 2, 2], [-1, 1, 2], [2, np.inf, 2], [2, 3], [1e-12, 2, 2]):
            with self.assertRaises(ValueError):
                ellipsoid_fill(mask, np.eye(4), widths, 60)
        with patch("OpenLIFULib.overlay_sampling.MAX_AUTO_POINTS", 1):
            for widths in ([7, 2, 2], [2, 2, 2]):
                with self.assertRaisesRegex(ValueError, "partial"):
                    ellipsoid_fill(mask, np.eye(4), widths, 60)

    def test_voxel_face_after_translation(self):
        mask = np.array([[[1, 0, 0, 1]]], dtype=np.uint8)
        affine = np.diag([0.3, 1, 1, 1])
        affine[0, 3] = -100
        points, _ = ellipsoid_fill(mask, affine, [0.6, 2, 2], 0)
        indices = np.rint((points[:, 0] + 100) / 0.3).astype(int)
        np.testing.assert_array_equal(np.sort(indices), [0, 3])
