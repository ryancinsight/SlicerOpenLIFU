"""Synthetic CT detection checks, without case coordinates or saved contours."""
import unittest
from unittest.mock import patch

import numpy as np

from OpenLIFULib.ear_landmarks import find_ear_candidates


def fixture():
    # Two dense blocks with a cavity, adjacent air columns and thin lateral folds.
    i, j, k = np.ogrid[-85:86, -31:32, -28:29]
    ct = np.zeros((171, 63, 57), dtype=np.float32)
    ct[np.broadcast_to(abs(i) > 67, ct.shape)] = -1000
    for side in (-1, 1):
        d = side * i - 36
        ct[(abs(d) <= 5) & (abs(j) <= 5) & (abs(k) <= 5)] = 2000
        ct[d**2 + j**2 + k**2 <= 4] = 100
        ct[(d >= 2) & (d <= 21) & ((j - 8)**2 + (k + 2)**2 < 12)] = -1000
        ct[(d >= 38) & (d <= 41) & (abs(j) < 10) & (abs(k) < 14)] = 0
    affine = np.eye(4)
    affine[:3, 3] = [-85, -31, -28]
    return ct, affine


class EarLandmarkTest(unittest.TestCase):
    def test_find_both_sides_without_prior_masks(self):
        ct, affine = fixture()
        original = ct.copy()
        for side, ear in zip((-1, 1), find_ear_candidates(ct, affine)):
            np.testing.assert_allclose(ear.inner, [36 * side, 0, 0], atol=2)
            np.testing.assert_allclose(ear.outer, [75 * side, 0, 0], atol=2)
            self.assertGreater(len(ear.canal), 14)
            np.testing.assert_allclose(ear.canal[:, 1], 8, atol=1)
            self.assertTrue((side * np.diff(ear.canal[:, 0]) > 0).all())
        np.testing.assert_array_equal(ct, original)

    def test_native_storage_and_oblique_ras(self):
        ct, affine = fixture()
        rotation = np.array([[.96, -.28, 0, 180], [.28, .96, 0, 94],
                             [0, 0, 1, -32], [0, 0, 0, 1]])
        reverse = np.eye(4)
        reverse[0, 0], reverse[0, 3] = -1, len(ct) - 1
        for side, ear in zip((-1, 1), find_ear_candidates(ct[::-1], rotation @ affine @ reverse)):
            expected = rotation @ [36 * side, 0, 0, 1]
            np.testing.assert_allclose(ear.inner, expected[:3], atol=2)
            self.assertIsNotNone(ear.outer)

    def test_no_fold_is_not_extrapolated(self):
        ct, affine = fixture()
        ct[:16] = -1000
        left, right = find_ear_candidates(ct, affine)
        self.assertIsNone(left.outer)
        self.assertIsNotNone(right.outer)

    def test_oblique_crop_or_padding_cannot_supply_air_gap(self):
        from OpenLIFULib.ear_landmarks import _outer_point

        # Some lateral rays enter a uniform slab from outside its oblique
        # field of view. There is no measured air or fold on those rays.
        slab = np.zeros((100, 70, 70), dtype=np.float32)
        inner = np.array([5., 4., 35.])
        track = np.array([[18., 0., 0.]])
        for padding in (0, 12):
            slab[:, :padding] = -1024.
            for a in (.28, .1):
                b = np.sqrt(1 - a * a)
                basis = np.array([[b, -a, 0], [a, b, 0], [0, 0, 1.]])
                self.assertIsNone(_outer_point(slab, np.eye(4), inner, basis, track))

    def test_missing_canal_or_side_and_uniform_image_rejected(self):
        ct, affine = fixture()
        ct[:85][ct[:85] < -500] = 0
        with self.assertRaisesRegex(ValueError, "No paired"):
            find_ear_candidates(ct, affine)
        ct[:85] = 0
        with self.assertRaisesRegex(ValueError, "No paired"):
            find_ear_candidates(ct, affine)
        with self.assertRaisesRegex(ValueError, "No paired"):
            find_ear_candidates(np.zeros_like(ct), affine)

    def test_implausible_images_and_geometry(self):
        ct, affine = fixture()
        for grid in (np.diag([1, 1, 0, 1]), np.diag([1, 1, 4, 1]),
                     np.full((4, 4), np.nan), np.triu(np.ones((4, 4)))):
            with self.assertRaises(ValueError):
                find_ear_candidates(ct, grid)
        ct[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            find_ear_candidates(ct, affine)

    def test_ambiguous_pairs_not_silently_selected(self):
        ct, affine = fixture()
        peaks = np.array([[-36., 0, 0], [36., 0, 0], [-36., 22, 0], [36., 22, 0]])
        with patch("OpenLIFULib.ear_landmarks._peaks", return_value=(peaks, np.ones(4))), \
                patch("OpenLIFULib.ear_landmarks._canal", return_value=(np.ones((14, 3)), np.eye(3))):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                find_ear_candidates(ct, affine)
