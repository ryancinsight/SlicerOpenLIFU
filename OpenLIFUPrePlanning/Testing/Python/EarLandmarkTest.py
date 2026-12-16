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
    def test_head_profile_without_air_extends_to_far_edge(self):
        from OpenLIFULib.ear_segmentation import _scalp

        solid = np.full((80, 108, 108), 50., dtype=np.float32)
        depth, _ = _scalp(solid, np.eye(4), np.array([0., 50., 52.]), np.eye(3))
        np.testing.assert_allclose(depth, 75.)
        air, _ = _scalp(solid - 1000, np.eye(4), np.array([0., 50., 52.]), np.eye(3))
        np.testing.assert_allclose(air, 0.)

    def test_seeded_native_segmentation_preserves_grid_and_air_gaps(self):
        from OpenLIFULib.ear_segmentation import segment_ears

        ct, affine = fixture()
        original = ct.copy()
        pair = find_ear_candidates(ct, affine)
        labels = segment_ears(ct, affine, pair)
        self.assertEqual(labels.shape, ct.shape)
        for code, side in enumerate((-1, 1), 1):
            for x, y, z in ((75, 0, 0), (36, 0, 0), (48, 8, -2)):
                self.assertEqual(labels[85 + side * x, 31 + y, 28 + z], code)
            self.assertEqual(labels[85 + side * 70, 31, 28], 0)
        reverse = np.eye(4)
        reverse[0, 0], reverse[0, 3] = -1, len(ct) - 1
        flipped = segment_ears(ct[::-1], affine @ reverse, pair)
        np.testing.assert_array_equal(labels, flipped[::-1])
        np.testing.assert_array_equal(ct, original)
        with self.assertRaisesRegex(ValueError, "order"):
            segment_ears(ct, affine, pair[::-1])
        ct[:15] = -1024
        with self.assertRaisesRegex(ValueError, "outer"):
            segment_ears(ct, affine, pair)
        pair[0].outer = None
        with self.assertRaisesRegex(ValueError, "Both outer"):
            segment_ears(ct, affine, pair)

    def test_union_only_adds_same_side_voxels(self):
        from OpenLIFULib.ear_segmentation import include_mr

        ct = np.array([[[1, 0, 0, 0, 2]]], dtype=np.uint8)
        mr = np.array([[[0, 1, 0, 2, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(include_mr(ct, mr), [[[1, 1, 0, 2, 2]]])
        self.assertEqual(ct.sum(), 3)
        self.assertEqual(mr.sum(), 3)
        for bad in (mr[..., :-1], ct[..., ::-1], mr * 2, np.zeros_like(mr)):
            with self.assertRaises(ValueError):
                include_mr(ct, bad)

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
