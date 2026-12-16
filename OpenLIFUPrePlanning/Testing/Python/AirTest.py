"""Synthetic registered CT cavities and cropped views."""
import unittest

import numpy as np

from OpenLIFULib.ct_air import AIR_HU, segment_air


class AirTest(unittest.TestCase):
    def setUp(self):
        self.ct = np.full((88, 80, 6), -970., dtype=np.float32)
        self.ct[10:78, 8:70] = 38.
        self.ct[15:73, 15:20] = 900.
        self.ct[30:58, 12:43] = -900.   # large cavity, clipped on part of scan
        self.ct[:, :22, :2] = -1024.
        self.ct[:32, 47:53] = -740.    # small passage open to room air
        self.ct[50, 55] = -1024.       # enclosed saturated air
        self.ct[65, 55] = AIR_HU

    def test_channels_crops_and_background(self):
        prior = self.ct.copy()
        mask = segment_air(self.ct, np.eye(4))
        np.testing.assert_array_equal(self.ct, prior)
        self.assertTrue(mask[38, 23].all())
        self.assertTrue(mask[38, 17, 2:].all())
        self.assertTrue(mask[20, 50].all())
        self.assertTrue(mask[50, 55].all())
        self.assertFalse(mask[65, 55].any())
        self.assertFalse(mask[:10].any())
        self.assertFalse(mask[:, :22, :2].any())
        self.assertFalse(mask[self.ct >= AIR_HU].any())

    def test_padding_rim_does_not_seal_wide_notch(self):
        self.ct[:3] = self.ct[-3:] = -1024.
        self.ct[:, :3] = self.ct[:, -3:] = -1024.
        self.ct[20:52, :40, 3:] = -980.
        self.ct[:, :3] = -1024.
        mask = segment_air(self.ct, np.eye(4))
        self.assertFalse(mask[35, 25, 3:].any())
        self.assertTrue(mask[38, 23, :2].all())

    def test_zero_strip_and_orientation(self):
        self.ct[:, -3:] = -1024.
        self.ct[:, -4] = 0.
        self.ct[60:64, -12:-4] = 20.
        grid = np.diag([.7, .65, 1.6, 1.])
        mask = segment_air(self.ct, grid)
        self.assertFalse(mask[:, 71:].any())
        grid[:3, 0] *= -1
        other = segment_air(self.ct[::-1].transpose(2, 0, 1), grid[:, [2, 0, 1, 3]])
        np.testing.assert_array_equal(mask[::-1].transpose(2, 0, 1), other)

    def test_bad_inputs_or_empty_mask_do_not_pass(self):
        with self.assertRaises(ValueError):
            segment_air(self.ct / 1024, np.eye(4))
        with self.assertRaises(ValueError):
            segment_air(self.ct, np.zeros((4, 4)))
        empty = np.full_like(self.ct, -900.)
        empty[20:30, 20:30] = 850.
        with self.assertRaisesRegex(ValueError, "No internal"):
            segment_air(empty, np.eye(4))
        self.ct[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            segment_air(self.ct, np.eye(4))
