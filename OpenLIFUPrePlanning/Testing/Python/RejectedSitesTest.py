"""Synthetic phantom positions. Diagnostics must never create a candidate."""
from types import SimpleNamespace
import unittest

import numpy as np

from OpenLIFULib.ear_screen import AirVoxels, EarVoxels, OrbitalVoxels
from OpenLIFULib.rejected_sites import inspect_rejections
from OpenLIFULib.steering_geometry import Envelope


class RejectedSitesTest(unittest.TestCase):
    def setUp(self):
        grid = np.eye(4)
        grid[0, 0] = -2
        grid[:3, 3] = [10, -10, -5]
        labels = np.zeros((15, 20, 50), np.uint8)
        labels[5, 10, 5], labels[10, 10, 5] = 1, 2
        ears = EarVoxels(labels, grid)
        labels.fill(0)
        labels[5, 10, 45] = 1
        air = AirVoxels(labels, grid)
        labels.fill(0)
        labels[1, 8, 20], labels[8, 8, 20] = 1, 2
        eyes = OrbitalVoxels(labels, grid, [0, 1, 0])
        self.rolled = []

        def check(pose):
            self.rolled.append(pose)
            flags = np.zeros((5, 2), bool)
            flags[-1, 0] = len(self.rolled) == 1
            flags[:, 1] = True
            return flags

        self.screen = SimpleNamespace(shapes=ears, air=air, orbits=eyes,
                                      points=np.array([[0., 0., 40.], [0., 0., 50.]]), conflicts=check)
        self.stand = np.eye(4)
        self.stand[0, 3] = 4
        self.poses = np.stack([self.stand, np.eye(4)])
        self.poses[1, 2, 3] = 200

    def inspect(self, vertices):
        return inspect_rejections(self.screen, self.poses, self.stand, vertices, Envelope())

    def test_contacts_and_unreachable_site(self):
        original = self.poses.copy()
        result = self.inspect([[-4, 0, 0]])
        np.testing.assert_array_equal(result.counts, [2, 0])
        np.testing.assert_array_equal(result.ear_hits[0], [0, 0, 0])
        self.assertTrue(np.isnan(result.ear_hits[1]).all())
        np.testing.assert_array_equal(result.blocked, [0])
        self.assertEqual(result.roll_counts, (7, 0))
        self.assertFalse(self.rolled)
        np.testing.assert_array_equal(self.poses, original)
        self.assertIn("at most 2/2", result.summary())

    def test_boundary_not_reported_as_direct_and_roll_before_standoff(self):
        result = self.inspect([[-3, 0, 0]])
        self.assertTrue(np.isnan(result.ear_hits).all())
        np.testing.assert_array_equal(result.sites[0], [0, 0, 0])
        self.assertEqual(len(self.rolled), 7)
        self.assertEqual(result.roll_counts, (7, len(self.rolled) - 1))
        for pose in self.rolled:
            np.testing.assert_allclose((pose @ np.linalg.inv(self.stand))[:3, 3], 0., atol=1e-7)
        self.assertFalse(hasattr(result, "pose"))

    def test_registered_diagnostic_uses_mesh_instead_of_combined_bounds(self):
        solid = SimpleNamespace(overlaps=lambda pose: False)
        result = inspect_rejections(self.screen, self.poses, self.stand, [[-3, 0, 0]], Envelope(), solid)
        self.assertEqual(result.roll_counts, (7, 7))
        self.assertFalse(self.rolled)

    def test_invalid_geometry(self):
        for bad in ([], [[np.nan, 0, 0]], [0, 0, 0]):
            with self.assertRaises(ValueError):
                self.inspect(bad)
        self.stand[0, 0] = 2
        with self.assertRaises(ValueError):
            self.inspect([[0, 0, 0]])
