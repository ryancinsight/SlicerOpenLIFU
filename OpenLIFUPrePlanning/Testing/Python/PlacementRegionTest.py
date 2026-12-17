"""Synthetic registered geometry. No device or acoustic solver."""
from types import SimpleNamespace as Obj
import unittest

import numpy as np
import vtk

from OpenLIFULib.ear_screen import AirVoxels, EarVoxels, EarScreen, OrbitalVoxels
from OpenLIFULib.element_paths import ElementPaths
from OpenLIFULib.placement_region import contact_pose, PlacementRegion, Surface
from OpenLIFULib.steering_geometry import Envelope


class PlacementRegionTest(unittest.TestCase):
    def setUp(self):
        self.options = Obj(steering_limits=[[-50, 50]]*3, units="mm", transducer_steering_center_distance=50.)
        self.grid = np.eye(4)
        self.grid[:3, 3] = [-16., -10., 30.]
        self.mask = np.ones((15, 21, 33), np.uint8)
        self.mask[:, :4, :6] = 0
        labels = np.zeros((81, 81, 81), np.uint8)
        labels[1, 1, 1], labels[-2, 1, 1] = 1, 2
        affine = np.eye(4)
        affine[:3, 3] = [-40, -40, -10]
        ears = EarVoxels(labels, affine)
        orbits = OrbitalVoxels(labels, affine, [0., 1., 0.])
        labels.fill(0)
        labels[37:43, 37:43, 49:52] = 1
        air = AirVoxels(labels, affine)
        face = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
        self.screen = EarScreen(ears, [[-2, -2, -3], [2, 2, 0]], face,
                                [[0., 0., 40.]], 1., air=air, orbits=orbits, spokes=4)

    def test_review_distinguishes_individual_paths_from_combined_bounds(self):
        from OpenLIFULib.placement_region import placement_report
        housing = Obj(overlaps=lambda p: False, paths=ElementPaths(self.screen))
        self.screen.points = np.array([[-14., 0., 40.], [14., 0., 40.]])
        text = placement_report(self.screen, housing, np.eye(4))
        self.assertIn("2/2 targets unflagged", text)
        self.assertIn("10/10 foci across 1 element", text)
        self.assertTrue(self.screen.conflicts(np.eye(4)).any())
        self.assertNotIn("Possible overlap", text)
        self.assertNotIn("combined", text)
        self.screen.points[0, 0] = 0.
        housing.overlaps = lambda p: True
        text = placement_report(self.screen, housing, np.eye(4))
        self.assertIn("cover · possible overlap", text)
        self.assertIn("1/2 targets unflagged", text)
        self.assertIn("CT air 1", text)
        self.screen.air = None
        with self.assertRaisesRegex(ValueError, "Missing"):
            placement_report(self.screen, housing, np.eye(4))

    def test_front_surface_and_standoff(self):
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(50)
        sphere.SetThetaResolution(96)
        sphere.SetPhiResolution(96)
        sphere.Update()
        surface = Surface(sphere.GetOutput())
        p, n = surface.pick([-100, 0, 0], [100, 0, 0])
        np.testing.assert_allclose(p, [-50, 0, 0], atol=.05)
        self.assertGreater(n[0], .999)
        self.assertIsNone(surface.pick([0, 0, 100], [0, 0, 80]))
        stand = np.eye(4)
        stand[:3, 3] = [3, 0, -8]
        pose = contact_pose(p, n, [0, 0, 1], 90, stand)
        np.testing.assert_allclose((pose @ np.linalg.inv(stand))[:3, 3], p)
        np.testing.assert_allclose(pose[:3, 2], n)
        self.assertGreater(pose[2, 3], 2.9)
        with self.assertRaises(ValueError):
            contact_pose(p, n, n, 0, stand)

    def test_oriented_envelope_and_intersection(self):
        original = self.mask.copy()
        self.grid[:3, :2] = self.grid[:3, [1, 0]] * [1, -1]
        self.grid[:2, 3] = [10, -16]
        region = PlacementRegion(self.mask, self.grid)
        pose = np.eye(4)
        limits = Envelope(13, 30, 60)
        inside = region.inside(pose, limits, self.options, 1.)
        self.assertTrue(0 < inside.sum() < len(inside))
        rotated = contact_pose([0, 0, 0], [1, 0, 0], [0, 0, 1], 0, pose)
        self.assertFalse(region.inside(rotated, limits, self.options, 1.).any())
        housing = Obj(overlaps=lambda _: False, paths=ElementPaths(self.screen))
        fill = region.distribute(pose, limits, self.options, self.screen, housing, [8]*3, 50)
        self.assertGreater(fill.rejected, 0)
        self.assertLessEqual(fill.covered, fill.inside)
        self.assertTrue((limits.margins(fill.points) > 1).all())
        self.assertFalse(self.screen.air.membership(fill.points).any())
        ijk = np.rint((fill.points-self.grid[:3, 3]) @ self.grid[:3, :3]).astype(int)
        self.assertTrue(original[tuple(ijk.T[::-1])].all())
        np.testing.assert_array_equal(original, self.mask)
        with self.assertRaisesRegex(ValueError, "Housing"):
            region.distribute(pose, limits, self.options, self.screen, Obj(overlaps=lambda _: True), [8]*3, 50)
        self.options.steering_limits = [[-20, 20], [-20, 20], [0, 50]]
        with self.assertRaisesRegex(ValueError, "outside"):
            region.distribute(pose, limits, self.options, self.screen, housing, [8]*3, 50)
