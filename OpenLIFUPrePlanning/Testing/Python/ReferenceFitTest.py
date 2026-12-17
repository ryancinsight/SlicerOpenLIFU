"""Reference fits are per-target and must clear both steering and all exclusions."""
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh

from OpenLIFULib.ear_screen import AirVoxels, EarScreen, EarVoxels, OrbitalVoxels
from OpenLIFULib.reference_fit import check_reference, find_reference
from OpenLIFULib.steering_geometry import Envelope


class ReferenceFitTest(unittest.TestCase):
    def setUp(self):
        self.options = SimpleNamespace(units="mm", steering_limits=[[-50., 50.]] * 3,
                                       transducer_steering_center_distance=50.)
        grid = np.eye(4)
        grid[:3, 3] = [-30, -30, -10]
        labels = np.zeros((61, 61, 70), np.uint8)
        labels[5, 1, 1], labels[55, 1, 1] = 1, 2
        ears = EarVoxels(labels, grid)
        labels.fill(0)
        labels[40, 30, 50] = 1
        air = AirVoxels(labels, grid)
        labels.fill(0)
        labels[5, 40, 40], labels[55, 40, 40] = 1, 2
        eyes = OrbitalVoxels(labels, grid, [0., 1., 0.])
        self.body = trimesh.creation.box([4., 4., 4.])
        face = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
        self.screen = EarScreen(ears, self.body.bounds, face,
                                [[0, 0, 40], [10, 0, 40], [19.5, 0, 50], [0, 0, 50]], 1.,
                                air=air, orbits=eyes, spokes=4)

    def find(self):
        return find_reference(self.screen, [np.eye(4)], np.eye(4), self.body.vertices,
                              self.body.faces, Envelope(), self.options)

    def check(self, result):
        check_reference(self.screen, result, self.body.vertices, self.body.faces, Envelope(), self.options)

    def test_excludes_air_and_incomplete_wheel_no_changes(self):
        points = self.screen.points.copy()
        result = self.find()
        self.assertEqual(sorted(result.indices), [0, 3])
        self.assertEqual(result.anchor, 3)
        self.check(result)
        np.testing.assert_array_equal(points, self.screen.points)
        self.screen.points[result.anchor] = [10., 0., 40.]
        with self.assertRaises(ValueError):
            self.check(result)

    def test_native_depth_limit_and_invalid_mesh(self):
        result = self.find()
        self.options.steering_limits[2] = [-5., 0.]
        with self.assertRaises(ValueError):
            self.check(result)
        with self.assertRaisesRegex(ValueError, "No screened reference"):
            self.find()
        self.body.update_faces(np.arange(4))
        with self.assertRaises(ValueError):
            self.find()

    def test_spoke_or_housing_contact_is_not_accepted(self):
        result = self.find()
        self.screen.points[:] = [9.25, 0., 40.]
        with self.assertRaises(ValueError):
            self.find()
        self.screen.points[:] = [0., 0., 40.]
        self.body.apply_translation([10., 0., 40.])
        with self.assertRaises(ValueError):
            self.check(result)
