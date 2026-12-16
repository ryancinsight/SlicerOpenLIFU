"""Synthetic millimetre fixtures, runnable without a Slicer scene."""
import unittest

import numpy as np

from OpenLIFULib.steering_geometry import Envelope, PatternBounds, array_points, pose_difference, rigid_pose


class SteeringGeometryTest(unittest.TestCase):
    def test_depth_radius_and_pattern_edges(self):
        limits = Envelope()
        xyz = [[12, 16, 30], [0, 0, 110], [0, 0, 29], [0, 0, 111], [15, 20, 50]]
        np.testing.assert_allclose(limits.margins(xyz), [0, 0, -1, -1, -5])
        patterns = [[[19.5, 0, 55], [20.5, 0, 55]], [[1, 0, 55], [2, 0, 55]]]
        np.testing.assert_array_equal((limits.margins(patterns) >= 0).all(axis=1), [False, True])
        self.assertTrue((Envelope(21, 40, 60).margins(patterns) >= 0).all())

    def test_world_pose_and_metres(self):
        native = np.array([[0, 0, 1000, 100], [0, 1000, 0, -60], [-1000, 0, 0, 3], [0, 0, 0, 1]])
        pose = rigid_pose(native, 1000)
        np.testing.assert_allclose(array_points([[150, -61, 1]], pose), [[2, -1, 50]])
        self.assertEqual(native[0, 2], 1000)
        np.testing.assert_allclose(pose_difference(np.eye(4), pose), [np.sqrt(13609), 90, 90])

    def test_rotation_about_same_origin(self):
        roll = np.diag([-1, -1, 1, 1])
        np.testing.assert_allclose(pose_difference(np.eye(4), roll), [0, 180, 0])
        tilt = np.diag([-1, 1, -1, 1])
        np.testing.assert_allclose(pose_difference(np.eye(4), tilt), [0, 180, 180])
        np.testing.assert_allclose(pose_difference(roll, roll), 0)

    def test_ranking_count_then_margin_and_limit_edits(self):
        points = [[0, 0, 50], [10, 0, 50], [20, 0, 50]]
        poses = [np.eye(4) for _ in range(3)]
        poses[1][0, 3] = 5
        poses[2][0, 3] = 10
        self.assertEqual(Envelope().best_index(points, poses), 2)
        self.assertEqual(Envelope(radius=6).best_index(points, poses), 1)
        self.assertEqual(Envelope().best_index(points, [poses[0]] * 2), 0)

    def test_all_focus_bounds_round_outward(self):
        groups = np.array([[[0, 0, 50], [12, 16, 29.999]], [[20.001, 0, 50], [0, 0, 51.001]]])
        raw = PatternBounds.from_foci(groups)
        self.assertEqual(raw, PatternBounds(20.001, 29.999, 51.001))
        limits = raw.preview_limits()
        self.assertEqual(limits, Envelope(20.1, 29.9, 51.1))
        self.assertTrue((limits.margins(groups) >= 0).all())
        for trial in (Envelope(20, 29.9, 51.1), Envelope(20.1, 30, 51.1), Envelope(20.1, 29.9, 51)):
            self.assertTrue((trial.margins(groups) < 0).any())

    def test_unrepresentable_and_flat_patterns(self):
        for z in (0, 50, 500):
            point = [[[0, 0, z]]]
            limits = PatternBounds.from_foci(point).preview_limits()
            self.assertEqual(limits.radius, 0.1)
            self.assertAlmostEqual(limits.far - limits.near, 0.1)
            self.assertTrue((limits.margins(point) >= 0).all())
        for focus in ([0, 0, -1], [0, 0, 501], [501, 0, 2]):
            self.assertIsNone(PatternBounds.from_foci([[focus]]).preview_limits())
        for invalid in ([], [1, 2, 3], [[1, 2, 3]], [[[0, np.nan, 0]]]):
            with self.assertRaises(ValueError):
                PatternBounds.from_foci(invalid)

    def test_invalid_inputs(self):
        for args in ((1, 1, 1), (0, 0, 1), (1, -1, 2), (np.nan, 1, 2), (3, 1, np.inf)):
            with self.assertRaises(ValueError):
                Envelope(*args)
        for bad in (np.eye(3), np.eye(4)*np.nan, np.diag([1, 1, -1, 1]), np.diag([1, 1, 2, 1]),
                    np.diag([1, 1, 1, 2]), np.eye(4) + np.eye(4, k=1)):
            with self.assertRaises(ValueError):
                rigid_pose(bad)
        for points in ([], [[np.nan, 0, 55]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                array_points(points, np.eye(4))
        with self.assertRaises(ValueError):
            Envelope().best_index([[0, 0, 1]], [])


if __name__ == "__main__":
    unittest.main()
