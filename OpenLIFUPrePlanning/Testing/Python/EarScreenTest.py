"""Synthetic geometry only, using millimetres in registered RAS."""
from types import SimpleNamespace as Obj
import unittest

import numpy as np

from OpenLIFULib.ear_screen import KEY, EarScreen, EarVoxels, ear_boxes


class EarScreenTest(unittest.TestCase):
    def setUp(self):
        self.left = [[-1., -1., -4.], [1., 1., -3.]]
        self.right = [[30., -2., 20.], [32., 2., 30.]]
        self.attrs = {"phantom": True, KEY: {"left": self.left, "right": self.right}}
        self.session = Obj(session=Obj(session=Obj(attrs=self.attrs)))

    def screen(self, points=((0., 0., 40.),), radius=0.):
        return EarScreen(ear_boxes(self.session), [[-4, -4, -5], [4, 4, 0]],
                         [[-2, -2, 0], [2, 2, 0]], points, radius)

    def test_bilateral_body_path_and_touch(self):
        self.assertEqual(self.screen().conflicts(np.eye(4)).tolist(), [[True, False], [False, False]])
        self.right[:] = [[-1, 1, 10], [2, 2, 15]]
        self.assertEqual(self.screen().conflicts(np.eye(4)).tolist(), [[True, False], [False, True]])
        self.left[:] = [[4, 0, -2], [5, 1, 0]]
        self.assertTrue(self.screen().conflicts(np.eye(4))[0, 0])

    def test_expansion_for_spokes_and_all_targets(self):
        self.left[:] = [[10.5, -1, 39], [12, 1, 41]]
        points = [[0, 0, 40], [10, 0, 40]]
        self.assertFalse(self.screen(points).conflicts(np.eye(4)).any())
        self.assertTrue(self.screen(points, 1).conflicts(np.eye(4))[0, 1])

    def test_filter_preserves_pose_and_fails_when_all_blocked(self):
        screen = self.screen()
        with self.assertRaisesRegex(ValueError, "No sampled pose"):
            screen.filter_poses([np.eye(4)])
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[0, 3] = -20
        kept, text = screen.filter_poses([np.eye(4), pose])
        self.assertIn("1/2 retained", text)
        self.assertIs(kept[0], pose)

    def test_missing_invalid_and_nonphantom(self):
        self.attrs["phantom"] = False
        self.assertIsNone(ear_boxes(self.session))
        self.attrs["phantom"] = True
        self.left[0][0] = np.nan
        with self.assertRaises(ValueError):
            ear_boxes(self.session)
        del self.attrs[KEY]["left"]
        with self.assertRaises(ValueError):
            ear_boxes(self.session)
        del self.attrs[KEY]
        self.assertIsNone(ear_boxes(self.session))

    def test_voxel_holes_and_wheel_expansion(self):
        labels = np.zeros((31, 1, 51), dtype=np.uint8)
        affine = np.eye(4)
        affine[:3, 3] = [-15, 0, -5]
        labels[[0, -1], 0, 2] = 1  # bounding box straddles housing, labels do not
        labels[26:, 0, 45] = 2
        shapes = EarVoxels(labels, affine)
        source = self.screen(((0, 0, 40), (10, 0, 40)))
        def check(radius):
            return EarScreen(shapes, [[-4, -4, -5], [4, 4, 0]], source.aperture,
                             source.points, radius).conflicts(np.eye(4))
        self.assertFalse(check(0).any())
        self.assertEqual(check(.5).tolist(), [[False, False], [False, True]])
        self.assertEqual(shapes.counts(np.array([[0, 0, -3], [15, 0, -3], [10.5, 0, 40],
                                                [-15, 0, -3], [100, 0, 0]])).tolist(), [2, 1])

    def test_voxel_runs_match_individual_cells_in_oblique_grid(self):
        labels = np.zeros((29, 7, 11), dtype=np.uint8)
        labels[1:19, 2, 5:7] = 1
        labels[19:, 4, :] = 2
        labels[20:23, 4, 5] = 0
        affine = np.array([[-.6, -.4, 0, 8], [-.8, .3, 0, 5],
                           [0, 0, 2, -10], [0, 0, 0, 1]])
        shapes = EarVoxels(labels, affine)
        rng = np.random.default_rng(37)
        for _ in range(50):
            axes = rng.normal(size=(13, 3))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            centre = rng.uniform(-10, 10, 3) @ axes.T
            half = rng.uniform(2, 8)
            support = np.abs(axes @ affine[:3, :3]).sum(axis=1) * .5 + 1e-6
            expected = []
            for code in (1, 2):
                xyz = np.argwhere(labels == code) @ affine[:3, :3].T + affine[:3, 3]
                expected.append((np.abs(xyz @ axes.T - centre) <= half + support).all(axis=1).any())
            np.testing.assert_array_equal(shapes.intersections(axes, centre - half, centre + half), expected)

    def test_invalid_or_missing_voxels_and_key_change(self):
        labels = np.array([[[1, 0]]], dtype=np.uint8)
        with self.assertRaises(ValueError):
            EarVoxels(labels, np.eye(4))
        labels[0, 0, 1] = 2
        with self.assertRaises(ValueError):
            EarVoxels(labels, np.zeros((4, 4)))
        before = EarVoxels(labels, np.eye(4))
        labels[:] = 3 - labels
        self.assertNotEqual(before.key, EarVoxels(labels, np.eye(4)).key)
        labels[0, 0, 0] = 3
        with self.assertRaises(ValueError):
            EarVoxels(labels, np.eye(4))
