"""Synthetic geometry only, using millimetres in registered RAS."""
from types import SimpleNamespace as Obj
import unittest

import numpy as np

from OpenLIFULib.ear_screen import KEY, EarScreen, ear_boxes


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
