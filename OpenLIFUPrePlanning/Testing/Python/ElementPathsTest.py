"""Synthetic element-to-focus contact tests in continuous voxel coordinates."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from OpenLIFULib.ear_screen import AirVoxels, EarScreen, EarVoxels, OrbitalVoxels
from OpenLIFULib.element_paths import ElementPaths, _intersect, _test


def face(x, size=.3):
    return np.array([[x-size, -size, 0.], [x-size, size, 0.],
                     [x+size, size, 0.], [x+size, -size, 0.]])


def screen(aperture, air, radius=0., spokes=0, center=True, pose=None):
    grid = np.eye(4) if pose is None else pose.copy()
    grid[:3, 3] -= grid[:3, :3] @ [16., 16., 1.]
    labels = np.zeros((33, 33, 32), np.uint8)
    labels[0, 0, 0], labels[-1, 0, 0] = 1, 2
    ears = EarVoxels(labels, grid)
    orbits = OrbitalVoxels(labels, grid, [0, 1, 0])
    labels.fill(0)
    for cell in air:
        labels[tuple(np.add(cell, [16, 16, 1]))] = 1
    return EarScreen(ears, [[-10, -10, -1], [10, 10, 0]], np.vstack(aperture), [[0., 0., 20.]],
                     radius, air=AirVoxels(labels, grid), orbits=orbits, spokes=spokes, center=center)


class ElementPathsTest(unittest.TestCase):
    def test_empty_space_between_elements_and_between_targets(self):
        s = screen([face(-6), face(6)], [(0, 0, 10)])
        self.assertTrue(s.conflicts(np.eye(4))[2, 1])
        paths = ElementPaths(s)
        self.assertFalse(paths.conflicts(s, np.eye(4), s.points).any())
        s = screen([face(0)], [(0, 0, 10)])
        hits = ElementPaths(s).conflicts(s, np.eye(4), [[-8., 0., 20.], [8., 0., 20.], [0., 0., 20.]])
        self.assertEqual(hits[:, 0, 2].tolist(), [False, False, True])

    def test_full_face_not_only_axis_and_closed_voxel_edge(self):
        s = screen([face(0, 5.)], [(3, 0, 10)])
        self.assertTrue(ElementPaths(s).conflicts(s, np.eye(4), s.points)[0, 0, 2])
        s = screen([face(0, 4.)], [(3, 0, 10)])
        self.assertFalse(ElementPaths(s).conflicts(s, np.eye(4), s.points).any())
        s = screen([face(0, .5)], [(1, 0, 0)])
        self.assertTrue(ElementPaths(s).conflicts(s, np.eye(4), s.points)[0, 0, 2])

    def test_separate_spokes_rotated_pose_and_no_centre(self):
        pose = np.array([[0., -1., 0., 40.], [1., 0., 0., -6.],
                         [0., 0., 1., 10.], [0., 0., 0., 1.]])
        for center in (False, True):
            s = screen([face(0)], [(2, 0, 10), (1, 1, 10)], 4., 4, center, pose)
            world = s.points @ pose[:3, :3].T + pose[:3, 3]
            hits = ElementPaths(s).conflicts(s, pose, world)
            self.assertEqual(hits[0, :, 2].tolist(), [False]*int(center)+[True, False, False, False])
            self.assertEqual(hits.sum(), 1)
        s.spokes = None
        with self.assertRaisesRegex(ValueError, "complete Wheel"):
            ElementPaths(s).conflicts(s, pose, world)

    def test_oblique_grid_and_run_endpoints(self):
        s = screen([face(0)], [(i, 0, 10) for i in range(-8, 2)])
        for mask in (s.shapes, s.air, s.orbits):
            # Use the actual constructors so the run starts are in world mm.
            grid = mask.affine.copy()
            grid[:3, :3] = [[-.8, -.6, 0.], [-.6, .8, 0.], [0., 0., 1.5]]
            grid[:3, 3] = -grid[:3, :3] @ [16., 16., 1.]
            if mask is s.air:
                s.air = AirVoxels(mask.labels, grid)
            elif mask is s.shapes:
                s.shapes = EarVoxels(mask.labels, grid)
            else:
                s.orbits = OrbitalVoxels(mask.labels, grid, [0, 1, 0])
        path = ElementPaths(s)
        self.assertEqual(len(path.cells), 14)
        self.assertTrue(path.conflicts(s, np.eye(4), s.points)[0, 0, 2])
        s.aperture[:] = 0
        with self.assertRaisesRegex(ValueError, "element faces"):
            path.conflicts(s, np.eye(4), s.points)

    def test_reused_path_index_rejects_changed_mask(self):
        s = screen([face(0)], [(0, 0, 10)])
        paths = ElementPaths(s)
        s.air = screen([face(0)], [(1, 0, 10)]).air
        with self.assertRaisesRegex(ValueError, "masks changed"):
            paths.conflicts(s, np.eye(4), s.points)

    def test_split_preserves_new_labels_and_commands_after_earlier_hits(self):
        faces = np.stack([face(-8.), face(8.)])
        foci = np.array([[0., 0., 20.], [0., 8., 20.], [0., -8., 20.]])
        cells = np.array([[-4., 0., 10.], [4., 0., 10.], [4., 4., 10.],
                          [-4., -4., 10.], [-5., -4., 10.], [0., 0., 10.]])
        groups = np.array([0, 1, 2, 3, 3, 4])
        hits = np.zeros((3, 5), bool)
        with patch("OpenLIFULib.element_paths._BATCH", 2):
            _test(faces, foci, cells, groups, np.arange(3), hits)
        np.testing.assert_array_equal(hits, [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])

    def test_against_convex_feasibility_and_subdivision(self):
        rng = np.random.default_rng(704)
        faces = rng.normal(size=(5, 4, 3))
        foci = rng.normal(size=(7, 3))
        cells = rng.normal(size=(18, 3))
        expected = np.zeros((7, 5), bool)
        for i, p in enumerate(foci):
            for j, f in enumerate(faces):
                rows = _intersect(np.repeat(f[None], len(cells), axis=0),
                                  np.repeat(p[None], len(cells), axis=0), cells)
                expected[i, j] = bool(len(rows))
                if j == 0:
                    vertices = np.vstack((f, p))
                    for k, cell in enumerate(cells):
                        feasible = linprog(np.zeros(5), np.vstack((vertices.T, -vertices.T)),
                                           np.r_[cell+.5, .5-cell], np.ones((1, 5)), [1.])
                        self.assertEqual(feasible.success, k in rows)
        hits = np.zeros_like(expected)
        with patch("OpenLIFULib.element_paths._BATCH", 12):
            for j, f in enumerate(faces):
                _test(f[None], foci, cells, np.full(len(cells), j), np.arange(7), hits)
        np.testing.assert_array_equal(hits, expected)
