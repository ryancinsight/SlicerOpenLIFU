"""Closed synthetic housings, including a gap inside the overall bounding box."""
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh

from OpenLIFULib.ear_screen import AirVoxels, EarVoxels, OrbitalVoxels
from OpenLIFULib.housing_geometry import HousingGeometry


class HousingGeometryTest(unittest.TestCase):
    def setUp(self):
        grid = np.eye(4)
        grid[0, 0], grid[0, 3] = -1., 40.
        labels = np.zeros((61, 61, 61), np.uint8)
        labels[40, 30, 30] = 1
        labels[10, 30, 30] = 2
        self.ears = EarVoxels(labels, grid)
        labels.fill(0)
        labels[40, 48, 30] = 1
        air = AirVoxels(labels, grid)
        labels.fill(0)
        labels[40, 15, 15] = 1
        labels[10, 15, 15] = 2
        eyes = OrbitalVoxels(labels, grid, [0., 1., 0.])
        aperture = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        self.screen = SimpleNamespace(shapes=self.ears, air=air, orbits=eyes, aperture=aperture)
        self.box = trimesh.creation.box([6., 6., 6.])

    @staticmethod
    def pose(x, y, z):
        p = np.eye(4)
        p[:3, 3] = [x, y, z]
        return p

    def test_inside_touch_and_clear(self):
        obj = HousingGeometry(self.screen, self.box.vertices, self.box.faces)
        self.assertTrue(obj.overlaps(self.pose(0, 30, 30)))
        self.assertTrue(obj.overlaps(self.pose(0, 30, 33.5)))
        self.assertTrue(obj.overlaps(self.pose(0, 48, 30)))
        self.assertFalse(obj.overlaps(self.pose(0, 39, 30)))
        p = self.pose(4.5, 30, 30)
        p[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        self.assertTrue(obj.overlaps(p))

    def test_projection_only_forward_and_across_triangle_interior(self):
        obj = HousingGeometry(self.screen, self.box.vertices, self.box.faces)
        self.assertTrue(obj.overlaps(self.pose(0, 85, 15)))
        self.assertTrue(obj.overlaps(self.pose(30, 50, 18.5)))
        self.assertFalse(obj.overlaps(self.pose(0, 6, 15)))
        self.assertFalse(obj.overlaps(self.pose(0, 85, 21)))

    def test_disjoint_parts_with_ear_or_orbit_in_gap(self):
        mesh = trimesh.util.concatenate([self.box.copy().apply_translation([x, 0, 0]) for x in [-12., 12.]])
        self.screen.aperture = np.vstack([self.screen.aperture+[x, 0., 0.] for x in (-12., 12.)])
        obj = HousingGeometry(self.screen, mesh.vertices, mesh.faces)
        self.assertFalse(obj.overlaps(self.pose(0, 30, 30)))
        self.assertFalse(obj.overlaps(self.pose(0, 85, 15)))
        self.assertTrue(obj.overlaps(self.pose(12, 30, 30)))

    def test_element_face_over_orbit_even_when_housing_is_clear(self):
        self.screen.aperture[:, 0] -= 12.
        obj = HousingGeometry(self.screen, self.box.vertices, self.box.faces)
        self.assertTrue(obj.overlaps(self.pose(12, 85, 15)))
        self.assertFalse(obj.overlaps(self.pose(12, 6, 15)))

    def test_unusable_mesh_or_grid_fails(self):
        for faces in (self.box.faces[1:], [[1, 2, 100]], []):
            with self.assertRaises(ValueError):
                HousingGeometry(self.screen, self.box.vertices, faces)
        self.screen.shapes = None
        with self.assertRaises(ValueError):
            HousingGeometry(self.screen, self.box.vertices, self.box.faces)
