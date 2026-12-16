"""Synthetic skin search and mandatory finalist checks. No subject data."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np
import vtk

from OpenLIFULib import placement_search as search
from OpenLIFULib.placement_region import Fill, NoCoverage, Surface
from OpenLIFULib.steering_geometry import rigid_pose


def finish(job):
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


class PlacementSearchTest(unittest.TestCase):
    def setUp(self):
        grid = np.eye(4)
        grid[:3, 3] = -20
        labels = np.zeros((41, 41, 41), np.uint8)
        mask = Obj(labels=labels, affine=grid)
        self.screen = Obj(air=mask, orbits=mask, shapes=mask, radius=1.,
                          aperture=np.array([[-1., 0., 0.], [1., 0., 0.]]))
        self.solid = Obj(vertices=np.array([[0., 0., 0.]]), overlaps=lambda p: False)
        self.limits = Obj(native=((-50., 50.),)*3, threshold=.8,
                          wheel_min=lambda xyz, radius: np.ones(xyz.shape[:-1]))
        self.options = Obj(steering_limits=self.limits.native, units="mm", transducer_steering_center_distance=0.)
        self.region = Obj(points=np.array([[0., 0., 10.]]))
        self.surface = Obj(pick=lambda a, b: ((a+b)/2, np.array([0., 0., 1.])))
        self.current = np.eye(4)
        self.current[0, 3] = -8

    def run_search(self, current=None):
        job = search.optimize(self.surface, self.region, self.screen, self.solid, np.eye(4), self.limits,
                              self.options, [8.]*3, 60., current)
        with patch.object(search, "_sites", return_value=[np.eye(4)]), patch.object(
                search, "_path_screen", return_value=Obj(conflicts=lambda pose: np.zeros((5, 2), bool))):
            return finish(job)

    def test_fibonacci_sites_and_roll(self):
        mesh = vtk.vtkSphereSource()
        mesh.SetRadius(70.)
        mesh.SetThetaResolution(144)
        mesh.SetPhiResolution(144)
        mesh.Update()
        sites = list(search._sites(Surface(mesh.GetOutput()), 64))
        self.assertGreater(len(sites), 60)
        for p in sites:
            rigid_pose(p)
            self.assertLess(p[:3, 3] @ p[:3, 2], -69.)
        turns = search._rotations([0, 90, 180, 270])
        np.testing.assert_allclose((sites[0] @ turns[1])[:3, 0], sites[0][:3, 1], atol=1e-8)

    def test_fine_roll_survives_local_shortlist(self):
        ranked = [(1, p) for p in search._rotations([0., 2., 4., 6., 8.])]
        self.assertEqual(len(search._distinct(ranked, 5, 1.)), 1)
        self.assertEqual(len(search._distinct(ranked, 5, 1., 1.9)), 5)

    def test_orbital_shadow_probe_accounts_for_pose_and_grid_edges(self):
        depth = np.full((5, 8), np.inf)
        depth[1, 3] = 2.
        self.solid.shadow = Obj(pixel=.2, offset=np.array([-1,-3]), basis=np.eye(3), maps={.2: depth})
        survey = search._Survey(self.region, self.screen, self.solid, self.limits, self.options)
        pose = np.eye(4)
        self.assertFalse(survey.shadows_orbit(pose))
        pose[2, 3] = 2.
        self.assertTrue(survey.shadows_orbit(pose))
        pose[0, 3] = -20.
        self.assertFalse(survey.shadows_orbit(pose))

    def test_obstruction_is_only_a_ranking_probe(self):
        survey = search._Survey(self.region, self.screen, self.solid, self.limits, self.options)
        self.assertEqual(survey.estimate(np.eye(4), self.region.points), 1)
        survey.mask[20,20,25] = 1
        self.assertEqual(survey.estimate(np.eye(4), self.region.points), 0)

    def test_final_score_is_covered_voxels_and_keeps_better_current(self):
        calls = []
        def distribute(pose, *args):
            calls.append(pose)
            better = pose[0, 3] < -7
            return Fill(np.ones((1 if better else 5, 3)), 0, 100, 80 if better else 100, 79 if better else 60)
        self.region.distribute = distribute
        result = self.run_search(self.current)
        self.assertGreater(result.detailed, 1)
        self.assertEqual(len(calls), result.detailed)
        self.assertEqual(result.baseline, 79)
        np.testing.assert_allclose(result.pose, self.current)
        self.assertTrue(any(not np.allclose(p[:3, :3], np.eye(3)) for p in calls))

    def test_full_checks_can_reject_all_or_replace_blocked_current(self):
        def blocked(pose, *args):
            raise NoCoverage("Blocked")
        self.region.distribute = blocked
        with self.assertRaisesRegex(ValueError, "No sampled"):
            self.run_search(self.current)
        self.region.distribute = lambda p, *a: (blocked(p) if p[0, 3] < -7
                                                  else Fill(self.region.points, 0, 100, 90, 78))
        result = self.run_search(self.current)
        self.assertEqual(result.baseline, 0)
        self.assertEqual(result.fill.covered, 78)
        self.solid.overlaps = lambda p: True
        with self.assertRaisesRegex(ValueError, "No sampled"):
            self.run_search()

    def test_missing_masks_and_invalid_data_fail_closed(self):
        def invalid(*args):
            raise ValueError("Changed inputs")
        self.region.distribute = invalid
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            self.run_search()
        self.screen.air = None
        with self.assertRaisesRegex(ValueError, "registered"):
            self.run_search()
