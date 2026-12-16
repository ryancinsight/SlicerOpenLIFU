from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from openlifu import Point, Protocol
from openlifu.bf.focal_patterns import Wheel
from openlifu.sim import SimSetup

from OpenLIFULib.phantom_simulation import prepare_phantom_protocol


class PhantomSimulationTest(unittest.TestCase):
    def setUp(self):
        self.grid = SimSetup(x_extent=(-30., 30.), y_extent=(-30., 30.), z_extent=(-4., 60.))
        self.protocol = Protocol(sim_setup=self.grid, focal_pattern=Wheel(center=True, num_spokes=4))
        self.target = Point(position=np.array([0., 0., 35.]), units="mm")
        self.corners = np.array([[[-45.1, -45., -44., -44.], [-19., -19., 19., 19.], [-1.6, 0., 0., 8.]]])
        self.array = SimpleNamespace(units="mm", get_corners=lambda units: self.corners)

    def prepare(self):
        return prepare_phantom_protocol(self.protocol, self.array, self.target)

    def test_asymmetric_array_keeps_grid_alignment_and_never_shrinks(self):
        before = self.grid.get_extent().copy()
        prepared = self.prepare()
        np.testing.assert_array_equal(self.protocol.sim_setup.get_extent(), before)
        np.testing.assert_array_equal(prepared.sim_setup.get_extent(), [[-54, 30], [-30, 30], [-10, 60]])
        self.protocol = prepared
        self.assertIs(self.prepare(), prepared)

    def test_interpolation_margin_and_parity_at_fractional_spacing(self):
        self.grid = replace(self.grid, spacing=0.5, options={"bli_tolerance": 0.1})
        self.protocol = replace(self.protocol, sim_setup=self.grid)
        extent = self.prepare().sim_setup.get_extent()
        self.assertLessEqual(extent[0, 0], -45.1 - 5 * 0.5)
        np.testing.assert_allclose(((extent[:, 1] - extent[:, 0]) / self.grid.spacing) % 2, 0)

    def test_spoke_beyond_grid_is_rejected_even_with_center_inside(self):
        self.target.position = np.array([0., 29.9, 35.])
        with self.assertRaisesRegex(ValueError, "Focus .*outside"):
            self.prepare()

    def test_invalid_tolerance_does_not_reach_solver(self):
        for value in ("0.1", None, 0, 1, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tolerance"):
                self.grid.options["bli_tolerance"] = value
                self.prepare()

    def test_incompatible_units(self):
        self.array.units = "m"
        with self.assertRaisesRegex(ValueError, "matching length units"):
            self.prepare()

    def test_bad_geometry_and_oversized_expansion(self):
        self.corners[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.prepare()
        self.corners[0, 0, 0] = -1000
        with self.assertRaisesRegex(ValueError, "much larger grid"):
            self.prepare()
