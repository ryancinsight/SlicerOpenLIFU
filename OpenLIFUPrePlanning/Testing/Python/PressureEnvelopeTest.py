"""Pressure threshold geometry in mm for a synthetic array frame."""
import unittest
from types import SimpleNamespace as Obj

import numpy as np
from openlifu import Point
from openlifu.bf.focal_patterns import Wheel

from OpenLIFULib.pressure_envelope import PressureEnvelope, wheel_offsets
from OpenLIFULib.placement_region import PlacementRegion
from OpenLIFULib.reference_fit import _margins

BOX = ((-50., 50.), (-50., 50.), (0., 100.))


def envelope(level=.8):
    x, y, z = np.ogrid[-50:51, -50:51, 12:101]
    return PressureEnvelope("synthetic", level, BOX, 4,
                            np.maximum(0., 1.-.02*abs(x)-.04*abs(y)-.01*abs(z-50)).astype(np.float32))


class PressureEnvelopeTest(unittest.TestCase):
    def test_limits_and_interpolation(self):
        q = envelope()
        points = [[0., 0., 50.], [3.5, -2., 49.], [0., 6., 50.], [0., 0., 11.9]]
        np.testing.assert_allclose(q.values(points), [1., .84, .76, 0.], atol=1e-6)
        self.assertFalse(q.pressure.flags.writeable)
        self.assertTrue(envelope(.4).margins(points)[2] > 0)
        self.assertTrue(q.margins(points)[2] < 0)
        with self.assertRaises(ValueError):
            envelope(float("nan"))

    def test_off_axis_wheel_matches_openlifu(self):
        xyz = np.array([[0., 4.4, 50.], [-6., .8, 49.], [0., 0., 50.]])
        wheel = Wheel(center=True, num_spokes=4, spoke_radius=1., distance_units="mm")
        native = np.array([[p.position for p in wheel.get_targets(
            Point(position=point, units="mm", dims=("x","y","z")))] for point in xyz])
        predicted = np.stack([xyz, *(xyz+d for d in wheel_offsets(xyz, 1., 4))], axis=1)
        np.testing.assert_allclose(predicted, native, atol=1e-10)
        q = envelope()
        np.testing.assert_allclose(q.wheel_min(xyz, 1.), q.values(native).min(1))
        self.assertTrue(q.margins(xyz)[0] > 0)
        self.assertTrue(_margins(xyz, q, np.array(BOX), 1.)[0] < 0)

    def test_array_frame_and_fill(self):
        q = envelope()
        pose = np.eye(4)
        pose[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
        pose[:3, 3] = [12., 32., 15.]
        np.testing.assert_allclose(q.placed_mesh(pose).GetBounds(), [42, 82, 22, 42, 10, 20], atol=.01)
        grid = np.eye(4)
        grid[:3, 3] = [59, 22, 5]
        region = PlacementRegion(np.ones((21, 21, 7), np.uint8), grid)
        options = Obj(units="mm", transducer_steering_center_distance=0., steering_limits=BOX)
        inside = region.inside(pose, q, options, 1.)
        self.assertTrue(0 < inside.sum() < len(inside))
        self.assertGreater(region.inside(pose, envelope(.4), options, 1.).sum(), inside.sum())

    def test_fractional_protocol_faces_cap_instead_of_taper(self):
        native = ((-33.4, 40.1), (-28.7, 25.6), (0., 85.5))
        for level in (.4, .8):
            q = PressureEnvelope("test", level, native, 4, np.ones((101,101,89), np.float32))
            np.testing.assert_allclose(q.mesh.GetBounds(), [-33.4, 40.1, -28.7, 25.6, 12., 85.5], atol=1e-5)
            np.testing.assert_array_equal(q.values([[40.05,0.,50.], [40.1,0.,50.]]), [1.,0.])

    def test_simulation_boundary_is_hard(self):
        q = PressureEnvelope("test", .4, BOX, 4, np.ones((101,101,89), np.float32))
        np.testing.assert_array_equal(q.values([[0,0,11], [0,0,12], [50,0,40], [0,0,100]]), [0,1,0,0])
        self.assertGreaterEqual(q.mesh.GetBounds()[4], 12)
        self.assertLessEqual(q.mesh.GetBounds()[5], 100)
