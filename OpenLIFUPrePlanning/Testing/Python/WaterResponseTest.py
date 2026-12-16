"""Steady water response checks using synthetic element geometry."""
import unittest

import numpy as np
from openlifu.bf.delay_methods.direct import Direct
from openlifu.geo import Point
from openlifu.xdc.element import Element
from openlifu.xdc.transducer import Transducer

from OpenLIFULib.water_response import DT, HZ, SPEED, columns, coefficients, green_response, mixing


class WaterResponseTest(unittest.TestCase):
    def setUp(self):
        self.array = Transducer(units="mm", frequency=HZ, crosstalk_dist=.0051, crosstalk_frac=.12,
                                elements=[Element(position=[0, y, 0], size=[4.7, 4.7])
                                          for y in (-2.5, 2.5, 7.5)])

    def test_direct_delays_follow_native_sample_truncation(self):
        points = np.array([[0., 0., 50.], [23., -6., 12.], [-1., 13., 78.]])
        for p, amplitudes in zip(points, coefficients(self.array, points)):
            delays = Direct(c0=SPEED).calc_delays(self.array, Point(position=p, units="mm"))
            expected = np.exp(-2j*np.pi*HZ*DT*np.array([int(d/DT) for d in delays]))
            np.testing.assert_allclose(amplitudes, expected)

    def test_crosstalk_and_column_geometry(self):
        np.testing.assert_allclose(mixing(self.array), [[1,.12,0],[.12,1,.12],[0,.12,1]])
        self.assertEqual(list(columns(self.array)), [(0, [(0,0), (1,5), (2,10)])])
        self.array.elements[1].orientation[0] = .1
        self.assertEqual(len(list(columns(self.array))), 2)
        self.array.elements[2].position[1] += .3
        with self.assertRaises(ValueError):
            list(columns(self.array))

    def test_sensitivity_before_crosstalk(self):
        self.array.sensitivity = 2.
        self.array.elements[1].sensitivity = 3.
        np.testing.assert_allclose([1., 0., 0.] @ mixing(self.array), [2., .24, 0.])
        np.testing.assert_allclose([0., 1., 0.] @ mixing(self.array), [.72, 6., .72])

    def test_translated_unit_response(self):
        first = green_response(self.array, 0)
        second = green_response(self.array, 1)
        self.assertTrue(np.isfinite(first).all())
        self.assertGreater(np.abs(first).max(), 0)
        np.testing.assert_allclose(second[:, 5:, :], first[:, :-5, :], rtol=2e-4, atol=1e-6)
