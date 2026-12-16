"""Exercise real VTK picking and mouse event dispatch without a GUI or renderer loop."""
import unittest
import numpy as np
import vtk

from OpenLIFULib.placement_region import PlacementRegion, Surface
from OpenLIFULib.surface_drag import SurfaceDrag, region_mesh


class SurfaceDragTest(unittest.TestCase):
    def setUp(self):
        self.rw = vtk.vtkRenderWindow()
        self.rw.SetOffScreenRendering(True)
        self.rw.SetSize(400, 400)
        renderer = vtk.vtkRenderer()
        self.rw.AddRenderer(renderer)
        camera = renderer.GetActiveCamera()
        camera.SetPosition(0., 0., 200.)
        camera.SetFocalPoint(0., 0., 0.)
        camera.SetClippingRange(1., 500.)
        self.camera = camera
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetInteractorStyle(None)
        self.interactor.SetRenderWindow(self.rw)
        self.addCleanup(self.interactor.SetRenderWindow, None)
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(50)
        sphere.SetThetaResolution(128)
        sphere.SetPhiResolution(128)
        sphere.Update()
        self.poses, self.errors = [], []
        self.drag = SurfaceDrag(self.interactor, renderer, Surface(sphere.GetOutput()), np.eye(4),
                                self.poses.append, self.errors.append)
        self.addCleanup(self.drag.close)

    def mouse(self, event, x, y=200):
        self.interactor.SetEventPosition(x, y)
        return self.interactor.InvokeEvent(event + "Event")

    def test_drag_updates_normal_roll_and_releases_camera(self):
        self.assertTrue(self.mouse("LeftButtonPress", 200))
        self.assertTrue(self.mouse("MouseMove", 240))
        self.assertTrue(self.mouse("LeftButtonRelease", 245))
        self.assertFalse(self.errors)
        first, last = self.poses[0], self.poses[-1]
        self.assertGreater(first[2, 3], 49.)
        self.assertGreater(last[0, 3], 5.)
        self.assertLess(last[0, 2], -.08)
        self.drag.set_roll(90)
        np.testing.assert_allclose(last[:3, 2:], self.poses[-1][:3, 2:], atol=1e-7)
        self.assertFalse(self.mouse("MouseMove", 245))
        self.drag.enabled = False
        self.assertFalse(self.mouse("LeftButtonPress", 200))
        self.drag.close()
        self.assertFalse(self.mouse("LeftButtonPress", 200))

    def test_parallel_miss_and_modifier(self):
        self.camera.ParallelProjectionOn()
        self.camera.SetParallelScale(100.)
        self.assertFalse(self.mouse("LeftButtonPress", 3))
        self.mouse("LeftButtonRelease", 3)
        self.interactor.SetShiftKey(1)
        self.assertFalse(self.mouse("LeftButtonPress", 200))
        self.mouse("LeftButtonRelease", 200)
        self.interactor.SetShiftKey(0)
        self.assertTrue(self.mouse("LeftButtonPress", 200))
        self.assertTrue(self.mouse("LeftButtonRelease", 1))
        self.assertFalse(self.drag.dragging)
        self.assertTrue(self.errors)

    def test_native_grid_display_bounds(self):
        grid = np.array([[0., -1., 0., 10.], [2., 0., 0., 5.], [0., 0., -3., 2.], [0., 0., 0., 1.]])
        region = PlacementRegion(np.ones((4, 5, 6), np.uint8), grid)
        mesh = region_mesh(region, region.ijk[:, 2] < 2)
        np.testing.assert_allclose(mesh.GetBounds(), [5.5, 10.5, 4., 16., -2.5, 3.5])
        self.assertFalse(region_mesh(region, region.ijk[:, 2] < 0).GetNumberOfPoints())
