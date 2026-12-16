"""Transient VTK interaction for placing an array on the visible phantom surface."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from OpenLIFULib.placement_region import contact_pose


def region_mesh(region, selected):
    """Show selected native voxels in their original RAS frame, even for oblique scans."""
    ijk = region.ijk[selected]
    if not len(ijk):
        return vtk.vtkPolyData()
    low = ijk.min(0) - 1
    shape = ijk.max(0) - low + 2
    if np.prod(shape, dtype=float) > 100_000_000:
        raise ValueError("Region extent is too large for interactive display.")
    labels = np.zeros(tuple(shape[::-1]), np.uint8)
    labels[tuple((ijk-low).T[::-1])] = 1
    image = vtk.vtkImageData()
    image.SetDimensions(*shape)
    image.SetOrigin(*low)
    image.GetPointData().SetScalars(numpy_to_vtk(labels.ravel(), deep=True))
    surface = vtk.vtkFlyingEdges3D()
    surface.SetInputData(image)
    surface.SetValue(0, .5)
    surface.ComputeScalarsOff()
    return transformed_mesh(surface.GetOutputPort(), region.matrix)


def transformed_mesh(port, matrix):
    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix.ravel().tolist())
    pipeline = vtk.vtkTransformPolyDataFilter()
    pipeline.SetTransform(transform)
    pipeline.SetInputConnection(port)
    pipeline.Update()
    return pipeline.GetOutput()


def display_ray(renderer, x, y):
    """Use VTK display coordinates directly, including the window's pixel scaling."""
    def world(depth):
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        point = np.asarray(renderer.GetWorldPoint())
        if not np.isfinite(point).all() or abs(point[3]) < 1e-12:
            raise ValueError("Cannot project this view onto the skin.")
        return point[:3] / point[3]
    return world(0.), world(1.)


class SurfaceDrag:
    """Capture only an unmodified left drag that starts on the skin."""

    def __init__(self, interactor, renderer, surface, stand, changed, failed):
        self.interactor = interactor
        self.renderer = renderer
        self.surface = surface
        self.stand = stand
        self.changed = changed
        self.failed = failed
        self.enabled = True
        self.dragging = False
        self.contact = None
        self.roll = 0.
        self.tags = {}
        for event in ("LeftButtonPressEvent", "MouseMoveEvent", "LeftButtonReleaseEvent"):
            self.tags[event] = interactor.AddObserver(event, self.event, 1.)

    def close(self):
        for tag in self.tags.values():
            self.interactor.RemoveObserver(tag)
        self.tags.clear()
        self.dragging = self.enabled = False

    def set_roll(self, roll):
        self.roll = roll
        if self.contact is not None:
            self.changed(contact_pose(*self.contact, roll, self.stand))

    def move(self, contact, normal, up):
        # Carry the unrolled tangent along the skull so small drags never
        # reset the twist to the current camera orientation.
        if self.contact is not None:
            tangent = self.contact[2]
            if abs(np.dot(tangent, normal)) < .98:
                up = tangent
        unrolled = contact_pose(contact, normal, up, 0., np.eye(4))
        self.contact = contact, normal, unrolled[:3, 1]
        self.set_roll(self.roll)

    def event(self, caller, event):
        pressed = event == "LeftButtonPressEvent"
        released = event == "LeftButtonReleaseEvent"
        if pressed:
            if (not self.enabled or caller.GetControlKey() or caller.GetShiftKey()
                    or caller.GetAltKey()):
                return
        elif not self.dragging:
            return
        try:
            hit = self.surface.pick(*display_ray(self.renderer, *caller.GetEventPosition()))
            if not hit and pressed:
                return
            caller.GetCommand(self.tags[event]).SetAbortFlag(1)
            self.dragging = not released
            if hit:
                self.move(*hit, self.renderer.GetActiveCamera().GetViewUp())
            else:
                self.failed("Drag back onto the visible skin.")
        except Exception as exc:
            self.failed(str(exc))
        finally:
            if released:
                self.dragging = False
