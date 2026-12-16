"""Transient, non-interactive steering geometry for 3D and slice views."""
import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.coordinate_system_utils import numpy_to_vtk_4x4
from OpenLIFULib.ellipsoid_display import ellipsoid_mesh, remove_spot_model
from OpenLIFULib.steering_geometry import array_points


def envelope_mesh(limits, pose):
    if hasattr(limits, "placed_mesh"):
        return limits.placed_mesh(pose)
    return cylinder_mesh(limits, pose)


def cylinder_mesh(limits, pose):
    """VTK cylinders are centred on local Y. Map Y to the positive array Z axis."""
    cylinder = vtk.vtkCylinderSource()
    cylinder.SetRadius(limits.radius)
    cylinder.SetHeight(limits.far - limits.near)
    cylinder.SetResolution(96)
    cylinder.CappingOn()
    transform = vtk.vtkTransform()
    transform.SetMatrix(numpy_to_vtk_4x4(pose))
    transform.Translate(0, 0, (limits.near + limits.far) / 2)
    transform.RotateX(90)
    placed = vtk.vtkTransformPolyDataFilter()
    placed.SetInputConnection(cylinder.GetOutputPort())
    placed.SetTransform(transform)
    placed.Update()
    return placed.GetOutput()


def make_model(name, color, opacity):
    # Mark both nodes before insertion so adding a display never reselects a fit.
    scene = slicer.mrmlScene
    model, display = slicer.vtkMRMLModelNode(), slicer.vtkMRMLModelDisplayNode()
    try:
        for node in (display, model):
            node.SetAttribute("OpenLIFU.SteeringPreview", "1")
            node.SetSaveWithScene(False)
            node.SetSelectable(False)
            node.SetHideFromEditors(True)
            scene.AddNode(node)
        model.SetName(name)
        model.SetAndObserveDisplayNodeID(display.GetID())
        display.SetColor(*color)
        display.SetOpacity(opacity)
        display.SetVisibility2D(True)
        display.SetSliceDisplayModeToIntersection()
        display.SetSliceIntersectionThickness(2)
        display.SetSliceIntersectionOpacity(0.95)
        display.SetBackfaceCulling(False)
        return model
    except Exception:
        for node in (model, display):
            if node.GetScene():
                scene.RemoveNode(node)
        raise


class SteeringDisplay:
    def __init__(self, panels, schedule):
        self.panels = panels
        self.schedule = schedule
        self.envelope = self.outside = None
        self.key = None
        self.enabled = True
        self.locations = []
        for panel in panels:
            panel.view = qt.QWidget()
            panel.layout.addWidget(panel.view)
            layout = qt.QVBoxLayout(panel.view)
            layout.setContentsMargins(0, 0, 0, 0)
            row = qt.QHBoxLayout()
            layout.addLayout(row)
            panel.show = qt.QCheckBox("Show envelope")
            panel.show.setChecked(True)
            row.addWidget(panel.show)
            panel.choice = qt.QComboBox()
            row.addWidget(panel.choice)
            row.addWidget(qt.QLabel("Cyan boundary  ·  Orange outside"))
            row.addStretch()
            panel.misses = qt.QComboBox()
            panel.misses.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            panel.misses.setMinimumContentsLength(18)
            layout.addWidget(panel.misses)
            panel.choice.currentIndexChanged.connect(lambda *_, p=panel: self.select(p))
            panel.show.toggled.connect(self.toggle)
            panel.misses.activated.connect(self.jump)
            panel.view.hide()

    def toggle(self, enabled):
        self.enabled = enabled
        for panel in self.panels:
            previous = panel.show.blockSignals(True)
            panel.show.setChecked(enabled)
            panel.show.blockSignals(previous)
        self.schedule()

    def select(self, panel):
        self.key = panel.choice.currentText
        self.schedule()

    def jump(self, index):
        if 1 <= index <= len(self.locations):
            slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *self.locations[index - 1])

    def remove_models(self):
        envelope, outside = self.envelope, self.outside
        self.envelope = self.outside = None
        remove_spot_model(outside)
        remove_spot_model(envelope)

    def clear(self):
        self.remove_models()
        self.locations = []
        self.key = None
        for panel in self.panels:
            panel.view.hide()

    def draw(self, poses, points, nodes, limits):
        if not poses:
            self.clear()
            return
        if self.key not in poses:
            self.key = next(k for k in ("Proposal", "Localized", "Planned") if k in poses)
        pose = poses[self.key][1]
        xyz = array_points(points, pose)
        margins = limits.margins(xyz)
        missed = np.flatnonzero(margins < 0)
        missed = missed[np.argsort(margins[missed])]
        self.locations = points[missed]
        labels = [f"Jump to an outside centre ({len(missed)})"]
        for i in missed:
            name = nodes[i].GetName() if nodes else f"Preview {i + 1}"
            radius = np.hypot(*xyz[i, :2])
            labels.append(f"{name}   ·   R {radius:.1f} mm   ·   Z {xyz[i, 2]:.1f} mm"
                          f"   ·   margin {margins[i]:+.3f} {getattr(limits, 'unit', 'mm')}")
        for panel in self.panels:
            panel.view.show()
            previous = panel.choice.blockSignals(True)
            panel.choice.clear()
            panel.choice.addItems(list(poses))
            panel.choice.setCurrentIndex(list(poses).index(self.key))
            panel.choice.blockSignals(previous)
            panel.misses.clear()
            panel.misses.addItems(labels)
            panel.misses.setVisible(bool(len(missed)))
        if not self.enabled:
            self.remove_models()
            return
        if not self.envelope or not self.envelope.GetScene():
            self.envelope = make_model("Estimated phantom steering envelope", (0.0, 0.83, 1.0), 0.12)
        self.envelope.SetAndObservePolyData(envelope_mesh(limits, pose))
        if len(missed):
            if not self.outside or not self.outside.GetScene():
                self.outside = make_model("Outside centre markers", (1., 0.34, 0.02), 0.95)
            self.outside.SetAndObservePolyData(ellipsoid_mesh(self.locations, [1.8, 1.8, 1.8]))
        elif self.outside:
            remove_spot_model(self.outside)
            self.outside = None
