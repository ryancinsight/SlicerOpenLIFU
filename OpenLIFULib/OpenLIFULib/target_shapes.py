"""Display estimated ellipsoids for the active phantom's overlay-generated targets."""
from collections import defaultdict
import logging

import qt
import slicer
import vtk

from OpenLIFULib.ellipsoid_display import ellipsoid_mesh, remove_spot_model, spot_model


class TargetShapes:
    """Keep native point coordinates and fitting intact. Store only display sizes in session attrs."""

    KEY = "phantom_target_diameters_ras_mm"

    def __init__(self, toolbar):
        self.model = None
        self.nodes = {}
        self.tags = {}
        self.visibility = {}
        self.toggle = qt.QCheckBox("Target ellipsoids")
        self.toggle.setToolTip("Show estimated shapes for locked targets. Unlock a target to edit its centre.")
        self.toggle.setChecked(True)
        self.action = toolbar.addWidget(self.toggle)
        self.action.setVisible(False)
        self.timer = qt.QTimer(toolbar)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.redraw)
        self.toggle.toggled.connect(self.redraw)

    def restore(self, session, targets):
        self.clear()
        if session.attrs.get("phantom") is not True:
            return
        sizes = session.attrs.get(self.KEY)
        if not isinstance(sizes, dict):
            return
        for node in targets:
            widths = sizes.get(node.GetName())
            if (isinstance(widths, (list, tuple)) and len(widths) == 3
                    and all(type(d) in (int, float) and 0.1 <= d <= 500 for d in widths)):
                self.track(node, widths)
        self.redraw()

    def write(self, session, targets):
        if session.attrs.get("phantom") is not True:
            return
        sizes = {node.GetName(): list(self.nodes[node]) for node in targets if node in self.nodes}
        if sizes:
            session.attrs[self.KEY] = sizes
        else:
            session.attrs.pop(self.KEY, None)

    def track(self, node, widths):
        if node in self.nodes:
            return
        self.nodes[node] = tuple(float(d) for d in widths)
        self.visibility[node] = node.GetDisplayVisibility()
        self.tags[node] = [
            node.AddObserver(event, self.schedule)
            for event in (node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent,
                          node.LockModifiedEvent, node.TransformModifiedEvent)
        ]

    def schedule(self, *args):
        self.timer.start(50)

    def forget(self, node):
        for tag in self.tags.pop(node):
            node.RemoveObserver(tag)
        del self.nodes[node]
        visible = self.visibility.pop(node)
        if node.GetScene() and not slicer.mrmlScene.IsClosing():
            node.SetDisplayVisibility(visible)

    def node_removed(self, node):
        if node in self.nodes:
            self.forget(node)
            self.schedule()
        elif node == self.model:
            self.model = None
            self.schedule()

    def clear(self):
        self.timer.stop()
        for node in list(self.nodes):
            self.forget(node)
        model, self.model = self.model, None
        remove_spot_model(model)
        self.action.setVisible(False)

    def redraw(self, *args):
        self.timer.stop()
        if slicer.mrmlScene.IsClosing():
            return
        self.action.setVisible(bool(self.nodes))
        try:
            self._draw()
        except Exception:
            # Keep native points usable even if the optional display fails.
            logging.exception("Could not draw phantom target ellipsoids")
            self.toggle.setChecked(False)

    def _draw(self):
        groups = defaultdict(list)
        visible = {}
        for node, widths in self.nodes.items():
            if not node.GetScene():
                continue
            use_shape = (self.toggle.checked and node.GetNumberOfControlPoints() == 1
                         and not node.GetParentTransformNode() and node.GetLocked())
            if use_shape:
                groups[widths].append(node.GetNthControlPointPositionWorld(0))
            visible[node] = 0 if use_shape else self.visibility[node]

        if groups:
            combined = vtk.vtkAppendPolyData()
            for widths, points in groups.items():
                combined.AddInputData(ellipsoid_mesh(points, widths))
            combined.Update()
            if self.model is None:
                self.model = spot_model("Phantom target ellipsoids", combined.GetOutput())
            else:
                self.model.SetAndObservePolyData(combined.GetOutput())
        elif self.model:
            model, self.model = self.model, None
            remove_spot_model(model)
        for node, value in visible.items():
            if node.GetDisplayVisibility() != value:
                node.SetDisplayVisibility(value)

    def locate(self, item):
        node = item.data(qt.Qt.UserRole)
        if node in self.nodes and node.GetNumberOfControlPoints() == 1:
            position = node.GetNthControlPointPositionWorld(0)
            slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *position)
