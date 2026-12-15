"""Overlay selection and temporary geometry in Pre-Planning's Targets section."""
import qt
import slicer
import vtk

from OpenLIFULib.overlay_sampling import MAX_POINTS, distribute_points
from OpenLIFULib.registered_overlay import check_grid, node_grid
from OpenLIFULib.util import BusyCursor


def overlay_points(viewer, region, count):
    """Read the currently displayed segments on the active session MR grid."""
    session = viewer.logic.getParameterNode().loaded_session
    if not viewer.session_pair or session is None or len(viewer.overlay_nodes) != 2:
        raise ValueError("Open a registered MR / CT session with contours first.")
    mr, ct = viewer.overlay_nodes
    seg = viewer.draft_node
    if (session.volume_node != mr or seg is None or len(viewer.draft_ids) != 2
            or not all(node.GetScene() == slicer.mrmlScene for node in (mr, ct, seg))
            or seg.GetParentTransformNode()):
        raise ValueError("Reload the registered session and its contours.")
    shape, matrix = node_grid(mr)
    check_grid(shape, matrix, *node_grid(ct))
    if any(mr.GetImageData().GetExtent()[::2]):
        raise ValueError("Expected a zero-based MR grid.")

    def read_segment(index):
        sid = viewer.draft_ids[index]
        if not seg.GetSegmentation().GetSegment(sid) or not seg.GetDisplayNode().GetSegmentVisibility(sid):
            raise ValueError("Show the selected overlay before previewing.")
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(seg, sid, mr)
        if mask.shape != shape[::-1] or mask.size == 0 or mask.min() < 0 or mask.max() > 1:
            raise ValueError("Expected a binary overlay on the session MR grid.")
        return mask

    if region == 2:
        mask = read_segment(1)
        mask[read_segment(0) != 0] = 0  # Work only on the exported copy.
    elif region in (0, 1):
        mask = read_segment(region)
    else:
        raise ValueError("Select an overlay.")
    return distribute_points(mask, matrix, count)


class OverlayPreview:
    """Preview points as one temporary model, never as target fiducials."""

    def __init__(self, parent, viewer):
        self.viewer = viewer
        self.model = None
        self.points = None
        self.observers = []
        self.box = qt.QGroupBox("Auto-distribute targets from overlay")
        parent.layout().insertWidget(0, self.box)
        layout = qt.QVBoxLayout(self.box)
        inputs = qt.QHBoxLayout()
        layout.addLayout(inputs)
        self.region = qt.QComboBox()
        for name in ("Draft contour", "Expansion (includes draft)", "Margin only (expansion minus draft)"):
            self.region.addItem(name)
        inputs.addWidget(self.region, 1)
        inputs.addWidget(qt.QLabel("Count"))
        self.count = qt.QSpinBox()
        self.count.setRange(1, MAX_POINTS)
        self.count.setValue(8)
        inputs.addWidget(self.count)
        self.preview = qt.QPushButton("Preview")
        inputs.addWidget(self.preview)
        self.actions = qt.QWidget()
        layout.addWidget(self.actions)
        self.buttons = qt.QHBoxLayout(self.actions)
        self.buttons.setContentsMargins(0, 0, 0, 0)
        self.buttons.addWidget(qt.QLabel("View point"))
        self.index = qt.QSpinBox()
        self.buttons.addWidget(self.index)
        self.buttons.addStretch(1)
        clear = qt.QPushButton("Clear preview")
        self.buttons.addWidget(clear)
        self.status = qt.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.status)
        self.preview.clicked.connect(self.generate)
        self.index.valueChanged.connect(self.jump)
        clear.clicked.connect(self.clear)
        self.region.currentIndexChanged.connect(self.clear)
        self.count.valueChanged.connect(self.clear)
        for check in viewer.session_checks:
            check.toggled.connect(self.clear)
        viewer.session_bar.visibilityChanged.connect(self.refresh)
        self.clear()
        self.refresh()

    def cleanup(self):
        self.clear()
        for check in self.viewer.session_checks:
            check.toggled.disconnect(self.clear)
        self.viewer.session_bar.visibilityChanged.disconnect(self.refresh)

    def refresh(self, *args):
        self.box.setVisible(bool(self.viewer.session_pair and self.viewer.draft_folder))

    def clear(self, *args):
        for obj, tag in self.observers:
            obj.RemoveObserver(tag)
        self.observers.clear()
        self.points = None
        self.actions.hide()
        self.status.setText("Phantom geometry only. Point count does not predict field overlap or coverage.")
        model, self.model = self.model, None
        if model and model.GetScene() and not slicer.mrmlScene.IsClosing():
            display = model.GetDisplayNode()
            slicer.mrmlScene.RemoveNode(model)
            if display and display.GetScene():
                slicer.mrmlScene.RemoveNode(display)

    def node_removed(self, node):
        if node in self.viewer.overlay_nodes or node == self.viewer.draft_node:
            self.clear()
            self.box.hide()
        elif self.model and node == self.model:
            self.clear()

    def generate(self, checked=False):
        self.clear()
        try:
            with BusyCursor():
                region = self.region.currentIndex
                for i, check in enumerate(self.viewer.session_checks):
                    if region in (i, 2):
                        check.setChecked(True)
                self.viewer.restore_review_pair()
                self.points = overlay_points(self.viewer, region, self.count.value)
                self.draw()
                for node in (*self.viewer.overlay_nodes, self.viewer.draft_node):
                    tag = node.AddObserver(vtk.vtkCommand.ModifiedEvent, self.clear)
                    self.observers.append((node, tag))
                self.index.setRange(1, len(self.points))
                self.index.setSuffix(f" of {len(self.points)}")
                self.index.setValue(1)
                self.jump(1)
                self.status.setText("Green markers show geometric centres only. No field coverage estimate.")
                self.actions.show()
        except Exception as exc:
            self.clear()
            self.status.setText(str(exc))

    def jump(self, index):
        if self.points is not None and 1 <= index <= len(self.points):
            slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *self.points[index - 1])

    def draw(self):
        """Use a single non-pickable model so even a one-point preview stays out of fitting."""
        centres = vtk.vtkPoints()
        for point in self.points:
            centres.InsertNextPoint(*point)
        data = vtk.vtkPolyData()
        data.SetPoints(centres)
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(1.25)
        glyphs = vtk.vtkGlyph3D()
        glyphs.SetInputData(data)
        glyphs.SetSourceConnection(sphere.GetOutputPort())
        glyphs.ScalingOff()
        glyphs.Update()
        self.model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Overlay preview")
        self.model.SetSaveWithScene(False)
        self.model.SetSelectable(False)
        self.model.SetAndObservePolyData(glyphs.GetOutput())
        self.model.CreateDefaultDisplayNodes()
        display = self.model.GetDisplayNode()
        display.SetSaveWithScene(False)
        display.SetColor(0.4, 1.0, 0.3)
        display.SetVisibility2D(True)
        display.SetSliceIntersectionThickness(2)
