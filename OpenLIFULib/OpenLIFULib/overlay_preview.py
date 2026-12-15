"""Overlay selection and temporary geometry in Pre-Planning's Targets section."""
import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.overlay_sampling import MAX_POINTS, distribute_points, ellipsoid_fill
from OpenLIFULib.registered_overlay import check_grid, node_grid
from OpenLIFULib.targets import batch_target_updates, get_target_candidates
from OpenLIFULib.util import BusyCursor


def overlay_grid(viewer, region):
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
    return mask, matrix


def overlay_points(viewer, region, count):
    mask, matrix = overlay_grid(viewer, region)
    return distribute_points(mask, matrix, count)


def is_phantom(session):
    """Only an explicit boolean in the active session opts in to batch placement."""
    return session is not None and session.session.session.attrs.get("phantom") is True


def append_targets(session, points, region):
    """Append a reviewed batch as locked, individually editable session targets."""
    if not is_phantom(session):
        raise ValueError("Batch placement requires a phantom session.")
    existing = [node.GetNthControlPointPositionWorld(0) for node in get_target_candidates()]
    prefix = ("Draft", "Expansion", "Margin")[region]
    previous = list(session.target_nodes)
    created = []
    try:
        with batch_target_updates():
            for i, point in enumerate(points, 1):
                if existing and np.any(np.linalg.norm(np.asarray(existing) - point, axis=1) < 0.001):
                    continue
                name = slicer.mrmlScene.GenerateUniqueName(f"{prefix}-{i:02d}")
                node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
                created.append(node)
                node.CreateDefaultDisplayNodes()
                node.SetMaximumNumberOfControlPoints(1)
                node.SetMarkupLabelFormat("%N")
                node.SetLocked(True)
                if node.AddControlPoint(vtk.vtkVector3d(*point), name) != 0:
                    raise RuntimeError("Could not create a target.")
                existing.append(point)
            if created:
                # Include unsaved additions in the normal session unload path.
                session.target_nodes = [*previous, *created]
        return created
    except Exception:
        with batch_target_updates():
            for node in reversed(created):
                slicer.mrmlScene.RemoveNode(node)
            session.target_nodes = previous
        raise


class OverlayPreview:
    """Preview points as one temporary model, never as target fiducials."""

    def __init__(self, parent, viewer, planning):
        self.planning = planning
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
        self.auto = qt.QCheckBox("Auto count")
        self.auto.setChecked(True)
        inputs.addWidget(self.auto)
        self.count = qt.QSpinBox()
        self.count.setRange(1, MAX_POINTS)
        self.count.setValue(8)
        self.count.setSuffix(" targets")
        inputs.addWidget(self.count)
        self.preview = qt.QPushButton("Preview")
        inputs.addWidget(self.preview)
        self.timer = qt.QTimer(self.box)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.generate)
        self.setup_spot_controls(layout)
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
        self.add = qt.QPushButton("Add to Targets")
        self.add.setToolTip("Append locked points to this session. Existing targets are kept.")
        self.buttons.addWidget(self.add)
        self.add.clicked.connect(self.add_targets)
        self.status = qt.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.status)
        self.preview.clicked.connect(self.generate)
        self.index.valueChanged.connect(self.jump)
        clear.clicked.connect(self.clear)
        self.region.currentIndexChanged.connect(self.settings_changed)
        self.auto.toggled.connect(self.clear)
        self.count.valueChanged.connect(self.clear)
        for check in viewer.session_checks:
            check.toggled.connect(self.clear)
        viewer.session_bar.visibilityChanged.connect(self.refresh)
        self.clear()
        self.refresh()

    def setup_spot_controls(self, layout):
        self.options = qt.QWidget()
        layout.addWidget(self.options)
        controls = qt.QVBoxLayout(self.options)
        controls.setContentsMargins(0, 0, 0, 0)

        dimensions = qt.QHBoxLayout()
        controls.addLayout(dimensions)

        def diameter(label, value):
            dimensions.addWidget(qt.QLabel(label))
            spin = qt.QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(0.1, 500)
            spin.setSuffix(" mm")
            spin.setSingleStep(0.5)
            spin.setValue(value)
            spin.setKeyboardTracking(False)
            dimensions.addWidget(spin)
            spin.valueChanged.connect(self.settings_changed)
            return spin

        # Representative single-module FWHM at 50 mm in ER-00015 Rev A, Table 3.
        self.width = diameter("Width", 8)
        self.length = diameter("Length", 34)
        dimensions.addWidget(qt.QLabel("Long axis"))
        self.axis = qt.QComboBox()
        for direction in ("Left / right", "Front / back", "Head / foot"):
            self.axis.addItem(direction)
        self.axis.setToolTip("Assumed direction in image RAS coordinates, independent of transducer pose.")
        dimensions.addWidget(self.axis, 1)
        self.axis.currentIndexChanged.connect(self.settings_changed)

        spacing = qt.QHBoxLayout()
        controls.addLayout(spacing)
        spacing.addWidget(qt.QLabel("Linear overlap"))
        self.overlap = qt.QSpinBox()
        self.overlap.setRange(0, 99)
        self.overlap.setSuffix("%")
        self.overlap.setValue(60)
        self.overlap.setKeyboardTracking(False)
        self.overlap.setToolTip("Grid step = full diameter × (1 − overlap). Extra points close gaps off the grid.")
        self.overlap.valueChanged.connect(self.settings_changed)
        spacing.addWidget(self.overlap)
        self.show_spot = qt.QCheckBox("Show selected spot")
        self.show_spot.setChecked(True)
        self.show_spot.toggled.connect(self.update_shape)
        spacing.addWidget(self.show_spot)
        spacing.addStretch(1)
        note = qt.QLabel("Starting dimensions use 1×155 kHz FWHM. The 2×155 kHz field is unverified.")
        note.setWordWrap(True)
        controls.addWidget(note)

    def settings_changed(self, *args):
        # A live preview follows edits. Clearing it or leaving the module cancels pending work.
        active = self.points is not None or self.timer.isActive()
        self.clear()
        if self.auto.checked and active:
            self.timer.start(350)

    def diameters(self):
        widths = np.full(3, self.width.value, dtype=float)
        widths[self.axis.currentIndex] = self.length.value
        return widths

    def proposal(self):
        region = self.region.currentIndex
        if not self.auto.checked:
            return overlay_points(self.viewer, region, self.count.value), 0
        mask, matrix = overlay_grid(self.viewer, region)
        return ellipsoid_fill(mask, matrix, self.diameters(), self.overlap.value)

    def describe(self, extra, phantom):
        if self.auto.checked:
            step = self.diameters() * (1 - self.overlap.value / 100)
            pitch = " × ".join(f"{v:.3g}" for v in step)
            count = len(self.points)
            noun = "target" if count == 1 else "targets"
            text = (f"{count} {noun}  ·  {count - extra} on grid + {extra} to fill gaps\n"
                    f"R/A/S step {pitch} mm. Covers all selected voxel centres geometrically.")
        else:
            text = "Green markers show geometric centres only. No field coverage estimate."
        if not phantom:
            text += " Preview only. Batch placement requires a marked phantom session."
        self.status.setText(text)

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
        self.timer.stop()
        self.points = self.markers = None
        self.options.setVisible(self.auto.checked)
        self.count.setVisible(not self.auto.checked)
        self.actions.hide()
        self.status.setText("Preview to calculate the count from the selected mask and estimated spot."
                            if self.auto.checked else "Manual count distributes centres by mask volume.")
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
                self.points, extra = self.proposal()
                self.draw()
                for node in (*self.viewer.overlay_nodes, self.viewer.draft_node):
                    tag = node.AddObserver(vtk.vtkCommand.ModifiedEvent, self.clear)
                    self.observers.append((node, tag))
                self.index.setRange(1, len(self.points))
                self.index.setSuffix(f" of {len(self.points)}")
                initial = 1
                if self.auto.checked:
                    distance = np.linalg.norm(self.points - self.points.mean(axis=0), axis=1)
                    initial = int(distance.argmin()) + 1
                self.index.setValue(initial)
                self.jump(initial)
                phantom = is_phantom(self.viewer.logic.getParameterNode().loaded_session)
                self.add.setEnabled(phantom)
                self.describe(extra, phantom)
                self.actions.show()
        except Exception as exc:
            self.clear()
            self.status.setText(str(exc))

    def add_targets(self, checked=False):
        """Re-read the source and reject stale previews before changing the scene."""
        if self.points is None:
            return
        try:
            with BusyCursor():
                params = self.viewer.logic.getParameterNode()
                planner = slicer.util.getModuleLogic("OpenLIFUSonicationPlanner")
                if params.loaded_solution is not None or planner.solution_analysis_exists():
                    raise ValueError("Close the active solution before adding targets.")
                interaction = slicer.mrmlScene.GetNodeByID("vtkMRMLInteractionNodeSingleton")
                if (interaction.GetCurrentInteractionMode() == interaction.Place
                        or self.planning._vf_interaction_in_progress):
                    raise ValueError("Finish manual placement or virtual fitting before adding targets.")
                region = self.region.currentIndex
                current, _ = self.proposal()
                if not self.model or not self.model.GetScene() or not np.array_equal(current, self.points):
                    raise ValueError("The overlay or preview changed. Preview the points again.")
                added = append_targets(params.loaded_session, current, region)
        except Exception as exc:
            self.clear()
            self.status.setText(str(exc))
            return

        self.clear()
        skipped = len(current) - len(added)
        if added:
            self.planning.selectTargetByID(added[0].GetID())
            self.planning.updateWorkflowControls()
        message = "Added 1 target." if len(added) == 1 else f"Added {len(added)} targets."
        if skipped:
            message += " Skipped 1 existing point." if skipped == 1 else f" Skipped {skipped} existing points."
        if added:
            message += " Save the session to keep them."
        self.status.setText(message)

    def jump(self, index):
        if self.points is not None and 1 <= index <= len(self.points):
            self.update_shape()
            slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *self.points[index - 1])

    def update_shape(self, *args):
        """Show one estimated ellipsoid at the indexed centre without adding a scene target."""
        if self.points is None or not self.model:
            return
        if not self.auto.checked or not self.show_spot.checked:
            self.model.SetAndObservePolyData(self.markers)
            return
        transform = vtk.vtkTransform()
        transform.Translate(*self.points[self.index.value - 1])
        transform.Scale(*self.diameters())
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(0.5)
        sphere.SetThetaResolution(48)
        sphere.SetPhiResolution(33)
        shape = vtk.vtkTransformPolyDataFilter()
        shape.SetTransform(transform)
        shape.SetInputConnection(sphere.GetOutputPort())
        combined = vtk.vtkAppendPolyData()
        combined.AddInputData(self.markers)
        combined.AddInputConnection(shape.GetOutputPort())
        combined.Update()
        self.model.SetAndObservePolyData(combined.GetOutput())

    def draw(self):
        """Use a single non-pickable model so even a one-point preview stays out of fitting."""
        centres = vtk.vtkPoints()
        for point in self.points:
            centres.InsertNextPoint(*point)
        data = vtk.vtkPolyData()
        data.SetPoints(centres)
        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(0.65 if self.auto.checked else 1.25)
        glyphs = vtk.vtkGlyph3D()
        glyphs.SetInputData(data)
        glyphs.SetSourceConnection(sphere.GetOutputPort())
        glyphs.ScalingOff()
        glyphs.Update()
        self.model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Overlay preview")
        self.model.SetSaveWithScene(False)
        self.model.SetSelectable(False)
        self.markers = glyphs.GetOutput()
        self.model.SetAndObservePolyData(self.markers)
        self.model.CreateDefaultDisplayNodes()
        display = self.model.GetDisplayNode()
        display.SetSaveWithScene(False)
        display.SetColor(0.4, 1.0, 0.3)
        display.SetVisibility2D(True)
        display.SetSliceIntersectionThickness(2)
