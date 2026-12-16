"""Review draft bilateral exclusion bounds in phantom Pre-Planning and Localization."""
import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.ear_screen import KEY, SIDES, ear_boxes
from OpenLIFULib.ellipsoid_display import remove_spot_model
from OpenLIFULib.registered_overlay import read_mr_ears
from OpenLIFULib.steering_display import make_model
from OpenLIFULib.util import get_openlifu_data_parameter_node


def edit_bounds(parent, boxes, invalid=False, mr_source=None):
    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("Draft ear exclusions · RAS mm")
    form = qt.QVBoxLayout(dialog)
    note = qt.QLabel("Enter the lower and upper coordinates for both boxes in the registered volume. "
                     "Check them against the phantom. Use Save Session to keep changes.")
    if invalid:
        note.setText("Stored bounds are invalid. Both boxes must be replaced before fitting. " + note.text)
    note.setWordWrap(True)
    form.addWidget(note)
    grid = qt.QGridLayout()
    form.addLayout(grid)
    for column, title in enumerate(("Ear", "Bound", "R (mm)", "A (mm)", "S (mm)")):
        grid.addWidget(qt.QLabel(title), 0, column)
    entries = []
    for i, side in enumerate(SIDES):
        for j, label in enumerate(("Min", "Max")):
            row = 1 + 2*i + j
            grid.addWidget(qt.QLabel(side.title()), row, 0)
            grid.addWidget(qt.QLabel(label), row, 1)
            for k in range(3):
                entry = qt.QLineEdit()
                entry.setMaximumWidth(100)
                if boxes is not None:
                    entry.setText(str(boxes[i, j, k]))
                grid.addWidget(entry, row, 2+k)
                entries.append(entry)
    if mr_source is not None and boxes is not None:
        extend = qt.QPushButton("Extend boxes to saved MR draft")
        extend.setToolTip("Use the stored outer-ear labels, independent of their visibility or scene edits. "
                          "Partial outlines can only enlarge the current entries.")
        form.addWidget(extend)
    error = qt.QLabel()
    error.setTextFormat(qt.Qt.PlainText)
    error.setWordWrap(True)
    form.addWidget(error)
    actions = qt.QDialogButtonBox()
    actions.setStandardButtons(qt.QDialogButtonBox.Ok | qt.QDialogButtonBox.Cancel)
    form.addWidget(actions)
    result = []

    def entered_bounds():
        try:
            values = np.array([float(entry.text) for entry in entries]).reshape(2, 2, 3)
            if not np.isfinite(values).all() or np.any(values[:, 1] <= values[:, 0]):
                raise ValueError
        except ValueError:
            error.setText("Every minimum must be below its maximum. Use decimal points.")
            return
        return values

    if mr_source is not None and boxes is not None:
        def include_mr(*args):
            values = entered_bounds()
            if values is None:
                return
            try:
                _, draft = read_mr_ears(*mr_source)
                # Round only the MR contribution outwards. Preserve wider manual entries.
                values[:, 0] = np.minimum(values[:, 0], np.floor(draft[:, 0] * 10) / 10)
                values[:, 1] = np.maximum(values[:, 1], np.ceil(draft[:, 1] * 10) / 10)
                for entry, value in zip(entries, values.flat):
                    entry.setText(str(value))
                error.setText("Included the visible portions of both outer ears. Check scan edges and CT "
                              "alignment. OK applies the boxes to this session. Cancel discards the changes.")
            except Exception as exc:
                error.setText(f"Could not include the MR draft. {exc}")

        extend.clicked.connect(include_mr)

    def accept():
        values = entered_bounds()
        if values is not None:
            result.append(values)
            dialog.accept()

    actions.accepted.connect(accept)
    actions.rejected.connect(dialog.reject)
    dialog.exec_()
    dialog.deleteLater()
    return result[0] if result else None


class EarReview:
    def __init__(self, coverage):
        self.coverage = coverage
        self.model = None
        self.rendered = None
        self.toggles = []
        for index, panel in enumerate(coverage.panels):
            row = qt.QHBoxLayout()
            panel.layout.insertLayout(2, row)
            toggle = qt.QCheckBox("Show draft ear boxes")
            toggle.setToolTip("Visibility only. Hiding boxes keeps the exclusions active.")
            toggle.setChecked(True)
            toggle.toggled.connect(self.toggle)
            self.toggles.append(toggle)
            row.addWidget(toggle)
            if index == 0:
                self.edit = qt.QPushButton("Edit ear boxes…")
                self.edit.clicked.connect(self.change)
                row.addWidget(self.edit)
            row.addStretch(1)

    def toggle(self, checked):
        for button in self.toggles:
            old = button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(old)
        self.coverage.schedule()

    def change(self, *args):
        try:
            session = self.coverage.action_session()
            try:
                boxes = ear_boxes(session)
                invalid = False
            except (TypeError, ValueError):
                boxes, invalid = None, True
            source = None
            if boxes is not None:
                viewer = self.coverage.planning.overlay_preview.viewer
                if (viewer.session_pair and viewer.draft_folder and viewer.overlay_nodes
                        and viewer.overlay_nodes[0] == session.volume_node
                        and (viewer.draft_folder / "mr_ears.nii.gz").is_file()):
                    source = (viewer.draft_folder, session.volume_node)
            values = edit_bounds(self.edit, boxes, invalid, source)
            if values is None:
                return
            active = self.coverage.action_session()
            if active.get_session_id() != session.get_session_id() or active.volume_node != session.volume_node:
                raise ValueError("Session changed. Reopen the editor.")
            active.session.session.attrs[KEY] = {side: bounds.tolist() for side, bounds in zip(SIDES, values)}
            # Publish the edited wrapper so subsequent Slicer reads see the new bounds.
            get_openlifu_data_parameter_node().loaded_session = active
            self.coverage.discard()
            self.toggle(True)
            self.coverage.message = "Boxes updated. Review both sides, save the session and rerun group fitting."
        except Exception as exc:
            self.coverage.message = f"Cannot edit ear boxes. {exc}"
        self.coverage.refresh()

    def clear(self):
        old, self.model = self.model, None
        self.rendered = None
        remove_spot_model(old)

    def refresh(self, session, visible):
        try:
            boxes = ear_boxes(session)
        except (TypeError, ValueError):
            self.clear()
            raise
        for toggle in self.toggles:
            toggle.setEnabled(boxes is not None)
        if not visible or boxes is None or not self.toggles[0].checked:
            self.clear()
            return
        if self.model and self.model.GetScene() and np.array_equal(boxes, self.rendered):
            return
        self.clear()
        mesh = vtk.vtkAppendPolyData()
        for low, high in boxes:
            cube = vtk.vtkCubeSource()
            cube.SetBounds(*np.column_stack((low, high)).ravel())
            cube.Update()
            mesh.AddInputData(cube.GetOutput())
        mesh.Update()
        self.model = make_model("Draft ear exclusions · geometry only", (1., .33, .04), .22)
        self.model.SetAndObservePolyData(mesh.GetOutput())
        self.rendered = boxes.copy()
