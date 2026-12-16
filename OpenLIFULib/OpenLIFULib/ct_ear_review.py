"""Temporary CT landmark navigation for registered phantom sessions."""
import qt
import slicer
import vtk

from OpenLIFULib.ellipsoid_display import remove_spot_model
from OpenLIFULib.registered_overlay import check_grid, node_grid
from OpenLIFULib.steering_display import make_model
from OpenLIFULib.util import BusyCursor


def marker_mesh(pair):
    """Small navigation symbols only. Never add fiducials to the target list."""
    mesh = vtk.vtkAppendPolyData()
    for ear in pair:
        for point, size in [(ear.inner, 1.6), (ear.outer, 1.6), *((p, .75) for p in ear.canal)]:
            if point is None:
                continue
            sphere = vtk.vtkSphereSource()
            sphere.SetCenter(*point)
            sphere.SetRadius(size)
            sphere.SetThetaResolution(16)
            sphere.SetPhiResolution(12)
            sphere.Update()
            mesh.AddInputData(sphere.GetOutput())
    mesh.Update()
    return mesh.GetOutput()


class CTEarReview:
    def __init__(self, viewer):
        self.viewer = viewer
        self.model = self.key = self.pair = None
        self.observers = []
        self.reset_shapes()
        self.button = qt.QPushButton("Find ears on CT")
        self.button.setToolTip("Find bilateral ear landmarks on the registered CT. Phantom review only.")
        self.button.clicked.connect(self.find)
        self.action = viewer.session_bar.addWidget(self.button)
        self.action.setVisible(False)
        self.dialog = qt.QDialog(viewer.session_bar)
        self.dialog.setWindowTitle("CT ear candidates · experimental")
        self.dialog.setFixedWidth(390)
        self.dialog.finished.connect(self.clear)
        layout = qt.QVBoxLayout(self.dialog)
        note = qt.QLabel("Yellow markers show possible inner-ear regions, air canals and outer folds. "
                         "Use CT opacity to compare with MR. Scan edges may crop the ears.")
        note.setWordWrap(True)
        layout.addWidget(note)
        grid = qt.QGridLayout()
        layout.addLayout(grid)
        self.buttons = {}
        for row, side in enumerate(("Left", "Right")):
            grid.addWidget(qt.QLabel(side), row, 0)
            for col, label in enumerate(("Inner region", "Canal", "Outer fold")):
                button = qt.QPushButton(label)
                button.clicked.connect(lambda checked=False, i=row, j=col: self.jump(i, j))
                self.buttons[row, col] = button
                grid.addWidget(button, row, col + 1)
        note = qt.QLabel("Landmarks are approximate. Marker sizes are symbolic. "
                         "Detection does not change targets, exclusions or fit approvals.")
        note.setWordWrap(True)
        layout.addWidget(note)
        close = qt.QPushButton("Clear markers and close")
        close.clicked.connect(self.dialog.reject)
        layout.addWidget(close)

    def _inputs(self, session=None):
        if session is None:
            session = self.viewer.logic.getParameterNode().loaded_session
        nodes = self.viewer.overlay_nodes
        if (not self.viewer.session_pair or session is None or len(nodes) != 2
                or session.session.session.attrs.get("phantom") is not True
                or session.volume_node != nodes[0] or nodes[0] == nodes[1]
                or any(node.GetScene() != slicer.mrmlScene for node in nodes)):
            raise ValueError("Open a registered phantom MR / CT pair first.")
        mr, ct = nodes
        mr_grid, ct_grid = node_grid(mr), node_grid(ct)
        check_grid(*mr_grid, *ct_grid)
        if any(node.GetImageData().GetExtent()[::2] != (0, 0, 0) for node in nodes):
            raise ValueError("Expected zero-based image grids for ear detection.")
        key = tuple((node.GetID(), node.GetImageData().GetMTime(), tuple(grid[1].flat))
                    for node, grid in zip(nodes, (mr_grid, ct_grid)))
        return ct, ct_grid[1], key

    def reset_shapes(self):
        self.shape_inputs = self.shapes = self.signature = self.shape_pair = None
        self.region_inputs = self.regions = self.region_error = None

    def build_shapes(self, session):
        """Reuse current landmarks or detect them on this registered pair."""
        import hashlib

        from OpenLIFULib.ear_landmarks import find_ear_candidates
        from OpenLIFULib.ear_screen import EarVoxels
        from OpenLIFULib.ear_segmentation import include_mr, segment_ears
        from OpenLIFULib.registered_overlay import read_mr_ears

        ct, matrix, key = self._inputs(session)
        folder = self.viewer.draft_folder
        path = folder / "mr_ears.nii.gz" if folder else None
        draft = None
        if path and path.is_file():
            stat = path.stat()
            draft = (path, stat.st_size, stat.st_mtime_ns)
        inputs = (key, draft)
        if self.shape_inputs != inputs:
            with BusyCursor():
                data = slicer.util.arrayFromVolume(ct).T
                pair = self.pair if self.key == key else find_ear_candidates(data, matrix)
                labels = segment_ears(data, matrix, pair)
                if draft:
                    labels = include_mr(labels, read_mr_ears(folder, session.volume_node)[0])
                shapes = EarVoxels(labels, matrix)
                # Persist a fingerprint only. Recompute and verify the masks on reload.
                digest = hashlib.sha256(repr((shapes.key[:3], matrix.tolist())).encode()).hexdigest()
                signature = ("CT+MR:" if draft else "CT:") + digest
                self.shape_inputs, self.shapes, self.signature = inputs, shapes, signature
                self.shape_pair = pair
        return self.shapes, self.signature

    def build_regions(self, session):
        """Rebuild once per registered grid and pair of image revisions."""
        from OpenLIFULib.ct_air import segment_air
        from OpenLIFULib.ear_landmarks import find_ear_candidates
        from OpenLIFULib.ear_screen import AirVoxels, OrbitalVoxels
        from OpenLIFULib.orbit_regions import segment_orbits

        ct, matrix, key = self._inputs(session)
        if key != self.region_inputs:
            self.regions = self.region_error = None
            try:
                with BusyCursor():
                    data = slicer.util.arrayFromVolume(ct).T
                    mr = slicer.util.arrayFromVolume(session.volume_node).T
                    pair = self.shape_pair if self.shape_inputs and self.shape_inputs[0] == key else None
                    if pair is None:
                        pair = self.pair if self.key == key else find_ear_candidates(data, matrix)
                    labels, anterior = segment_orbits(data, mr, matrix, pair)
                    orbits = OrbitalVoxels(labels, matrix, anterior)
                    air = AirVoxels(segment_air(data, matrix), matrix)
                    self.regions = (air, orbits)
            except Exception as exc:
                self.region_error = str(exc) or type(exc).__name__
            self.region_inputs = key
        if self.region_error or self.regions is None:
            raise ValueError(f"No-pass masks unavailable. {self.region_error} Check the pair and reopen.")
        return self.regions

    def find(self, *args):
        self.clear()
        try:
            from OpenLIFULib.ear_landmarks import find_ear_candidates

            ct, matrix, key = self._inputs()
            with BusyCursor():
                pair = find_ear_candidates(slicer.util.arrayFromVolume(ct).T, matrix)
                self.model = make_model("CT ear candidates · review only", (1., .87, .12), .9)
                self.model.SetAndObservePolyData(marker_mesh(pair))
            self.pair, self.key = pair, key
            for i, ear in enumerate(pair):
                outer = self.buttons[i, 2]
                outer.setEnabled(ear.outer is not None)
                outer.setText("Outer fold" if ear.outer is not None else "Not found")
            for node in self.viewer.overlay_nodes:
                for event in (vtk.vtkCommand.ModifiedEvent, node.TransformModifiedEvent, node.ImageDataModifiedEvent):
                    self.observers.append((node, node.AddObserver(event, self._changed)))
            scene = slicer.mrmlScene
            self.observers.append((scene, scene.AddObserver(scene.NodeRemovedEvent, self._changed)))
            self.dialog.show()
            self.jump(0, 0)
        except Exception as exc:
            self.clear()
            slicer.util.errorDisplay(str(exc), windowTitle="CT ear detection unavailable")

    def _changed(self, *args):
        if self.key is None:
            return
        try:
            if self.model.GetScene() and self.key == self._inputs()[2]:
                return
        except (AttributeError, ValueError, RuntimeError):
            pass
        self.clear()

    def jump(self, side, location):
        self._changed()
        if self.pair is None:
            return
        ear = self.pair[side]
        point = (ear.inner, ear.canal[len(ear.canal) // 2], ear.outer)[location]
        if point is not None:
            self.viewer.restore_review_pair()
            slicer.modules.markups.logic().JumpSlicesToLocation(*point, True)

    def clear(self, *args):
        self.key = self.pair = None
        for node, tag in self.observers:
            node.RemoveObserver(tag)
        self.observers.clear()
        self.dialog.hide()
        model, self.model = self.model, None
        remove_spot_model(model)
