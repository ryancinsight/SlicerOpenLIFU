"""Placement-first, registered phantom planning in the existing Pre-Planning module."""
import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.ear_screen import registered_phantom, session_screen
from OpenLIFULib.ellipsoid_display import ellipsoid_mesh, remove_spot_model
from OpenLIFULib.housing_geometry import HousingGeometry
from OpenLIFULib.overlay_preview import is_phantom, overlay_grid
from OpenLIFULib.phantom_placement import _housing, source_key
from OpenLIFULib.placement_region import PlacementRegion, Surface, contact_pose
from OpenLIFULib.placement_search import optimize
from OpenLIFULib.placement_session import PLACEMENT, REGIONS, SIZES, save_placement
from OpenLIFULib.skinseg import generate_skin_segmentation, get_skin_segmentation
from OpenLIFULib.steering_display import envelope_mesh, make_model
from OpenLIFULib.steering_geometry import Envelope, array_points
from OpenLIFULib.pressure_envelope import REFERENCE, pressure_limits
from OpenLIFULib.surface_drag import SurfaceDrag, region_mesh
from OpenLIFULib.user_account_mode_util import get_current_user, get_user_account_mode_state
from OpenLIFULib.util import BusyCursor, get_cur_db
from OpenLIFULib.targets import batch_target_updates, get_target_candidates
from OpenLIFULib.transducer_tracking_results import get_transducer_tracking_result_nodes_in_scene
from OpenLIFULib.virtual_fit_results import get_virtual_fit_result_nodes


def _check_access(protocol):
    if get_user_account_mode_state():
        roles = get_current_user().roles
        if "admin" not in roles and not any(role in protocol.allowed_roles for role in roles):
            raise PermissionError("The current user does not have access to this protocol.")


def _row(layout, *controls):
    row = qt.QHBoxLayout()
    for control in controls:
        row.addWidget(qt.QLabel(control) if isinstance(control, str) else control)
    layout.addLayout(row)


def _spin(value, minimum=.1, maximum=500., suffix=" mm"):
    spin = qt.QDoubleSpinBox()
    spin.setDecimals(2)
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)
    return spin


class PlacementTool:
    def __init__(self, planning):
        self.planning = planning
        self.coverage = planning.coverage
        self.overlay = planning.overlay_preview
        self.viewer = self.overlay.viewer
        self.drag = self.pose = self.saved = self.volume = None
        self.solid = self.region = self.screen = None
        self.models = {}
        self.hidden = []
        self.watched = ()
        self.layout_manager = None
        self.job = None
        self.start = qt.QPushButton("Position transducer first…")
        self.shortcut = qt.QPushButton("Position transducer first…")
        self.box = qt.QWidget()
        parent = planning.ui.permissionsWidget1.layout()
        parent.insertWidget(0, self.start)
        parent.insertWidget(1, self.box)
        self.manual = {}
        self.clear_button = qt.QPushButton("Clear all targets…")
        self.clear_button.setToolTip("Remove session targets and their unapproved fits from the current scene.")
        self.clear_button.clicked.connect(self.clear_all)
        self.clear_button.hide()
        parent.insertWidget(2, self.clear_button)
        self.rebuild_actions = []
        for container, index in ((parent, 2), (planning.ui.permissionsWidget2.layout(), 0)):
            button = qt.QPushButton("Rebuild targets at 50% overlap…")
            button.setToolTip("Use the saved pose, overlay and contour. Adjust overlap before saving a new session.")
            button.clicked.connect(self.rebuild)
            button.hide()
            container.insertWidget(index, button)
            self.rebuild_actions.append(button)
        planning.ui.permissionsWidget2.layout().insertWidget(0, self.shortcut)
        self.direct = qt.QPushButton("Auto-fit Expansion · 0.8 MPa")
        self.direct.setToolTip("Search skin position and roll for coverage after exclusions. Preview only.")
        planning.ui.permissionsWidget2.layout().insertWidget(0, self.direct)
        self.direct.hide()
        self.direct.clicked.connect(self.expansion_fit)
        self.start.clicked.connect(self.begin)
        self.shortcut.clicked.connect(self.begin)
        self.box.hide()
        self.start.hide()
        self.shortcut.hide()
        panel = qt.QVBoxLayout(self.box)
        panel.setContentsMargins(0, 0, 0, 0)
        self.controls = qt.QGroupBox("Position on skin · phantom only")
        panel.addWidget(self.controls)
        layout = qt.QVBoxLayout(self.controls)
        self.choice = qt.QComboBox()
        self.choice.addItems(["Draft contour", "Expansion", "Margin only"])
        self.choice.setCurrentIndex(1)
        self.choice.currentIndexChanged.connect(self.change_region)
        self.move = qt.QCheckBox("Drag on skin")
        self.move.setChecked(True)
        self.move.toggled.connect(self.toggle_drag)
        _row(layout, "Overlay", self.choice, self.move)
        self.roll = qt.QSlider(qt.Qt.Horizontal)
        self.roll.setRange(-180, 180)
        self.roll_label = qt.QLabel("0°")
        self.roll.valueChanged.connect(self.twist)
        _row(layout, "Roll", self.roll, self.roll_label)
        self.radius, self.near, self.far = _spin(20.), _spin(30., 0.), _spin(110.)
        self.geometry = qt.QWidget()
        geometry = qt.QVBoxLayout(self.geometry)
        geometry.setContentsMargins(0, 0, 0, 0)
        _row(geometry, "Radius", self.radius, "Near", self.near, "Far", self.far)
        layout.addWidget(self.geometry)
        self.water_limits = None
        self.pressure = _spin(.8, .01, 2., " MPa")
        self.pressure.setPrefix("Water contour   ")
        self.pressure.setSingleStep(.05)
        self.pressure.valueChanged.connect(self.schedule)
        self.pressure.setToolTip("Display and target filter only. Does not change the pulse or dose.")
        layout.addWidget(self.pressure)
        self.widths = [_spin(d) for d in (8., 8., 11.25)]
        _row(layout, "Spot X", self.widths[0], "Y", self.widths[1], "Z", self.widths[2])
        self.overlap = _spin(60., 0., 99., "%")
        _row(layout, "Linear overlap", self.overlap)
        for spin in (self.radius, self.near, self.far, *self.widths, self.overlap):
            spin.valueChanged.connect(self.schedule)
        self.help_text = qt.QLabel()
        self.help_text.setWordWrap(True)
        layout.addWidget(self.help_text)
        self.readout = qt.QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        self.save = qt.QPushButton("Save placement and populate targets")
        self.save.setToolTip("Write a separate session. Existing targets, fits and approvals stay in the original.")
        self.save.clicked.connect(self.populate)
        layout.addWidget(self.save)
        self.auto = qt.QPushButton("Auto-fit overlay · position and rotation")
        self.auto.setToolTip("Compare sampled placements at the selected water contour. No approvals or writes.")
        self.auto.clicked.connect(self.toggle_search)
        panel.addWidget(self.auto)
        self.step = qt.QTimer(self.box)
        self.step.setSingleShot(True)
        self.step.timeout.connect(self.advance)
        self.status = qt.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        panel.addWidget(self.status)
        self.open = qt.QPushButton("Open saved session")
        self.open.clicked.connect(self.open_saved)
        self.cancel = qt.QPushButton("Close placement")
        self.cancel.clicked.connect(self.stop)
        _row(panel, self.open, self.cancel)
        self.paint = qt.QTimer(self.box)
        self.paint.setSingleShot(True)
        self.paint.timeout.connect(self.draw)
        self.check = qt.QTimer(self.box)
        self.check.setSingleShot(True)
        self.check.timeout.connect(self.check_housing)
        self.viewer.session_bar.visibilityChanged.connect(self.refresh)

    def workflow_hint(self):
        if self.volume is None:
            return None
        if self.saved is not None:
            return "Open the last saved fit for review. No new auto-fit is needed."
        return "Save placement and populate targets to create a separate session with virtual fits."

    def available(self):
        session = self.viewer.logic.getParameterNode().loaded_session
        return bool(is_phantom(session) and registered_phantom(session)
                    and self.viewer.session_pair and self.viewer.draft_folder)

    def refresh(self, *args):
        available = self.available()
        if self.volume is not None and (not available or not self.viewer.overlay_nodes
                            or self.viewer.overlay_nodes[0] != self.volume):
            self.stop()
            return
        if self.volume is not None:
            self.overlay.box.hide()
        visible = available and self.volume is None
        self.start.setVisible(visible)
        self.clear_button.setVisible(visible)
        self.shortcut.setVisible(visible)
        source = self.viewer.logic.getParameterNode().loaded_session if visible else None
        water = bool(source and source.session.session.transducer_id == "openlifu_2x155")
        self.direct.setVisible(water)
        saved = source.session.session.attrs.get(PLACEMENT) if water else None
        for button in self.rebuild_actions:
            button.setVisible(isinstance(saved, dict) and "response_id" in saved)

    def remember_target(self, node):
        # Single-point landmarks from other modules are not ours to delete.
        if self.available():
            session = self.viewer.logic.getParameterNode().loaded_session
            self.manual[node] = (session.volume_node, session.get_session_id())

    def clear_inputs(self):
        if self.volume is not None or not self.available():
            raise ValueError("Close placement and open the registered phantom first.")
        session = self.coverage.action_session()
        source = session.session.session
        sid = session.get_session_id()
        if not sid or self.viewer.logic.subject.id != source.subject_id:
            raise ValueError("Reload the phantom session.")
        db = get_cur_db()
        _check_access(db.load_protocol(source.protocol_id))
        if list(get_transducer_tracking_result_nodes_in_scene(session_id=sid)):
            raise ValueError("This session has localization results. Rebuild in a new placement instead.")
        owned = {n for n in session.target_nodes if n is not None and n.GetScene() == slicer.mrmlScene}
        owned.update(n for n, owner in self.manual.items() if owner == (session.volume_node, sid)
                     and n.GetScene() == slicer.mrmlScene and n.GetNumberOfControlPoints() == 1)
        nodes = list(get_target_candidates())
        if not owned:
            raise ValueError("There are no session targets to clear.")
        if set(nodes) != owned:
            raise ValueError("The scene also contains other markups or incomplete targets. "
                             "Resolve those before clearing session targets.")
        names = {node.GetName() for node in nodes}
        if len(names) != len(nodes):
            raise ValueError("Resolve duplicate target names before clearing.")
        fits = list(get_virtual_fit_result_nodes(session_id=sid))
        if any(fit.GetAttribute("VF:targetID") not in names for fit in fits):
            raise ValueError("A fit has no matching target. Reload the saved session.")
        if any(fit.GetAttribute("VF:approvalStatus") != "0" for fit in fits):
            raise ValueError("Revoke fit approvals first or rebuild in a separate placement.")
        fingerprint = (db, source.subject_id, sid, session.volume_node,
                       tuple((n, n.GetMTime()) for n in nodes + fits))
        return session, nodes, fits, fingerprint

    def clear_all(self, *args):
        try:
            session, nodes, fits, before = self.clear_inputs()
            if not slicer.util.confirmYesNoDisplay(
                    f"Remove all {len(nodes)} targets and {len(fits)} unapproved fits from this scene? "
                    "The registered images, masks and saved placement are kept. "
                    "Unsaved target edits will be lost. Saving this session will overwrite its target list. "
                    "Changing overlap does not require clearing.",
                    "Clear all phantom targets"):
                return
            # The confirmation can dispatch scene, session or access changes.
            session, nodes, fits, after = self.clear_inputs()
            if before != after:
                raise ValueError("Targets, fits or session changed. Review the list and try again.")
            with BusyCursor(), batch_target_updates():
                self.overlay.clear()
                self.coverage.discard()
                self.coverage.display.clear()
                wrapper = session.get_transducer()
                if wrapper.transform_node.GetAttribute("matching_transform") in {n.GetID() for n in fits}:
                    wrapper.set_matching_transform(None)
                for fit in fits:
                    slicer.mrmlScene.RemoveNode(fit)
                session.target_nodes = []
                for node in nodes:
                    slicer.mrmlScene.RemoveNode(node)
                self.viewer.target_shapes.clear()
                source = session.session.session
                source.targets = []
                source.virtual_fit_results = {}
                source.attrs.pop(SIZES, None)
                saved = source.attrs.get(PLACEMENT)
                if isinstance(saved, dict):
                    for key in ("region_voxels", "in_range_voxels", "covered_in_range_voxels", "rejected_centres"):
                        saved.pop(key, None)
                self.planning.logic.chosen_virtual_fit = None
            self.planning.updateVirtualFitRelatedLabels()
            self.planning.updateWorkflowControls()
            self.coverage.schedule()
            self.refresh()
        except Exception as exc:
            slicer.util.errorDisplay(str(exc), "Could not clear targets")

    def model(self, key, color, opacity, slices=True):
        node = make_model("Placement · " + key, color, opacity)
        self.models[key] = node
        node.GetDisplayNode().SetVisibility2D(slices)
        return node

    def hide_original(self, node):
        if node and node.GetScene() and node.GetDisplayNode() and node.GetDisplayNode().GetVisibility():
            self.hidden.append(node)
            node.GetDisplayNode().SetVisibility(False)

    def load_region(self):
        index = self.choice.currentIndex
        for i, toggle in enumerate(self.viewer.session_checks):
            if index in (i, 2):
                toggle.setChecked(True)
        self.viewer.restore_review_pair()
        self.region = PlacementRegion(*overlay_grid(self.viewer, index))
        self.region_index = index

    def begin(self, *args):
        if self.volume is not None or not self.available():
            return
        try:
            session = self.coverage.action_session()
            lm = slicer.app.layoutManager()
            widget = lm.threeDWidget(0) if lm.threeDViewCount else None
            if widget is None:
                raise ValueError("Choose a layout with a 3D view, then try again.")
            view = widget.threeDView()
            window = view.renderWindow()
            renderer = window.GetRenderers().GetFirstRenderer()
            self.planning.ui.targetsCollapsible.collapsed = False
            with BusyCursor():
                self.was_enabled = self.planning.ui.virtualfitCollapsible.enabled
                self.was_collapsed = self.planning.ui.virtualfitCollapsible.collapsed
                self.original_checks = [toggle.checked for toggle in self.viewer.session_checks]
                self.volume = session.volume_node
                self.db = get_cur_db()
                self.water = self.coverage.water
                self.auto.setVisible(self.water)
                self.geometry.setVisible(not self.water)
                self.pressure.setVisible(self.water)
                if self.water:
                    self.pressure.setValue(self.coverage.panels[0].pressure.value)
                    self.water_limits = self.coverage.response(session, self.pressure.value)
                self.help_text.setText(
                    "Drag in 3D. Uncheck Drag on skin to rotate the view. Green includes the full Wheel. "
                    "Orange is outside. " + (
                        f"Cyan shows nominal 2×155 kHz pressure in water at fixed {REFERENCE:g} V. "
                        "Grid ±50 mm XY, 12–100 mm deep. Clipped at edges. No skull or calibration. "
                        "The contour changes the preview and target filter only."
                        if self.water else "Cyan shows the estimated steering cylinder."))
                self.restore_settings(session.session.session.attrs.get(PLACEMENT))
                self.overlay.clear()
                self.coverage.discard()
                self.coverage.display.remove_models()
                self.coverage.positioning = True
                self.load_region()
                skin = get_skin_segmentation(self.volume)
                if skin is None:
                    skin = generate_skin_segmentation(self.volume)
                if skin.GetParentTransformNode():
                    raise ValueError("Use an untransformed skin surface.")
                self.surface = Surface(skin.GetPolyData())
                self.sample = self.region.points[:1].copy()
                self.screen = session_screen(session, self.sample)
                if not self.screen or not self.screen.shapes or not self.screen.air or not self.screen.orbits:
                    raise ValueError("Load the registered ear, CT air and orbital masks.")
                self.key = source_key(session, self.sample)
                self.options = session.get_protocol().protocol.virtual_fit_options
                wrapper = session.get_transducer()
                self.stand = wrapper.transducer.transducer.get_standoff_transform_in_units("mm")
                self.solid = HousingGeometry(self.screen, *_housing(session))
                for node in (skin, wrapper.model_node, wrapper.body_model_node, wrapper.surface_model_node,
                             wrapper.cloned_virtual_fit_model,
                             self.viewer.target_shapes.model, *session.target_nodes):
                    self.hide_original(node)
                self.model("Skin", (.78, .79, .85), .24, False).SetAndObservePolyData(skin.GetPolyData())
                self.model("Inside", (.20, .97, .48), .84)
                self.model("Outside", (1., .43, .08), .68)
                self.model("Envelope", (0., .84, 1.), .17)
                self.model("Spots", (1., .94, .33), .45)
                self.transform = vtk.vtkTransform()
                self.body = vtk.vtkTransformPolyDataFilter()
                self.body.SetInputData(wrapper.body_model_node.GetPolyData())
                self.body.SetTransform(self.transform)
                self.model("Array", (.22, .51, 1.), .86)
                self.drag = SurfaceDrag(window.GetInteractor(), renderer, self.surface, self.stand,
                                        self.changed, self.failed)
                self.move.setChecked(True)
                self.roll.setValue(0)
                self.status.setText("Pick a point on the skin.")
                self.open.hide()
                self.box.show()
                self.save.setEnabled(False)
                self.planning.ui.virtualfitCollapsible.collapsed = True
                self.planning.ui.virtualfitCollapsible.setEnabled(False)
                self.planning.updateWorkflowControls()
                self.refresh()
                self.coverage.schedule()
                lm.layoutChanged.connect(self.layout_changed)
                self.layout_manager = lm
                self.watched = (self.volume, self.viewer.overlay_nodes[1], self.viewer.draft_node,
                                skin, wrapper.body_model_node)
                self.initial_pose(session)
                renderer.ResetCameraClippingRange()
                self.choice.setFocus()
        except Exception as exc:
            self.stop()
            slicer.util.errorDisplay(f"Could not begin positioning. {exc}")

    def restore_settings(self, settings):
        if not settings:
            return
        self.choice.setCurrentIndex(REGIONS.index(settings["region"]))
        if not self.water:
            self.radius.setValue(settings["radius_mm"])
            self.near.setValue(settings["near_mm"])
            self.far.setValue(settings["far_mm"])
        for spin, value in zip(self.widths, settings["diameters_ras_mm"]):
            spin.setValue(value)
        self.overlap.setValue(settings["overlap_percent"])

    def initial_pose(self, session):
        source = session.session.session
        if PLACEMENT in source.attrs:
            pose = np.diag([-1., -1., 1., 1.]) @ source.array_transform.matrix
            base = pose @ np.linalg.inv(self.stand)
            try:
                hit = self.surface.pick(base[:3, 3]-base[:3, 2]*3, base[:3, 3]+base[:3, 2]*3)
            except ValueError:
                hit = None
            if hit and np.linalg.norm(hit[0]-base[:3, 3]) < .1 and hit[1] @ base[:3, 2] > .999:
                self.drag.move(hit[0], hit[1], base[:3, 1])
                return
        center = self.surface.points.mean(0)
        direction = self.region.points.mean(0) - center
        if np.linalg.norm(direction) > 1e-6:
            try:
                hit = self.surface.pick(center + direction / np.linalg.norm(direction)*350., center)
            except ValueError:
                hit = None
            if hit:
                up = [0., 0., 1.] if abs(hit[1][2]) < .98 else [0., 1., 0.]
                self.drag.move(*hit, up)
                return
        self.models["Outside"].SetAndObservePolyData(region_mesh(self.region, slice(None)))

    def toggle_drag(self, enabled):
        if self.drag:
            self.drag.enabled = enabled

    def twist(self, value):
        self.roll_label.setText(f"{value}°")
        if self.drag:
            self.drag.set_roll(value)

    def change_region(self, *args):
        if not self.drag:
            return
        self.region = None
        try:
            with BusyCursor():
                self.load_region()
            if self.pose is None:
                self.models["Outside"].SetAndObservePolyData(region_mesh(self.region, slice(None)))
            self.schedule()
        except Exception as exc:
            self.failed(str(exc))

    def changed(self, pose):
        self.pose = pose.copy()
        self.schedule()

    def failed(self, message):
        self.pose = None
        self.paint.stop()
        self.check.stop()
        self.save.setEnabled(False)
        self.readout.setText("")
        self.status.setText(message)
        for key in ("Array", "Spots", "Envelope", "Inside", "Outside"):
            self.models[key].GetDisplayNode().SetVisibility(False)

    def schedule(self, *args):
        if self.pose is None or self.region is None:
            return
        self.check.stop()
        self.save.setEnabled(False)
        self.models["Spots"].GetDisplayNode().SetVisibility(False)
        self.status.setText("Updating placement…")
        if not self.paint.isActive():
            self.paint.start(35)

    def limits(self):
        if self.water:
            if self.water_limits.threshold != self.pressure.value:
                from dataclasses import replace
                self.water_limits = replace(self.water_limits, threshold=self.pressure.value)
            return self.water_limits
        return Envelope(self.radius.value, self.near.value, self.far.value)

    def draw(self):
        if self.pose is None or self.region is None:
            return
        try:
            self.transform.SetMatrix(self.pose.ravel().tolist())
            self.body.Update()
            array = self.models["Array"]
            array.SetAndObservePolyData(self.body.GetOutput())
            array.GetDisplayNode().SetColor(.22, .51, 1.)
            array.GetDisplayNode().SetVisibility(True)
            limits = self.limits()
            comparison = ""
            if self.water:
                xyz = array_points(self.region.points, self.pose)
                weakest = limits.wheel_min(xyz, self.screen.radius)
                active = weakest - limits.threshold > 1e-6
                comparison = (f" Full Wheels at 0.8 MPa {(weakest-.8 > 1e-6).mean():.1%}"
                              f" · 0.4 MPa {(weakest-.4 > 1e-6).mean():.1%}.")
            else:
                active = self.region.inside(self.pose, limits, self.options, self.screen.radius)
            envelope = self.models["Envelope"]
            envelope.SetAndObservePolyData(envelope_mesh(limits, self.pose))
            envelope.GetDisplayNode().SetVisibility(True)
            for name, selected in (("Inside", active), ("Outside", ~active)):
                node = self.models[name]
                if selected.any():
                    node.SetAndObservePolyData(region_mesh(self.region, selected))
                node.GetDisplayNode().SetVisibility(bool(selected.any()))
            self.drag.renderer.ResetCameraClippingRange()
            self.readout.setText(f"{active.mean():.1%} of the selected region in range "
                                 f"({active.sum():,} of {len(active):,} voxels). Before path checks.{comparison}")
            if not active.any():
                self.status.setText("Move the array until some of the region is in range.")
                return
            self.status.setText("Checking housing…")
            self.check.start(250)
        except Exception as exc:
            self.readout.setText("")
            self.status.setText(str(exc))
            for name in ("Inside", "Outside", "Envelope"):
                self.models[name].GetDisplayNode().SetVisibility(False)

    def check_housing(self):
        if self.pose is None or self.region is None or self.drag.dragging:
            return
        try:
            if self.solid.overlaps(self.pose):
                self.models["Array"].GetDisplayNode().SetColor(1., .15, .13)
                self.status.setText("Housing intersects a no-pass region or covers an orbit. Move the array.")
                return
            self.status.setText("Save to check every candidate path against ears, CT air and orbits. "
                                "Only passing targets will be saved in a new session.")
            self.save.setEnabled(True)
        except Exception as exc:
            self.status.setText(str(exc))

    def rebuild(self, *args):
        """Reopen an existing screened placement for a separate, editable distribution."""
        if self.volume is not None or not self.available():
            return
        try:
            self.coverage.refresh()
            session = self.coverage.action_session()
            db = get_cur_db()
            source = db.load_session(self.viewer.logic.subject, session.get_session_id())
            saved = source.attrs[PLACEMENT]
            if (not self.coverage.water or source.array_transform.units != "mm"
                    or source.subject_id != session.get_subject_id() or "response_id" not in saved):
                raise ValueError("Open a saved water placement in mm first.")
            pose = np.diag([-1., -1., 1., 1.]) @ source.array_transform.matrix
            self.begin()
            if not self.drag:
                return
            if (self.db is not db or self.volume != session.volume_node or self.pose is None
                    or self.region_index != REGIONS.index(saved["region"])
                    or self.limits().key != saved["response_id"]
                    or not np.allclose(self.pose, pose, rtol=0., atol=.0002)
                    or not np.array_equal([s.value for s in self.widths], saved["diameters_ras_mm"])):
                raise ValueError("Could not reproduce the saved skin contact and geometry. Reload the session.")
            self.move.setChecked(False)
            self.pressure.setValue(saved["pressure_MPa"])
            self.overlap.setValue(50.)
            self.set_pose(pose)
            self.help_text.setText(
                "Rebuilding at the saved pose. Adjust linear overlap, then save to a separate session. "
                + self.help_text.text)
        except Exception as exc:
            if self.volume is not None:
                self.stop()
            slicer.util.errorDisplay(str(exc), "Cannot rebuild targets")

    def expansion_fit(self, *args):
        if self.volume is not None or not self.available():
            return
        self.coverage.refresh()
        if not self.coverage.water:
            return
        self.begin()
        if not self.drag or not self.water:
            return
        self.choice.setCurrentIndex(1)
        self.pressure.setValue(.8)
        self.toggle_search()

    def search_settings(self):
        return (self.choice.currentIndex, self.limits(), tuple(w.value for w in self.widths),
                self.overlap.value, None if self.pose is None else tuple(self.pose.flat))

    def toggle_search(self, *args):
        if self.job is not None:
            self.end_search()
            self.schedule()
            self.status.setText("Search cancelled. Original placement retained.")
            return
        if not self.drag or self.drag.dragging or not self.water or self.region is None:
            return
        try:
            self.checked_source()
            self.inputs = self.search_settings()
            _, limits, widths, overlap, _ = self.inputs
            self.job = optimize(self.surface, self.region, self.screen, self.solid, self.stand,
                                limits, self.options, widths, overlap, self.pose)
            self.paint.stop()
            self.check.stop()
            self.save.setEnabled(False)
            self.controls.setEnabled(False)
            self.open.setEnabled(False)
            self.drag.enabled = False
            self.auto.setText("Cancel overlay search")
            self.status.setText("Searching skin contacts and rotations…")
            self.step.start(1)
        except Exception as exc:
            self.end_search()
            self.status.setText(str(exc))

    def end_search(self):
        if self.job is not None:
            self.step.stop()
            self.job.close()
            self.job = None
            self.controls.setEnabled(True)
            self.open.setEnabled(True)
            self.auto.setText("Auto-fit overlay · position and rotation")
            if self.drag:
                self.drag.enabled = self.move.checked

    def advance(self):
        running = self.job
        if running is None:
            return
        try:
            try:
                message = next(running)
            except StopIteration as done:
                result = done.value
            else:
                self.status.setText(message)
                self.step.start(1)
                return
            # Slicer may dispatch pending UI events during mask extraction.
            # Keep the search active through that read and respect cancellation.
            self.status.setText("Verifying the current overlay and exclusions…")
            self.checked_source()
            if self.job is not running:
                return
            if self.inputs != self.search_settings():
                raise ValueError("Placement inputs changed. Search again.")
        except Exception as exc:
            if self.job is running:
                self.end_search()
                self.status.setText(f"Search stopped. {exc}")
            return
        self.end_search()
        try:
            self.show_result(result)
        except Exception as exc:
            self.failed(f"Could not display the placement. {exc}")

    def set_pose(self, pose):
        # Display roll relative to the superior tangent. Keep the sub-degree
        # remainder in the tangent so the next slider move cannot jump.
        base = pose @ np.linalg.inv(self.stand)
        x, y, z, point = base[:3].T
        up = [0., 0., 1.] if abs(z[2]) < .98 else [0., 1., 0.]
        zero = contact_pose(point, z, up, 0., np.eye(4))
        roll = int(round(np.degrees(np.arctan2(x @ zero[:3, 1], x @ zero[:3, 0]))))
        self.drag.contact = None
        self.roll.setValue(roll)
        self.drag.set_roll(roll)
        angle = np.deg2rad(roll)
        self.drag.move(point, z, np.sin(angle)*x + np.cos(angle)*y)
        self.changed(pose)

    def show_result(self, result):
        self.set_pose(result.pose)
        self.paint.stop()
        self.draw()
        if not self.check.isActive():
            return
        self.check.stop()
        self.check_housing()
        if not self.save.enabled:
            return
        fill = result.fill
        self.models["Spots"].SetAndObservePolyData(ellipsoid_mesh(fill.points, self.inputs[2]))
        self.models["Spots"].GetDisplayNode().SetVisibility(True)
        self.status.setText(
            f"Best tested placement · {result.sampled:,} poses sampled, {result.detailed} detailed checks. "
            f"Estimated overlay coverage {fill.covered/fill.total:.1%} "
            f"(starting pose {result.baseline/fill.total:.1%}). "
            f"{len(fill.points)} targets after exclusions. Save to create a separate session.")

    def checked_source(self):
        session = self.coverage.action_session()
        source = session.session.session
        if (self.volume != session.volume_node or self.db is not get_cur_db()
                or self.viewer.logic.subject.id != source.subject_id
                or not self.available() or self.key != source_key(session, self.sample)):
            raise ValueError("Session inputs changed. Reopen placement.")
        current = PlacementRegion(*overlay_grid(self.viewer, self.choice.currentIndex))
        if (self.region_index != self.choice.currentIndex
                or not np.array_equal(current.matrix, self.region.matrix)
                or not np.array_equal(current.ijk, self.region.ijk)):
            raise ValueError("The overlay changed. Reopen placement.")
        protocol = self.db.load_protocol(source.protocol_id)
        _check_access(protocol)
        array = self.db.load_transducer(source.transducer_id)
        live = session.get_protocol().protocol
        if self.water:
            limits = self.limits()
            if (pressure_limits(array, protocol, limits.threshold) != limits
                    or self.coverage.response(session, limits.threshold) != limits):
                raise ValueError("The pressure response changed. Reopen placement.")
        if (repr(protocol.virtual_fit_options) != repr(live.virtual_fit_options)
                or repr(protocol.focal_pattern) != repr(live.focal_pattern)
                or not np.array_equal(array.get_corners(units="mm"),
                                      session.get_transducer().transducer.transducer.get_corners(units="mm"))
                or not np.array_equal(array.get_standoff_transform_in_units("mm"), self.stand)):
            raise ValueError("Protocol or transducer differs from the database. Reload the session.")
        return source

    def populate(self, *args):
        if (self.job is not None or not self.drag or self.drag.dragging or self.pose is None or self.region is None
                or not self.save.enabled):
            return
        self.save.setEnabled(False)
        try:
            with BusyCursor():
                source = self.checked_source()
                limits = self.limits()
                widths = [spin.value for spin in self.widths]
                overlap = self.overlap.value
                fill = self.region.distribute(self.pose, limits, self.options, self.screen,
                                              self.solid, widths, overlap)
                spots = ellipsoid_mesh(fill.points, widths)
                saved = save_placement(self.db, source, self.pose, fill, self.region_index,
                                       widths, overlap, limits)
            self.saved = saved
            self.open.setText(f"Open last saved fit for review · {saved.id}")
            self.open.show()
            self.planning.updateWorkflowControls()
            self.status.setText(f"Saved {len(fill.points)} targets with one shared, unapproved pose. "
                                f"{fill.rejected} candidates excluded. Estimated ellipsoids cover "
                                f"{fill.covered / fill.inside:.1%} of in-range voxels "
                                f"({fill.covered / fill.total:.1%} of the selected region).")
            self.models["Spots"].SetAndObservePolyData(spots)
            self.models["Spots"].GetDisplayNode().SetVisibility(True)
        except Exception as exc:
            self.status.setText(str(exc))

    def check_open(self, saved, db, volume):
        session = self.coverage.action_session()
        subject = self.viewer.logic.subject
        if (db is not get_cur_db() or volume != session.volume_node or subject is None
                or subject.id != saved.subject_id or session.get_subject_id() != saved.subject_id
                or session.get_session_id() != saved.attrs[PLACEMENT]["source_session"]):
            raise ValueError("The active session changed. Open the saved placement from Data.")
        record = db.load_session(subject, saved.id)
        if (record.id != saved.id or record.subject_id != subject.id
                or record.protocol_id != saved.protocol_id or record.volume_id != saved.volume_id
                or record.transducer_id != saved.transducer_id
                or record.attrs.get(PLACEMENT) != saved.attrs[PLACEMENT]):
            raise ValueError("The saved session changed. Reopen it from Data.")
        _check_access(db.load_protocol(record.protocol_id))

    def open_saved(self, *args):
        saved, db, volume = self.saved, self.db, self.volume
        if not saved:
            return
        try:
            self.check_open(saved, db, volume)
            if not slicer.util.confirmYesNoDisplay(
                    f"Open {saved.name}? This unloads the current session and discards its unsaved changes.",
                    "Open saved placement"):
                return
            if self.saved is not saved or self.volume != volume:
                raise ValueError("Placement closed or changed. Reopen the saved placement from Data.")
            # A modal dialog processes scene, database and login changes.
            self.check_open(saved, db, volume)
            self.stop()
            with BusyCursor():
                self.check_open(saved, db, volume)
                self.viewer.logic.load_session(saved.subject_id, saved.id)
                loaded = self.viewer.logic.getParameterNode().loaded_session
                if loaded is None or loaded.get_session_id() != saved.id:
                    return
                self.planning.updateInputOptions()
                self.coverage.refresh()
                self.coverage.mode = "single"
                self.coverage.refresh()
                combo = self.planning.algorithm_input_widget.inputs_dict["Target"].combo_box
                node = loaded.target_nodes[0]
                combo.setCurrentIndex(next(i for i in range(combo.count) if combo.itemData(i) == node))
                self.planning.selectTargetByID(node.GetID())
                self.planning.updateVirtualFitResultsTable()
                fit = next(iter(get_virtual_fit_result_nodes(session_id=saved.id, target_id=node.GetName())))
                self.planning.setCurrentVirtualFitSelection(fit)
                self.planning.ui.targetsCollapsible.collapsed = True
                self.planning.ui.virtualfitCollapsible.collapsed = False
                self.planning.updateWorkflowControls()
        except Exception as exc:
            slicer.util.errorDisplay(f"Saved session {saved.id}. Could not display the first fit. {exc}")

    def node_removed(self, node):
        self.manual.pop(node, None)
        if self.volume is not None and (node in self.watched or node in self.models.values()):
            self.stop()

    def layout_changed(self, *args):
        self.stop()

    def cleanup(self):
        self.viewer.session_bar.visibilityChanged.disconnect(self.refresh)
        self.stop(closing=True)

    def stop(self, *args, closing=False):
        if self.volume is None:
            return
        self.end_search()
        self.volume = None
        self.watched = ()
        self.paint.stop()
        self.check.stop()
        if self.layout_manager:
            self.layout_manager.layoutChanged.disconnect(self.layout_changed)
            self.layout_manager = None
        if self.drag:
            self.drag.close()
        self.drag = self.pose = self.region = self.saved = self.db = None
        self.water_limits = None
        self.solid = self.screen = self.surface = self.body = self.transform = None
        self.coverage.positioning = False
        self.planning.ui.virtualfitCollapsible.setEnabled(self.was_enabled)
        self.box.hide()
        self.readout.setText("")
        for node in self.models.values():
            remove_spot_model(node)
        self.models.clear()
        if not closing and not slicer.mrmlScene.IsClosing():
            for node in self.hidden:
                if node.GetScene() and node.GetDisplayNode():
                    node.GetDisplayNode().SetVisibility(True)
            if self.viewer.session_pair:
                for toggle, checked in zip(self.viewer.session_checks, self.original_checks):
                    toggle.setChecked(checked)
            self.planning.ui.virtualfitCollapsible.collapsed = self.was_collapsed
            self.planning.updateWorkflowControls()
            self.overlay.refresh()
            self.refresh()
            self.coverage.schedule()
        self.hidden.clear()
