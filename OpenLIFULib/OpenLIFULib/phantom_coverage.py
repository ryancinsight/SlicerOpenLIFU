"""Geometric comparison of fixed placements in explicitly marked phantom sessions."""
import logging

import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.coordinate_system_utils import get_xx2mm_scale_factor
from OpenLIFULib.ear_review import EarReview
from OpenLIFULib.housing_geometry import HousingGeometry
from OpenLIFULib.placement_region import placement_report
from OpenLIFULib.placement_session import PLACEMENT
from OpenLIFULib.pressure_envelope import REFERENCE, pressure_limits
from OpenLIFULib.ear_screen import NoPassingPose, SHAPES, session_screen
from OpenLIFULib.overlay_preview import is_phantom
from OpenLIFULib.phantom_placement import _housing, append_fit, pattern_points, propose, propose_reference, target_keys
from OpenLIFULib.rejection_display import RejectionDisplay
from OpenLIFULib.steering_display import SteeringDisplay
from OpenLIFULib.steering_geometry import Envelope, PatternBounds, array_points, pose_difference, rigid_pose
from OpenLIFULib.targets import get_target_candidates
from OpenLIFULib.transducer_tracking_results import (
    TransducerTrackingTransformType, get_transducer_tracking_result_nodes_in_scene,
)
from OpenLIFULib.util import BusyCursor, get_openlifu_data_parameter_node
from OpenLIFULib.virtual_fit_results import get_approval_from_virtual_fit_result_node


def world_pose(node, transducer):
    if node.GetScene() != slicer.mrmlScene or not node.IsTransformToWorldLinear():
        raise ValueError("A linear transducer transform in the current scene is required.")
    return rigid_pose(slicer.util.arrayFromTransformMatrix(node, toWorld=True),
                      get_xx2mm_scale_factor(transducer.units))


def difference_text(planned, localized):
    shift, rotation, tilt = pose_difference(planned, localized)
    return f"Origin shift {shift:.2f} mm   ·   Rotation {rotation:.2f}°   ·   Axis tilt {tilt:.2f}°"


def blocked_centres(mask, points, nodes, labels):
    """Report matching centres without modifying the session or preview."""
    hits = mask.membership(points)
    descriptions = []
    for label, row in zip(labels, hits):
        indices = np.flatnonzero(row)
        names = [nodes[i].GetName() if nodes else f"#{i+1}" for i in indices[:4]]
        if len(indices) > 4:
            names.append(f"+{len(indices)-4} more")
        text = f"{label} {len(indices)}"
        if names:
            text += " (" + ", ".join(names) + ")"
        descriptions.append(text)
    return " · ".join(descriptions), bool(hits.any())


def summary(limits, xyz, foci):
    margins = limits.margins(xyz)
    inside = margins >= 0
    count = int(inside.sum())
    text = f"{count}/{len(xyz)} centres ({count / len(xyz):.1%})"
    if foci is None:
        text += "   ·   Pattern unavailable"
    else:
        complete = (limits.margins(foci) >= 0).all(axis=1)
        text += f"   ·   {complete.sum()}/{len(xyz)} full patterns"
    unit = getattr(limits, "unit", "mm")
    minimum = f"{margins.min():+.3f}" if unit == "MPa" else f"{margins.min():+.2f}"
    text += f"\n{len(xyz) - count} outside   ·   Worst centre margin {minimum} {unit}"
    return text, inside


def bounds_text(bounds, count):
    """Use the same outward rounding as the preview controls."""
    limits = bounds.preview_limits()
    if limits is None:
        reason = "behind the array" if bounds.near < 0 else "beyond the 500 mm controls"
        return f"All {count:,} foci cannot fit the preview. Some lie {reason}."
    return (f"All {count:,} foci need R {limits.radius:.1f} mm   ·   "
            f"Z {limits.near:.1f}–{limits.far:.1f} mm")


class CoveragePanel:
    def __init__(self, parent, index, controller):
        self.box = qt.QGroupBox("Single placement  ·  Phantom estimate")
        parent.layout().insertWidget(index, self.box)
        self.box.hide()
        self.layout = qt.QVBoxLayout(self.box)
        self.note = self.label()
        self.pressure = qt.QDoubleSpinBox()
        self.pressure.setRange(.01, 2.)
        self.pressure.setDecimals(2)
        self.pressure.setSingleStep(.05)
        self.pressure.setValue(.8)
        self.pressure.setPrefix("Water contour   ")
        self.pressure.setSuffix(" MPa")
        self.pressure.setKeyboardTracking(False)
        self.pressure.valueChanged.connect(controller.change_pressure)
        self.pressure.hide()
        self.layout.addWidget(self.pressure)
        self.geometry = qt.QWidget()
        row = qt.QHBoxLayout(self.geometry)
        row.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(self.geometry)
        self.spins = []
        for name, value in zip(("Radius", "Min Z", "Max Z"), (20, 30, 110)):
            row.addWidget(qt.QLabel(name))
            spin = qt.QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(0 if name == "Min Z" else 0.1, 500)
            spin.setValue(value)
            spin.setSuffix(" mm")
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda *args: controller.edit(self))
            row.addWidget(spin)
            self.spins.append(spin)
        reset = qt.QPushButton("Reset")
        reset.setToolTip("Restore the 2×400 kHz estimate for both views.")
        reset.clicked.connect(lambda *_: controller.edit(None))
        row.addWidget(reset)
        self.status = self.label()
        self.status.setToolTip("Margin is the smallest radial or axial clearance across all centres. "
                               "A negative value is outside. A full pattern requires every focus inside. "
                               "Pose differences do not measure registration accuracy or focal error.")

    def label(self):
        label = qt.QLabel()
        label.setWordWrap(True)
        label.setTextFormat(qt.Qt.PlainText)
        self.layout.addWidget(label)
        return label


class PhantomCoverage:
    """Share limits across both workflow steps, never modify the protocol or approvals."""

    def __init__(self, planning, localization):
        self.planning = planning
        self.localization = localization
        self.observers = []
        self.cache = {}
        self.volume = None
        self.timer = qt.QTimer(planning.ui.permissionsWidget1)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        fit_layout = planning.ui.permissionsWidget2.layout()
        self.scope_row = qt.QWidget()
        row = qt.QFormLayout(self.scope_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.scope = qt.QComboBox()
        self.scope.setToolTip("Rank a single placement for the entire list, or manage a fit for one target.")
        row.addRow("Fit scope", self.scope)
        self.scope_row.hide()
        fit_layout.insertWidget(1, self.scope_row)
        self.reference_note = qt.QLabel()
        self.reference_note.setTextFormat(qt.Qt.PlainText)
        self.reference_note.setWordWrap(True)
        self.reference_note.hide()
        fit_layout.insertWidget(2, self.reference_note)
        self.added_reference = None
        self.mode = None
        self.scope.currentIndexChanged.connect(self.change_scope)
        self.single_text = planning.ui.virtualfitButton.text
        self.panels = (
            CoveragePanel(planning.ui.permissionsWidget2, fit_layout.indexOf(planning.ui.virtualFitResultsOptions), self),
            CoveragePanel(localization.ui.permissionsWidget, 0, self),
        )
        self.proposal = None
        self.message = ""
        self.required = {}
        self.active = False
        self.positioning = False
        self.water = False
        self.water_limits = None
        self.in_localization = False
        self.display = SteeringDisplay(self.panels, self.schedule)
        for panel in self.panels:
            panel.preview_limits = qt.QPushButton()
            panel.preview_limits.setToolTip("Use the smallest cylinder at this pose that contains every focus "
                                           "position. Rounded outward to 0.1 mm. No allowance for uncertainty "
                                           "or spot size. Reset restores the proxy.")
            panel.preview_limits.clicked.connect(self.preview_required)
            panel.view.layout().addWidget(panel.preview_limits)
        panel = self.panels[0]
        actions = qt.QHBoxLayout()
        panel.layout.insertLayout(2, actions)
        self.find = qt.QPushButton("Run auto-fitting on overlay preview")
        self.find.setToolTip("Search around the target median. Coarse angular steps may be halved. "
                             "Rank Wheels by complete patterns, then centres within the entered limits. "
                             "Compare the smallest radius and shortest depth span for all foci. "
                             "Does not select or approve a virtual fit.")
        self.find.clicked.connect(self.search)
        actions.addWidget(self.find)
        self.use = qt.QPushButton("Add as virtual fit")
        self.use.setToolTip("Append an unapproved fit for the in-range target closest to the median. "
                            "Existing fits are kept. Approvals remain per target.")
        self.use.clicked.connect(self.use_fit)
        actions.addWidget(self.use)
        self.dismiss = qt.QPushButton("Dismiss")
        self.dismiss.clicked.connect(self.discard)
        actions.addWidget(self.dismiss)
        self.placements_box = qt.QComboBox()
        self.placements_box.setToolTip("Each row is a separate fixed placement. Minima use all generated "
                                       "focus positions, independent of the preview limits. Only sampled "
                                       "placements with every focus in front of the array qualify.")
        panel.layout.insertWidget(3, self.placements_box)
        self.placements_box.currentIndexChanged.connect(self.select_placement)
        self.placements_box.hide()
        self.rejected = RejectionDisplay(panel, self)
        self.ears = EarReview(self)
        self.edit(None)

    @property
    def group_fit(self):
        return self.mode in ("all", "preview")

    def change_scope(self, index):
        if index < 0 or self.planning._vf_interaction_in_progress:
            return
        self.mode = self.scope.itemData(index)
        self.discard()
        self.refresh()

    def sync_scope(self, session):
        ui = self.planning.ui
        target = self.planning.algorithm_input_widget.inputs_dict["Target"]
        options = []
        saved = session is not None and PLACEMENT in session.session.session.attrs
        if session is not None:
            count = len(get_target_candidates())
            preview = self.planning.overlay_preview
            if count > 1:
                options.append(("all", f"All targets ({count}) · one placement"))
            if (preview.points is not None and preview.viewer.overlay_nodes
                    and preview.viewer.overlay_nodes[0] == session.volume_node):
                options.append(("preview", f"Overlay preview ({len(preview.points)}) · one placement"))
            options.append(("single", "Selected target"))
            if self.planning._vf_interaction_in_progress:
                self.mode = "single"
            if self.mode not in dict(options):
                self.mode = "single" if saved else (options[0][0] if len(options) > 1 else None)
        else:
            self.mode = None
        previous = self.scope.blockSignals(True)
        self.scope.clear()
        for key, label in options:
            self.scope.addItem(label, key)
        if self.mode:
            self.scope.setCurrentIndex(self.scope.findData(self.mode))
        self.scope.blockSignals(previous)
        self.scope_row.setVisible(len(options) > 1)
        self.scope.setEnabled(not self.planning._vf_interaction_in_progress)
        group = self.group_fit
        for widget in (target.combo_box, target.label, ui.virtualFitResultsOptions):
            widget.setVisible(not group)
        ui.virtualfitButton.setVisible(self.mode != "preview")
        single = "Re-fit selected target (replaces its fits)" if saved else self.single_text
        ui.virtualfitButton.setText("Run auto-fitting for all targets" if group else single)
        self.find.setVisible(self.mode == "preview")
        if group:
            ui.virtualfitButton.setToolTip(self.find.toolTip)
        elif ui.virtualfitButton.toolTip == self.find.toolTip:
            ui.virtualfitButton.setToolTip("Replace any existing virtual fit results for the selected target.")
        self.panels[0].box.setVisible(group or self.water)

    def change_pressure(self, value):
        for panel in self.panels:
            previous = panel.pressure.blockSignals(True)
            panel.pressure.setValue(value)
            panel.pressure.blockSignals(previous)
        self.water_limits = None
        if self.water and (self.proposal or self.rejected.review):
            self.discard()
            self.use.setEnabled(False)
            self.use.hide()
            self.message = "Pressure contour changed. Find a placement again."
        self.schedule()

    def edit(self, source):
        defaults = Envelope()
        values = ([s.value for s in source.spins] if source else
                  [defaults.radius, defaults.near, defaults.far])
        for panel in self.panels:
            for spin, value in zip(panel.spins, values):
                previous = spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(previous)
            prefix = "2×400 kHz proxy" if values == [20, 30, 110] else "Custom limits"
            panel.note.setText(f"{prefix}  ·  Cylinder along array +Z. Unverified for 2×155 kHz. "
                               "Geometry only. No change to protocol or approvals.")
        self.schedule()

    def preview_required(self, *args):
        # Re-read the current target list and pose even during the debounce interval.
        key = self.display.key
        self.refresh()
        limits = self.required.get(key)
        if key != self.display.key or limits is None:
            return
        panel = self.panels[0]
        for spin, value in zip(panel.spins, (limits.radius, limits.near, limits.far)):
            previous = spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(previous)
        self.edit(panel)
        self.refresh()

    def limits(self):
        if self.water:
            session = get_openlifu_data_parameter_node().loaded_session
            if not session or session.volume_node != self.volume:
                raise ValueError("Reopen the registered phantom.")
            current = self.response(session, self.panels[0].pressure.value)
            if self.water_limits != current:
                self.water_limits = current
            return self.water_limits
        return Envelope(*(s.value for s in self.panels[0].spins))

    @staticmethod
    def response(session, threshold):
        with BusyCursor():
            result = pressure_limits(session.get_transducer().transducer.transducer,
                                     session.get_protocol().protocol, threshold)
        saved = session.session.session.attrs.get(PLACEMENT, {})
        if "response_id" in saved and (saved["response_id"] != result.key
                                       or saved.get("model_reference_V") != REFERENCE):
            raise ValueError("The saved response differs from this model. Recheck from the source.")
        return result

    def schedule(self, *args):
        self.timer.start(80)

    def set_active(self, active, *, localization=False):
        self.active = active
        self.in_localization = active and localization
        if not active or localization:
            self.rejected.draw([], False)
        if not active:
            self.ears.clear()
            self.display.remove_models()
        self.schedule()

    def stop_observing(self):
        self.timer.stop()
        for node, tag in self.observers:
            node.RemoveObserver(tag)
        self.observers.clear()

    def clear(self):
        self.stop_observing()
        self.ears.clear()
        self.display.clear()
        self.cache.clear()
        self.rejected.clear()
        self.added_reference = None
        self.reference_note.hide()
        self.required.clear()
        self.proposal = None
        self.message = ""
        self.volume = None
        self.water = False
        self.water_limits = None
        self.sync_scope(None)
        for panel in self.panels:
            panel.box.hide()
            panel.status.clear()

    def watch(self, node, *events):
        for event in events:
            self.observers.append((node, node.AddObserver(event, self.schedule)))

    def targets(self, session):
        preview = self.planning.overlay_preview
        if self.mode == "preview":
            if (preview.points is None or not preview.viewer.overlay_nodes
                    or preview.viewer.overlay_nodes[0] != session.volume_node):
                raise ValueError("Overlay preview changed. Select the fit scope again.")
            return preview.points, "Overlay preview", []
        # Match Pre-Planning and session save, including unsaved manual additions.
        nodes = get_target_candidates()
        for node in nodes:
            self.watch(node, node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent,
                       node.TransformModifiedEvent)
            if (node.GetNumberOfControlPoints() != 1 or
                    node.GetNthControlPointPositionStatus(0) != node.PositionDefined):
                raise ValueError("Finish editing the session targets to compare placements.")
        return np.array([n.GetNthControlPointPositionWorld(0) for n in nodes]), "Targets list (all single-point markups)", nodes

    def placements(self, session):
        loc = self.localization
        inputs = loc.algorithm_input_widget.get_current_data()
        transducer = session.get_transducer().transducer.transducer
        selected = self.planning.algorithm_input_widget.get_current_data()["Target"]
        fit = loc._virtual_fit_transform_for_tracking
        if (fit and fit.GetScene() == slicer.mrmlScene and selected and
                fit.GetAttribute("VF:sessionID") == session.get_session_id() and
                fit.GetAttribute("VF:targetID") == selected.GetName()):
            self.watch(fit, fit.TransformModifiedEvent, vtk.vtkCommand.ModifiedEvent)
            approval = "approved" if get_approval_from_virtual_fit_result_node(fit) else "unapproved"
            yield "Planned", f"{fit.GetName()} ({approval})", world_pose(fit, transducer)

        scan = inputs["Photoscan"]
        if (scan and scan.id in session.get_affiliated_photoscan_ids() and
                inputs["Volume"] == session.volume_node and inputs["Transducer"] and
                inputs["Transducer"].transducer.transducer.id == transducer.id):
            result = loc.logic.get_transducer_tracking_result_node(
                scan.id, TransducerTrackingTransformType.TRANSDUCER_TO_VOLUME)
            if result:
                self.watch(result, result.TransformModifiedEvent, vtk.vtkCommand.ModifiedEvent)
                approved = loc.logic.get_transducer_tracking_approval(scan.id)
                label = f"{scan.id} ({'approved' if approved else 'unapproved'})"
                yield "Localized", label, world_pose(result, transducer)

    def pattern(self, session, key, xyz):
        protocol = session.get_protocol().protocol
        pattern = protocol.focal_pattern
        units = session.get_transducer().transducer.transducer.units
        cached = self.cache.get(key)
        signature = (units, repr(pattern))
        if cached is None or signature != cached[0] or not np.array_equal(xyz, cached[1]):
            self.cache[key] = signature, xyz, pattern_points(pattern, xyz, units)
        return self.cache[key][2]

    def select_placement(self, index):
        if self.proposal is None or not 0 <= index < len(self.proposal.choices):
            return
        self.proposal.selected = index
        self.display.key = "Proposal"
        self.message = ""
        self.refresh()

    def list_placements(self):
        previous = self.placements_box.blockSignals(True)
        self.placements_box.clear()
        for choice in self.proposal.choices:
            label = choice.name
            if choice.bounds:
                limits = choice.bounds.preview_limits()
                if limits:
                    label += f"  ·  R {limits.radius:.1f} mm  ·  Z {limits.near:.1f}–{limits.far:.1f} mm"
                else:
                    label += "  ·  Beyond preview range"
            self.placements_box.addItem(label)
        self.placements_box.setCurrentIndex(self.proposal.selected)
        self.placements_box.blockSignals(previous)

    def discard(self, *args):
        self.rejected.clear()
        self.proposal = None
        self.message = ""
        self.schedule()

    def action_session(self):
        params = get_openlifu_data_parameter_node()
        session = params.loaded_session
        if not is_phantom(session) or self.volume != session.volume_node:
            raise ValueError("Open a phantom session first.")
        if self.localization._running_wizard or self.planning._vf_interaction_in_progress:
            raise ValueError("Finish localization or manual fitting first.")
        interaction = slicer.mrmlScene.GetNodeByID("vtkMRMLInteractionNodeSingleton")
        if interaction.GetCurrentInteractionMode() == interaction.Place:
            raise ValueError("Finish manual placement first.")
        if params.loaded_solution or slicer.util.getModuleLogic("OpenLIFUSonicationPlanner").solution_analysis_exists():
            raise ValueError("Close the active solution first.")
        return session

    def search(self, *args):
        self.discard()
        try:
            session = self.action_session()
            limits = self.limits()
            self.stop_observing()
            points, _, _ = self.targets(session)
            if not len(points):
                raise ValueError("Preview or add targets first.")
            with BusyCursor():
                self.proposal = propose(session, points, limits)
                self.list_placements()
                self.display.key = "Proposal"
        except NoPassingPose as exc:
            self.rejected.review = exc.review
            self.message = str(exc)
        except Exception as exc:
            self.message = f"Placement unavailable. {exc}"
        self.refresh()

    def search_reference(self, *args):
        try:
            session = self.action_session()
            review = self.rejected.review
            if self.mode != "all" or not review or not self.planning.ui.virtualfitButton.isEnabled():
                raise ValueError("Use the all-target search first.")
            self.stop_observing()
            points, _, nodes = self.targets(session)
            with BusyCursor():
                proposal = propose_reference(session, points, nodes, self.limits(), review)
            self.rejected.clear()
            self.message = ""
            self.proposal = proposal
            self.list_placements()
            self.display.key = "Proposal"
        except Exception as exc:
            self.message = f"Reference unavailable. {exc}"
        self.refresh()

    def use_fit(self, *args):
        try:
            session = self.action_session()
            if (self.proposal is None or self.mode != "all"
                    or not self.planning.ui.virtualfitButton.isEnabled()):
                raise ValueError("Add the preview to Targets and check virtual fitting inputs first.")
            if list(get_transducer_tracking_result_nodes_in_scene(session_id=session.get_session_id())):
                raise ValueError("Localization already exists. Keep the measured pose and compare coverage.")
            with BusyCursor():
                proposal = self.proposal
                fit = append_fit(self.planning, session, proposal, get_target_candidates(), self.limits())
                self.added_reference = (fit, proposal) if proposal.reference else None
                self.display.key = "Planned"
            self.mode = "single"
            self.discard()
        except Exception as exc:
            self.message = f"Could not add the fit. {exc}"
        self.refresh()

    def placement_check(self, session, screen, pose, key):
        body = session.get_transducer().body_model_node
        mesh = body.GetPolyData()
        self.watch(mesh, vtk.vtkCommand.ModifiedEvent)
        geometry = (body.GetID(), mesh.GetMTime(), screen.key)
        signature = (geometry, screen.points.tobytes(), pose.tobytes())
        slot = ("placement", key)
        previous = self.cache.get(slot)
        if previous is not None and previous[0] == signature:
            return previous[1]
        with BusyCursor():
            solid = self.cache.get("housing")
            if solid is None or solid[0] != geometry:
                solid = (geometry, HousingGeometry(screen, *_housing(session)))
                self.cache["housing"] = solid
            report = placement_report(screen, solid[1], pose)
            self.cache[slot] = (signature, report)
            return report

    def report(self, session):
        limits = self.limits()
        points, source, nodes = self.targets(session)
        self.find.setEnabled(bool(len(points)))
        review = self.rejected.review
        if ((self.proposal and not self.proposal.matches(session, points))
                or (self.water and self.proposal and self.proposal.limits != limits)
                or (self.proposal and self.proposal.reference
                    and (self.proposal.target_keys != target_keys(nodes) or self.proposal.limits != limits))
                or (review and not review.matches(session, points, limits))):
            self.discard()
            self.message = "Targets or inputs changed. Find a placement again."
        if not len(points):
            self.display.clear()
            return "Preview an overlay or add session targets to check coverage."
        poses = {key: (label, pose) for key, label, pose in self.placements(session)}
        lines = [f"{source}  ·  {len(points)} centres"]
        reference = self.proposal and self.proposal.reference
        planned_reference = None
        if self.added_reference and self.mode != "preview":
            fit, previous = self.added_reference
            if (fit.GetScene() == slicer.mrmlScene and previous.target_keys == target_keys(nodes)
                    and previous.limits == limits and previous.matches(session, points)):
                if ("Planned" in poses and fit == self.localization._virtual_fit_transform_for_tracking
                        and np.allclose(previous.pose, poses["Planned"][1], atol=1e-6, rtol=0)):
                    planned_reference = previous
                    if self.mode == "single":
                        self.reference_note.setText(previous.ear_report)
                        self.reference_note.show()
            else:
                self.added_reference = None
        screen = session_screen(session, points)
        if screen is None:
            lines.append("Ear clearance unchecked · no paired ear exclusions supplied.")
        else:
            if screen.shapes:
                source = session.session.session.attrs.get(SHAPES, "automatic").split(":")[0]
                kind = "masks"
                lines.append(f"Partial {source} ear masks · anatomy beyond scan edges is unknown.")
                counts = screen.shapes.counts(points)
            else:
                kind = "boxes"
                lines.append("Draft ear boxes")
                counts = [int(np.count_nonzero(((points >= low) & (points <= high)).all(axis=1)))
                          for low, high in screen.boxes]
            lines.append("Housing and straight-path geometry only. Acoustic exposure is unknown.")
            lines.append(f"Centres in ear {kind} · left {counts[0]}, right {counts[1]}")
            if screen.air:
                air, in_air = blocked_centres(screen.air, points, nodes, ("air",))
                eyes, in_orbit = blocked_centres(screen.orbits, points, nodes, ("left orbit", "right orbit"))
                lines.append("CT air (pink) and draft orbits (cyan) block paths and housing. "
                             "Housing directly in front of either orbit is excluded too.")
                lines.append(f"Centres in {air} · {eyes}")
                counts = [*counts, in_air, in_orbit]
            if any(counts):
                lines.append("Check the no-pass regions and targets. Moving the array cannot resolve this overlap.")
            if "Planned" not in poses:
                wrapper = session.get_transducer()
                transform = wrapper.transform_node
                if transform.GetAttribute("matching_transform"):
                    self.watch(transform, transform.TransformModifiedEvent, vtk.vtkCommand.ModifiedEvent)
                    current = world_pose(transform, wrapper.transducer.transducer)
                    detail = (self.placement_check(session, screen, current, "Current")
                              if screen.shapes and screen.air else screen.describe(current))
                    lines.append("Current array · " + detail)
            if self.proposal:
                lines.append(self.proposal.ear_report)
        if self.proposal:
            poses["Proposal"] = (f"Median search · {self.proposal.count} sampled placements",
                                 self.proposal.pose)
            origin = ", ".join(f"{v:.1f}" for v in self.proposal.pose[:3, 3])
            axis = ", ".join(f"{v:.3f}" for v in self.proposal.pose[:3, 2])
            lines.append(f"Array origin in RAS ({origin}) mm   ·   +Z direction ({axis})")
            lines.append("Adding keeps existing fits. Approval applies only to the reference target.")
            if reference:
                lines.append("The all-target search is still blocked. Coverage below is steering only.")
            elif self.water:
                lines.append("Only the indicated water contour is used to count in-range foci.")
            elif len(self.proposal.choices) == 1:
                lines.append("No full-pattern minimum available for these candidates and pattern.")
            elif self.proposal.selected == 0:
                bounds = self.proposal.choices[1].bounds.preview_limits()
                if bounds:
                    lines.append(f"Smallest radius among candidates   ·   R {bounds.radius:.1f} mm"
                                 f"   ·   Z {bounds.near:.1f}–{bounds.far:.1f} mm")
            if self.proposal.limits != limits and self.proposal.selected == 0:
                lines.append("Placement held fixed. Search again to rank with these limits.")
        inside = {}
        for key in ("Proposal", "Planned", "Localized"):
            if key == "Proposal" and not self.proposal:
                continue
            if key not in poses:
                lines.append(f"{key}  ·  " + ("Select a virtual fit." if key == "Planned"
                                              else "No localization for the selected photoscan."))
                continue
            label, pose = poses[key]
            xyz = array_points(points, pose)
            foci = self.pattern(session, key, xyz)
            text, inside[key] = summary(limits, xyz, foci)
            lines.append(f"{key}  ·  {label}\n{text}")
            if key == "Planned" and planned_reference:
                lines.append(planned_reference.ear_report)
            elif screen is not None and not (key == "Proposal" and reference):
                if screen.shapes and screen.air:
                    lines.append(self.placement_check(session, screen, pose, key))
                else:
                    lines.append(screen.describe(pose))
            if not self.water and foci is not None and not (key == "Proposal" and reference):
                bounds = PatternBounds.from_foci(foci)
                self.required[key] = bounds.preview_limits()
                lines.append(bounds_text(bounds, len(points) * foci.shape[1]))
        if "Proposal" in inside:
            ready = inside["Proposal"].any()
            if self.water:
                ready = False
                if screen is not None:
                    xyz = array_points(points, self.proposal.pose)
                    complete = limits.wheel_min(xyz, screen.radius) >= limits.threshold
                    ready = complete[reference.anchor] if reference else complete.any()
            if not ready:
                lines.append("No complete pattern available for handoff at this contour." if self.water
                             else "No centres inside at this placement.")
            elif not nodes:
                lines.append("Add the preview to Targets, then run auto-fitting again for all targets.")
            elif list(get_transducer_tracking_result_nodes_in_scene(session_id=session.get_session_id())):
                lines.append("Existing localization kept. The proposal is for comparison only.")
            else:
                self.use.setEnabled(True)
        if "Planned" in inside and "Localized" in inside:
            before, after = inside["Planned"], inside["Localized"]
            lines.append(f"Centres lost {(before & ~after).sum()}   ·   gained {(after & ~before).sum()}")
            lines.append(difference_text(poses["Planned"][1], poses["Localized"][1]))
        if self.rejected.review:
            self.rejected.draw(nodes, self.active and self.group_fit and not self.in_localization)
        if self.active and (self.group_fit or self.in_localization or self.water):
            self.display.draw(poses, points, nodes, limits)
        elif self.active:
            self.display.clear()
        return "\n".join(lines)

    def clear_rejection(self):
        if self.rejected.review:
            self.rejected.clear()
            self.message = ""

    def refresh(self):
        self.stop_observing()
        self.required.clear()
        session = get_openlifu_data_parameter_node().loaded_session
        if slicer.mrmlScene.IsClosing() or not is_phantom(session) or not session.volume_node:
            self.clear()
            return
        if self.volume != session.volume_node:
            self.clear()
            self.volume = session.volume_node
            saved = session.session.session.attrs.get(PLACEMENT)
            self.edit(None)
            source = session.session.session
            self.water = (getattr(source, "transducer_id", None) == "openlifu_2x155"
                          and "review_ct_id" in source.attrs)
            for panel in self.panels:
                panel.geometry.setVisible(not self.water)
                panel.pressure.setVisible(self.water)
                if self.water:
                    panel.note.setText(f"2×155 kHz · modeled in water at fixed {REFERENCE:g} V. "
                                       "1 mm grid, depth 12–100 mm. Uncalibrated. No skull propagation.")
                    panel.status.setToolTip("Pressure margin at the commanded centre, in MPa. "
                                            "Out-of-grid points are excluded. No protocol changes.")
            if self.water:
                self.change_pressure((saved or {}).get("pressure_MPa", .8))
            elif isinstance(saved, dict):
                try:
                    limits = Envelope(*(float(saved[k]) for k in ("radius_mm", "near_mm", "far_mm")))
                    if max(limits.radius, limits.far) <= 500:
                        for spin, value in zip(self.panels[0].spins, (limits.radius, limits.near, limits.far)):
                            spin.setValue(value)
                except (KeyError, TypeError, ValueError):
                    logging.warning("Unable to restore saved placement limits")
        old_mode = self.mode
        self.sync_scope(session)
        if self.mode != old_mode:
            self.discard()
        self.reference_note.hide()
        self.find.setEnabled(False)
        self.use.setEnabled(False)
        if self.localization._running_wizard:
            self.ears.clear()
            self.display.clear()
            self.clear_rejection()
            text = "Waiting for localization to finish."
        else:
            try:
                if self.active and "review_ct_id" in session.session.session.attrs:
                    for image in self.planning.overlay_preview.viewer.overlay_nodes:
                        self.watch(image, image.ImageDataModifiedEvent, image.TransformModifiedEvent,
                                   vtk.vtkCommand.ModifiedEvent)
                self.ears.refresh(session, self.active and (self.group_fit or self.in_localization or self.positioning or self.water))
                text = "Positioning on the skin." if self.positioning else self.report(session)
            except (ValueError, RuntimeError) as exc:
                self.display.clear()
                self.clear_rejection()
                text = f"Coverage unavailable. {exc}"
            except Exception:
                self.display.clear()
                self.clear_rejection()
                logging.exception("Unable to compare phantom placements")
                text = "Coverage unavailable. Check the session inputs."
        self.dismiss.setVisible(bool(self.proposal or self.message))
        self.use.setText("Add reference fit" if self.proposal and self.proposal.reference else "Add as virtual fit")
        self.use.setVisible(bool(self.proposal))
        self.placements_box.setVisible(bool(self.proposal and len(self.proposal.choices) > 1))
        if self.message:
            text += "\n" + self.message
        for panel in self.panels:
            panel.status.setText(text)
            key = self.display.key
            panel.preview_limits.setVisible(self.required.get(key) is not None)
            panel.preview_limits.setText(f"Preview required limits for {key}")
            panel.box.setVisible(panel is self.panels[1] or self.group_fit or self.water)
