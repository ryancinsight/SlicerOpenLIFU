"""Read-only comparison of fixed placements in explicitly marked phantom sessions."""
import logging

import numpy as np
import qt
import slicer
import vtk

from OpenLIFULib.coordinate_system_utils import get_xx2mm_scale_factor
from OpenLIFULib.lazyimport import openlifu_lz
from OpenLIFULib.overlay_preview import is_phantom
from OpenLIFULib.steering_geometry import Envelope, array_points, pose_difference, rigid_pose
from OpenLIFULib.targets import get_target_candidates
from OpenLIFULib.transducer_tracking_results import TransducerTrackingTransformType
from OpenLIFULib.util import get_openlifu_data_parameter_node
from OpenLIFULib.virtual_fit_results import get_approval_from_virtual_fit_result_node


def world_pose(node, transducer):
    if node.GetScene() != slicer.mrmlScene or not node.IsTransformToWorldLinear():
        raise ValueError("A linear transducer transform in the current scene is required.")
    return rigid_pose(slicer.util.arrayFromTransformMatrix(node, toWorld=True),
                      get_xx2mm_scale_factor(transducer.units))


def difference_text(planned, localized):
    shift, rotation, tilt = pose_difference(planned, localized)
    return f"Origin shift {shift:.2f} mm   ·   Rotation {rotation:.2f}°   ·   Axis tilt {tilt:.2f}°"


def pattern_points(pattern, xyz, units):
    """Use the installed focal pattern in the array frame, including off-axis spoke tilt."""
    if (pattern is None or units != "mm" or getattr(pattern, "distance_units", "mm") != "mm"
            or not 1 <= pattern.num_foci() <= 256 or pattern.num_foci() * len(xyz) > 100000):
        return None
    point = openlifu_lz().Point
    groups = []
    for row in xyz:
        foci = pattern.get_targets(point(position=row.copy(), units="mm", dims=("x", "y", "z")))
        if len(foci) != pattern.num_foci() or any(f.units != "mm" for f in foci):
            return None
        groups.append([f.position for f in foci])
    return np.asarray(groups)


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
    text += f"\n{len(xyz) - count} outside   ·   Worst centre margin {margins.min():+.2f} mm"
    return text, inside


class CoveragePanel:
    def __init__(self, parent, index, controller):
        self.box = qt.QGroupBox("Single placement  ·  Phantom estimate")
        parent.layout().insertWidget(index, self.box)
        self.box.hide()
        self.layout = qt.QVBoxLayout(self.box)
        self.note = self.label()
        row = qt.QHBoxLayout()
        self.layout.addLayout(row)
        self.spins = []
        for name, value in zip(("Radius", "Min Z", "Max Z"), (20, 30, 110)):
            row.addWidget(qt.QLabel(name))
            spin = qt.QDoubleSpinBox()
            spin.setDecimals(1)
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
        self.panels = (
            CoveragePanel(planning.ui.permissionsWidget1, 1, self),
            CoveragePanel(localization.ui.permissionsWidget, 0, self),
        )
        self.edit(None)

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

    def limits(self):
        return Envelope(*(s.value for s in self.panels[0].spins))

    def schedule(self, *args):
        self.timer.start(80)

    def stop_observing(self):
        self.timer.stop()
        for node, tag in self.observers:
            node.RemoveObserver(tag)
        self.observers.clear()

    def clear(self):
        self.stop_observing()
        self.cache.clear()
        self.volume = None
        for panel in self.panels:
            panel.box.hide()
            panel.status.clear()

    def watch(self, node, *events):
        for event in events:
            self.observers.append((node, node.AddObserver(event, self.schedule)))

    def targets(self, session):
        preview = self.planning.overlay_preview
        if (preview.points is not None and preview.viewer.overlay_nodes
                and preview.viewer.overlay_nodes[0] == session.volume_node):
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

    def report(self, session):
        limits = self.limits()
        points, source, nodes = self.targets(session)
        if not len(points):
            return "Preview an overlay or add session targets to check coverage."
        poses = {key: (label, pose) for key, label, pose in self.placements(session)}
        lines = [f"{source}  ·  {len(points)} centres"]
        inside = {}
        for key in ("Planned", "Localized"):
            if key not in poses:
                lines.append(f"{key}  ·  " + ("Select a virtual fit." if key == "Planned"
                                              else "No localization for the selected photoscan."))
                continue
            label, pose = poses[key]
            xyz = array_points(points, pose)
            text, inside[key] = summary(limits, xyz, self.pattern(session, key, xyz))
            lines.append(f"{key}  ·  {label}\n{text}")
        if len(inside) == 2:
            before, after = inside["Planned"], inside["Localized"]
            lines.append(f"Centres lost {(before & ~after).sum()}   ·   gained {(after & ~before).sum()}")
            lines.append(difference_text(poses["Planned"][1], poses["Localized"][1]))
        return "\n".join(lines)

    def refresh(self):
        self.stop_observing()
        session = get_openlifu_data_parameter_node().loaded_session
        if slicer.mrmlScene.IsClosing() or not is_phantom(session) or not session.volume_node:
            self.clear()
            return
        if self.volume != session.volume_node:
            self.clear()
            self.volume = session.volume_node
            self.edit(None)
        if self.localization._running_wizard:
            text = "Waiting for localization to finish."
        else:
            try:
                text = self.report(session)
            except (ValueError, RuntimeError) as exc:
                text = f"Coverage unavailable. {exc}"
            except Exception:
                logging.exception("Unable to compare phantom placements")
                text = "Coverage unavailable. Check the session inputs."
        for panel in self.panels:
            panel.status.setText(text)
            panel.box.show()
