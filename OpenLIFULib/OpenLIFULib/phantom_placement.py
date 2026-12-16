"""Sample a group placement without creating a surrogate target or approving a fit."""
from dataclasses import dataclass, replace

import numpy as np
import slicer

from OpenLIFULib.coordinate_system_utils import get_IJK2RAS
from OpenLIFULib.lazyimport import openlifu_lz, threadpoolctl_lz
from OpenLIFULib.skinseg import generate_skin_segmentation, get_skin_segmentation
from OpenLIFULib.steering_geometry import Envelope, array_points, rigid_pose
from OpenLIFULib.transform_conversion import transducer_transform_node_from_openlifu
from OpenLIFULib.virtual_fit_results import add_virtual_fit_result, get_virtual_fit_result_nodes


LPS_TO_RAS = np.diag([-1., -1., 1., 1.])


@dataclass
class Proposal:
    points: np.ndarray
    pose: np.ndarray
    count: int
    limits: Envelope
    source: tuple

    def matches(self, session, points):
        return self.source == source_key(session) and np.array_equal(self.points, points)


def source_key(session):
    volume = session.volume_node
    skin = get_skin_segmentation(volume)
    array = session.get_transducer().transducer.transducer
    options = session.get_protocol().protocol.virtual_fit_options
    return (session.get_session_id(), volume.GetID(), volume.GetImageData().GetMTime(),
            tuple(get_IJK2RAS(volume).flat),
            bool(volume.GetParentTransformNode()), array.id, repr(options),
            tuple(array.get_standoff_transform_in_units("mm").flat),
            skin.GetID() if skin else None, skin.GetPolyData().GetMTime() if skin else None,
            bool(skin and skin.GetParentTransformNode()))


def propose(session, points, limits):
    """Run the protocol search about the coordinate median and score all returned poses."""
    volume = session.volume_node
    if volume.GetParentTransformNode():
        raise ValueError("Use an untransformed session volume for surface fitting.")
    skin = get_skin_segmentation(volume)
    if skin is None:
        skin = generate_skin_segmentation(volume)
    if skin.GetParentTransformNode() or not skin.GetPolyData().GetNumberOfPoints():
        raise ValueError("An untransformed session surface is required.")
    array = session.get_transducer().transducer.transducer
    options = session.get_protocol().protocol.virtual_fit_options
    # Keep the protocol's median search constraints. Only lift the top-four truncation
    # on a private copy, otherwise the group is scored on just the nearest four poses.
    options = replace(options, top_n_candidates=10000)
    with threadpoolctl_lz().threadpool_limits(limits=1):
        candidates = openlifu_lz().run_virtual_fit(
            units="mm", target_RAS=np.median(points, axis=0),
            standoff_transform=array.get_standoff_transform_in_units("mm"),
            options=options, skin_mesh=skin.GetPolyData())
    poses = [rigid_pose(LPS_TO_RAS @ transform) for transform in candidates]
    best = limits.best_index(points, poses)
    return Proposal(points.copy(), poses[best], len(poses), limits, source_key(session))


def append_fit(planning, session, proposal, nodes, limits):
    """Explicit handoff to the native workflow. Preserve existing fits and their approvals."""
    points = np.array([node.GetNthControlPointPositionWorld(0) for node in nodes])
    if not len(nodes) or not proposal.matches(session, points):
        raise ValueError("Targets or fitting inputs changed. Find a placement again.")
    if any(n.GetParentTransformNode() for n in nodes):
        raise ValueError("Native virtual fitting requires untransformed targets.")
    inside = limits.margins(array_points(points, proposal.pose)) >= 0
    if not inside.any():
        raise ValueError("No target centres are inside this envelope.")
    distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    anchor = nodes[int(np.argmin(np.where(inside, distance, np.inf)))]
    target_id = anchor.GetName()
    if sum(n.GetName() == target_id for n in nodes) != 1:
        raise ValueError("Give the reference target a unique name first.")
    combo = planning.algorithm_input_widget.inputs_dict["Target"].combo_box
    index = next((i for i in range(combo.count) if combo.itemData(i) == anchor), -1)
    if index < 0:
        raise ValueError("The reference target is missing from Virtual Fitting.")
    session_id = session.get_session_id()
    previous = get_virtual_fit_result_nodes(target_id=target_id, session_id=session_id)
    rank = 1 + max((int(n.GetAttribute("VF:rank")) for n in previous), default=0)
    transducer = session.get_transducer()
    combo.setCurrentIndex(index)
    transform = transducer_transform_node_from_openlifu(
        LPS_TO_RAS @ proposal.pose, transducer.transducer.transducer, "mm")
    try:
        fit = add_virtual_fit_result(transform, target_id, session_id, approval_status=False, rank=rank)
        transducer.move_node_into_transducer_sh_folder(fit)
        planning.updateVirtualFitResultsTable()
        planning.setCurrentVirtualFitSelection(fit)
        planning.selectTargetByID(anchor.GetID())
        planning.updateWorkflowControls()
    except Exception:
        slicer.mrmlScene.RemoveNode(transform)
        raise
    return fit
