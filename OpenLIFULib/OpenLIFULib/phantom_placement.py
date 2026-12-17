"""Sample a group placement without creating a surrogate target or approving a fit."""
from dataclasses import dataclass, replace

import numpy as np
import slicer

from OpenLIFULib.coordinate_system_utils import get_IJK2RAS
from OpenLIFULib.ear_screen import EarVoxels, NoPassingPose, registered_phantom, session_screen
from OpenLIFULib.housing_geometry import HousingGeometry
from OpenLIFULib.lazyimport import openlifu_lz, threadpoolctl_lz
from OpenLIFULib.reference_fit import Reference, check_reference, filter_mesh_poses, find_reference
from OpenLIFULib.rejected_sites import Rejections, inspect_rejections
from OpenLIFULib.skinseg import generate_skin_segmentation, get_skin_segmentation
from OpenLIFULib.steering_geometry import Envelope, PatternBounds, array_points, rigid_pose
from OpenLIFULib.transform_conversion import transducer_transform_node_from_openlifu
from OpenLIFULib.virtual_fit_results import add_virtual_fit_result, get_virtual_fit_result_nodes


LPS_TO_RAS = np.diag([-1., -1., 1., 1.])


@dataclass
class Placement:
    name: str
    pose: np.ndarray
    bounds: PatternBounds | None = None


@dataclass
class Proposal:
    points: np.ndarray
    choices: list[Placement]
    count: int
    limits: Envelope
    source: tuple
    selected: int = 0
    ear_report: str = ""
    reference: Reference | None = None
    target_keys: tuple = ()

    @property
    def pose(self):
        return self.choices[self.selected].pose

    def matches(self, session, points):
        return np.array_equal(self.points, points) and self.source == source_key(session, points)


@dataclass
class RejectionReview:
    points: np.ndarray
    limits: Envelope
    source: tuple
    result: Rejections
    poses: np.ndarray | None = None

    def matches(self, session, points, limits):
        return (self.limits == limits and np.array_equal(self.points, points)
                and self.source == source_key(session, points))


def source_key(session, points):
    screen = session_screen(session, points)
    volume = session.volume_node
    skin = get_skin_segmentation(volume)
    wrapper = session.get_transducer()
    array = wrapper.transducer.transducer
    body = getattr(wrapper, "body_model_node", None)
    mesh = body.GetPolyData() if body else None
    protocol = session.get_protocol().protocol
    options = protocol.virtual_fit_options
    return (mesh.GetMTime() if mesh else None, array.units, repr(getattr(protocol, "focal_pattern", None)),
            session.get_session_id(), volume.GetID(), volume.GetImageData().GetMTime(),
            tuple(get_IJK2RAS(volume).flat),
            bool(volume.GetParentTransformNode()), array.id, repr(options),
            tuple(array.get_standoff_transform_in_units("mm").flat),
            skin.GetID() if skin else None, skin.GetPolyData().GetMTime() if skin else None,
            bool(skin and skin.GetParentTransformNode()), screen.key if screen is not None else None)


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


def candidate_bounds(pattern, xyz, units):
    """Find extrema using the same Wheel implementation as the per-pose readout."""
    from openlifu.bf.focal_patterns import SinglePoint, Wheel

    if units != "mm":
        return None
    if type(pattern) is SinglePoint:
        return PatternBounds.from_foci(xyz[:, None, :])
    if (type(pattern) is not Wheel or pattern.distance_units != "mm"
            or pattern.num_foci() * len(xyz) > 100000 or not np.isfinite(pattern.spoke_radius)):
        return None
    # A spoke can move any depth or transverse radius by at most its length.
    # Even with no central focus, rows more than two lengths from all three
    # centre extrema cannot set a bound. Evaluate all spokes on the remaining rows.
    depth = xyz[:, 2]
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    band = (1 if pattern.center else 2) * pattern.spoke_radius + 1e-8
    edge = ((radius >= radius.max() - band) | (depth <= depth.min() + band)
            | (depth >= depth.max() - band))
    foci = pattern_points(pattern, xyz[edge], units)
    return None if foci is None else PatternBounds.from_foci(foci)


def best_wheel_pose(points, poses, limits, wheel):
    """Maximize complete Wheels, then centres and worst centre margin in fit order."""
    if hasattr(limits, "wheel_min"):
        def score(index):
            xyz = array_points(points, poses[index])
            full = limits.wheel_min(xyz, wheel.spoke_radius) >= limits.threshold
            centres = limits.margins(xyz)
            return full.sum(), (centres >= 0).sum(), centres.min(), -index
        return poses[max(range(len(poses)), key=score)]
    # A spoke can change the signed margin by at most its length. Outside this
    # boundary band we already know whether all the foci fit.
    band = wheel.spoke_radius + 2e-8
    lower = 0.0 if wheel.center else -band
    candidates = []
    for index, pose in enumerate(poses):
        margin = limits.margins(array_points(points, pose))
        candidates.append((np.count_nonzero(margin >= lower), np.count_nonzero(margin >= 0),
                           margin.min(), -index))

    best = None
    for upper, centres, worst, order in sorted(candidates, reverse=True):
        if best is not None and (upper, centres, worst, order) <= best:
            break
        xyz = array_points(points, poses[-order])
        margin = limits.margins(xyz)
        complete = np.count_nonzero(margin > band)
        edge = (margin >= lower) & (margin <= band)
        if edge.any():
            foci = pattern_points(wheel, xyz[edge], "mm")
            if foci is None:
                raise ValueError("Cannot evaluate full Wheel patterns for this placement.")
            complete += np.count_nonzero((limits.margins(foci) >= 0).all(axis=1))
        score = (complete, centres, worst, order)
        if best is None or score > best:
            best = score
    return poses[-best[-1]]


def group_search_options(options):
    """Refine coarse sampling when the number of grid points stays bounded."""
    steps = {}
    size = 1
    for axis in ("pitch", "yaw"):
        start, stop = getattr(options, axis + "_range")
        step = getattr(options, axis + "_step")
        refined = step / 2 if step >= 5 else step
        steps[axis + "_step"] = refined
        size *= max(1, int(np.ceil((stop - start) / refined)))
    # Keep large/custom searches at their specified resolution. Every original
    # sample is still on the refined grid and the angular ranges never change.
    return replace(options, top_n_candidates=10000, **(steps if size <= 4096 else {}))


def rank_placements(points, poses, limits, pattern, units):
    """Keep each minimum paired with the exact candidate that produced it."""
    best = limits.best_index(points, poses)
    choices = [Placement("Most centres at search limits", poses[best])]
    if pattern is None:
        return choices
    scored = []
    for pose in poses:
        bounds = candidate_bounds(pattern, array_points(points, pose), units)
        if bounds is None:
            return choices
        if bounds.near >= 0:
            scored.append((bounds.radius, bounds.far - bounds.near, bounds, pose))
    from openlifu.bf.focal_patterns import Wheel
    if type(pattern) is Wheel:
        choices[0] = Placement("Most full patterns at search limits",
                               best_wheel_pose(points, poses, limits, pattern))
    if not scored:
        return choices
    for name, primary, secondary in (("Smallest radius", 0, 1), ("Shortest depth span", 1, 0)):
        _, _, bounds, pose = min(scored, key=lambda row: (row[primary], row[secondary]))
        choices.append(Placement(name, pose, bounds))
    return choices


def single_fit_inputs(session, volume, target, transducer, protocol):
    """Screen the actual selections. Progress callbacks may process scene edits."""
    if session is None or not registered_phantom(session):
        return None, None
    if (volume != session.volume_node or target.GetParentTransformNode()
            or target.GetScene() != slicer.mrmlScene or target.GetNumberOfControlPoints() != 1
            or target.GetNthControlPointPositionStatus(0) != target.PositionDefined):
        raise ValueError("Select the paired phantom volume and a defined, untransformed target.")
    point = np.array([target.GetNthControlPointPositionWorld(0)])
    screen = session_screen(session, point, wrapper=transducer, protocol=protocol)
    if not screen or not screen.air or not screen.orbits:
        raise ValueError("Missing phantom no-pass masks.")
    for name, mask in (("CT air", screen.air), ("an orbit", screen.orbits), ("an ear", screen.shapes)):
        if mask and mask.membership(point).any():
            raise ValueError(f"{target.GetName()} is inside {name}. Check this target before fitting.")
    body = transducer.body_model_node
    key = (body.GetID(), body.GetPolyData().GetMTime(),
           session.get_session_id(), volume.GetID(), volume.GetImageData().GetMTime(),
           target.GetID(), target.GetName(), tuple(point[0]), screen.key,
           transducer.transducer.transducer.id, protocol.protocol.id, repr(protocol.protocol.virtual_fit_options),
           repr(protocol.protocol.focal_pattern),
           tuple(transducer.transducer.transducer.get_standoff_transform_in_units("mm").flat))
    return key, screen


def filter_single_fits(transforms, screen, limit, wrapper=None):
    """Keep native ranking and original LPS transforms, after the RAS screen."""
    poses = [rigid_pose(LPS_TO_RAS @ transform) for transform in transforms]
    if isinstance(screen.shapes, EarVoxels) and screen.air:
        solid = HousingGeometry(screen, *_body_mesh(wrapper))
        kept, _ = filter_mesh_poses(screen, solid, poses, limit)
    else:
        kept, _ = screen.filter_poses(poses)
    accepted = {id(pose) for pose in kept}
    return [t for pose, t in zip(poses, transforms) if id(pose) in accepted][:limit]


def propose(session, points, limits):
    """Run the protocol search about the coordinate median and score all returned poses."""
    screen = session_screen(session, points)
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
    options = group_search_options(options)
    with threadpoolctl_lz().threadpool_limits(limits=1):
        candidates = openlifu_lz().run_virtual_fit(
            units="mm", target_RAS=np.median(points, axis=0),
            standoff_transform=array.get_standoff_transform_in_units("mm"),
            options=options, skin_mesh=skin.GetPolyData())
    poses = [rigid_pose(LPS_TO_RAS @ transform) for transform in candidates]
    pattern = getattr(session.get_protocol().protocol, "focal_pattern", None)
    solid = None
    try:
        if registered_phantom(session):
            solid = HousingGeometry(screen, *_housing(session))
            eligible, report = filter_mesh_poses(screen, solid, poses)
        else:
            eligible, report = screen.filter_poses(poses) if screen is not None else (poses, "")
    except NoPassingPose as exc:
        if poses and screen.shapes and screen.air and screen.orbits:
            from vtk.util.numpy_support import vtk_to_numpy

            try:
                mesh = session.get_transducer().body_model_node.GetPolyData()
                result = inspect_rejections(screen, poses, array.get_standoff_transform_in_units("mm"),
                                            vtk_to_numpy(mesh.GetPoints().GetData()), limits, solid)
                exc.review = RejectionReview(points.copy(), limits, source_key(session, points), result,
                                             np.stack(poses))
            except (ValueError, RuntimeError, AttributeError, TypeError) as error:
                exc.args = (f"{exc}\nSite review unavailable. {error}",)
        raise
    choices = rank_placements(points, eligible, limits, pattern, array.units)
    return Proposal(points.copy(), choices, len(poses), limits, source_key(session, points), ear_report=report)


def _housing(session):
    return _body_mesh(session.get_transducer())


def _body_mesh(wrapper):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    body = wrapper.body_model_node
    if body is None or body.GetScene() != slicer.mrmlScene or not body.GetPolyData():
        raise ValueError("Missing transducer housing.")
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(body.GetPolyData())
    triangulate.PassLinesOff()
    triangulate.PassVertsOff()
    triangulate.Update()
    mesh = triangulate.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError("Missing surface triangles.")
    faces = vtk_to_numpy(mesh.GetPolys().GetData()).reshape(-1, 4)
    if np.any(faces[:, 0] != 3):
        raise ValueError("Unable to triangulate the housing.")
    return vtk_to_numpy(mesh.GetPoints().GetData()).copy(), faces[:, 1:].copy()


def target_keys(nodes):
    return tuple((node.GetID(), node.GetName()) for node in nodes)


def propose_reference(session, points, nodes, limits, review):
    if (not registered_phantom(session) or not nodes or len(points) != len(nodes)
            or any(node.GetParentTransformNode() for node in nodes) or not review or review.poses is None
            or not review.matches(session, points, limits)):
        raise ValueError("Run the all-target search on untransformed phantom targets first.")
    keys = target_keys(nodes)
    screen = session_screen(session, points)
    options = session.get_protocol().protocol.virtual_fit_options
    stand = session.get_transducer().transducer.transducer.get_standoff_transform_in_units("mm")
    with threadpoolctl_lz().threadpool_limits(limits=1):
        result = find_reference(screen, review.poses, stand, *_housing(session), limits, options)
    name = keys[result.anchor][1]
    label = f"Reference only · {name}"
    report = (f"{label} · {len(result.indices)}/{len(points)} individually screened patterns. "
              f"Roll {result.roll}° before standoff. Closed housing, aperture, steering and straight paths checked. "
              "Other targets receive no fit.")
    if result.truncated:
        report += " Search stopped at the detailed housing check limit."
    return Proposal(points.copy(), [Placement(label, result.pose.copy())], len(review.poses), limits,
                    review.source, ear_report=report, reference=result, target_keys=keys)


def append_fit(planning, session, proposal, nodes, limits):
    """Explicit handoff to the native workflow. Preserve existing fits and their approvals."""
    if any(node.GetScene() != slicer.mrmlScene or node.GetNumberOfControlPoints() != 1
           or node.GetNthControlPointPositionStatus(0) != node.PositionDefined for node in nodes):
        raise ValueError("Use defined, single-point targets in the current scene.")
    points = np.array([node.GetNthControlPointPositionWorld(0) for node in nodes])
    if not len(nodes) or not proposal.matches(session, points):
        raise ValueError("Targets or fitting inputs changed. Find a placement again.")
    screen = session_screen(session, points)
    reference = proposal.reference
    if reference is not None:
        if (not registered_phantom(session) or screen is None or not screen.air or not screen.orbits
                or not screen.shapes or limits != proposal.limits or target_keys(nodes) != proposal.target_keys
                or not np.array_equal(proposal.pose, reference.pose)):
            raise ValueError("Reference inputs changed. Run the search again.")
        with threadpoolctl_lz().threadpool_limits(limits=1):
            check_reference(screen, reference, *_housing(session), limits, session.get_protocol().protocol.virtual_fit_options)
    elif registered_phantom(session):
        filter_mesh_poses(screen, HousingGeometry(screen, *_housing(session)), [proposal.pose])
    elif screen is not None and screen.conflicts(proposal.pose).any():
        raise ValueError("Possible housing or path overlap with a no-pass region.")
    if any(n.GetParentTransformNode() for n in nodes):
        raise ValueError("Native virtual fitting requires untransformed targets.")
    xyz = array_points(points, proposal.pose)
    if hasattr(limits, "wheel_min"):
        if screen is None or limits != proposal.limits:
            raise ValueError("The water response changed. Search again.")
        inside = limits.wheel_min(xyz, screen.radius) >= limits.threshold
    else:
        inside = limits.margins(xyz) >= 0
    if not inside.any():
        raise ValueError("No target centres are inside this envelope.")
    distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    anchor = nodes[reference.anchor if reference else int(np.argmin(np.where(inside, distance, np.inf)))]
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
        if reference:
            fit.SetAttribute("DisplayName", f"Reference fit {rank} · {target_id} only")
        transducer.move_node_into_transducer_sh_folder(fit)
        planning.updateVirtualFitResultsTable()
        planning.setCurrentVirtualFitSelection(fit)
        planning.selectTargetByID(anchor.GetID())
        planning.updateWorkflowControls()
    except Exception:
        slicer.mrmlScene.RemoveNode(transform)
        raise
    return fit
