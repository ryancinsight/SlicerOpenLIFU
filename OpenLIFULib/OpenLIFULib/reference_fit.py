"""Find a single reference target for a stationary registered phantom array.

A reference never clears the rest of the target list. The score counts
separate full-pattern checks, using the entire aperture at every target.
"""
from dataclasses import dataclass

import numpy as np

from OpenLIFULib.ear_screen import NoPassingPose
from OpenLIFULib.housing_geometry import HousingGeometry
from OpenLIFULib.steering_geometry import array_points, rigid_pose


@dataclass
class Reference:
    pose: np.ndarray
    indices: np.ndarray
    anchor: int
    roll: int
    checked: int
    truncated: bool


def _limits(options):
    bounds = np.asarray(options.steering_limits, dtype=float)
    center = options.transducer_steering_center_distance
    if (options.units != "mm" or bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or not np.isfinite(center) or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Need native steering bounds in mm.")
    return bounds + np.array([0., 0., center])[:, None]


def _margins(xyz, limits, native, radius):
    if hasattr(limits, "wheel_min"):
        if not np.array_equal(native, limits.native):
            raise ValueError("Protocol steering bounds changed.")
        return limits.wheel_min(xyz, radius) - limits.threshold
    # Enclose every spoke direction, including off-axis tilt. Both limits
    # must contain the entire sphere. Keep the native strict inequality.
    protocol = np.minimum(xyz-native[:, 0], native[:, 1]-xyz).min(axis=-1)
    return np.minimum(limits.margins(xyz), protocol) - radius


def _rolls(screen, poses, stand, limits, native):
    contacts = poses @ np.linalg.inv(rigid_pose(stand))
    for roll in range(0, 360, 15):
        a = np.deg2rad(roll)
        turn = np.eye(4)
        turn[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        for batch in np.array_split(contacts, 1+len(contacts)*len(screen.points)//100000):
            candidates = batch @ turn @ stand
            xyz = (screen.points - candidates[:, None, :3, 3]) @ candidates[:, :3, :3]
            margins = _margins(xyz, limits, native, screen.radius)
            for i in np.flatnonzero((margins > 1e-6).any(1)):
                yield int((margins[i] > 1e-6).sum()), roll, candidates[i]


def _touches(vertices, pose, inverse, excluded):
    """Cheap rejection only. Absence of vertex hits never establishes clearance."""
    ijk = inverse @ pose
    g = np.rint(vertices @ ijk[:3, :3].T + ijk[:3, 3]).astype(np.int64)
    valid = ((g >= 0) & (g < excluded.shape)).all(1)
    return bool(excluded[tuple(g[valid].T)].any())


def filter_mesh_poses(screen, solid, poses, limit=None):
    """Keep native rank order. Require every command of every requested target."""
    kept = []
    bodies = paths = 0
    sample = solid.vertices[::max(1, len(solid.vertices)//1500)]
    inverse = np.linalg.inv(screen.air.affine)
    for pose in poses:
        # A vertex in a labelled voxel proves contact. A missed sample proves nothing.
        if (_touches(sample, pose, inverse, screen.shapes.labels)
                or _touches(sample, pose, inverse, screen.air.labels)
                or solid.overlaps(pose)):
            bodies += 1
        elif solid.paths.conflicts(screen, pose, screen.points).any():
            paths += 1
        else:
            kept.append(pose)
            if limit is not None and len(kept) == limit:
                break
    report = (f"Segmented no-pass checks · {len(kept)} retained · "
              f"{bodies} excluded by housing or orbital cover · {paths} by individual paths.")
    if not kept:
        raise NoPassingPose(report + " No sampled pose passes all checks.")
    return kept, report


def find_reference(screen, poses, stand, vertices, faces, limits, options):
    """Sample rolls at the original native sites, then rank independently cleared targets."""
    if (not len(poses) or len(poses) > 4096 or len(poses)*len(screen.points) > 2_000_000
            or not screen.shapes or not screen.air or not screen.orbits):
        raise ValueError("Reference search needs a bounded registered search with all three masks.")
    native = _limits(options)
    poses = np.stack([rigid_pose(p) for p in poses])
    stand = rigid_pose(stand)
    solid = HousingGeometry(screen, vertices, faces)
    inverse = np.linalg.inv(screen.air.affine)
    excluded = screen.shapes.labels | screen.air.labels | screen.orbits.labels
    candidates = sorted(_rolls(screen, poses, stand, limits, native), key=lambda item: -item[0])
    sample = vertices[::max(1, len(vertices)//1000)]
    best = None
    checked = 0
    for upper, roll, pose in candidates:
        if best and upper <= len(best.indices):
            break
        if _touches(sample, pose, inverse, excluded) or _touches(vertices, pose, inverse, excluded):
            continue
        if checked >= 100:
            if best:
                best.truncated = True
                break
            raise ValueError("No reference cleared the first 100 detailed housing checks.")
        checked += 1
        if solid.overlaps(pose):
            continue
        margins = _margins(array_points(screen.points, pose), limits, native, screen.radius)
        ids = np.flatnonzero(margins > 1e-6)
        # Do not join paths through space between unrelated targets.
        if not len(ids):
            continue
        clear = ids[~solid.paths.conflicts(screen, pose, screen.points[ids]).any(axis=(1, 2))]
        if len(clear) and (best is None or len(clear) > len(best.indices)):
            anchor = clear[np.argmax(margins[clear])]
            best = Reference(pose.copy(), clear, int(anchor), roll, checked, False)
    if best is None:
        raise ValueError("No screened reference found within both steering estimates.")
    best.checked = checked
    return best


def check_reference(screen, reference, vertices, faces, limits, options):
    """Recheck the one target at native handoff. No bulk approval or target changes."""
    index = reference.anchor
    if index not in reference.indices or not 0 <= index < len(screen.points):
        raise ValueError("Invalid phantom reference.")
    pose = rigid_pose(reference.pose)
    xyz = array_points(screen.points[[index]], pose)
    solid = HousingGeometry(screen, vertices, faces)
    if (_margins(xyz, limits, _limits(options), screen.radius)[0] <= 1e-6
            or solid.overlaps(pose) or solid.paths.conflicts(screen, pose, screen.points[[index]]).any()):
        raise ValueError("The reference no longer passes the steering, housing or path checks.")
