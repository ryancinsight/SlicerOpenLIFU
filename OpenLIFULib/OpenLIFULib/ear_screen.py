"""Conservative, geometric exclusions for phantom group fitting in registered RAS mm."""
import hashlib
from itertools import product

import numpy as np

from OpenLIFULib.steering_geometry import rigid_pose


KEY = "phantom_ear_boxes_ras_mm"
SHAPES = "phantom_ear_shapes"
SIDES = ("left", "right")
_SIGNS = np.asarray(list(product((-1., 1.), repeat=3)))
_DIRECTIONS = np.asarray([v for v in product((-1., 0., 1.), repeat=3) if v > (0., 0., 0.)])
_DIRECTIONS /= np.linalg.norm(_DIRECTIONS, axis=1, keepdims=True)


def ear_boxes(session):
    """Return paired [min, max] boxes, never silently ignore partial or invalid entries."""
    attrs = session.session.session.attrs
    if attrs.get("phantom") is not True or KEY not in attrs:
        return None
    data = attrs[KEY]
    if not isinstance(data, dict) or set(data) != set(SIDES):
        raise ValueError("Define both ear boxes in registered RAS mm.")
    boxes = np.asarray([data[side] for side in SIDES], dtype=float)
    if (boxes.shape != (2, 2, 3) or not np.isfinite(boxes).all()
            or np.any(boxes[:, 0] >= boxes[:, 1])):
        raise ValueError("Ear boxes need finite, increasing bounds on all three RAS axes.")
    return boxes


def _corners(bounds):
    low, high = bounds
    return (high + low) / 2 + _SIGNS * ((high - low) / 2)


class VoxelMask:
    """Registered IJK labels. Keep holes and include the entire voxel cell."""
    codes = (1, 2)

    def __init__(self, labels, affine):
        self.affine = np.array(affine, dtype=float, copy=True)
        if (self.affine.shape != (4, 4) or not np.isfinite(self.affine).all()
                or not np.array_equal(self.affine[3], [0, 0, 0, 1])
                or np.linalg.matrix_rank(self.affine[:3, :3]) != 3):
            raise ValueError("Invalid exclusion mask grid.")
        if (labels.ndim != 3 or labels.dtype != np.uint8 or not labels.size
                or labels.max() > max(self.codes)):
            raise ValueError("Invalid IJK exclusion labels.")
        self.labels = np.array(labels, copy=True, order="F")
        self.affine.flags.writeable = self.labels.flags.writeable = False
        digest = hashlib.sha256(self.labels.T).hexdigest()
        self.key = ("voxels", digest, self.labels.shape, tuple(self.affine.flat))
        self.sides = tuple(self._runs(code) for code in self.codes)

    def _runs(self, code):
        # Consecutive occupied cells along I. Each row begins and ends on background.
        edges = np.argwhere(np.diff(self.labels.T == code, axis=2, prepend=False, append=False))
        if not len(edges):
            raise ValueError("All requested exclusions must have nonempty masks.")
        ijk = edges[::2, ::-1]
        last = edges[1::2, 2] - ijk[:, 0] - 1
        start = ijk @ self.affine[:3, :3].T + self.affine[:3, 3]
        return start, last

    def counts(self, points):
        return self.membership(points).sum(axis=1)

    def membership(self, points):
        inv = np.linalg.inv(self.affine)
        ijk = points @ inv[:3, :3].T + inv[:3, 3]
        # Count both neighbours for a point on a shared voxel face.
        lower = np.ceil(ijk - .500001).astype(int)
        upper = np.floor(ijk + .500001).astype(int)
        hits = np.zeros((len(self.codes), len(points)), dtype=bool)
        for corner in product((False, True), repeat=3):
            indices = np.where(corner, upper, lower)
            valid = ((indices >= 0) & (indices < self.labels.shape)).all(axis=1)
            hits[:, valid] |= self.labels[tuple(indices[valid].T)] == np.asarray(self.codes)[:, None]
        return hits

    def intersections(self, axes, low, high):
        # Project the physical voxel half-widths even on flipped and oblique grids.
        steps = axes @ self.affine[:3, :3]
        support = np.abs(steps).sum(axis=1) * .5 + 1e-6
        slabs = list(zip(axes, low - support, high + support, steps[:, 0]))

        def possible(start, last):
            # Clip each run to integer centres passing *all* slabs. A gap in a
            # label is never bridged, even if both sides intersect different slabs.
            first = np.zeros(len(last))
            active = np.arange(len(last))
            for axis, a, b, step in slabs:
                v = start[active] @ axis
                if step == 0.:
                    keep = (v >= a) & (v <= b)
                else:
                    if step < 0:
                        a, b = b, a
                    first = np.maximum(first, np.ceil((a - v) / step))
                    last = np.minimum(last, np.floor((b - v) / step))
                    keep = first <= last
                if not keep.any():
                    return False
                if not keep.all():
                    active, first, last = active[keep], first[keep], last[keep]
            return True

        return np.array([possible(*side) for side in self.sides])


class EarVoxels(VoxelMask):
    """Paired ear labels in left/right order."""


class AirVoxels(VoxelMask):
    codes = (1,)


class OrbitalVoxels(VoxelMask):
    """Project orbital tissue forward for housing only, including beyond the grid."""
    def __init__(self, labels, affine, anterior):
        super().__init__(labels, affine)
        direction = np.array(anterior, dtype=float, copy=True)
        if (direction.shape != (3,) or not np.isfinite(direction).all()
                or not np.isclose(np.linalg.norm(direction), 1.) or direction[1] < .5):
            raise ValueError("Invalid anterior direction for orbital screening.")
        self.front = direction / np.linalg.norm(direction)
        self.key += (tuple(self.front),)
        lateral = np.cross(self.front, [0., 0., 1.])
        lateral /= np.linalg.norm(lateral)
        self.axes = _DIRECTIONS @ np.stack((lateral, self.front, np.cross(lateral, self.front)))

    def housing(self, axes, vertices):
        # Projecting the mask along +front makes one side of each projected
        # interval unbounded. Perpendicular axes retain the orbital silhouette.
        axes = np.vstack((self.axes, axes))
        projected = vertices @ axes.T
        low, high = projected.min(axis=0), projected.max(axis=0)
        slope = axes @ self.front
        low[slope > 1e-12] = -np.inf
        high[slope < -1e-12] = np.inf
        return self.intersections(axes, low, high)


class NoPassingPose(ValueError):
    """No fit. Optional diagnostics are for review only."""
    review = None


class EarScreen:
    """Reject possible overlaps. Neither screen estimates acoustic exposure.

    The housing box includes the body and aperture. For paths use the convex
    envelope from the aperture to ALL target centres expanded by the maximum
    spoke offset. A separating projection proves disjointness. With a limited
    set of directions some disjoint shapes can still be rejected.
    """
    def __init__(self, boxes, body_bounds, aperture, points, radius, *, air=None, orbits=None,
                 spokes=None, center=True):
        if (air is not None or orbits is not None) and not (
                isinstance(air, AirVoxels) and isinstance(orbits, OrbitalVoxels)
                and air.labels.shape == orbits.labels.shape and np.array_equal(air.affine, orbits.affine)):
            raise ValueError("Require both CT air and orbital masks on the same grid.")
        self.air, self.orbits = air, orbits
        self.shapes = boxes if isinstance(boxes, EarVoxels) else None
        self.boxes = None if self.shapes else boxes
        self.aperture = np.asarray(aperture, dtype=float)
        self.points = np.asarray(points, dtype=float)
        self.radius = float(radius)
        self.spokes, self.center = spokes, center
        for cloud in (self.aperture, self.points):
            if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud) or not np.isfinite(cloud).all():
                raise ValueError("Missing aperture or target coordinates for the ear screen.")
        bounds = np.asarray(body_bounds, dtype=float)
        if (bounds.shape != (2, 3) or np.any(bounds[0] >= bounds[1]) or not np.isfinite(bounds).all()
                or not np.isfinite(self.radius) or self.radius < 0):
            raise ValueError("Invalid housing or spoke geometry for the ear screen.")
        self.body = _corners((np.minimum(bounds[0], self.aperture.min(axis=0)),
                              np.maximum(bounds[1], self.aperture.max(axis=0))))
        geometry = self.shapes.key if self.shapes else tuple(boxes.flat)
        self.key = (geometry, tuple(self.body.flat), tuple(self.aperture.flat), self.radius, spokes, center)
        if self.air:
            self.key += (air.key, orbits.key)

    def foci(self, xyz):
        """Discrete commands in array mm, with a separate tilted frame at each target."""
        if not self.radius and not self.spokes and self.center:
            return xyz[:, None, :]
        if (not isinstance(self.spokes, int) or not isinstance(self.center, bool)
                or self.spokes < 1 or self.spokes + self.center > 16 or self.radius <= 0):
            raise ValueError("Need a complete Wheel pattern for individual path checks.")
        from OpenLIFULib.pressure_envelope import wheel_offsets
        points = [xyz] if self.center else []
        points.extend(xyz + offset for offset in wheel_offsets(xyz, self.radius, self.spokes))
        return np.stack(points, axis=1)

    def conflicts(self, pose):
        """Rows for ears and optional air and orbits. Columns for housing and paths."""
        pose = rigid_pose(pose)
        rotation, origin = pose[:3, :3], pose[:3, 3]
        axes = np.vstack((_DIRECTIONS, _DIRECTIONS @ rotation.T))
        def possible(low, high):
            if self.shapes:
                return self.shapes.intersections(axes, low, high)
            centers = self.boxes.mean(axis=1) @ axes.T
            radii = ((self.boxes[:, 1] - self.boxes[:, 0]) / 2) @ np.abs(axes.T)
            return ((high >= centers - radii - 1e-6) & (low <= centers + radii + 1e-6)).all(axis=1)

        housing = (self.body @ rotation.T + origin) @ axes.T
        aperture = (self.aperture @ rotation.T + origin) @ axes.T
        targets = self.points @ axes.T
        path_low = np.minimum(aperture.min(axis=0), targets.min(axis=0) - self.radius)
        path_high = np.maximum(aperture.max(axis=0), targets.max(axis=0) + self.radius)
        body = possible(housing.min(axis=0), housing.max(axis=0))
        path = possible(path_low, path_high)
        path_axes = axes
        if (self.shapes or self.air) and not body.any() and (path.any() or self.air):
            # Fixed directions often straddle oblique sides of the path envelope.
            # Only remaining candidates need the extra separating-plane test.
            world = self.aperture @ rotation.T + origin
            extra = self._path_axes(world)
            if len(extra):
                projected = world @ extra.T
                foci = self.points @ extra.T
                low = np.minimum(projected.min(axis=0), foci.min(axis=0) - self.radius)
                high = np.maximum(projected.max(axis=0), foci.max(axis=0) + self.radius)
                path_axes = np.vstack((axes, extra))
                path_low, path_high = np.r_[path_low, low], np.r_[path_high, high]
                if self.shapes:
                    path = self.shapes.intersections(path_axes, path_low, path_high)
        if self.air:
            air_body = self.air.intersections(axes, housing.min(axis=0), housing.max(axis=0))
            orbit_body = self.orbits.housing(axes, self.body @ rotation.T + origin)
            body = np.concatenate((body, air_body, orbit_body))
            path = np.concatenate((path, self.air.intersections(path_axes, path_low, path_high),
                                   self.orbits.intersections(path_axes, path_low, path_high)))
        return np.column_stack((body, path))

    def _path_axes(self, aperture):
        """Use a hull to find useful directions, never as a replacement for the full wheel.

        The six offsets just suggest face normals. For every normal we still
        project every aperture corner, every centre with a full sphere of
        spoke radius, and the entire physical cell of every labelled voxel.
        A failed or degenerate hull leaves the original flags in place.
        """
        from scipy.spatial import ConvexHull, QhullError

        targets = self.points
        if self.radius:
            offsets = np.vstack((np.eye(3), -np.eye(3))) * self.radius
            targets = (targets[:, None] + offsets).reshape(-1, 3)
        try:
            hull = ConvexHull(np.vstack((aperture, targets)))
        except QhullError:
            return ()
        normals = np.unique(hull.equations[:, :3].round(8), axis=0)
        return normals / np.linalg.norm(normals, axis=1, keepdims=True)

    def filter_poses(self, poses):
        eligible = []
        counts = np.zeros((3, 2), dtype=int)
        for pose in poses:
            hits = self.conflicts(pose)
            counts[0] += hits[:2].any(axis=0)
            if self.air:
                counts[1] += hits[2]
                counts[2] += hits[3:].any(axis=0)
            if not hits.any():
                eligible.append(pose)
        title = "No-pass screen" if self.air else "Ear screen"
        result = (f"{title} · {len(eligible)}/{len(poses)} retained. Possible overlaps can coincide.\n"
                  f"Ears · housing {counts[0, 0]}, straight paths {counts[0, 1]}.")
        if self.air:
            result += (f"\nCT air · housing {counts[1, 0]}, straight paths {counts[1, 1]}."
                       f"\nOrbits · housing or cover {counts[2, 0]}, straight paths {counts[2, 1]}.")
        if not eligible:
            raise NoPassingPose(result + " No sampled pose passes all checks.")
        return eligible, result

    def describe(self, pose):
        hits = self.conflicts(pose)
        names = ("left ear", "right ear", "CT air", "left orbit", "right orbit")
        flags = [f"{side} {label}" for side, row in zip(names, hits)
                 for label, hit in zip(("housing", "path"), row) if hit]
        return "Possible overlap · " + ", ".join(flags) if flags else "No geometric overlap flagged."


def registered_phantom(session):
    attrs = session.session.session.attrs
    return attrs.get("phantom") is True and "review_ct_id" in attrs


def _ct_ear_review():
    import slicer
    return slicer.util.getModuleWidget("OpenLIFUData").ct_ears


def registered_regions(session):
    if not registered_phantom(session):
        return None, None
    air, orbits = _ct_ear_review().build_regions(session)
    if not isinstance(air, AirVoxels) or not isinstance(orbits, OrbitalVoxels):
        raise ValueError("Missing CT air or orbital masks.")
    return air, orbits


def exclusions(session):
    """A requested mask must be reproduced. Never substitute boxes on failure."""
    attrs = session.session.session.attrs
    if attrs.get("phantom") is not True or (SHAPES not in attrs and (
            KEY in attrs or not registered_phantom(session))):
        return ear_boxes(session)
    shapes, signature = _ct_ear_review().build_shapes(session)
    if SHAPES in attrs and signature != attrs[SHAPES]:
        raise ValueError("The saved ear shapes could not be reproduced. Check the pair and segment again.")
    return shapes


def session_screen(session, points, *, wrapper=None, protocol=None):
    geometry = exclusions(session)
    if registered_phantom(session) and not isinstance(geometry, EarVoxels):
        raise ValueError("Segment both ears before fitting this registered pair.")
    if geometry is None:
        return None
    from openlifu import Point
    from openlifu.bf.focal_patterns import SinglePoint, Wheel
    if wrapper is None:
        wrapper = session.get_transducer()
    array = wrapper.transducer.transducer
    body = wrapper.body_model_node
    if array.units != "mm" or body is None or body.GetPolyData() is None:
        raise ValueError("Ear screening requires the transducer housing in mm.")
    if body.GetParentTransformNode() != wrapper.transform_node:
        raise ValueError("Finish moving the transducer housing before ear screening.")
    bounds = np.asarray(body.GetPolyData().GetBounds()).reshape(3, 2).T
    if protocol is None:
        protocol = session.get_protocol()
    pattern = protocol.protocol.focal_pattern
    if type(pattern) is Wheel and pattern.distance_units == "mm":
        pattern.get_targets(Point(position=[0, 0, 1]))
        radius = pattern.spoke_radius
        spokes, center = pattern.num_spokes, pattern.center
    elif type(pattern) is SinglePoint:
        radius = 0.
        spokes, center = 0, True
    else:
        raise ValueError("Ear screening requires SinglePoint or a Wheel in mm.")
    corners = np.asarray(array.get_corners(units="mm"))
    if corners.shape != (array.numelements(), 3, 4):
        raise ValueError("Invalid aperture corners.")
    air, orbits = registered_regions(session)
    return EarScreen(geometry, bounds, corners.transpose(0, 2, 1).reshape(-1, 3), points, radius,
                     air=air, orbits=orbits, spokes=spokes, center=center)
