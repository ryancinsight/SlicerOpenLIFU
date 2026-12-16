"""Conservative, geometric exclusions for phantom group fitting in registered RAS mm."""
from itertools import product

import numpy as np

from OpenLIFULib.steering_geometry import rigid_pose


KEY = "phantom_ear_boxes_ras_mm"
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


class EarScreen:
    """Reject possible overlaps. Neither screen estimates acoustic exposure.

    The housing box includes the body and aperture. For paths use the convex
    envelope from the aperture to ALL target centres expanded by the maximum
    spoke offset. A separating projection proves disjointness. With a limited
    set of directions some disjoint shapes can still be rejected.
    """
    def __init__(self, boxes, body_bounds, aperture, points, radius):
        self.boxes = boxes
        self.aperture = np.asarray(aperture, dtype=float)
        self.points = np.asarray(points, dtype=float)
        self.radius = float(radius)
        for cloud in (self.aperture, self.points):
            if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud) or not np.isfinite(cloud).all():
                raise ValueError("Missing aperture or target coordinates for the ear screen.")
        bounds = np.asarray(body_bounds, dtype=float)
        if (bounds.shape != (2, 3) or np.any(bounds[0] >= bounds[1]) or not np.isfinite(bounds).all()
                or not np.isfinite(self.radius) or self.radius < 0):
            raise ValueError("Invalid housing or spoke geometry for the ear screen.")
        self.body = _corners((np.minimum(bounds[0], self.aperture.min(axis=0)),
                              np.maximum(bounds[1], self.aperture.max(axis=0))))
        self.key = (tuple(boxes.flat), tuple(self.body.flat), tuple(self.aperture.flat), self.radius)

    def conflicts(self, pose):
        """Two rows (left/right), two columns (housing/path). Touching counts."""
        pose = rigid_pose(pose)
        rotation, origin = pose[:3, :3], pose[:3, 3]
        axes = np.vstack((_DIRECTIONS, _DIRECTIONS @ rotation.T))
        centers = self.boxes.mean(axis=1) @ axes.T
        radii = ((self.boxes[:, 1] - self.boxes[:, 0]) / 2) @ np.abs(axes.T)
        def possible(low, high):
            return ((high >= centers - radii - 1e-6) & (low <= centers + radii + 1e-6)).all(axis=1)

        housing = (self.body @ rotation.T + origin) @ axes.T
        aperture = (self.aperture @ rotation.T + origin) @ axes.T
        targets = self.points @ axes.T
        path_low = np.minimum(aperture.min(axis=0), targets.min(axis=0) - self.radius)
        path_high = np.maximum(aperture.max(axis=0), targets.max(axis=0) + self.radius)
        return np.column_stack((possible(housing.min(axis=0), housing.max(axis=0)),
                                possible(path_low, path_high)))

    def filter_poses(self, poses):
        eligible = []
        body = path = 0
        for pose in poses:
            hits = self.conflicts(pose).any(axis=0)
            body += int(hits[0])
            path += int(hits[1])
            if not hits.any():
                eligible.append(pose)
        result = (f"Ear screen · {len(eligible)}/{len(poses)} retained. Possible overlap · "
                  f"housing {body}, straight paths {path}. Counts can overlap.")
        if not eligible:
            raise ValueError(result + " No sampled pose passes both checks.")
        return eligible, result

    def describe(self, pose):
        hits = self.conflicts(pose)
        flags = [f"{side} {label}" for side, row in zip(SIDES, hits)
                 for label, hit in zip(("housing", "path"), row) if hit]
        return "Possible ear overlap · " + ", ".join(flags) if flags else "No geometric ear overlap flagged."


def session_screen(session, points):
    boxes = ear_boxes(session)
    if boxes is None:
        return None
    from openlifu import Point
    from openlifu.bf.focal_patterns import SinglePoint, Wheel
    wrapper = session.get_transducer()
    array = wrapper.transducer.transducer
    body = wrapper.body_model_node
    if array.units != "mm" or body is None or body.GetPolyData() is None:
        raise ValueError("Ear screening requires the transducer housing in mm.")
    if body.GetParentTransformNode() != wrapper.transform_node:
        raise ValueError("Finish moving the transducer housing before ear screening.")
    bounds = np.asarray(body.GetPolyData().GetBounds()).reshape(3, 2).T
    pattern = session.get_protocol().protocol.focal_pattern
    if type(pattern) is Wheel and pattern.distance_units == "mm":
        pattern.get_targets(Point(position=[0, 0, 1]))
        radius = pattern.spoke_radius
    elif type(pattern) is SinglePoint:
        radius = 0.
    else:
        raise ValueError("Ear screening requires SinglePoint or a Wheel in mm.")
    corners = np.asarray(array.get_corners(units="mm"))
    if corners.shape != (array.numelements(), 3, 4):
        raise ValueError("Invalid aperture corners.")
    return EarScreen(boxes, bounds, corners.transpose(0, 2, 1).reshape(-1, 3), points, radius)
