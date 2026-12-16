"""Geometric estimates for one stationary phantom transducer. All lengths in mm."""
from dataclasses import dataclass

import numpy as np


def rigid_pose(matrix, mm_per_unit=1.0):
    """Convert native array units → world RAS mm to local mm → world RAS mm."""
    pose = np.array(matrix, dtype=float, copy=True)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.isfinite(mm_per_unit) or mm_per_unit <= 0):
        raise ValueError("Invalid transducer transform or units.")
    rotation = pose[:3, :3]
    rotation /= mm_per_unit
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
            or np.linalg.det(rotation) <= 0):
        raise ValueError("Expected a rigid transducer pose. Check units, scale and orientation.")
    # Remove round-off before comparing angles or testing boundary points.
    u, _, vt = np.linalg.svd(rotation)
    rotation[:] = u @ vt
    return pose


def pose_difference(planned, localized):
    """Origin separation (mm), total rotation and beam-axis tilt (degrees)."""
    a, b = rigid_pose(planned), rigid_pose(localized)
    relative = a[:3, :3].T @ b[:3, :3]
    cosines = [(np.trace(relative) - 1) / 2, relative[2, 2]]
    rotation, tilt = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    return np.linalg.norm(a[:3, 3] - b[:3, 3]), rotation, tilt


def array_points(points_ras, pose):
    """Transform rows of world RAS centres to transducer XYZ, with depth along +Z."""
    points = np.asarray(points_ras, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite 3D target centres.")
    pose = rigid_pose(pose)
    return (points - pose[:3, 3]) @ pose[:3, :3]


@dataclass(frozen=True)
class PatternBounds:
    """Tight coaxial bounds on focus positions at one fixed pose, before display rounding."""
    radius: float
    near: float
    far: float

    @classmethod
    def from_foci(cls, foci):
        points = np.asarray(foci, dtype=float)
        if points.ndim != 3 or points.shape[2] != 3 or not points.size or not np.isfinite(points).all():
            raise ValueError("Expected a complete set of finite 3D foci for every target.")
        radii = np.hypot(points[..., 0], points[..., 1])
        return cls(float(radii.max()), float(points[..., 2].min()), float(points[..., 2].max()))

    def preview_limits(self):
        """Round outwards on the 0.1 mm controls. Never clip a required focus."""
        if self.near < 0 or self.radius > 500 or self.far > 500:
            return None
        radius = max(1, int(np.ceil(self.radius * 10)))
        near = int(np.floor(self.near * 10))
        far = int(np.ceil(self.far * 10))
        # A point or planar pattern needs a nonzero display height.
        if near == far:
            if far == 5000:
                near -= 1
            else:
                far += 1
        return Envelope(radius / 10, near / 10, far / 10)


@dataclass(frozen=True)
class Envelope:
    """Cylindrical approximation of the representative 2×400 kHz steering ranges.

    https://docs.openwater.health/openlifu/system/#transmit-module-acoustic-output
    The shape is an assumption. No measured 2×155 kHz field is implied.
    """
    radius: float = 20.0
    near: float = 30.0
    far: float = 110.0

    def __post_init__(self):
        if (not np.isfinite([self.radius, self.near, self.far]).all()
                or self.radius <= 0 or not 0 <= self.near < self.far):
            raise ValueError("Use a positive radius and a minimum depth below the maximum.")

    def margins(self, xyz):
        """Clearance to the limiting radial or depth constraint, negative outside."""
        points = np.asarray(xyz, dtype=float)
        if not points.size or points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Expected finite transducer coordinates.")
        radius = np.hypot(points[..., 0], points[..., 1])
        z = points[..., 2]
        margin = np.minimum(self.radius - radius, np.minimum(z - self.near, self.far - z))
        return np.where(np.abs(margin) < 1e-8, 0.0, margin)

    def best_index(self, points_ras, poses):
        """Rank the sampled poses by centre count, then worst clearance. Ties retain fit order."""
        def score(index):
            clearance = self.margins(array_points(points_ras, poses[index]))
            return np.count_nonzero(clearance >= 0), clearance.min()

        if not len(poses):
            raise ValueError("No candidate placements were found.")
        return max(range(len(poses)), key=score)
