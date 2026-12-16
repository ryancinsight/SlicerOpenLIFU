"""Placement-first phantom geometry on an unmodified registered overlay."""
from dataclasses import dataclass
from copy import copy

import numpy as np
from scipy.spatial import cKDTree

from OpenLIFULib.overlay_sampling import _validate_grid, ellipsoid_fill
from OpenLIFULib.reference_fit import _limits, _margins, _path_screen
from OpenLIFULib.steering_geometry import array_points, rigid_pose


def contact_pose(contact, normal, up, roll, standoff):
    """Local +Z points into the phantom. Rotate about the contact before standoff."""
    frame = np.asarray([contact, normal, up], dtype=float)
    if frame.shape != (3, 3) or not np.isfinite(frame).all() or not np.isfinite(roll):
        raise ValueError("Invalid surface pose.")
    z = frame[1]
    if np.linalg.norm(z) < 1e-8:
        raise ValueError("Missing surface normal.")
    z = z / np.linalg.norm(z)
    x = np.cross(frame[2], z)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("Ambiguous roll. Rotate the view and pick again.")
    x /= np.linalg.norm(x)
    basis = np.eye(4)
    basis[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    basis[:3, 3] = frame[0]
    a = np.deg2rad(roll)
    turn = np.eye(4)
    turn[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return rigid_pose(basis @ turn @ rigid_pose(standoff))


class Surface:
    """Pick the front skin, independent of other actors, slices and overlay opacity."""

    def __init__(self, mesh):
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy

        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(mesh)
        self.locator.BuildLocator()
        self.points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
        self.tree = cKDTree(self.points)

    def pick(self, start, end):
        import vtk

        point = [0., 0., 0.]
        hit = self.locator.IntersectWithLine(start, end, 1e-6, vtk.reference(0.), point,
                                             [0., 0., 0.], vtk.reference(0), vtk.reference(0))
        if not hit:
            return None
        patch = self.points[self.tree.query_ball_point(point, 12.)]
        if len(patch) < 6:
            raise ValueError("Insufficient skin around this contact.")
        values, axes = np.linalg.eigh(np.cov(patch.T))
        if values[1] < 1e-5 or values[0] > .5 * values[1]:
            raise ValueError("No stable surface normal at this point.")
        normal = axes[:, 0]
        ray = np.subtract(end, start)
        dot = normal @ ray
        if abs(dot) < .1 * np.linalg.norm(ray):
            raise ValueError("Rotate the view to face this contact.")
        return np.array(point), normal * np.sign(dot)


@dataclass
class Fill:
    points: np.ndarray
    rejected: int
    total: int
    inside: int
    covered: int


def placement_report(screen, housing, pose):
    """Recheck the current pose with the same closed solid and separate paths as Save."""
    if not (screen.shapes and screen.air and screen.orbits):
        raise ValueError("Missing registered no-pass masks.")
    pose = rigid_pose(pose)
    blocked = housing.overlaps(pose)
    hits = np.stack([_path_screen(screen, [i]).conflicts(pose) for i in range(len(screen.points))])
    clear = ~hits.any(axis=(1, 2))
    labels = ("left ear", "right ear", "CT air", "left orbit", "right orbit")
    details = [f"{label} {count}" for label, count in zip(labels, hits.any(axis=2).sum(0)) if count]
    body = "possible overlap" if blocked else "no overlap flagged"
    report = (f"Closed housing and orbital cover · {body}. "
              f"Individual aperture and Wheel paths · {clear.sum()}/{len(clear)} unflagged.")
    if details:
        report += " Possible overlaps · " + ", ".join(details) + "."
    return report + "\nBounding box and combined paths · " + screen.describe(pose)


class NoCoverage(ValueError):
    """A valid candidate pose cannot generate any screened targets."""


class PlacementRegion:
    """Cache physical voxel centres for interactive steering-only coverage."""

    def __init__(self, mask, matrix):
        self.matrix = _validate_grid(mask, matrix, 1).copy()
        self.ijk = np.argwhere(mask)[:, ::-1]
        self.points = self.ijk @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def inside(self, pose, limits, options, radius):
        xyz = array_points(self.points, pose)
        return _margins(xyz, limits, _limits(options), radius) > 1e-6

    def distribute(self, pose, limits, options, screen, housing, diameters, overlap):
        """Fill the intersection first, then test actual subvoxel centres and paths."""
        pose = rigid_pose(pose)
        inside = self.inside(pose, limits, options, screen.radius)
        if not inside.any():
            raise NoCoverage("The selected region is outside the steering envelope.")
        if housing.overlaps(pose):
            raise NoCoverage("Housing intersects a no-pass region or covers an orbit. Move the array.")
        # Crop without interpolating. Never write to the input segmentation.
        selected = self.ijk[inside]
        offset = selected.min(0)
        mask = np.zeros(tuple((selected.max(0) - offset + 1)[::-1]), dtype=np.uint8)
        mask[tuple((selected - offset).T[::-1])] = 1
        grid = self.matrix.copy()
        grid[:3, 3] += grid[:3, :3] @ offset
        candidates, _ = ellipsoid_fill(mask, grid, diameters, overlap)
        # A lattice point can be offset from its voxel centre near the cylinder wall.
        xyz = array_points(candidates, pose)
        eligible = _margins(xyz, limits, _limits(options), screen.radius) > 1e-6
        ijk = np.rint((candidates-grid[:3, 3]) @ np.linalg.inv(grid[:3, :3]).T).astype(int)
        if not (((ijk >= 0) & (ijk < mask.shape[::-1])).all() and mask[tuple(ijk.T[::-1])].all()):
            raise ValueError("A proposed centre left the selected segmentation.")
        trial = copy(screen)
        trial.points = candidates
        ids = [i for i in np.flatnonzero(eligible) if not _path_screen(trial, [i]).conflicts(pose).any()]
        if not ids:
            raise NoCoverage("No target passed the full aperture, path and steering checks.")
        points = candidates[ids]
        radii = np.asarray(diameters) / 2
        distances = cKDTree(points / radii).query(self.points[inside] / radii)[0]
        return Fill(points, len(candidates)-len(ids), len(self.points), int(inside.sum()),
                    int((distances <= 1 + 1e-10).sum()))
