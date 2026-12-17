"""Conservative closed-body tests in registered phantom RAS (mm).

The aperture, target paths and steering require separate checks. No inference
about acoustic fields, coupling, or regions missing from the scans.
"""
from itertools import product

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
import trimesh

from OpenLIFULib.element_paths import ElementPaths
from OpenLIFULib.steering_geometry import rigid_pose


_EPS = 1e-5
_MAX_FACES = 500_000


def _split(triangles):
    """Bisect the longest edge. Both halves are retained."""
    if len(triangles) > _MAX_FACES:
        raise ValueError("Housing mesh exceeds the refinement limit.")
    edges = triangles - np.roll(triangles, -1, axis=1)
    longest = (edges**2).sum(2).argmax(1)
    rows = np.arange(len(triangles))
    a, b, c = [triangles[rows, (longest+i) % 3] for i in range(3)]
    mid = (a + b) / 2
    return np.concatenate([np.stack((a, mid, c), 1), np.stack((b, mid, c), 1)])


def _columns(vertices, faces):
    """Enclose every triangle in 1 mm XY columns with continuous depth bounds.

    Fill between extrema even across internal gaps. A closed solid cannot
    extend beyond both surface intersections of a line parallel to Z.
    """
    origin = vertices[:, :2].min(0) - 4.
    shape = np.ceil(vertices[:, :2].max(0) - origin + 5.).astype(int)
    low, high = np.full(shape, np.inf), np.full(shape, -np.inf)
    for batch in np.array_split(faces, 1+len(faces)//12000):
        triangles = vertices[batch]
        for _ in range(48):
            mn, mx = triangles.min(1), triangles.max(1)
            small = (mx-mn).max(1) <= 1.
            if small.any():
                a, b = mn[small], mx[small]
                start = np.floor(a[:, :2] - origin).astype(int)
                stop = np.floor(b[:, :2] - origin).astype(int)
                if np.any(stop - start > 1):
                    raise ValueError("Ambiguous mesh boundary.")
                for offset in product((0, 1), repeat=2):
                    xy = start + offset
                    valid = (xy <= stop).all(1)
                    index = tuple(xy[valid].T)
                    np.minimum.at(low, index, a[valid, 2])
                    np.maximum.at(high, index, b[valid, 2])
            if small.all():
                break
            triangles = _split(triangles[~small])
        else:
            raise ValueError("Unable to enclose the transducer housing.")
    return origin, low, high


def _centres(mask):
    ijk = np.argwhere(mask.labels)
    return ijk @ mask.affine[:3, :3].T + mask.affine[:3, 3]


class _OrbitShadow:
    """Bound the forward extrusion of all orbital cells in the frontal plane."""
    pixel = .2

    def __init__(self, mask):
        front = mask.front
        side = np.cross(front, [0., 0., 1.])
        side /= np.linalg.norm(side)
        self.basis = np.array([side, np.cross(side, front), front])
        xyz = _centres(mask) @ self.basis.T
        half = np.abs(self.basis @ mask.affine[:3, :3]).sum(1) / 2 + _EPS
        # The stencil includes the entire projected voxel and the entire
        # triangle box around its centre. Outside the padded image is clear.
        indices = np.floor(xyz[:, :2] / self.pixel).astype(int)
        self.stencils = {}
        for size in (24., 6., 1.5, .4, .2):
            half_width = np.ceil((half[:2] + size/2) / self.pixel).astype(int)
            self.stencils[size] = 2*half_width + 1
        border = max(self.stencils[24.]) + 1
        self.offset = indices.min(0) - border
        shape = indices.max(0) - self.offset + border + 1
        if np.any(shape > 3000):
            raise ValueError("Orbital shadow is outside the supported field of view.")
        depth = np.full(shape, np.inf)
        np.minimum.at(depth, tuple((indices - self.offset).T), xyz[:, 2] - half[2])
        self.maps = {s: minimum_filter(depth, size=w, mode="constant", cval=np.inf)
                     for s, w in self.stencils.items()}

    def overlaps(self, vertices, faces, rotation, origin):
        # Any forward ray hitting the closed solid must meet its surface.
        triangles = (vertices @ (self.basis @ rotation).T + self.basis @ origin)[faces]
        for size, depth in self.maps.items():
            # Refine large triangles before applying this stencil.
            for _ in range(48):
                mn, mx = triangles.min(1), triangles.max(1)
                small = (mx[:, :2]-mn[:, :2]).max(1) <= size
                centre = (mn[:, :2]+mx[:, :2]) / 2
                ij = np.floor(centre / self.pixel).astype(int) - self.offset
                valid = ((ij >= 0) & (ij < depth.shape)).all(1) & small
                keep = np.zeros(len(triangles), bool)
                keep[valid] = depth[tuple(ij[valid].T)] <= mx[valid, 2] + _EPS
                if small.all():
                    triangles = triangles[keep]
                    break
                triangles = np.concatenate([triangles[keep], _split(triangles[~small])])
            else:
                raise ValueError("Unable to bound the projected housing.")
            if not len(triangles):
                return False
        return True


class HousingGeometry:
    """Test a watertight model against ear and CT air cells and orbital cover."""

    def __init__(self, screen, vertices, faces):
        masks = screen.shapes, screen.air, screen.orbits
        if not all(masks) or any(not np.array_equal(m.affine, screen.air.affine)
                                 or m.labels.shape != screen.air.labels.shape for m in masks):
            raise ValueError("Need ear, CT air and orbital masks on one registered grid.")
        self.vertices = np.array(vertices, dtype=float, copy=True)
        self.faces = np.array(faces, copy=True)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not len(self.vertices)
                or not np.isfinite(self.vertices).all() or np.max(abs(self.vertices)) > 500.
                or self.faces.ndim != 2 or self.faces.shape[1] != 3
                or self.faces.dtype.kind not in "iu" or not 0 < len(self.faces) <= _MAX_FACES
                or self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("Invalid or oversized transducer mesh.")
        mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        if not mesh.is_volume:
            raise ValueError("Require a closed, consistently oriented housing mesh.")
        self.grid = screen.air.affine[:3, :3]
        if not np.allclose(self.grid.T @ self.grid, np.diag((self.grid**2).sum(0)), atol=1e-4):
            raise ValueError("Expected an orthogonal registered grid.")
        self.radius = max(np.linalg.norm(self.grid @ signs) for signs in product((-.5, .5), repeat=3))
        if self.radius > 3.:
            raise ValueError("Unsupported exclusion voxel size.")
        self.shadow = _OrbitShadow(screen.orbits)
        self.paths = ElementPaths(screen)
        # Check the orbital silhouette of the actual element faces too.
        # Do not bridge the space between separated aperture panels.
        self.aperture = np.asarray(screen.aperture, dtype=float).copy()
        if (self.aperture.ndim != 2 or self.aperture.shape[1] != 3 or not len(self.aperture)
                or len(self.aperture) % 4 or not np.isfinite(self.aperture).all()):
            raise ValueError("Expected four corners for each active element.")
        indices = np.arange(len(self.aperture)).reshape(-1, 4)
        self.triangles = indices[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        self.offset, self.low, self.high = _columns(self.vertices, self.faces)
        self.cells = cKDTree(np.vstack([_centres(screen.shapes), _centres(screen.air)]))
        self.search_radius = np.linalg.norm(np.abs(self.vertices).max(0)) + self.radius + _EPS

    def overlaps(self, pose):
        pose = rigid_pose(pose)
        r, origin = pose[:3, :3], pose[:3, 3]
        # Project each full voxel onto all three housing axes. Expand the
        # neighbourhood before looking up extrema, including shared faces.
        half = np.abs(r.T @ self.grid).sum(1) / 2 + _EPS
        rows = self.cells.query_ball_point(origin, self.search_radius)
        local = (self.cells.data[rows] - origin) @ r
        xy = np.floor(local[:, :2] - self.offset).astype(int)
        valid = ((xy >= 0) & (xy < self.low.shape)).all(1)
        index = tuple(xy[valid].T)
        z = local[valid, 2]
        width = 2*np.ceil(half[:2]).astype(int) + 1
        lo = minimum_filter(self.low, width)[index]
        hi = maximum_filter(self.high, width)[index]
        if np.any((z >= lo-half[2]) & (z <= hi+half[2])):
            return True
        return (self.shadow.overlaps(self.aperture, self.triangles, r, origin)
                or self.shadow.overlaps(self.vertices, self.faces, r, origin))
