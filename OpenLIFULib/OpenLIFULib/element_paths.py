"""Straight paths from complete element faces to separate foci in a registered phantom.

Work in continuous IJK so each segmented voxel is a closed unit cube, even
on flipped or oblique grids. No sampling along rays or filling gaps between
elements, targets or spokes. This is geometry, not an acoustic field.
"""
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from OpenLIFULib.steering_geometry import array_points, rigid_pose


_PAD = .5 + 1e-6
_BATCH = 32768
REGIONS = ("left ear", "right ear", "CT air", "left orbit", "right orbit")


def _nearby(vertices, cells):
    """Cull only on proven separation. A shared hull can never declare a hit."""
    ids = np.flatnonzero(((cells >= vertices.min(0) - _PAD)
                          & (cells <= vertices.max(0) + _PAD)).all(1))
    if len(ids) < 12:
        return ids
    try:
        normals = ConvexHull(vertices).equations[:, :3]
    except QhullError:
        return ids  # Coplanar paths still get the full intersection test.
    # Any subset of separating directions is valid for culling. Reproject
    # every original point rather than assuming a rounded hull is enclosing.
    normals = normals[::max(1, len(normals)//64)]
    bound = (vertices @ normals.T).max(0) + _PAD * np.abs(normals).sum(1)
    for normal, maximum in zip(normals, bound):
        ids = ids[cells[ids] @ normal <= maximum]
        if not len(ids):
            break
    return ids


def _intersect(faces, foci, cells):
    """Separating axis test for paired face-to-focus pyramids and unit cells.

    The hull has five vertices. All triples include every facet normal,
    and all pairs include every edge for the edge/cube cross products.
    This also handles a focus in the plane of the face. Touching counts.
    """
    ids = np.arange(len(cells))
    vertices = np.concatenate((faces, foci[:, None]), axis=1) - cells[:, None]
    keep = ((vertices.min(1) <= _PAD) & (vertices.max(1) >= -_PAD)).all(1)
    ids, vertices = ids[keep], vertices[keep]
    for i, j, k in combinations((4, 0, 1, 2, 3), 3):
        if not len(ids):
            return ids
        axis = np.cross(vertices[:, j]-vertices[:, i], vertices[:, k]-vertices[:, i])
        extent = _PAD * np.abs(axis).sum(1)
        projection = np.einsum("nvc,nc->nv", vertices, axis)
        keep = (projection.min(1) <= extent) & (projection.max(1) >= -extent)
        ids, vertices = ids[keep], vertices[keep]
    for i, j in combinations(range(5), 2):
        if not len(ids):
            break
        axis = np.cross((vertices[:, i]-vertices[:, j])[:, None], np.eye(3))
        extent = _PAD * np.abs(axis).sum(2)
        projection = np.einsum("nvc,nac->nva", vertices, axis)
        keep = ((projection.min(1) <= extent) & (projection.max(1) >= -extent)).all(1)
        ids, vertices = ids[keep], vertices[keep]
    return ids


def _test(faces, foci, cells, groups, indices, hits):
    """Split the widest set of paths until exact tests fit a bounded batch."""
    ids = _nearby(np.vstack((faces.reshape(-1, 3), foci)), cells)
    if not len(ids):
        return
    cells, groups = cells[ids], groups[ids]
    count = len(faces)*len(foci)*len(cells)
    if count > _BATCH:
        # A conflict is existential per command and label. A hit in one
        # branch settles that pair only. Never infer clearance from a sample.
        found = hits[indices]
        if found.any():
            present = np.bincount(groups, minlength=hits.shape[1]) > 0
            pending = (~found & present).any(axis=1)
            if not pending.any():
                return
            indices, foci = indices[pending], foci[pending]
            needed = ~found[pending].all(axis=0)[groups]
            cells, groups = cells[needed], groups[needed]
            count = len(faces)*len(foci)*len(cells)
    if count > _BATCH and (len(faces) > 1 or len(foci) > 1):
        centres = faces.mean(1)
        split_faces = len(faces) > 1 and (
            len(foci) == 1 or np.ptp(centres, axis=0).max() >= np.ptp(foci, axis=0).max())
        values = centres if split_faces else foci
        order = np.argsort(values[:, np.ptp(values, axis=0).argmax()])
        for part in np.array_split(order, 2):
            if split_faces:
                _test(faces[part], foci, cells, groups, indices, hits)
            else:
                _test(faces, foci[part], cells, groups, indices[part], hits)
        return
    for start in range(0, count, _BATCH):
        a, b, c = np.unravel_index(np.arange(start, min(start+_BATCH, count)),
                                   (len(faces), len(foci), len(cells)))
        todo = ~hits[indices[b], groups[c]]
        a, b, c = a[todo], b[todo], c[todo]
        rows = _intersect(faces[a], foci[b], cells[c])
        hits[indices[b[rows]], groups[c[rows]]] = True


class ElementPaths:
    """Index the five registered labels once per housing, keeping overlaps."""

    def __init__(self, screen):
        masks = (screen.shapes, screen.air, screen.orbits)
        if not all(masks) or any(m.labels.shape != screen.air.labels.shape
                                 or not np.array_equal(m.affine, screen.air.affine) for m in masks):
            raise ValueError("Need all registered no-pass masks on one grid.")
        self.keys = tuple(mask.key for mask in masks)
        self.inverse = np.linalg.inv(screen.air.affine)
        # Expand existing occupied runs, never the full image or a label box.
        cells = []
        for mask in masks:
            for start, last in mask.sides:
                ijk = np.rint(start @ self.inverse[:3, :3].T + self.inverse[:3, 3])
                rows = np.repeat(ijk, last+1, axis=0)
                rows[:, 0] += np.arange(len(rows)) - np.repeat(np.cumsum(last+1) - last - 1, last+1)
                cells.append(rows)
        if len(cells) != len(REGIONS):
            raise ValueError("Expected paired ears, CT air and paired orbits.")
        self.cells = np.vstack(cells)
        self.groups = np.repeat(np.arange(len(cells)), list(map(len, cells)))

    def conflicts(self, screen, pose, points):
        """Return [target, command, mask]. No element is silently disabled."""
        if self.keys != (screen.shapes.key, screen.air.key, screen.orbits.key):
            raise ValueError("No-pass masks changed. Rebuild the geometry.")
        pose = rigid_pose(pose)
        faces = np.asarray(screen.aperture, dtype=float).reshape(-1, 4, 3)
        if (not len(faces) or not np.isfinite(faces).all()
                or (np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0],
                                             faces[:, 3]-faces[:, 0]), axis=1) < 1e-10).any()):
            raise ValueError("Invalid element faces.")
        xyz = array_points(points, pose)
        foci = screen.foci(xyz)
        if (foci.ndim != 3 or foci.shape[0] != len(xyz) or not foci.shape[1]
                or foci.shape[2] != 3 or not np.isfinite(foci).all()):
            raise ValueError("Missing or invalid individual focal points.")
        grid = self.inverse @ pose
        elements = faces @ grid[:3, :3].T + grid[:3, 3]
        commands = foci.reshape(-1, 3) @ grid[:3, :3].T + grid[:3, 3]
        hits = np.zeros((len(commands), len(REGIONS)), dtype=bool)
        _test(elements, commands, self.cells, self.groups, np.arange(len(commands)), hits)
        return hits.reshape(*foci.shape[:2], len(REGIONS))
