"""Geometric placement inside a binary image. No acoustic field model."""
from numbers import Integral, Real

import numpy as np

# Limit both temporary arrays and the number of individual MRML nodes per batch.
MAX_POINTS = 64
MAX_VOXELS = 2_000_000


def _validate_grid(mask_kji, ijk_to_ras, count):
    matrix = np.asarray(ijk_to_ras, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[3], [0, 0, 0, 1])
            or np.linalg.matrix_rank(matrix[:3, :3]) != 3):
        raise ValueError("Invalid image geometry.")
    mask = np.asarray(mask_kji)
    if (mask.ndim != 3 or not mask.size or mask.dtype.kind not in "biu"
            or mask.min() < 0 or mask.max() > 1):
        raise ValueError("Choose a binary 3D overlay.")
    size = np.count_nonzero(mask)
    if size < count:
        raise ValueError(f"Only {size} occupied voxels in this overlay. Choose fewer points or another overlay.")
    if size > MAX_VOXELS:
        raise ValueError("This overlay is too large for interactive distribution.")
    return matrix


def distribute_points(mask_kji, ijk_to_ras, count):
    """Return distinct RAS voxel centres, with approximately equal mask volume per point.

    Recursively partition along the longest physical image axis. Within each
    partition, choose an occupied voxel nearest its centroid, even for a
    concave or disconnected mask. Small components may share a partition.
    """
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= MAX_POINTS:
        raise ValueError(f"Choose between 1 and {MAX_POINTS} points.")
    count = int(count)
    matrix = _validate_grid(mask_kji, ijk_to_ras, count)
    mask = np.asarray(mask_kji)
    axes = matrix[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    points = []

    def partition(ijk, n):
        if n == 1:
            delta = (ijk - ijk.mean(axis=0)) @ axes.T
            nearest = np.argmin(np.einsum("ij,ij->i", delta, delta))
            points.append(ijk[nearest])
            return
        axis = np.argmax(np.ptp(ijk, axis=0) * spacing)
        ordered = ijk[np.argsort(ijk[:, axis], kind="stable")]
        left = n // 2
        split = len(ordered) * left // n
        partition(ordered[:split], left)
        partition(ordered[split:], n - left)

    partition(np.argwhere(mask)[:, ::-1], count)
    return np.asarray(points) @ axes.T + matrix[:3, 3]


# The grid is evaluated before creating any scene objects. Reject oversized
# proposals as a whole so an incomplete batch cannot look like a full fill.
MAX_AUTO_POINTS = 1024
MAX_GRID_CELLS = 2_000_000


def ellipsoid_fill(mask_kji, ijk_to_ras, diameters_ras, overlap_percent):
    """Estimate a grid of ellipsoids covering the selected voxel centres.

    Diameters are full widths along the RAS axes in mm. Overlap is the linear
    fraction shared by neighbouring diameters on a grid axis. Boundary repairs
    are off-grid. Return the centres and the number of off-grid additions.
    This is a discrete geometric estimate, not a minimum or a field simulation.
    """
    from scipy.spatial import cKDTree

    matrix = _validate_grid(mask_kji, ijk_to_ras, 1)
    mask = np.asarray(mask_kji)
    widths = np.asarray(diameters_ras, dtype=float)
    if widths.shape != (3,) or not np.isfinite(widths).all() or (widths <= 0).any():
        raise ValueError("Enter three positive spot diameters in mm.")
    if (isinstance(overlap_percent, bool) or not isinstance(overlap_percent, Real)
            or not 0 <= overlap_percent < 100):
        raise ValueError("Overlap must be at least 0% and less than 100%.")
    step = widths * (1 - float(overlap_percent) / 100)
    # Work relative to the image origin, in physical RAS directions even on
    # oblique grids. Only the final list of points needs the translation.
    axes = matrix[:3, :3]
    voxels = np.argwhere(mask)[:, ::-1] @ axes.T
    low = voxels.min(axis=0)
    span = voxels.max(axis=0) - low
    # One diameter covers the outer ends, each additional spot adds one pitch.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        counts = 1 + np.ceil(np.maximum(span - widths, 0) / step - 1e-10)
    if not np.isfinite(counts).all() or counts.prod() > MAX_GRID_CELLS:
        raise ValueError("The proposed grid is too large. Check spot dimensions and overlap.")
    counts = counts.astype(int)
    start = low + (span - (counts - 1) * step) / 2
    inverse = np.linalg.inv(axes)
    limit = f"More than {MAX_AUTO_POINTS} points required. No partial preview was created."

    # Test lattice centres against the original voxel cells without resampling.
    batches = []
    total = 0
    for first in range(0, int(counts.prod()), 65536):
        flat = np.arange(first, min(first + 65536, counts.prod()))
        grid = np.column_stack(np.unravel_index(flat, counts)) * step + start
        # Disambiguate exact voxel faces before the RAS round trip. Otherwise
        # adding the origin can flip the nearest voxel to an empty neighbour.
        ijk = grid @ inverse.T
        faces = np.abs(ijk - np.rint(ijk)) > 0.5 - 1e-8
        grid += (faces * np.sign(np.rint(ijk) - ijk) * 1e-8) @ axes.T
        grid = (grid + matrix[:3, 3]) - matrix[:3, 3]
        kji = np.rint(grid @ inverse.T).astype(np.int64)[:, ::-1]
        valid = ((kji >= 0) & (kji < mask.shape)).all(axis=1)
        selected = grid[valid][mask[tuple(kji[valid].T)] != 0]
        total += len(selected)
        if total > MAX_AUTO_POINTS:
            raise ValueError(limit)
        batches.append(selected)
    grid = np.concatenate(batches)

    # Scale each ellipsoid to a unit ball. Check every occupied voxel centre
    # against its closest grid point, without a voxels-by-targets distance array.
    radii = widths / 2
    voxels /= radii
    if len(grid):
        distance = cKDTree(grid / radii).query(voxels)[0]
    else:
        distance = np.full(len(voxels), np.inf)
    outside = distance > 1 + 1e-10
    remaining, distance = voxels[outside], distance[outside]
    repairs = []
    while len(remaining):
        if total + len(repairs) >= MAX_AUTO_POINTS:
            raise ValueError(limit)
        # Start at the largest gap. Move to a nearby occupied centre towards
        # the middle of the gap while still covering the starting voxel.
        seed = remaining[np.argmax(distance)]
        delta = remaining - seed
        group = remaining[np.einsum("ij,ij->i", delta, delta) <= 1]
        offset = group - group.mean(axis=0)
        centre = group[np.argmin(np.einsum("ij,ij->i", offset, offset))]
        repairs.append(centre.copy() * radii)
        delta = remaining - centre
        distance = np.minimum(distance, np.sqrt(np.einsum("ij,ij->i", delta, delta)))
        outside = distance > 1 + 1e-10
        remaining, distance = remaining[outside], distance[outside]

    points = np.vstack((grid, np.asarray(repairs).reshape(-1, 3))) + matrix[:3, 3]
    return points, len(repairs)
