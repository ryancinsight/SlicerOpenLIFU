"""Count-based placement inside a binary image. No acoustic field model."""
from numbers import Integral

import numpy as np

# Limit both temporary arrays and the number of individual MRML nodes per batch.
MAX_POINTS = 64
MAX_VOXELS = 2_000_000


def distribute_points(mask_kji, ijk_to_ras, count):
    """Return distinct RAS voxel centres, with approximately equal mask volume per point.

    Recursively partition along the longest physical image axis. Within each
    partition, choose an occupied voxel nearest its centroid, even for a
    concave or disconnected mask. Small components may share a partition.
    """
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= MAX_POINTS:
        raise ValueError(f"Choose between 1 and {MAX_POINTS} points.")
    count = int(count)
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
