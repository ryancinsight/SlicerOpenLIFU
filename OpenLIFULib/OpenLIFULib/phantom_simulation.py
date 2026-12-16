"""Validate the phantom model domain before resampling a volume or starting k-Wave."""
from dataclasses import replace
import math

import numpy as np


def prepare_phantom_protocol(protocol, array, target):
    """Keep the entire array in the grid without editing the session's saved settings.

    OpenLIFU maps the coordinates of simulation voxels through the transducer
    transform directly. This path therefore requires matching native length units.
    """
    setup = protocol.sim_setup
    if (setup.units != "mm" or setup.units != array.units or target.units != array.units or
            getattr(protocol.focal_pattern, "distance_units", array.units) != array.units):
        raise ValueError("Use matching length units (mm) for the phantom array, grid, target and focal pattern.")
    corners = np.asarray(array.get_corners(units=setup.units), dtype=float)
    if (corners.ndim != 3 or not len(corners) or corners.shape[1:] != (3, 4)
            or not np.isfinite(corners).all()):
        raise ValueError("Invalid phantom array geometry.")
    # k-Wave trims integration points outside the grid. Reserve the off-grid
    # interpolation support from kwave.utils.conversion.tol_star plus one grid cell.
    tolerance = setup.options.get("bli_tolerance", 0.05)
    if not isinstance(tolerance, (float, int)) or not 0 < tolerance < 1:
        raise ValueError("Invalid k-Wave interpolation tolerance.")
    step = setup.spacing
    padding = step * (math.ceil(1 / (math.pi * tolerance)) + 1)
    bounds = setup.get_extent().astype(float)
    if not np.isfinite(bounds).all() or not np.isfinite(step) or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid phantom simulation grid.")
    low, high = bounds.T
    add_low = np.maximum(0, np.ceil((low - corners.min(axis=(0, 2)) + padding) / step))
    add_high = np.maximum(0, np.ceil((corners.max(axis=(0, 2)) + padding - high) / step))
    if np.any(add_low) or np.any(add_high):
        # Preserve the original voxel lattice and parity of each axis.
        add_high += (add_low + add_high) % 2
        low -= step * add_low
        high += step * add_high
        if np.prod((high - low) / step + 1) > 4 * float(np.prod(setup.get_size())):
            raise ValueError("The array needs a much larger grid. Review phantom simulation extents first.")
        setup = replace(setup, x_extent=tuple(bounds[0]), y_extent=tuple(bounds[1]), z_extent=tuple(bounds[2]))
        protocol = replace(protocol, sim_setup=setup)

    foci = protocol.focal_pattern.get_targets(target)
    if not foci:
        raise ValueError("The focal pattern has no focus positions.")
    for index, focus in enumerate(foci, 1):
        point = np.asarray(focus.get_position(units=setup.units))
        if point.shape != (3,) or not np.isfinite(point).all() or not ((low <= point) & (point <= high)).all():
            raise ValueError(f"Focus {index} is invalid or outside the phantom grid. Check the fit and extents.")
    return protocol
