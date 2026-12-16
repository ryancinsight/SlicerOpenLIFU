"""Draft air spaces on the registered phantom CT. Intensities must be in HU."""
import numpy as np
from scipy import ndimage as ndi


AIR_HU = -350  # Same experimental air/tissue split as the canal segmentation.


def _section(plane, close_size, inset):
    # Use only the principal tissue component as support. Disconnected table,
    # bedding and scanner borders are not a head outline.
    # Zero-valued reconstruction strips adjoining the padding can otherwise
    # bridge to the scalp and enclose exterior air along the table.
    rim, _ = ndi.label((plane <= -1024) | (plane == 0))
    edge = np.unique(np.r_[rim[0], rim[-1], rim[:, 0], rim[:, -1]])
    outer_zero = (plane == 0) & np.isin(rim, edge)
    components, count = ndi.label((plane >= AIR_HU) & ~outer_zero)
    if not count:
        return np.zeros(plane.shape, bool)
    head = components == (np.bincount(components.ravel())[1:].argmax() + 1)
    # A cut across the nasal passages may open them onto a padding plane.
    # Seal that edge for the fill only. Keep enclosed saturated air voxels.
    missing, _ = ndi.label(plane <= -1024)
    border = np.unique(np.r_[missing[0], missing[-1], missing[:, 0], missing[:, -1]])
    padding = (missing != 0) & np.isin(missing, border)
    # Only bridge a crop where the head touches the first valid pixel
    # on both sides of the gap. A full rim must not seal the outside air.
    support = head.copy()
    for tissue, missing, dest in ((head, padding, support), (head.T, padding.T, support.T)):
        for step in (1, -1):
            starts = np.logical_and.accumulate(missing[::step], axis=0).sum(axis=0)
            columns = np.flatnonzero((starts > 0) & (starts < len(tissue)))
            contact = columns[tissue[::step][starts[columns], columns]]
            if len(contact) > 1:
                between = slice(contact[0], contact[-1] + 1)
                dest[::step, between] |= np.arange(len(tissue))[:, None] < starts[between]
    filled = ndi.binary_fill_holes(support)

    def bracketed(rows):
        return np.maximum.accumulate(rows, 0) & np.maximum.accumulate(rows[::-1], 0)[::-1]

    # A narrow opening can connect a canal directly to exterior air. Close
    # on a private support mask only and inset to suppress shallow skin folds.
    closed = ndi.minimum_filter(ndi.maximum_filter(head, size=close_size, mode="constant"),
                                size=close_size, mode="constant")
    recessed = ndi.minimum_filter(closed, size=inset, mode="constant")
    inside = bracketed(head) | bracketed(head.T).T
    return (plane < AIR_HU) & ~padding & inside & (filled | recessed)


def segment_air(ct, affine):
    """Find low-attenuation cavities and recesses, including open canals.

    This is a partial geometric mask. Exterior air, scan padding and unseen
    anatomy are not modelled. The input array and its native grid are preserved.
    """
    ct, affine = np.asarray(ct), np.asarray(affine, dtype=float)
    if (ct.ndim != 3 or min(ct.shape) < 2 or ct.dtype.kind not in "ifu"
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.array_equal(affine[3], [0, 0, 0, 1])):
        raise ValueError("Invalid CT or grid for air segmentation.")
    if (not np.isfinite(ct.min()) or not np.isfinite(ct.max())
            or ct.min() > -600 or ct.max() < 400):
        raise ValueError("Air screening requires a head CT with air and bone contrast in HU.")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if spacing.min() < .05 or spacing.max() > 2:
        raise ValueError("Unsupported CT spacing for air segmentation.")
    direction = affine[:3, :3] / spacing
    axis = int(np.argmax(np.abs(direction[2])))
    if abs(direction[2, axis]) < .8 or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError("Expected a near-axial orthogonal CT grid.")
    pitch = np.delete(spacing, axis)
    close_size = 2 * np.ceil(5. / pitch).astype(int) + 1
    inset = 2 * np.ceil(1.5 / pitch).astype(int) + 1
    result = np.empty(ct.shape, dtype=np.uint8, order="F")
    for plane, dest in zip(np.moveaxis(ct, axis, 0), np.moveaxis(result, axis, 0)):
        dest[:] = _section(plane, close_size, inset)
    if not result.any():
        raise ValueError("No internal CT air detected. Check scan coverage and HU.")
    return result
