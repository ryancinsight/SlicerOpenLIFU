"""Experimental bilateral ear landmarks for registered phantom CT review only.

The output is a set of review locations, never a segmentation or clearance test.
All distances used in the search are in mm and intensities are assumed to be HU.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi


@dataclass
class EarCandidate:
    inner: np.ndarray
    canal: np.ndarray
    outer: np.ndarray | None


def _peaks(ct, affine):
    """Find small low-attenuation spaces in dense bone with nearby air."""
    scale = np.linalg.norm(affine[:3, :3], axis=0)
    dirs = affine[:3, :3] / scale
    if (scale.min() < .05 or scale.max() > 2 or
            not np.allclose(dirs.T @ dirs, np.eye(3), atol=1e-4)):
        raise ValueError("Use a registered CT with orthogonal voxel axes and spacing at most 2 mm.")
    # Sample a private, roughly 1 mm grid including both end planes. Keep the
    # physical extent and orientation even with reversed or oblique input axes.
    last = np.asarray(ct.shape) - 1
    shape = np.rint(last * scale).astype(int) + 1
    if min(shape) < 25 or max(shape) > 600 or np.prod(shape) > 22_000_000:
        raise ValueError("Use a head CT with both temporal bones in view.")
    step = last / (shape - 1)
    grid = ndi.affine_transform(ct, np.diag(step), output_shape=tuple(shape), order=1, output=np.float32)
    # Heuristic contrast on nested neighbourhoods. Reject the volume boundary,
    # pure air and the very dense peaks of solid bone.
    score = ndi.uniform_filter(np.clip((grid - 1150) / 700, 0, 1), 9, mode="constant")
    score += 2 * ndi.uniform_filter(np.clip((grid - 1550) / 550, 0, 1), 7, mode="constant")
    score += ndi.uniform_filter((grid > 950).astype("f"), 7, mode="constant")
    air = ndi.uniform_filter((grid < -480).astype("f"), 17, mode="constant")
    valid = (grid < 490) & (grid > -210) & (air > .01) & (air < .44) & (score > .82)
    for axis in range(3):
        np.moveaxis(valid, axis, 0)[:8] = False
        np.moveaxis(valid, axis, 0)[-8:] = False
    score[~valid] = 0.
    maxima = valid & (ndi.maximum_filter(score, 11) == score)
    if np.count_nonzero(maxima) > 10000:
        raise ValueError("Too many similar CT peaks. Review the image manually.")
    peaks = np.argwhere(maxima)
    strength = score[tuple(peaks.T)]
    ras = (peaks * step) @ affine[:3, :3].T + affine[:3, 3]
    # Collapse flat maxima before limiting the search. Break ties in physical
    # coordinates so a reversed storage axis does not change the candidates.
    keep = []
    for i in np.lexsort((*ras.T, -strength)):
        if all(np.linalg.norm(ras[i] - ras[j]) > 5 for j in keep):
            keep.append(i)
            if len(keep) == 16:
                break
    return ras[keep], strength[keep]


def _section_centers(frame, offsets):
    """Find bounded air cross sections, excluding open air and crop edges."""
    labels, _ = ndi.label(frame < -520)
    area = np.bincount(labels.ravel()) * .25  # 0.5 mm in-plane samples
    centers = []
    for code, box in enumerate(ndi.find_objects(labels), 1):
        if not 12 <= area[code] <= 145 or any(s.start == 0 or s.stop == len(offsets) for s in box):
            continue
        ii, jj = np.nonzero(labels == code)
        if max(np.ptp(ii), np.ptp(jj)) > 40:
            continue
        center = np.array([offsets[ii].mean(), offsets[jj].mean()])
        # In an irregular section the centroid can lie in the wall. Keep
        # the nearest in-component sample, rejecting strongly concave blobs.
        distance = np.hypot(offsets[ii] - center[0], offsets[jj] - center[1])
        nearest = np.argmin(distance)
        if np.linalg.norm(center) < 20 and distance[nearest] <= 1.5:
            centers.append(np.array([offsets[ii[nearest]], offsets[jj[nearest]]]))
    return centers


def _trace(frames, offsets):
    """Longest continuous, gently moving series of enclosed cross sections."""
    tracks = []
    best = []
    for depth, frame in enumerate(frames, 1):
        current = []
        for center in _section_centers(frame, offsets):
            previous = max((t for t in tracks if np.linalg.norm(center - t[-1][1:]) < 2.6),
                           key=len, default=[])
            if not previous and depth > 10:
                continue
            path = previous + [np.r_[depth, center]]
            current.append(path)
            if depth >= 14 and len(path) > len(best):
                best = path
        tracks = current
    return np.array(best) if len(best) >= 11 else None


def _sample(ct, inverse, origin, basis, axes, *, outer=False):
    grid = np.stack(np.meshgrid(*axes, indexing="ij"))
    coords = inverse[:3, :3] @ (origin[:, None] + basis @ grid.reshape(3, -1)) + inverse[:3, 3:]
    samples = ndi.map_coordinates(ct, coords, order=1, output=np.float32, cval=np.nan if outer else -1024.)
    if outer:
        # An oblique ray can spend several mm crossing one padded voxel.
        # Test all source corners, before treating interpolated HU as evidence.
        lo = np.floor(coords).astype(int)
        hi = np.ceil(coords).astype(int)
        for corner in np.ndindex(2, 2, 2):
            idx = tuple(np.clip((lo, hi)[side][dim], 0, ct.shape[dim] - 1)
                        for dim, side in enumerate(corner))
            samples[ct[idx] <= -1024] = np.nan
    return samples.reshape(grid.shape[1:])


def _outer_point(ct, inverse, inner, basis, track):
    """Look for a lateral soft tissue fold separated by air, not just a fixed offset."""
    # Search near the lateral canal on a 1 mm grid. Labels from the MR,
    # target coordinates and prior ear boxes are never used.
    u, v = track[-1, 1:]
    axes = (np.arange(20, 66), np.arange(-28, 29) + u, np.arange(-28, 29) + v)
    roi = _sample(ct, inverse, inner, basis, axes, outer=True)
    # Neither cropped samples nor CT padding are evidence of an air gap.
    air = (roi > -1024) & (roi < -600)
    gap = air[2:] & air[1:-1] & air[:-2]  # gap[i] spans depths i through i+2
    tissue = (roi > -250) & (roi < 400)
    fold = tissue.copy()
    fold[:10] = False
    has_gap = np.maximum.accumulate(gap, axis=0)
    fold[10:] &= has_gap[7:-1]  # at least three air samples before this voxel
    # Suppress isolated voxels and require an extended patch.
    fold &= ndi.uniform_filter(tissue.astype("f"), size=3, mode="constant") > .55
    groups, count = ndi.label(fold, structure=np.ones((3, 3, 3)))
    if not count:
        return None
    sizes = np.bincount(groups.ravel())[1:]
    points = np.argwhere(groups == 1 + np.argmax(sizes))
    if len(points) < 100 or np.ptp(points[:, 2]) < 12:
        return None
    mids = np.median(points, axis=0)
    pos = points[np.argmin(np.linalg.norm(points - mids, axis=1))]
    return inner + basis @ np.array([axis[i] for axis, i in zip(axes, pos)])


def _canal(ct, inverse, inner, lateral):
    front = np.cross([0, 0, 1], lateral)
    front /= np.linalg.norm(front)
    basis = np.column_stack((lateral, front, np.cross(lateral, front)))
    offsets = np.arange(-24., 24.1, .5)
    # Connect missing data to open air so a clipped section fails the edge check.
    frames = _sample(ct, inverse, inner, basis, (np.arange(1, 37), offsets, offsets))
    track = _trace(frames, offsets)
    if track is None:
        return None
    return track, basis


def find_ear_candidates(ct, affine):
    """Find paired CT landmark candidates in RAS mm from an IJK volume alone."""
    ct, affine = np.asarray(ct), np.asarray(affine, dtype=float)
    if (ct.ndim != 3 or min(ct.shape) < 2 or ct.dtype.kind not in "ifu"
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1]) or np.linalg.matrix_rank(affine) != 4):
        raise ValueError("Invalid CT volume or RAS geometry.")
    if not np.isfinite(ct.min()) or not np.isfinite(ct.max()):
        raise ValueError("Invalid CT intensities.")
    peaks, scores = _peaks(ct, affine)
    inverse = np.linalg.inv(affine)
    pairs = []
    for i, j in combinations(range(len(peaks)), 2):
        left, right = sorted((peaks[i], peaks[j]), key=lambda p: p[0])
        delta = right - left
        width = np.linalg.norm(delta)
        if 52 <= width <= 100 and delta[0] > .83 * width:
            pairs.append((scores[i] + scores[j], left, right, delta / width))

    candidates = []
    for score, left, right, direction in sorted(pairs, key=lambda p: -p[0])[:8]:
        a = _canal(ct, inverse, left, -direction)
        if a is None:
            continue
        b = _canal(ct, inverse, right, direction)
        if b is None:
            continue
        # Check correspondence across the head, allowing modest asymmetry.
        ends = b[1] @ b[0][-1] - a[1] @ a[0][-1]
        if np.linalg.norm(ends - direction * (ends @ direction)) > 10:
            continue
        merit = score + .02 * min(len(a[0]), len(b[0]))
        candidates.append((merit, (left, *a), (right, *b)))
    if not candidates:
        raise ValueError("No paired CT ear landmarks with continuous canal evidence. Review both sides manually.")
    candidates.sort(key=lambda p: -p[0])
    score, left, right = candidates[0]
    for other, a, b in candidates[1:]:
        if (score - other < .1 and
                max(np.linalg.norm(left[0] - a[0]), np.linalg.norm(right[0] - b[0])) > 12):
            raise ValueError("Ambiguous ear landmarks. Review both sides manually.")

    def location(inner, track, basis):
        outer = _outer_point(ct, inverse, inner, basis, track)
        return EarCandidate(inner, track @ basis.T + inner, outer)

    return location(*left), location(*right)
