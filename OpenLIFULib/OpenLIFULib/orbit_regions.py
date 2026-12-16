"""Experimental bilateral orbital regions on paired phantom MR and CT grids."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi


def _globes(mr, ct):
    """Look for a paired dark core with a bright surrounding ring in the MR."""
    scale = np.percentile(mr, 99)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Missing MR contrast for orbital screening.")
    dark = (ndi.gaussian_filter(mr, .7) < .32 * scale) & (mr > .05 * scale)
    size = ndi.distance_transform_edt(dark)
    peaks = np.argwhere((ndi.maximum_filter(size, 9) == size) & (size > 6) & (size < 14)
                        & (ct > -130) & (ct < 120))
    if len(peaks) > 500:
        raise ValueError("Ambiguous MR contrast for orbital screening.")
    radius = np.linalg.norm(np.mgrid[-15:16, -15:16, -15:16], axis=0)
    shell = (radius > 11.5) & (radius < 14.5)
    candidates = [[], []]
    for p in peaks:
        if np.any(p < 15) or np.any(p + 15 >= mr.shape) or not 18 <= abs(p[0]-68) <= 47:
            continue
        patch = mr[tuple(slice(i-15, i+16) for i in p)]
        contrast = np.mean(patch[shell] > scale * .43)
        if contrast > .45 and np.mean(patch[radius < 7]) < .31 * scale:
            candidates[int(p[0] > 68)].append((contrast * size[tuple(p)], p))
    pairs = []
    for (ls, left), (rs, right) in product(*candidates):
        delta = right - left
        if 47 <= delta[0] <= 81 and abs(delta[1]) <= 12 and abs(delta[2]) <= 9:
            pairs.append((ls + rs, np.stack((left, right))))
    if not pairs:
        raise ValueError("Both globes require visible dark MR cores and CT support. Check the paired scans.")
    pairs.sort(key=lambda row: -row[0])
    best, centers = pairs[0]
    if any(score > .9 * best and np.max(np.linalg.norm(pts-centers, axis=1)) > 6
           for score, pts in pairs[1:]):
        raise ValueError("Ambiguous orbital landmarks. Check the paired scans.")
    return centers, scale


def _orbit(ct, mr, affine, center, basis, side, scale):
    # Bound the search from the globe back towards the medial, narrower apex.
    corners = np.array(list(product((-32, 32), (-42, 22), (-24, 24))))
    inv = np.linalg.inv(affine)
    ijk = (corners @ basis.T + center) @ inv[:3, :3].T + inv[:3, 3]
    low = np.maximum(0, np.floor(ijk.min(axis=0)).astype(int))
    high = np.minimum(ct.shape, np.ceil(ijk.max(axis=0)).astype(int) + 1)
    if np.any(high <= low):
        raise ValueError("Orbital candidate outside the image.")
    region = tuple(map(slice, low, high))
    indices = np.ogrid[region]
    def coordinate(axis):
        weights = axis @ affine[:3, :3]
        return sum(np.float32(w) * i.astype("f") for w, i in zip(weights, indices)) + np.float32(
            axis @ (affine[:3, 3] - center))
    x, y, z = (coordinate(axis) for axis in basis.T)
    depth = np.clip((-y - 8.) / 31., 0., 1.)
    wall = ((x + side * 12. * depth) / (21. - 13. * depth))**2 + (z / (19. - 12. * depth))**2
    search = (wall <= 1.) & (y >= -39.) & (y <= 19.)
    # At a cropped CT face, retain visible MR tissue. Never infer a clear
    # orbit just because the CT does not cover the anterior globe.
    hu = ct[region]
    support = ((hu > -240) & (hu < 260)) | ((hu <= -1024) & (mr[region] > .085 * scale))
    # A connected component alone may wrap around the orbital wall into
    # neighbouring tissue. Stop posterior rays at visible dense bone.
    posterior = np.nonzero(search & support & (y < -7.))
    voxels = np.array(posterior, dtype=np.float32)
    seed = (inv[:3, :3] @ center + inv[:3, 3] - low).astype("f")[:, None]
    delta = voxels - seed
    behind_bone = np.zeros(delta.shape[1], dtype=bool)
    for fraction in np.linspace(.15, 1., 42):
        behind_bone |= ndi.map_coordinates(hu, seed + fraction * delta, order=1, mode="nearest") > 400
    support[posterior] &= ~behind_bone
    labels, _ = ndi.label(search & support)
    seeds = (x*x + y*y + z*z) < 6**2
    counts = np.bincount(labels[seeds])
    if len(counts) < 2 or counts[1:].max() < .75 * seeds.sum():
        raise ValueError("Insufficient orbital tissue around an MR core.")
    mask = labels == (np.argmax(counts[1:]) + 1)
    if mask.sum() * abs(np.linalg.det(affine[:3, :3])) < 4000:
        raise ValueError("Incomplete orbital candidate.")
    return region, mask


def segment_orbits(ct, mr, affine, pair):
    """Return left/right draft masks and an anterior axis for housing projection.

    Expects the registered pair and CT landmark candidates in RAS millimetres.
    The search grid is temporary. The actual masks use native image samples.
    """
    ct, mr, affine = np.asarray(ct), np.asarray(mr), np.asarray(affine, dtype=float)
    if (ct.ndim != 3 or ct.shape != mr.shape or len(pair) != 2 or affine.shape != (4, 4)
            or not np.isfinite(affine).all() or np.linalg.matrix_rank(affine) != 4
            or not np.array_equal(affine[3], [0, 0, 0, 1])
            or any(img.dtype.kind not in "ifu" or not np.isfinite(img.min()) or not np.isfinite(img.max())
                   for img in (mr, ct))):
        raise ValueError("Invalid registered CT / MR for orbital screening.")
    origin = (pair[0].inner + pair[1].inner) / 2
    x = pair[1].inner - pair[0].inner
    width = np.linalg.norm(x)
    if not np.isfinite(width) or width <= 0 or x[0] <= .83 * width:
        raise ValueError("Invalid left/right ear landmarks for orbital screening.")
    x = x / width
    y = np.array([-x[1], x[0], 0.])
    y /= np.linalg.norm(y)
    basis = np.column_stack((x, y, np.cross(x, y)))
    offset = np.array([-68, 25, -5])
    inv = np.linalg.inv(affine)
    matrix = inv[:3, :3] @ basis
    start = inv[:3, :3] @ origin + inv[:3, 3] + matrix @ offset
    def sample(image):
        return ndi.affine_transform(image, matrix, offset=start, order=1,
                                    output_shape=(137, 105, 91), output=np.float32, cval=-1024)
    centers, scale = _globes(sample(mr), sample(ct))
    labels = np.zeros(ct.shape, np.uint8, order="F")
    for code, p in enumerate(centers, 1):
        center = basis @ (p + offset) + origin
        region, mask = _orbit(ct, mr, affine, center, basis, -1 if code == 1 else 1, scale)
        if labels[region][mask].any():
            raise ValueError("Overlapping orbital regions.")
        labels[region][mask] = code
    return labels, y
