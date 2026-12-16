"""Landmark-seeded, partial ear masks for geometric phantom review on native CT."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi


def _connected(mask, seeds, name):
    components, _ = ndi.label(mask, structure=np.ones((3, 3, 3)))
    selected = np.unique(components[seeds])
    selected = selected[selected != 0]
    if not len(selected):
        raise ValueError(f"Missing CT support at the {name} landmark.")
    return np.isin(components, selected)


def _scalp(ct, affine, origin, basis):
    """Estimate the medial attachment from the bulk head profile on a 1 mm grid."""
    offsets = np.array([0., -50., -52.])
    transform = np.linalg.inv(affine)
    grid = ndi.affine_transform(
        ct, transform[:3, :3] @ basis,
        offset=transform[:3, :3] @ (origin + basis @ offsets) + transform[:3, 3],
        output_shape=(76, 101, 105), order=1, output=np.float32, cval=-1024.)
    # Thin folds lose support at this scale. Keep the contiguous head mass.
    mass = ndi.gaussian_filter((grid > -375).astype("f"), 6, mode="nearest")
    below = mass < .51
    depth = np.where(below.any(axis=0), below.argmax(axis=0), mass.shape[0] - 1)
    return ndi.gaussian_filter(depth.astype(float), 3), offsets


def _side(ct, affine, ear, axis):
    front = np.cross([0, 0, 1], axis)
    front /= np.linalg.norm(front)
    basis = np.column_stack((axis, front, np.cross(axis, front)))
    outer = (ear.outer - ear.inner) @ basis
    canal = (ear.canal - ear.inner) @ basis
    if np.any(np.diff(canal[:, 0]) <= 0):
        raise ValueError("Invalid canal landmark order.")
    # Restrict work to a physical neighbourhood, independent of scan storage order.
    corners = np.array(list(product((-10, 75), (-48, 48), (-51, 51))))
    inv = np.linalg.inv(affine)
    index = (ear.inner + corners @ basis.T) @ inv[:3, :3].T + inv[:3, 3]
    lo = np.maximum(0, np.floor(index.min(axis=0)).astype(int))
    hi = np.minimum(ct.shape, np.ceil(index.max(axis=0)).astype(int) + 1)
    if np.any(hi <= lo) or np.prod(hi - lo) > 22_000_000:
        raise ValueError("Unsupported ear crop.")
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    roi = ct[region]
    origin = affine[:3, :3] @ lo + affine[:3, 3] - ear.inner
    ijk = np.ogrid[tuple(slice(0, n) for n in roi.shape)]

    def coordinate(direction):
        weights = direction @ affine[:3, :3]
        return sum(np.float32(w) * i.astype("f") for w, i in zip(weights, ijk)) + np.float32(direction @ origin)

    x, y, z = (coordinate(direction) for direction in basis.T)
    depth, offsets = _scalp(ct, affine, ear.inner, basis)
    surface = ndi.map_coordinates(depth, [y - offsets[1], z - offsets[2]], order=1, mode="nearest")
    # Start at the detected fold. Include the adjacent root, limiting spread
    # onto the cheek or scalp when the acquisition is cropped.
    mid = (outer + canal[-1]) / 2
    limit = ((y - mid[1]) / 26)**2 + ((z - mid[2]) / 38)**2 <= 1
    base = np.maximum(outer[0] - 20., surface - 1.5)
    pinna = (roi > -375) & (roi < 450) & limit & (x >= base) & (x <= outer[0] + 20)
    seeds = (x - outer[0])**2 + (y - outer[1])**2 + (z - outer[2])**2 < 3**2
    pinna = _connected(pinna, seeds, "outer fold")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if pinna.sum() * np.prod(spacing) < 100:
        raise ValueError("Insufficient outer-ear tissue for a paired mask.")

    # Seed in the measured canal. Allow limited continuation toward its
    # lateral opening, constrained by the CT air/tissue interface.
    u = np.interp(x, canal[:, 0], canal[:, 1])
    v = np.interp(x, canal[:, 0], canal[:, 2])
    radial = (y - u)**2 + (z - v)**2
    measured = (x >= canal[0, 0] - 1.) & (x <= canal[-1, 0] + 1.)
    tube = (x >= canal[0, 0] - 2.) & (x <= np.minimum(canal[-1, 0] + 16., surface))
    channel = _connected(tube & (radial < 6.5**2) & (roi < -350) & (roi > -1024),
                         measured & (radial < 1.5**2), "canal")
    # This is a local cavity candidate, not a delineation of the cochlea.
    distance = x*x + y*y + z*z
    cavity = _connected((roi > -250) & (roi < 900) & (distance < 7.5**2),
                        distance < 2**2, "inner region")
    return region, pinna | channel | cavity


def segment_ears(ct, affine, pair):
    """Label visible CT candidates 1 (left) and 2 (right) in native IJK."""
    ct, affine = np.asarray(ct), np.asarray(affine, dtype=float)
    if (ct.ndim != 3 or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or np.linalg.matrix_rank(affine) != 4 or len(pair) != 2):
        raise ValueError("Need a CT grid and two ear candidates.")
    if any(ear.outer is None for ear in pair):
        raise ValueError("Both outer folds must be detected before segmentation.")
    for ear in pair:
        if (ear.canal.ndim != 2 or ear.canal.shape[1] != 3 or len(ear.canal) < 2
                or not np.isfinite(np.vstack((ear.inner, ear.outer, ear.canal))).all()):
            raise ValueError("Invalid ear landmarks.")
    axis = pair[1].inner - pair[0].inner
    if not np.isfinite(axis).all() or axis[0] <= .83 * np.linalg.norm(axis):
        raise ValueError("Invalid ear landmark order in RAS.")
    axis = axis / np.linalg.norm(axis)
    labels = np.zeros(ct.shape, dtype=np.uint8)
    for code, (ear, direction) in enumerate(zip(pair, (-axis, axis)), 1):
        region, mask = _side(ct, affine, ear, direction)
        if labels[region][mask].any():
            raise ValueError("Overlapping left and right ear candidates.")
        labels[region][mask] = code
    return labels

def include_mr(labels, mr):
    """Take a side-preserving union. MR can add coverage where the CT is clipped."""
    if labels.shape != mr.shape or labels.ndim != 3:
        raise ValueError("Mismatched MR and CT label grids.")
    for array in (labels, mr):
        if (array.dtype.kind not in "iu" or array.min() != 0 or array.max() != 2
                or not (array == 1).any()):
            raise ValueError("Both labels are required in each mask.")
    if np.any((labels != 0) & (mr != 0) & (labels != mr)):
        raise ValueError("Contradictory MR and CT ear labels. Check registration.")
    return np.maximum(labels, mr).astype(np.uint8, copy=False)
