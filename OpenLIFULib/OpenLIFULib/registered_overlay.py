"""Display-only comparison of two already registered subject volumes."""
from itertools import product
from pathlib import Path

import numpy as np
import slicer
import vtk


def check_grid(shape, affine, other_shape, other_affine):
    if len(shape) != 3 or tuple(shape) != tuple(other_shape) or min(shape) < 2:
        raise ValueError("Choose two 3D volumes with matching dimensions.")
    for matrix in (affine, other_affine):
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 4:
            raise ValueError("Invalid volume geometry.")
    corners = np.array([(*xyz, 1) for xyz in product(*[(0, n - 1) for n in shape])])
    error = np.linalg.norm((corners @ (affine - other_affine).T)[:, :3], axis=1).max()
    if error > 0.001:
        raise ValueError(f"Grid corners differ by up to {error:.3f} mm. Use registered images on the same grid.")


def preflight(paths):
    import nibabel as nib

    if paths[0].samefile(paths[1]):
        raise ValueError("Choose different MR and CT volumes.")
    grids = []
    for path in paths:
        if not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("Choose registered NIfTI volumes (.nii or .nii.gz).")
        image = nib.load(str(path))
        if not (image.header["sform_code"] or image.header["qform_code"]):
            raise ValueError("Missing NIfTI spatial transform.")
        if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError("Expected coordinates in millimetres.")
        grids.extend((image.shape, image.affine))
    check_grid(*grids)


def node_grid(node):
    image = node.GetImageData()
    if not image or image.GetNumberOfScalarComponents() != 1 or node.GetParentTransformNode():
        raise ValueError("Expected a scalar volume without a parent transform.")
    matrix = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(matrix)
    return image.GetDimensions(), slicer.util.arrayFromVTKMatrix(matrix)


def load_pair(records, assign_metadata):
    """Read just the selected pair, with no voxel processing or resampling."""
    paths = [Path(record["data_abspath"]) for record in records]
    preflight(paths)
    nodes = []
    try:
        for path, record in zip(paths, records):
            node = slicer.util.loadVolume(str(path), properties={"show": False})
            nodes.append(node)
            assign_metadata(node, record)
        mr, ct = nodes
        check_grid(*node_grid(mr), *node_grid(ct))
        display = ct.GetDisplayNode()
        display.AutoWindowLevelOff()
        display.SetWindowLevel(1800, 400)
        return mr, ct
    except Exception:
        for node in nodes:
            slicer.mrmlScene.RemoveNode(node)
        raise
