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


def review_mask_folder(mr_path):
    """Keep derived masks outside the database, keyed to the exact reference file."""
    import hashlib

    root = Path(slicer.app.slicerHome) / "Profile" / "ReviewMasks"
    if not root.is_dir():
        return None
    with Path(mr_path).open("rb") as stream:
        folder = root / hashlib.file_digest(stream, "sha256").hexdigest()
    return folder if folder.is_dir() else None


def read_draft_mask(path, reference):
    import nibabel as nib

    image = nib.load(str(path))
    if image.header.get_xyzt_units()[0] != "mm" or not (
        image.header["sform_code"] or image.header["qform_code"]
    ):
        raise ValueError("Draft mask requires an explicit transform in millimetres.")
    check_grid(*node_grid(reference), image.shape, image.affine)
    values = np.asarray(image.dataobj)
    if values.dtype.kind not in "ui" or values.min() != 0 or values.max() != 1:
        raise ValueError("Expected a nonempty binary draft mask.")
    return np.ascontiguousarray(values.T, dtype=np.uint8)


def load_draft_segments(folder, mr):
    """Show the two saved masks without changing the source volumes or creating targets."""
    inner = read_draft_mask(folder / "lesion.nii.gz", mr)
    outer = read_draft_mask(folder / "expanded.nii.gz", mr)
    if np.any(inner > outer):
        raise ValueError("The expanded mask does not contain the original contour.")
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Draft contours (review only)")
    try:
        node.SetSaveWithScene(False)
        node.SetReferenceImageGeometryParameterFromVolumeNode(mr)
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        display.SetVisibility3D(False)
        display.SetOpacity2DFill(0.15)
        display.SetOpacity2DOutline(1.0)
        ids = []
        for name, color, mask in (
            ("Draft contour", (1.0, 0.52, 0.05), inner),
            ("Draft expansion", (0.0, 0.92, 1.0), outer),
        ):
            sid = node.GetSegmentation().AddEmptySegment("", name, color)
            slicer.util.updateSegmentBinaryLabelmapFromArray(mask, node, sid, mr)
            ids.append(sid)
        display.SetSegmentOpacity2DFill(ids[1], 0.0)
        return node, ids
    except Exception:
        slicer.mrmlScene.RemoveNode(node)
        raise


def overlap_reference(parent):
    """Illustrate idealized overlap in a separate dialog with no scene or device links."""
    import qt

    dialog = qt.QDialog(parent)
    dialog.setWindowTitle("FWHM size reference")
    layout = qt.QVBoxLayout(dialog)
    layout.addWidget(qt.QLabel("Single 155 kHz reference at 50 mm focus"))
    layout.addWidget(qt.QLabel("Axial 34 mm   /   Transverse 8 mm   /   Idealized ellipsoids"))
    scene = qt.QGraphicsScene(dialog)
    scene.setSceneRect(0, 0, 420, 198)
    view = qt.QGraphicsView(scene)
    view.setFixedSize(430, 208)
    view.setBackgroundBrush(qt.QBrush(qt.QColor("#122133")))
    layout.addWidget(view)
    label = qt.QLabel()
    layout.addWidget(label)
    slider = qt.QSlider(qt.Qt.Horizontal)
    slider.setObjectName("referenceOverlap")
    slider.setRange(0, 100)
    layout.addWidget(slider)
    note = qt.QLabel("Overlap is measured along one transverse diameter. The shaded shapes "
                     "are a scale illustration only. They do not predict the dual-array field, "
                     "exposure, or coverage in this phantom.")
    note.setWordWrap(True)
    note.setFixedWidth(420)
    layout.addWidget(note)
    layout.addWidget(qt.QLabel("Openwater ER-00015 Rev A, Table 3"))
    close = qt.QPushButton("Close")
    close.clicked.connect(dialog.close)
    layout.addWidget(close)

    def draw(percent):
        scene.clear()
        # Uniform scale in both directions. Keep the two FWHM diameters fixed.
        width, height = 340, 80
        offset = (1 - percent / 100) * height / 2
        for side, color in ((-1, "#48cae4"), (1, "#ffb35b")):
            pen = qt.QPen(qt.QColor(color))
            pen.setWidth(2)
            fill = qt.QColor(color)
            fill.setAlpha(105)
            scene.addEllipse(40, 59 + side * offset, width, height, pen, qt.QBrush(fill))
        label.setText(f"Linear overlap   {percent}%   (FWHM stays at half maximum)")

    slider.valueChanged.connect(draw)
    slider.setValue(60)
    return dialog
