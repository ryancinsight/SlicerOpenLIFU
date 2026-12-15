"""Offline checks for the registered volume viewer in Slicer."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import slicer

from OpenLIFULib.registered_overlay import check_grid, load_pair, preflight


class RegisteredOverlayTest(unittest.TestCase):
    def test_geometry(self):
        shape = (20, 25, 30)
        affine = np.eye(4)
        check_grid(shape, affine, shape, affine.copy())
        for axis, delta in ((0, -2), (1, 0.01), (3, 2)):
            other = affine.copy()
            other[0, axis] += delta
            with self.assertRaises(ValueError):
                check_grid(shape, affine, shape, other)
        with self.assertRaises(ValueError):
            check_grid(shape, affine, shape[::-1], affine)

    def test_pair(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("mr.nii.gz", "ct.nii.gz")]
            values = np.arange(-60, 60, dtype=np.int16).reshape(4, 5, 6)
            for path in paths:
                nib.save(nib.Nifti1Image(values, np.eye(4)), path)
            with self.assertRaises(ValueError):
                preflight([paths[0], paths[0]])
            records = [{"data_abspath": path} for path in paths]
            nodes = load_pair(records, lambda *_: None)
            try:
                for node in nodes:
                    np.testing.assert_array_equal(slicer.util.arrayFromVolume(node), values.T)
            finally:
                for node in nodes:
                    slicer.mrmlScene.RemoveNode(node)
            before = slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLScalarVolumeNode")
            read = slicer.util.loadVolume

            def fail_second(path, **kwargs):
                if path == str(paths[1]):
                    raise RuntimeError("read failed")
                return read(path, **kwargs)

            with patch.object(slicer.util, "loadVolume", fail_second), self.assertRaises(RuntimeError):
                load_pair(records, lambda *_: None)
            self.assertEqual(before, slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLScalarVolumeNode"))

    def test_draft_masks(self):
        from OpenLIFULib.registered_overlay import load_draft_segments

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            values = np.zeros((8, 9, 10), dtype=np.uint8)
            values[2:4, 3:5, 4:6] = 1

            def save(name, data, affine):
                image = nib.Nifti1Image(data, affine)
                image.header.set_xyzt_units("mm")
                nib.save(image, folder / (name + ".nii.gz"))

            save("lesion", values, np.eye(4))
            mr = slicer.util.loadVolume(str(folder / "lesion.nii.gz"), properties={"show": False})
            try:
                shifted = np.eye(4)
                shifted[1, 3] = 1
                save("expanded", values, shifted)
                with self.assertRaises(ValueError):
                    load_draft_segments(folder, mr)
                save("expanded", 1 - values, np.eye(4))
                with self.assertRaises(ValueError):
                    load_draft_segments(folder, mr)
                expanded = values.copy()
                expanded[1:6, 2:7, 3:8] = 1
                save("expanded", expanded, np.eye(4))
                node, ids = load_draft_segments(folder, mr)
                try:
                    for sid, expected in zip(ids, (values, expanded)):
                        actual = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, mr)
                        np.testing.assert_array_equal(actual, expected.T)
                finally:
                    slicer.mrmlScene.RemoveNode(node)
            finally:
                slicer.mrmlScene.RemoveNode(mr)
