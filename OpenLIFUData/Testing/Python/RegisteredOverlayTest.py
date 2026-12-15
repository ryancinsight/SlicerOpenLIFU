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
