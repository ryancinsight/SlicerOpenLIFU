"""Foreground thresholding on small synthetic volumes in Dev Slicer."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import slicer

from OpenLIFULib import session_load_cache, volume_thresholding


class VolumeThresholdTest(unittest.TestCase):
    def test_failure_removes_import_and_keeps_existing_nodes(self):
        scene = slicer.mrmlScene
        existing = slicer.util.addVolumeFromArray(np.ones((3, 4, 5), dtype=np.uint8))
        self.addCleanup(scene.RemoveNode, existing)
        classes = ("vtkMRMLScalarVolumeNode", "vtkMRMLScalarVolumeDisplayNode", "vtkMRMLVolumeArchetypeStorageNode")

        def ids():
            return {node.GetID() for cls in classes for node in slicer.util.getNodesByClass(cls)}

        before = ids()
        selection = slicer.app.applicationLogic().GetSelectionNode()
        active = selection.GetActiveVolumeID()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.nii.gz"
            data = np.arange(120, dtype=np.uint8).reshape(4, 5, 6)
            nib.save(nib.Nifti1Image(data, np.eye(4)), path)
            with patch.object(session_load_cache, "foreground_mask", side_effect=RuntimeError("mask failed")):
                with self.assertRaisesRegex(RuntimeError, "mask failed"):
                    volume_thresholding.load_volume_and_threshold_background(str(path))
        self.assertEqual(ids(), before)
        self.assertEqual(selection.GetActiveVolumeID(), active)

    def test_success_selects_thresholded_volume(self):
        logic = slicer.app.applicationLogic()
        selection = logic.GetSelectionNode()
        previous = selection.GetActiveVolumeID()
        try:
            with TemporaryDirectory() as temp:
                path = Path(temp) / "volume.nii.gz"
                data = np.arange(120, dtype=np.int16).reshape(4, 5, 6)
                nib.save(nib.Nifti1Image(data, np.eye(4)), path)
                with patch.object(session_load_cache, "foreground_mask", return_value=data.T > 15):
                    node, mask = volume_thresholding.load_volume_and_threshold_background(str(path))
                self.addCleanup(slicer.mrmlScene.RemoveNode, node)
                self.assertEqual(selection.GetActiveVolumeID(), node.GetID())
                np.testing.assert_array_equal(slicer.util.arrayFromVolume(node), np.where(mask, data.T, -1))
        finally:
            selection.SetReferenceActiveVolumeID(previous)
            logic.PropagateVolumeSelection()

    def test_integer_extrema_survive_background_promotion(self):
        for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32):
            with self.subTest(dtype=dtype):
                low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
                data = np.array([low, high, 1, 2, low, high, 3, 4], dtype=dtype).reshape(2, 2, 2)
                mask = np.ones(data.shape, dtype=bool)
                mask[0, 1, 1] = False
                node = slicer.util.addVolumeFromArray(data)
                self.addCleanup(slicer.mrmlScene.RemoveNode, node)
                with patch.object(session_load_cache, "foreground_mask", return_value=mask):
                    volume_thresholding.threshold_volume_by_foreground_mask(node)
                actual = slicer.util.arrayFromVolume(node)
                self.assertEqual(actual.dtype, np.float32 if data.itemsize <= 2 else np.float64)
                np.testing.assert_array_equal(actual[mask], data[mask])
                self.assertEqual(actual[0, 1, 1], int(low) - 1)
                self.assertEqual(node.GetImageData().GetScalarRange(), (int(low) - 1, int(high)))

    def test_bad_mask_does_not_change_input(self):
        data = np.arange(120, dtype=np.uint8).reshape(4, 5, 6)
        node = slicer.util.addVolumeFromArray(data)
        self.addCleanup(slicer.mrmlScene.RemoveNode, node)
        before = node.GetImageData()
        for invalid in (None, np.zeros((3, 5, 6), dtype=bool), np.ones_like(data)):
            with patch.object(session_load_cache, "foreground_mask", return_value=invalid):
                with self.assertRaisesRegex(ValueError, "mask"):
                    volume_thresholding.threshold_volume_by_foreground_mask(node)
            self.assertIs(node.GetImageData(), before)
            np.testing.assert_array_equal(slicer.util.arrayFromVolume(node), data)
