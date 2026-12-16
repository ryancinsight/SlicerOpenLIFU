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
            with patch.object(slicer.util, "loadVolume", side_effect=AssertionError("GUI load")):
                nodes = load_pair(records, lambda *_: None)
            try:
                for node in nodes:
                    np.testing.assert_array_equal(slicer.util.arrayFromVolume(node), values.T)
            finally:
                for node in nodes:
                    slicer.mrmlScene.RemoveNode(node)
            before = slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLScalarVolumeNode")
            from OpenLIFULib.registered_overlay import read_registered_volume as read

            def fail_second(path, **kwargs):
                if Path(path) == paths[1]:
                    raise RuntimeError("read failed")
                return read(path, **kwargs)

            with patch("OpenLIFULib.registered_overlay.read_registered_volume", fail_second), self.assertRaises(RuntimeError):
                load_pair(records, lambda *_: None)
            self.assertEqual(before, slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLScalarVolumeNode"))

    def test_registered_active_volume_and_grid(self):
        from OpenLIFULib.registered_overlay import read_registered_volume, node_grid
        logic = slicer.app.applicationLogic()
        previous = logic.GetSelectionNode().GetActiveVolumeID()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.registered.nii.gz"
            with self.assertRaises(ValueError):
                read_registered_volume(path)
            data = np.arange(-60, 60, dtype=np.int16).reshape(4, 5, 6)
            affine = np.array([[0, -.6, 0, 5], [-.8, 0, 0, -4], [0, 0, 1.5, 12], [0, 0, 0, 1]])
            nib.save(nib.Nifti1Image(data, affine), path)
            node = read_registered_volume(path, show=True)
            try:
                self.assertEqual(logic.GetSelectionNode().GetActiveVolumeID(), node.GetID())
                # Slicer converts this left-handed file to a right-handed grid
                # by reversing K. Compare every sample at its original RAS point.
                grid = node_grid(node)[1]
                ijk = np.indices(data.shape).reshape(3, -1)
                source = np.linalg.solve(affine, grid @ np.vstack((ijk, np.ones(ijk.shape[1]))))[:3]
                indices = np.rint(source).astype(int)
                np.testing.assert_allclose(source, indices, atol=1e-5)
                self.assertTrue(((indices >= 0) & (indices < np.array(data.shape)[:, None])).all())
                self.assertEqual(len(np.unique(indices.T, axis=0)), data.size)
                np.testing.assert_array_equal(slicer.util.arrayFromVolume(node).T.ravel(), data[tuple(indices)])
            finally:
                logic.GetSelectionNode().SetActiveVolumeID(previous)
                logic.PropagateVolumeSelection()
                slicer.mrmlScene.RemoveNode(node)

    def test_ct_landmarks_are_temporary_and_phantom_only(self):
        from types import SimpleNamespace as Obj
        import qt

        from OpenLIFULib.ct_ear_review import CTEarReview
        from OpenLIFULib.ear_landmarks import EarCandidate
        from OpenLIFULib.targets import get_target_candidates

        parent = qt.QWidget()
        self.addCleanup(parent.deleteLater)
        toolbar = qt.QToolBar(parent)
        mr, ct = [slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode") for _ in range(2)]
        for node in (mr, ct):
            slicer.util.updateVolumeFromArray(node, np.zeros((12, 18, 20), dtype=np.float32))
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
        attrs = {"phantom": True}
        session = Obj(volume_node=mr, session=Obj(session=Obj(attrs=attrs)))
        viewer = Obj(session_bar=toolbar, session_pair=True, overlay_nodes=(mr, ct),
                     logic=Obj(getParameterNode=lambda: Obj(loaded_session=session)),
                     restore_review_pair=lambda: None)
        review = CTEarReview(viewer)
        review.action.setVisible(True)
        self.addCleanup(review.clear)
        left = EarCandidate(np.array([2., 6., 6.]), np.array([[1., 5., 6.]]), None)
        right = EarCandidate(np.array([12., 6., 6.]), np.array([[14., 5., 6.]]), np.array([17., 4., 6.]))
        targets = get_target_candidates()
        with patch("OpenLIFULib.ear_landmarks.find_ear_candidates", return_value=(left, right)) as find, \
                patch.object(slicer.util, "errorDisplay") as error:
            review.dialog.setAttribute(qt.Qt.WA_DontShowOnScreen, True)
            review.button.click()
            error.assert_not_called()
            find.assert_called_once()
            self.assertEqual(find.call_args.args[0].shape, (20, 18, 12))
            model = review.model
            self.assertFalse(model.GetSaveWithScene())
            self.assertFalse(review.buttons[0, 2].enabled)
            self.assertTrue(review.buttons[1, 2].enabled)
            review.buttons[1, 2].click()
            self.assertEqual(get_target_candidates(), targets)
            self.assertEqual(attrs, {"phantom": True})
            review.dialog.reject()
            self.assertFalse(model.GetScene())
            self.assertFalse(review.observers)
            review.button.click()
            self.assertIsNotNone(review.pair)
            ct.SetOrigin(5., 0., 0.)
            self.assertIsNone(review.pair)
            self.assertFalse(review.dialog.visible)
            review.button.click()
            error.assert_called_once()
            self.assertIsNone(review.model)
            ct.SetOrigin(0., 0., 0.)
            attrs["phantom"] = False
            review.button.click()
            self.assertEqual(find.call_count, 2)
            self.assertEqual(error.call_count, 2)
            self.assertFalse(review.observers)

    def test_partial_mr_ears(self):
        from OpenLIFULib.registered_overlay import load_mr_ears, read_mr_ears

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            labels = np.zeros((28, 27, 26), dtype=np.uint8)
            labels[17:24, 7:15, 0:8] = 1
            labels[2:7, 8:18, 4:16] = 2
            # Left has larger I. Bounds must include oblique voxel corners.
            affine = np.array([[-.8, .6, 0, 12], [.6, .8, 0, -5], [0, 0, -2, -7], [0, 0, 0, 1.]])

            def save(data, matrix=affine):
                image = nib.Nifti1Image(data, matrix)
                image.header.set_xyzt_units("mm")
                nib.save(image, folder / "mr_ears.nii.gz")

            save(labels)
            mr = slicer.util.loadVolume(str(folder / "mr_ears.nii.gz"), properties={"show": False})
            self.addCleanup(slicer.mrmlScene.RemoveNode, mr)
            _, bounds = read_mr_ears(folder, mr)
            np.testing.assert_allclose(bounds[0], [[-2.9, 10.1, -22], [7.5, 20.7, -6]], atol=1e-5)
            node, ids = load_mr_ears(folder, mr)
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
            self.assertFalse(node.GetSaveWithScene())
            self.assertEqual(len(ids), 2)
            self.assertTrue(node.GetSegmentation().ContainsRepresentation("Closed surface"))
            for code, sid in enumerate(ids, 1):
                actual = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, mr)
                np.testing.assert_array_equal(actual, labels.T == code)

            before = slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode")
            moved = affine.copy()
            moved[1, 3] += 1
            for values, grid in ((labels, moved), (labels[::-1], affine),
                                 (labels * 2, affine), ((labels == 2).astype(np.uint8) * 2, affine)):
                save(values, grid)
                with self.assertRaises(ValueError):
                    load_mr_ears(folder, mr)
            self.assertEqual(before, slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode"))
            np.testing.assert_array_equal(slicer.util.arrayFromVolume(mr), labels.T)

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
