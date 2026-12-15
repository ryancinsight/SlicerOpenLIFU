"""Synthetic Slicer checks for overlay selection and preview isolation."""
from types import SimpleNamespace
import unittest

import numpy as np
import qt
import slicer

from OpenLIFULib.overlay_preview import OverlayPreview, overlay_points
from OpenLIFULib.targets import get_target_candidates


class OverlayPreviewTest(unittest.TestCase):
    def setUp(self):
        def add(kind):
            node = slicer.mrmlScene.AddNewNodeByClass(kind)
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
            return node

        mr, ct = [add("vtkMRMLScalarVolumeNode") for _ in range(2)]
        full = np.ones((5, 8, 11), dtype=np.uint8)
        for node in (mr, ct):
            slicer.util.updateVolumeFromArray(node, full)
        seg = add("vtkMRMLSegmentationNode")
        seg.CreateDefaultDisplayNodes()
        ids = []
        inner = full.copy()
        inner[:, :, 3:] = 0
        for name, values in (("Inner", inner), ("Outer", full)):
            sid = seg.GetSegmentation().AddEmptySegment("", name)
            slicer.util.updateSegmentBinaryLabelmapFromArray(values, seg, sid, mr)
            ids.append(sid)
        self.params = SimpleNamespace(loaded_session=SimpleNamespace(volume_node=mr))
        self.viewer = SimpleNamespace(
            logic=SimpleNamespace(getParameterNode=lambda: self.params),
            overlay_nodes=(mr, ct), draft_node=seg, draft_ids=ids,
            session_pair=True, draft_folder=True, session_bar=qt.QToolBar(),
            session_checks=[qt.QCheckBox(), qt.QCheckBox()], restore_review_pair=lambda: None)

    def test_regions_and_validation(self):
        for region in range(3):
            ras = overlay_points(self.viewer, region, 9)
            self.assertEqual(ras.shape, (9, 3))
            if region == 0:
                self.assertTrue((ras[:, 0] < 3).all())
            if region == 2:
                self.assertTrue((ras[:, 0] >= 3).all())
        mr, ct = self.viewer.overlay_nodes
        outer = slicer.util.arrayFromSegmentBinaryLabelmap(self.viewer.draft_node, self.viewer.draft_ids[1], mr)
        self.assertTrue(outer.all())
        ct.SetOrigin(1, 0, 0)
        with self.assertRaises(ValueError):
            overlay_points(self.viewer, 0, 5)
        ct.SetOrigin(0, 0, 0)
        self.params.loaded_session = None
        with self.assertRaises(ValueError):
            overlay_points(self.viewer, 0, 5)

    def test_temporary_model_is_never_a_target(self):
        parent = qt.QWidget()
        qt.QVBoxLayout(parent)
        self.addCleanup(parent.deleteLater)
        preview = OverlayPreview(parent, self.viewer)
        self.addCleanup(preview.cleanup)
        before = get_target_candidates()
        preview.count.setValue(1)
        preview.preview.click()
        self.assertIsNotNone(preview.model, preview.status.text)
        self.assertFalse(preview.model.GetSaveWithScene())
        self.assertEqual(get_target_candidates(), before)
        model = preview.model
        preview.count.setValue(2)
        self.assertIsNone(model.GetScene())
        self.assertIsNone(preview.points)
        preview.preview.click()
        self.assertIsNotNone(preview.points)
        self.viewer.draft_node.Modified()
        self.assertIsNone(preview.points)
