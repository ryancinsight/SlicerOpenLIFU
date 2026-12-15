"""Synthetic Slicer checks for overlay selection and preview isolation."""
from types import SimpleNamespace
import unittest

import numpy as np
import qt
import slicer

from OpenLIFULib.overlay_preview import OverlayPreview, append_targets, overlay_points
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
        self.session = SimpleNamespace(volume_node=mr, target_nodes=[],
                                       session=SimpleNamespace(session=SimpleNamespace(attrs={})))
        self.params = SimpleNamespace(loaded_session=self.session)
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
        preview = OverlayPreview(parent, self.viewer, None)
        self.addCleanup(preview.cleanup)
        before = get_target_candidates()
        preview.auto.setChecked(False)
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
        self.assert_surfaces(preview.model, preview.points, [8, 8, 11.25])
        self.viewer.draft_node.Modified()
        self.assertIsNone(preview.points)

    def assert_surfaces(self, model, expected, diameters):
        poly = model.GetPolyData()
        self.assertFalse(model.GetSaveWithScene())
        self.assertFalse(model.GetSelectable())
        self.assertTrue(model.GetDisplayNode().GetVisibility2D())
        xyz = np.array([poly.GetPoint(i) for i in range(poly.GetNumberOfPoints())])
        surfaces = xyz.reshape(len(expected), -1, 3)
        spans = np.broadcast_to(diameters, (len(expected), 3))
        np.testing.assert_allclose(np.ptp(surfaces, axis=1), spans, atol=1e-4)
        centres = (surfaces.min(axis=1) + surfaces.max(axis=1)) / 2
        np.testing.assert_allclose(centres, expected, atol=1e-4)
        distances = np.linalg.norm((surfaces - centres[:, None]) * 2 / diameters, axis=2)
        np.testing.assert_allclose(distances, 1, atol=1e-4)

    def test_automatic_preview(self):
        parent = qt.QWidget()
        qt.QVBoxLayout(parent)
        self.addCleanup(parent.deleteLater)
        preview = OverlayPreview(parent, self.viewer, None)
        self.addCleanup(preview.cleanup)
        self.assertTrue(preview.auto.checked)
        self.assertEqual(preview.overlap.value, 60)
        np.testing.assert_equal(preview.diameters(), [8, 8, 11.25])
        self.assertIn("4 × 4 × 5.625 mm", preview.half_lengths.text)
        before = get_target_candidates()
        preview.region.setCurrentIndex(1)
        preview.preview.click()
        self.assertIsNotNone(preview.points, preview.status.text)
        self.assertFalse(preview.add.enabled)
        self.assert_surfaces(preview.model, preview.points, preview.diameters())
        self.assert_surfaces(preview.highlight, [preview.points[preview.index.value - 1]], preview.diameters())
        preview.show_all.setChecked(False)
        self.assertFalse(preview.model.GetDisplayVisibility())
        self.assertTrue(preview.highlight.GetDisplayVisibility())
        preview.show_all.setChecked(True)
        highlight = preview.highlight
        preview.z_mm.setValue(17)
        self.assertIsNone(preview.model)
        self.assertTrue(preview.timer.isActive())
        preview.overlap.setValue(50)
        preview.x_mm.setValue(4)
        preview.y_mm.setValue(6)
        np.testing.assert_equal(preview.diameters(), [4, 6, 17])
        self.assertIn("2 × 3 × 8.5 mm", preview.half_lengths.text)
        preview.preview.click()
        self.assertFalse(preview.timer.isActive())
        self.assertIn("on grid", preview.status.text)
        self.assertIsNone(highlight.GetScene())
        self.assert_surfaces(preview.model, preview.points, [4, 6, 17])
        preview.index.setValue(len(preview.points))
        self.assert_surfaces(preview.highlight, [preview.points[-1]], [4, 6, 17])
        self.assertEqual(get_target_candidates(), before)
        preview.z_mm.setValue(12)
        preview.clear()
        self.assertFalse(preview.timer.isActive())

    def test_batch_requires_explicit_phantom_flag(self):
        before = get_target_candidates()
        points = overlay_points(self.viewer, 1, 3)
        for attrs in ({}, {"phantom": False}, {"phantom": "true"}, {"phantom": 1}):
            self.session.session.session.attrs = attrs
            with self.assertRaisesRegex(ValueError, "phantom"):
                append_targets(self.session, points, 1)
        self.assertEqual(get_target_candidates(), before)
        self.assertEqual(self.session.target_nodes, [])

    def test_batch_targets(self):
        before = get_target_candidates()
        session = self.session
        session.session.session.attrs["phantom"] = True
        points = overlay_points(self.viewer, 1, 4)
        added = append_targets(session, points, 1)
        for node in added:
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
        self.assertEqual(session.target_nodes, added)
        self.assertEqual(len(get_target_candidates()), len(before) + 4)
        for node, point in zip(added, points):
            self.assertTrue(node.GetLocked())
            self.assertEqual(node.GetMaximumNumberOfControlPoints(), 1)
            self.assertEqual(node.GetNthControlPointLabel(0), node.GetName())
            np.testing.assert_allclose(node.GetNthControlPointPositionWorld(0), point)
        self.assertEqual(append_targets(session, points, 1), [])
        self.assertEqual(session.target_nodes, added)

    def test_target_shapes_follow_session_and_edits(self):
        from OpenLIFULib.target_shapes import TargetShapes

        session = self.session
        record = session.session.session
        record.attrs["phantom"] = True
        points = overlay_points(self.viewer, 1, 2)
        nodes = append_targets(session, points, 1)
        for node in nodes:
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
        shapes = TargetShapes(self.viewer.session_bar)
        self.addCleanup(shapes.clear)
        for node in nodes:
            shapes.track(node, [8, 8, 11.25])
        shapes.redraw()
        self.assert_surfaces(shapes.model, points, [8, 8, 11.25])
        self.assertFalse(nodes[0].GetDisplayVisibility())
        shapes.toggle.setChecked(False)
        self.assertIsNone(shapes.model)
        self.assertTrue(nodes[0].GetDisplayVisibility())
        shapes.toggle.setChecked(True)
        nodes[0].SetLocked(False)
        shapes.redraw()
        self.assertTrue(nodes[0].GetDisplayVisibility())
        self.assert_surfaces(shapes.model, points[1:], [8, 8, 11.25])
        nodes[0].SetNthControlPointPosition(0, 3, 4, 5)
        nodes[0].SetLocked(True)
        self.assertTrue(shapes.timer.isActive())
        nodes[0].SetName("Renamed-spot")
        shapes.write(record, nodes)
        self.assertEqual(record.attrs[shapes.KEY]["Renamed-spot"], [8, 8, 11.25])
        shapes.restore(record, nodes)
        self.assert_surfaces(shapes.model, [[3, 4, 5], points[1]], [8, 8, 11.25])
        shapes.node_removed(nodes[0])
        shapes.redraw()
        self.assert_surfaces(shapes.model, points[1:], [8, 8, 11.25])
        shapes.write(record, nodes[1:])
        self.assertNotIn("Renamed-spot", record.attrs[shapes.KEY])
        record.attrs["phantom"] = False
        shapes.restore(record, nodes)
        self.assertIsNone(shapes.model)
        self.assertTrue(nodes[1].GetDisplayVisibility())

    def test_partial_batch_rollback(self):
        before = get_target_candidates()
        session = self.session
        session.session.session.attrs["phantom"] = True
        points = overlay_points(self.viewer, 1, 2)
        with self.assertRaises((ValueError, TypeError)):
            append_targets(session, [points[0], [1, 2, 3, 4]], 1)
        self.assertEqual(session.target_nodes, [])
        self.assertEqual(get_target_candidates(), before)
