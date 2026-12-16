"""Exercise placement state transitions without a running view or a real database."""
from contextlib import nullcontext
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import vtk

from OpenLIFULib import placement_tool as module
from OpenLIFULib.placement_region import Fill, PlacementRegion


class PlacementToolTest(unittest.TestCase):
    def setUp(self):
        t = self.tool = module.PlacementTool.__new__(module.PlacementTool)
        t.planning = MagicMock()
        t.job = None
        t.manual, t.clear_button, t.rebuild_actions = {}, MagicMock(), []
        t.direct, t.auto, t.step, t.controls, t.move = (MagicMock() for _ in range(5))
        t.save = MagicMock(enabled=False)
        t.save.setEnabled.side_effect = lambda value: setattr(t.save, "enabled", value)
        t.status, t.readout, t.open = MagicMock(), MagicMock(), MagicMock()
        t.paint, t.check = MagicMock(), MagicMock()
        t.paint.isActive.return_value = False
        t.drag = MagicMock(dragging=False)
        t.solid = MagicMock()
        t.solid.overlaps.return_value = False
        t.transform = vtk.vtkTransform()
        t.body = vtk.vtkTransformPolyDataFilter()
        t.body.SetTransform(t.transform)
        self.cube = vtk.vtkCubeSource()
        t.body.SetInputConnection(self.cube.GetOutputPort())
        t.models = {name: MagicMock() for name in ("Array", "Inside", "Outside", "Envelope", "Spots")}
        t.pose = None
        t.water = False
        t.screen = Obj(radius=1.)
        t.options = Obj(steering_limits=[[-30, 30], [-30, 30], [-50, 50]],
                        transducer_steering_center_distance=60, units="mm")
        t.radius, t.near, t.far = Obj(value=10.), Obj(value=30.), Obj(value=110.)
        t.widths, t.overlap = [Obj(value=x) for x in (8., 8., 11.25)], Obj(value=60.)
        self.grid = np.eye(4)
        self.grid[2, 3] = 60
        self.mask = np.ones((3, 4, 20), dtype=np.uint8)
        t.region = PlacementRegion(self.mask, self.grid)
        t.choice = Obj(currentIndex=1)
        t.region_index = 1

    def reset_fixture(self):
        t = self.tool
        t.volume = None
        t.available = lambda: True
        t.viewer, t.overlay, t.coverage = MagicMock(), MagicMock(), MagicMock()
        t.start, t.shortcut = MagicMock(), MagicMock()
        t.viewer.logic.subject.id = "phantom"
        scene = MagicMock()
        app = MagicMock(mrmlScene=scene)
        node, fit = MagicMock(), MagicMock()
        node.GetScene.return_value = scene
        node.GetName.return_value = "target"
        fit.GetAttribute.side_effect = {"VF:targetID": "target", "VF:approvalStatus": "0"}.get
        session = t.coverage.action_session.return_value
        session.target_nodes = [node]
        session.get_session_id.return_value = "one"
        source = session.session.session
        source.subject_id = "phantom"
        source.attrs = {module.SIZES: {"target": [1]*3}, module.PLACEMENT: {"region": "Expansion",
                        "overlap_percent": 60, "covered_in_range_voxels": 93}}
        for name, value in {
                "slicer": app, "get_cur_db": MagicMock(), "_check_access": MagicMock(),
                "get_target_candidates": MagicMock(return_value=[node]),
                "get_virtual_fit_result_nodes": MagicMock(return_value=[fit]),
                "get_transducer_tracking_result_nodes_in_scene": MagicMock(return_value=[]),
                "BusyCursor": nullcontext, "batch_target_updates": nullcontext}.items():
            mock = patch.object(module, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        return app, session, node, fit

    def test_bulk_removal_requires_confirmation_and_stable_inputs(self):
        app, session, node, fit = self.reset_fixture()
        app.util.confirmYesNoDisplay.return_value = False
        self.tool.clear_all()
        app.util.confirmYesNoDisplay.assert_called_once()
        app.mrmlScene.RemoveNode.assert_not_called()
        node.GetMTime.side_effect = [1, 2]
        app.util.confirmYesNoDisplay.return_value = True
        self.tool.clear_all()
        app.mrmlScene.RemoveNode.assert_not_called()
        self.assertIn("changed", app.util.errorDisplay.call_args.args[0])
        self.assertEqual(session.target_nodes, [node])

    def test_bulk_removal_preserves_foreign_marks_approvals_and_localization(self):
        app, session, node, fit = self.reset_fixture()
        module.get_target_candidates.return_value = [node, MagicMock()]
        self.tool.clear_all()
        module.get_target_candidates.return_value = [node]
        module.get_transducer_tracking_result_nodes_in_scene.return_value = [MagicMock()]
        self.tool.clear_all()
        module.get_transducer_tracking_result_nodes_in_scene.return_value = []
        fit.GetAttribute.side_effect = {"VF:targetID": "target", "VF:approvalStatus": "1"}.get
        self.tool.clear_all()
        app.util.confirmYesNoDisplay.assert_not_called()
        app.mrmlScene.RemoveNode.assert_not_called()
        self.assertEqual(app.util.errorDisplay.call_count, 3)

    def test_bulk_removal_clears_session_targets_and_fits_only_in_scene(self):
        app, session, node, fit = self.reset_fixture()
        app.util.confirmYesNoDisplay.return_value = True
        manual = MagicMock()
        manual.GetName.return_value = "manual"
        manual.GetNumberOfControlPoints.return_value = 1
        manual.GetScene.return_value = app.mrmlScene
        self.tool.manual[manual] = (session.volume_node, "one")
        module.get_target_candidates.return_value = [node, manual]
        self.tool.clear_all()
        app.util.errorDisplay.assert_not_called()
        removed = [c.args[0] for c in app.mrmlScene.RemoveNode.call_args_list]
        self.assertEqual(removed, [fit, node, manual])
        self.assertEqual(session.target_nodes, [])
        source = session.session.session
        self.assertEqual(source.virtual_fit_results, {})
        self.assertEqual(source.attrs[module.PLACEMENT], {"region": "Expansion", "overlap_percent": 60})
        self.assertNotIn(module.SIZES, source.attrs)
        self.tool.viewer.target_shapes.clear.assert_called_once()
        module.get_cur_db.return_value.write_session.assert_not_called()

    def test_drag_invalidation_housing_and_recovery(self):
        t = self.tool
        t.changed(np.eye(4))
        self.assertFalse(t.save.enabled)
        t.draw()
        for key in ("Envelope", "Inside", "Outside"):
            mesh = t.models[key].SetAndObservePolyData.call_args.args[0]
            self.assertGreater(mesh.GetNumberOfPoints(), 0)
        t.check_housing()
        self.assertTrue(t.save.enabled)
        t.solid.overlaps.return_value = True
        t.changed(np.eye(4))
        t.draw()
        t.check_housing()
        self.assertFalse(t.save.enabled)
        self.assertIn("Housing", t.status.setText.call_args.args[0])
        t.near.value = 120
        t.schedule()
        t.draw()
        self.assertIn("depth", t.status.setText.call_args.args[0])
        t.near.value = 30
        t.solid.overlaps.return_value = False
        t.schedule()
        t.draw()
        t.check_housing()
        self.assertTrue(t.save.enabled)
        t.failed("Miss")
        self.assertIsNone(t.pose)
        self.assertFalse(t.save.enabled)
        t.models["Envelope"].GetDisplayNode().SetVisibility.assert_called_with(False)

    def test_pressure_contour_controls_filter_and_mesh_together(self):
        from OpenLIFULib.pressure_envelope import PressureEnvelope
        t = self.tool
        t.water = True
        t.pressure = Obj(value=.8)
        t.options.steering_limits = [[-50, 50], [-50, 50], [-60, 40]]
        box = ((-50, 50), (-50, 50), (0, 100))
        x, y, z = np.ogrid[-50:51, -50:51, 12:101]
        p = np.maximum(0., 1.-.02*abs(x)-.01*abs(y)-.01*abs(z-60)).astype(np.float32)
        t.water_limits = PressureEnvelope("test", .8, box, 4, p)
        t.changed(np.eye(4))
        t.draw()
        t.check_housing()
        self.assertTrue(t.save.enabled)
        self.assertIn("0.4 MPa", t.readout.setText.call_args.args[0])
        first = t.models["Envelope"].SetAndObservePolyData.call_args.args[0].GetBounds()
        t.pressure.value = .4
        t.schedule()
        self.assertFalse(t.save.enabled)
        t.draw()
        second = t.models["Envelope"].SetAndObservePolyData.call_args.args[0].GetBounds()
        self.assertGreater(second[1], first[1])
        self.assertIn("100.0%", t.readout.setText.call_args.args[0])
        self.assertEqual(t.limits().metadata()["pressure_MPa"], .4)

    def test_failed_start_restores_fit_panel(self):
        t = self.tool
        t.coverage, t.viewer, t.overlay, t.box = (MagicMock() for _ in range(4))
        t.viewer.session_checks = []
        t.volume, t.layout_manager, t.drag, t.hidden, t.models = None, None, None, [], {}
        t.start, t.shortcut = MagicMock(), MagicMock()
        t.coverage.water = False
        t.geometry, t.pressure, t.help_text = MagicMock(), MagicMock(), MagicMock()
        t.available = lambda: True
        panel = t.planning.ui.virtualfitCollapsible
        panel.enabled, panel.collapsed = True, False
        with patch.object(module, "slicer") as app, patch.object(module, "get_cur_db"), \
                patch.object(module, "BusyCursor", nullcontext), patch.object(
                    t, "load_region", side_effect=ValueError("Invalid mask")):
            app.mrmlScene.IsClosing.return_value = False
            app.app.layoutManager.return_value.threeDViewCount = 1
            t.coverage.action_session.return_value.session.session.attrs = {}
            t.begin()
            self.assertIn("Invalid mask", app.util.errorDisplay.call_args.args[0])
        self.assertIsNone(t.volume)
        self.assertFalse(panel.collapsed)
        panel.setEnabled.assert_called_with(True)
        t.planning.updateWorkflowControls.assert_called_once()

    def test_placement_guidance_keeps_original_and_saved_fit_separate(self):
        t = self.tool
        t.volume, t.saved = object(), None
        self.assertIn("Save placement", t.workflow_hint())
        t.saved = Obj(id="new")
        self.assertIn("Open the last saved fit", t.workflow_hint())
        t.volume = None
        self.assertIsNone(t.workflow_hint())

    def test_changed_source_or_mask_blocks_writes(self):
        t = self.tool
        t.volume = object()
        t.viewer = Obj(logic=Obj(subject=Obj(id="subject")))
        t.db = MagicMock()
        t.available = lambda: True
        t.key, t.sample = "same", t.region.points[:1]
        session = Obj(session=Obj(session=Obj(subject_id="subject")), volume_node=t.volume)
        t.coverage = Obj(action_session=lambda: session)
        with patch.object(module, "get_cur_db", return_value=t.db), \
                patch.object(module, "source_key", return_value="new") as key, \
                patch.object(module, "overlay_grid", return_value=(self.mask, self.grid)):
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                t.checked_source()
            key.return_value = t.key
            self.mask[0, 0, 0] = 0
            with self.assertRaisesRegex(ValueError, "overlay changed"):
                t.checked_source()
            t.db.write_session.assert_not_called()

    def test_only_explicit_save_uses_screened_intersection(self):
        t = self.tool
        source = object()
        t.db = object()
        t.checked_source = lambda: source
        t.changed(np.eye(4))
        t.draw()
        t.check_housing()
        fill = Fill(np.array([[0., 0., 60.]]), 4, 240, 100, 83)
        with patch.object(module, "BusyCursor", nullcontext), \
                patch.object(t.region, "distribute", return_value=fill) as distribute, \
                patch.object(module, "save_placement", return_value=Obj(id="new")) as save:
            t.drag.dragging = True
            t.populate()
            save.assert_not_called()
            t.drag.dragging = False
            t.populate()
            t.populate()
            distribute.assert_called_once()
            save.assert_called_once()
            self.assertIs(save.call_args.args[3], fill)
            self.assertEqual(save.call_args.args[4:7], (1, [8., 8., 11.25], 60.))
            self.assertIn("83.0%", t.status.setText.call_args.args[0])
            t.open.show.assert_called_once()

    def test_open_rechecks_session_after_confirmation(self):
        t = self.tool
        t.volume, t.db = object(), MagicMock()
        t.saved = Obj(id="new", subject_id="subject", name="Saved", volume_id="mr",
                      transducer_id="model", protocol_id="protocol",
                      attrs={module.PLACEMENT: {"source_session": "old"}})
        t.db.load_session.return_value = t.saved
        t.viewer = MagicMock()
        t.viewer.logic.subject.id = "subject"
        session = MagicMock(volume_node=t.volume)
        session.get_subject_id.return_value = "subject"
        session.get_session_id.return_value = "old"
        t.coverage = Obj(action_session=lambda: session)
        t.stop = MagicMock()

        def switch(*args):
            session.get_session_id.return_value = "other"
            return True

        with patch.object(module, "get_cur_db", return_value=t.db), \
                patch.object(module, "get_user_account_mode_state", return_value=False), \
                patch.object(module, "slicer") as app:
            app.util.confirmYesNoDisplay.side_effect = switch
            t.open_saved()
            app.util.confirmYesNoDisplay.assert_called_once()
            self.assertIn("session changed", app.util.errorDisplay.call_args.args[0])
            t.stop.assert_not_called()
            t.viewer.logic.load_session.assert_not_called()

    def start_search(self, t):
        t.water, t.stand, t.surface = True, np.eye(4), object()
        t.checked_source, t.limits = MagicMock(), MagicMock(return_value="water")
        t.pose = np.eye(4)
        t.move.checked = True
        def run():
            yield "Progress"
            return "result"
        with patch.object(module, "optimize", return_value=run()):
            t.toggle_search()
        self.assertFalse(t.drag.enabled)
        t.advance()
        self.assertEqual(t.status.setText.call_args.args, ("Progress",))

    def test_search_cancel_restores_inputs_without_writes(self):
        t = self.tool
        self.start_search(t)
        t.show_result = MagicMock()
        with patch.object(module, "save_placement") as save:
            t.populate()
            t.toggle_search()
            t.advance()
            save.assert_not_called()
        t.show_result.assert_not_called()
        self.assertTrue(t.drag.enabled)
        t.controls.setEnabled.assert_called_with(True)
        self.assertIsNone(t.job)

    def test_search_revalidates_source_and_inputs(self):
        t = self.tool
        self.start_search(t)
        t.show_result = MagicMock()
        t.overlap.value = 55.
        t.advance()
        t.show_result.assert_not_called()
        self.assertIn("inputs changed", t.status.setText.call_args.args[0])
        self.start_search(t)
        t.checked_source.side_effect = ValueError("Masks changed")
        t.advance()
        t.show_result.assert_not_called()
        self.assertIn("Masks changed", t.status.setText.call_args.args[0])
        self.start_search(t)
        t.advance()
        t.show_result.assert_called_once_with("result")

    def test_cancel_during_final_mask_read_cannot_apply_result(self):
        t = self.tool
        self.start_search(t)
        t.show_result = MagicMock()
        running = t.job
        observed = []
        def cancel():
            observed.append(t.job)
            t.toggle_search()
        t.checked_source.side_effect = cancel
        t.advance()
        self.assertEqual(observed, [running])
        t.show_result.assert_not_called()
        self.assertIsNone(t.job)
        self.assertTrue(t.drag.enabled)

    def test_result_preserves_exact_orientation_and_only_previews(self):
        t = self.tool
        t.stand = np.eye(4)
        t.stand[2, 3] = -3.
        t.roll = MagicMock()
        t.inputs = (1, None, (8., 8., 11.25))
        t.pose = np.eye(4)
        pose = module.contact_pose([1., 0., 3.], [0., 0., 1.], [0., 1., 0.], 42.35, t.stand)
        fill = Fill(np.array([[0., 0., 60.]]), 2, 100, 85, 74)
        with patch.object(module, "save_placement") as save:
            t.show_result(Obj(pose=pose, fill=fill, sampled=10, detailed=3, baseline=60))
            save.assert_not_called()
        roll = t.roll.setValue.call_args.args[0]
        self.assertEqual(roll, 42)
        np.testing.assert_allclose(module.contact_pose(*t.drag.move.call_args.args, roll, t.stand), pose, atol=1e-8)
        self.assertIn("74.0%", t.status.setText.call_args.args[0])

    def rebuild_fixture(self, offset=0.):
        t = self.tool
        t.viewer, t.coverage = MagicMock(), MagicMock()
        t.volume = None
        t.available = lambda: True
        t.pressure, t.overlap, t.set_pose = MagicMock(), MagicMock(), MagicMock()
        t.help_text = MagicMock(text="Model assumptions.")
        session = t.coverage.action_session.return_value
        session.get_subject_id.return_value = "phantom"
        saved = {"region": "Expansion", "pressure_MPa": .8, "response_id": "map",
                 "diameters_ras_mm": [8., 8., 11.25], "overlap_percent": 60.}
        db = MagicMock()
        db.load_session.return_value = Obj(subject_id="phantom", attrs={module.PLACEMENT: saved},
                                           array_transform=Obj(units="mm", matrix=np.diag([-1., -1., 1., 1.])))
        def begin():
            t.db, t.volume = db, session.volume_node
            t.pose = np.eye(4)
            t.pose[1, 3] = offset
        t.begin = begin
        t.limits = lambda: Obj(key="map")
        t.stop = MagicMock()
        with patch.object(module, "get_cur_db", return_value=db), patch.object(module, "slicer") as app:
            t.rebuild()
        db.write_session.assert_not_called()
        self.assertEqual(saved["overlap_percent"], 60.)
        return app

    def test_rebuild_uses_saved_pose_and_preserves_source(self):
        t = self.tool
        app = self.rebuild_fixture()
        app.util.errorDisplay.assert_not_called()
        t.move.setChecked.assert_called_with(False)
        t.pressure.setValue.assert_called_with(.8)
        t.overlap.setValue.assert_called_with(50.)
        np.testing.assert_array_equal(t.set_pose.call_args.args[0], np.eye(4))

    def test_rebuild_rejects_fallback_pose(self):
        t = self.tool
        app = self.rebuild_fixture(2.)
        t.stop.assert_called_once()
        self.assertIn("saved skin contact", app.util.errorDisplay.call_args.args[0])
        t.set_pose.assert_not_called()

    def test_protocol_access_matches_data(self):
        protocol = Obj(allowed_roles=["operator"])
        with patch.object(module, "get_user_account_mode_state", return_value=True), \
                patch.object(module, "get_current_user", return_value=Obj(roles=["viewer"])) as user:
            with self.assertRaises(PermissionError):
                module._check_access(protocol)
            for role in ("admin", "operator"):
                user.return_value.roles = [role]
                module._check_access(protocol)
