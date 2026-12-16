"""Synthetic Slicer tests. No subject data, fitting, approval or disk writes."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np
import qt
import slicer

from OpenLIFULib.phantom_coverage import PhantomCoverage, world_pose
from OpenLIFULib.phantom_placement import candidate_bounds, pattern_points, rank_placements
from OpenLIFULib.steering_geometry import Envelope, PatternBounds, array_points


class OffscreenEditor:
    """Run real modal editor tests without flashing dialogs on the desktop."""
    def __getattr__(self, name):
        return getattr(qt, name)

    @staticmethod
    def QDialog(parent):
        dialog = qt.QDialog(parent)
        dialog.setAttribute(qt.Qt.WA_DontShowOnScreen, True)
        return dialog


class PhantomCoverageTest(unittest.TestCase):
    def setUp(self):
        def add(kind):
            node = slicer.mrmlScene.AddNewNodeByClass(kind)
            self.addCleanup(slicer.mrmlScene.RemoveNode, node)
            return node

        def parent():
            widget = qt.QWidget()
            qt.QVBoxLayout(widget)
            self.addCleanup(widget.deleteLater)
            return widget

        self.fit, self.tracked = [add("vtkMRMLTransformNode") for _ in range(2)]
        self.volume = add("vtkMRMLScalarVolumeNode")
        self.target = add("vtkMRMLMarkupsFiducialNode")
        self.target.AddControlPoint(0, 0, 50)
        for key, value in (("targetID", self.target.GetName()), ("sessionID", "test"), ("approvalStatus", "0")):
            self.fit.SetAttribute("VF:" + key, value)
        self.fit.SetAttribute("VF:rank", "1")
        self.fit.SetAttribute("DisplayName", "Virtual Fit 1")
        self.fit.CreateDefaultDisplayNodes()
        self.addCleanup(slicer.mrmlScene.RemoveNode, self.fit.GetDisplayNode())
        self.fit.SetAttribute("isVirtualFitResult", "1")
        self.fit.SetName("Plan fixture")
        self.preview = Obj(points=np.array([[0., 0, 50], [19.5, 0, 50], [21, 0, 50]]),
                           viewer=Obj(overlay_nodes=[self.volume]))
        array = Obj(transducer=Obj(transducer=Obj(units="mm", id="fixture")))
        from openlifu.bf.focal_patterns.wheel import Wheel
        self.wheel = Wheel()
        self.session = Obj(volume_node=self.volume, target_nodes=[self.target],
                           session=Obj(session=Obj(attrs={"phantom": True})),
                           get_transducer=lambda: array, get_session_id=lambda: "test",
                           get_affiliated_photoscan_ids=lambda: ["scan"],
                           get_protocol=lambda: Obj(protocol=Obj(focal_pattern=self.wheel)))
        params = Obj(loaded_session=self.session)
        mock = patch("OpenLIFULib.phantom_coverage.get_openlifu_data_parameter_node", return_value=params)
        mock.start()
        self.addCleanup(mock.stop)
        self.inputs = {"Photoscan": Obj(id="scan"), "Volume": self.volume, "Transducer": array}
        ui = Obj(permissionsWidget1=parent(), permissionsWidget2=parent(),
                 virtualfitButton=qt.QPushButton("Run auto-fitting algorithm"), virtualFitResultsOptions=qt.QWidget())
        ui.permissionsWidget2.layout().addWidget(ui.virtualfitButton)
        ui.permissionsWidget2.layout().addWidget(ui.virtualFitResultsOptions)
        # Scope changes show these controls. Keep them inside the disposable test UI.
        target = Obj(combo_box=qt.QComboBox(ui.permissionsWidget1), label=qt.QLabel(ui.permissionsWidget1))
        inputs = {"Target": target}
        planning = Obj(ui=ui, overlay_preview=self.preview, _vf_interaction_in_progress=False,
                       algorithm_input_widget=Obj(inputs_dict=inputs, get_current_data=lambda: {"Target": self.target}))
        loc = Obj(ui=Obj(permissionsWidget=parent()), _running_wizard=False,
                  algorithm_input_widget=Obj(get_current_data=lambda: self.inputs),
                  _virtual_fit_transform_for_tracking=self.fit,
                  logic=Obj(get_transducer_tracking_result_node=lambda *args: self.tracked,
                            get_transducer_tracking_approval=lambda _: False))
        self.controller = PhantomCoverage(planning, loc)
        self.addCleanup(self.controller.clear)
        self.a, self.b = self.controller.panels

    def display(self):
        self.controller.refresh()
        self.assertEqual(self.a.status.text, self.b.status.text)
        return self.a.status.text

    def test_clear_keeps_target_controls_inside_the_fixture(self):
        self.controller.clear()
        self.assertEqual(self.session_bar().parent(), self.controller.planning.ui.permissionsWidget1)
        target = self.controller.planning.algorithm_input_widget.inputs_dict["Target"]
        for control in (target.combo_box, target.label):
            self.assertFalse(control.isWindow())
            self.assertFalse(control.isVisible())

    def test_fit_scope_separates_targets_preview_and_single_fit(self):
        c = self.controller
        ui = c.planning.ui
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, node)
        node.AddControlPoint(4, 1, 50)
        self.assertIn("/2 centres", self.display())
        self.assertEqual(c.mode, "all")
        self.assertIn("All targets (2)", c.scope.currentText)
        self.assertEqual(self.a.box.parent(), ui.permissionsWidget2)
        self.assertTrue(ui.virtualFitResultsOptions.isHidden())
        self.assertIn("all targets", ui.virtualfitButton.text)
        c.scope.setCurrentIndex(c.scope.findData("preview"))
        self.assertIn("/3 centres", self.display())
        self.assertTrue(ui.virtualfitButton.isHidden())
        c.scope.setCurrentIndex(c.scope.findData("single"))
        self.assertFalse(c.group_fit)
        self.assertFalse(ui.virtualFitResultsOptions.isHidden())
        self.assertTrue(self.a.box.isHidden())
        self.assertEqual(ui.virtualfitButton.text, "Run auto-fitting algorithm")
        c.scope.setCurrentIndex(c.scope.findData("all"))
        self.session.session.session.attrs["phantom"] = False
        self.display()
        self.assertFalse(c.group_fit)
        self.assertTrue(c.scope_row.isHidden())
        self.assertFalse(ui.virtualFitResultsOptions.isHidden())

    def test_saved_placement_opens_for_review_with_optional_refit(self):
        from OpenLIFULib.placement_session import PLACEMENT
        self.session.session.session.attrs[PLACEMENT] = {}
        c = self.controller
        c.sync_scope(self.session)
        self.assertEqual(c.mode, "single")
        ui = c.planning.ui
        self.assertFalse(ui.virtualFitResultsOptions.isHidden())
        self.assertIn("replaces", ui.virtualfitButton.text)
        c.mode = "preview"
        c.sync_scope(self.session)
        self.assertTrue(c.group_fit)

    def test_single_water_controls_and_pressure_change_clear_proposals(self):
        c = self.controller
        self.display()
        c.water = True
        c.mode = "single"
        c.sync_scope(self.session)
        self.assertFalse(self.a.box.isHidden())
        c.proposal = Obj(reference=None)
        c.use.setEnabled(True)
        c.use.show()
        self.b.pressure.setValue(.4)
        self.assertAlmostEqual(self.a.pressure.value, .4)
        self.assertIsNone(c.proposal)
        self.assertTrue(c.use.isHidden())
        self.assertFalse(c.use.enabled)

    def test_scope_removes_models_except_in_localization(self):
        c = self.controller
        c.set_active(True)
        self.display()
        self.assertIsNotNone(c.display.envelope)
        self.assertIsNotNone(c.display.outside)
        c.scope.setCurrentIndex(c.scope.findData("single"))
        self.assertIsNone(c.display.envelope)
        self.assertIsNone(c.display.outside)
        c.set_active(True, localization=True)
        self.display()
        self.assertIsNotNone(c.display.envelope)
        c.set_active(True)
        self.display()
        self.assertIsNone(c.display.envelope)

    @patch("OpenLIFULib.ear_review.qt", OffscreenEditor())
    def test_ear_editor_accepts_only_increasing_coordinates(self):
        from OpenLIFULib.ear_review import edit_bounds
        values = np.array([[[-10, -2, -5], [-5, 1, 7]], [[4, -2, -5], [10, 2, 5]]])
        clicks = []

        def check_dialog():
            dialog = qt.QApplication.activeModalWidget()
            try:
                ok = dialog.findChildren("QDialogButtonBox")[0].button(qt.QDialogButtonBox.Ok)
                ok.click()
                clicks.append(dialog.isVisible())
                for field, value in zip(dialog.findChildren("QLineEdit"), values.ravel()):
                    field.setText(str(value))
                ok.click()
            finally:
                if dialog.isVisible():
                    dialog.reject()

        qt.QTimer.singleShot(100, check_dialog)
        result = edit_bounds(self.controller.ears.edit, None)
        self.assertEqual(clicks, [True])
        np.testing.assert_array_equal(result, values)

    @patch("OpenLIFULib.ear_review.qt", OffscreenEditor())
    def test_mr_button_expands_only_and_requires_accept(self):
        from OpenLIFULib.ear_review import edit_bounds

        boxes = np.array([[[-10., -2, -5], [-5, 1, 7]], [[4, -2, -5], [10, 2, 5]]])
        draft = np.array([[[-9., -2.11, -4], [-6, 1.01, 6]], [[3.99, -1, -3], [9, 1, 6.03]]])
        expected = [[[-10, -2.2, -5], [-5, 1.1, 7]], [[3.9, -2, -5], [10, 2, 6.1]]]
        original = boxes.copy()

        def click(accept):
            dialog = qt.QApplication.activeModalWidget()
            try:
                button = next(b for b in dialog.findChildren("QPushButton") if b.text.startswith("Extend"))
                button.click()
                box = dialog.findChildren("QDialogButtonBox")[0]
                box.button(qt.QDialogButtonBox.Ok if accept else qt.QDialogButtonBox.Cancel).click()
            finally:
                if dialog.isVisible():
                    dialog.reject()

        source = ("test", self.volume)
        with patch("OpenLIFULib.ear_review.read_mr_ears", return_value=(None, draft)) as read:
            qt.QTimer.singleShot(50, lambda: click(False))
            self.assertIsNone(edit_bounds(self.controller.ears.edit, boxes, mr_source=source))
            read.assert_called_once_with(*source)
            qt.QTimer.singleShot(50, lambda: click(True))
            result = edit_bounds(self.controller.ears.edit, boxes, mr_source=source)
            np.testing.assert_array_equal(result, expected)
            read.side_effect = ValueError("Misaligned draft")
            qt.QTimer.singleShot(50, lambda: click(True))
            unchanged = edit_bounds(self.controller.ears.edit, boxes, mr_source=source)
            np.testing.assert_array_equal(unchanged, original)
        np.testing.assert_array_equal(boxes, original)

    def test_invalid_ear_boxes_can_be_repaired(self):
        from OpenLIFULib.ear_screen import KEY
        c = self.controller
        self.session.session.session.attrs[KEY] = {"left": []}
        with patch.object(c, "action_session", return_value=self.session), patch(
                "OpenLIFULib.ear_review.edit_bounds", return_value=None) as editor:
            c.ears.change()
            editor.assert_called_once_with(c.ears.edit, None, True, None)
        self.assertEqual(self.session.session.session.attrs[KEY], {"left": []})

    def test_ear_overlay_visibility_and_cleanup(self):
        from OpenLIFULib.ear_screen import KEY
        ears = self.controller.ears
        boxes = {"left": [[-12, -4, -3], [-7, 5, 8]], "right": [[6, -4, -3], [13, 5, 8]]}
        self.session.session.session.attrs[KEY] = boxes
        ears.refresh(self.session, True)
        model = ears.model
        self.assertFalse(model.GetSaveWithScene())
        self.assertFalse(model.GetSelectable())
        np.testing.assert_allclose(model.GetPolyData().GetBounds(), [-12, 13, -4, 5, -3, 8])
        ears.toggles[1].setChecked(False)
        ears.refresh(self.session, True)
        self.assertIsNone(model.GetScene())
        self.assertFalse(ears.toggles[0].checked)
        self.assertEqual(self.session.session.session.attrs[KEY], boxes)
        ears.toggles[0].setChecked(True)
        ears.refresh(self.session, True)
        self.controller.set_active(False)
        self.assertIsNone(ears.model)

    def test_shape_overlay_and_saved_exclusions(self):
        from OpenLIFULib.ear_screen import KEY, SHAPES, EarVoxels, exclusions

        c = self.controller
        ears = c.ears
        labels = np.zeros((12, 4, 8), np.uint8)
        labels[:3, 1, 2] = 1
        labels[-2:, 3, 4] = 2
        affine = np.array([[0, -2, 0, 5], [1, 0, 0, -4], [0, 0, 3, 2], [0, 0, 0, 1]])
        shapes = EarVoxels(labels, affine)
        viewer = self.preview.viewer
        viewer.ct_ears = Obj(build_shapes=lambda s: (shapes, "CT+MR:test"))
        attrs = self.session.session.session.attrs
        attrs[KEY] = {"left": [[-10, -4, -3], [-7, 5, 8]], "right": [[6, -4, -3], [13, 5, 8]]}
        ears.refresh(self.session, True)
        old = ears.model
        with patch.object(c, "action_session", return_value=self.session), patch.object(c, "refresh"), patch(
                "OpenLIFULib.ear_review.get_openlifu_data_parameter_node", return_value=Obj()):
            ears.segment_button.click()
        self.assertNotIn(KEY, attrs)
        self.assertEqual(attrs[SHAPES], "CT+MR:test")
        with patch("OpenLIFULib.ear_screen._ct_ear_review", return_value=viewer.ct_ears):
            ears.refresh(self.session, True)
            self.assertIsNone(old.GetScene())
            self.assertFalse(ears.model.GetSelectable())
            np.testing.assert_allclose(ears.model.GetPolyData().GetBounds(), [-2, 4, -4.5, 7.5, 6.5, 15.5])
            ears.toggles[1].setChecked(False)
            ears.refresh(self.session, True)
            self.assertIsNone(ears.model)
            self.assertIs(exclusions(self.session), shapes)
            attrs[SHAPES] = "CT:changed"
            with self.assertRaisesRegex(ValueError, "could not be reproduced"):
                exclusions(self.session)

    def test_automatic_no_pass_visibility_and_failure(self):
        from OpenLIFULib.ear_screen import (KEY, AirVoxels, OrbitalVoxels, registered_regions)

        attrs = self.session.session.session.attrs
        attrs[KEY] = {"left": [[-12, -4, -3], [-7, 5, 8]], "right": [[6, -4, -3], [13, 5, 8]]}
        self.assertEqual(registered_regions(self.session), (None, None))
        attrs["review_ct_id"] = "test-ct"
        labels = np.zeros((10, 3, 6), np.uint8)
        labels[1, 1, 2], labels[8, 1, 4] = 1, 2
        air = AirVoxels(np.minimum(labels, 1), np.eye(4))
        orbits = OrbitalVoxels(labels, np.eye(4), [0, 1, 0])
        from OpenLIFULib.phantom_coverage import blocked_centres
        text, blocked = blocked_centres(air, np.array([[1, 1, 2]]), [self.target], ("air",))
        self.assertTrue(blocked)
        self.assertIn(self.target.GetName(), text)
        self.assertIn("#2", blocked_centres(air, np.array([[0, 0, 0], [1, 1, 2]]), [], ("air",))[0])
        review = Obj(build_regions=lambda session: (air, orbits))
        ears = self.controller.ears
        # Real scene observers need the original module lookup during model updates.
        lookup = slicer.util.getModuleWidget
        with patch("OpenLIFULib.ear_screen._ct_ear_review", return_value=review):
            ears.refresh(self.session, True)
            self.assertIs(slicer.util.getModuleWidget, lookup)
            self.assertTrue(ears.air.model.GetScene() and ears.orbits.model.GetScene())
            ears.air.buttons[1].setChecked(False)
            ears.refresh(self.session, True)
            self.assertIsNone(ears.air.model)
            self.assertFalse(ears.air.buttons[0].checked)
            self.assertTrue(ears.orbits.model.GetScene())
            self.assertEqual(registered_regions(self.session), (air, orbits))
            review.build_regions = lambda session: (None, None)
            with self.assertRaisesRegex(ValueError, "Missing CT"):
                ears.refresh(self.session, True)
            self.assertIsNone(ears.orbits.model)
            attrs["phantom"] = False
            self.assertEqual(registered_regions(self.session), (None, None))

    def session_bar(self):
        return qt.QToolBar(self.controller.planning.ui.permissionsWidget1)

    def test_no_pass_cache_tracks_pair_revisions(self):
        from OpenLIFULib.ct_ear_review import CTEarReview

        ct = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, ct)
        for node in (self.volume, ct):
            slicer.util.updateVolumeFromArray(node, np.zeros((5, 3, 8), np.int16))
        viewer = Obj(overlay_nodes=(self.volume, ct), session_bar=self.session_bar(),
                     session_pair=True, draft_folder=None)
        review = CTEarReview(viewer)
        labels = np.zeros((8, 3, 5), np.uint8)
        labels[0, 0, 0], labels[-1, -1, -1] = 1, 2
        with patch("OpenLIFULib.ear_landmarks.find_ear_candidates"), patch(
                "OpenLIFULib.orbit_regions.segment_orbits", return_value=(labels, [0, 1, 0])), patch(
                "OpenLIFULib.ct_air.segment_air", return_value=np.minimum(labels, 1)) as air:
            regions = review.build_regions(self.session)
            self.assertIs(review.build_regions(self.session), regions)
            air.assert_called_once()
            self.volume.GetImageData().Modified()
            self.assertIsNot(review.build_regions(self.session), regions)
            air.side_effect = ValueError("bad volume")
            ct.GetImageData().Modified()
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "bad volume"):
                    review.build_regions(self.session)
            self.assertEqual(air.call_count, 3)
            ct.SetOrigin(15, 0, 0)
            with self.assertRaisesRegex(ValueError, "Grid corners"):
                review.build_regions(self.session)

    def test_no_pass_grid_recovers_after_transform_removed(self):
        from OpenLIFULib.ct_ear_review import CTEarReview
        from OpenLIFULib.ear_screen import KEY

        ct = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, ct)
        for node in (self.volume, ct):
            slicer.util.updateVolumeFromArray(node, np.zeros((5, 3, 8), np.int16))
        viewer = self.preview.viewer
        viewer.session_bar = self.session_bar()
        viewer.overlay_nodes, viewer.session_pair = (self.volume, ct), True
        viewer.ct_ears = CTEarReview(viewer)
        attrs = self.session.session.session.attrs
        attrs["review_ct_id"] = "test-ct"
        attrs[KEY] = {"left": [[-12, -4, -3], [-7, 5, 8]], "right": [[6, -4, -3], [13, 5, 8]]}
        labels = np.zeros((8, 3, 5), np.uint8)
        labels[0, 0, 0], labels[-1, -1, -1] = 1, 2
        c = self.controller
        c.set_active(True, localization=True)
        with patch("OpenLIFULib.ear_screen._ct_ear_review", return_value=viewer.ct_ears), patch.object(
                c, "report", return_value="ready"), patch("OpenLIFULib.ear_landmarks.find_ear_candidates"), patch(
                "OpenLIFULib.orbit_regions.segment_orbits", return_value=(labels, [0, 1, 0])), patch(
                "OpenLIFULib.ct_air.segment_air", return_value=np.minimum(labels, 1)):
            ct.SetAndObserveTransformNodeID(self.tracked.GetID())
            self.assertIn("Coverage unavailable", self.display())
            self.assertIsNone(c.ears.orbits.model)
            c.timer.stop()
            ct.SetAndObserveTransformNodeID(None)
            self.assertTrue(c.timer.isActive())
            self.assertEqual(self.display(), "ready")
            self.assertIsNotNone(c.ears.orbits.model)

    def test_single_screen_uses_selected_pattern_and_blocks_air(self):
        from OpenLIFULib.ear_screen import AirVoxels
        from OpenLIFULib.phantom_placement import single_fit_inputs
        args = (self.session, self.volume, self.target, self.session.get_transducer(), self.session.get_protocol())
        self.assertEqual(single_fit_inputs(*args), (None, None))
        self.session.session.session.attrs["review_ct_id"] = "ct"
        affine = np.eye(4)
        affine[2, 3] = 50
        air = AirVoxels(np.ones((1, 1, 1), np.uint8), affine)
        with patch("OpenLIFULib.phantom_placement.session_screen",
                   return_value=Obj(air=air, orbits=air, shapes=None)) as screen:
            with self.assertRaisesRegex(ValueError, "inside CT air"):
                single_fit_inputs(*args)
            self.assertIs(screen.call_args.kwargs["wrapper"], args[-2])
            self.assertIs(screen.call_args.kwargs["protocol"], args[-1])
        self.target.SetAndObserveTransformNodeID(self.tracked.GetID())
        with self.assertRaisesRegex(ValueError, "untransformed"):
            single_fit_inputs(*args)

    def test_single_ranking_converts_lps_and_filters_before_truncating(self):
        from OpenLIFULib.ear_screen import EarScreen
        from OpenLIFULib.phantom_placement import filter_single_fits
        screen = EarScreen(np.array([[[-12, -1, -3], [-8, 1, -1]], [[80, 80, 80], [90, 90, 90]]]),
                           [[-3, -3, -5], [3, 3, 0]], [[-1, -1, 0], [1, 1, 0]], [[0, 0, 50]], 1.)
        poses = [np.eye(4) for _ in range(3)]
        for x, pose in zip([10., -10., -15.], poses):
            pose[0, 3] = x
        kept = filter_single_fits(poses, screen, 1)
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0], poses[1])
        with self.assertRaisesRegex(ValueError, "No sampled pose"):
            filter_single_fits(poses[:1], screen, 1)

    def test_single_rejection_precedes_clearing_existing_fits(self):
        import OpenLIFUPrePlanning as module
        from dataclasses import dataclass
        from unittest.mock import Mock

        @dataclass
        class Options:
            top_n_candidates: int = 2

        transducer = self.session.get_transducer()
        transducer.transducer.transducer.get_standoff_transform_in_units = lambda units: np.eye(4)
        protocol = Obj(protocol=Obj(virtual_fit_options=Options()))
        logic = Mock()
        method = module.OpenLIFUPrePlanningLogic.virtual_fit
        rejected = Mock()
        rejected.filter_poses.side_effect = ValueError("No sampled pose")
        for current in ("initial", "changed"):
            with patch.object(module, "get_openlifu_data_parameter_node", return_value=Obj(
                    loaded_session=self.session)), patch.object(module, "get_skin_segmentation", return_value=Mock()), patch.object(
                    module, "single_fit_inputs", side_effect=[("initial", rejected), (current, rejected)]), patch.object(
                    module, "openlifu_lz", return_value=Obj(run_virtual_fit=Mock(return_value=[np.eye(4)]))) as api:
                with self.assertRaisesRegex(ValueError, "No sampled pose|inputs changed"):
                    method(logic, protocol, transducer, self.volume, self.target, None, False)
                self.assertEqual(api.return_value.run_virtual_fit.call_args.kwargs["options"].top_n_candidates, 10000)
                self.assertEqual(protocol.protocol.virtual_fit_options.top_n_candidates, 2)
                logic.clear_virtual_fit_results.assert_not_called()

        selections = {"Volume": self.volume, "Target": self.target,
                      "Transducer": transducer, "Protocol": protocol}
        with patch.object(module, "get_openlifu_data_parameter_node", return_value=Obj(
                loaded_session=self.session)), patch.object(module, "get_skin_segmentation", return_value=Mock()), patch.object(
                module, "single_fit_inputs", return_value=("initial", rejected)), patch.object(
                module, "openlifu_lz", return_value=Obj(run_virtual_fit=Mock(return_value=[np.eye(4)]))):
            with self.assertRaisesRegex(ValueError, "selections changed"):
                method(logic, protocol, transducer, self.volume, self.target, None, False,
                       live_selection=lambda: {**selections, "Target": None})

            def renamed():
                self.target.SetName("changed while fitting")
                return selections

            with self.assertRaisesRegex(ValueError, "inputs changed"):
                method(logic, protocol, transducer, self.volume, self.target, None, False, live_selection=renamed)
            logic.clear_virtual_fit_results.assert_not_called()

    def test_shape_regeneration_and_marker_independence(self):
        from OpenLIFULib.ct_ear_review import CTEarReview

        ct = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, ct)
        for node in (self.volume, ct):
            slicer.util.updateVolumeFromArray(node, np.zeros((8, 4, 12), np.int16))
        viewer = Obj(overlay_nodes=(self.volume, ct), session_bar=self.session_bar(),
                     session_pair=True, draft_folder=None)
        review = CTEarReview(viewer)
        labels = np.zeros((12, 4, 8), np.uint8)
        labels[0, 0, 0], labels[-1, -1, -1] = 1, 2
        with patch("OpenLIFULib.ear_landmarks.find_ear_candidates") as detect, patch(
                "OpenLIFULib.ear_segmentation.segment_ears", return_value=labels) as segment:
            review.pair, review.key = ("left", "right"), review._inputs(self.session)[2]
            shapes, signature = review.build_shapes(self.session)
            detect.assert_not_called()
            self.assertEqual(segment.call_args.args[2], review.pair)
            review.clear()
            self.assertIs(review.build_shapes(self.session)[0], shapes)
            ct.GetImageData().Modified()
            self.assertEqual(review.build_shapes(self.session)[1], signature)
            detect.assert_called_once()
            ct.SetAndObserveTransformNodeID(self.tracked.GetID())
            with self.assertRaises(ValueError):
                review.build_shapes(self.session)

    def test_before_after_and_limit_edits(self):
        pose = np.eye(4)
        pose[0, 3] = -3
        slicer.util.updateTransformMatrixFromArray(self.tracked, pose)
        text = self.display()
        self.assertIn("2/3 centres", text)
        self.assertIn("1/3 full patterns", text)
        self.assertIn("1/3 centres", text)
        self.assertIn("lost 1", text)
        self.assertIn("3.00 mm", text)
        self.assertIn("unapproved", text)
        self.b.spins[0].setValue(26)
        self.assertEqual(self.a.spins[0].value, 26)
        self.assertIn("3/3 full patterns", self.display())
        self.a.spins[1].setValue(120)
        self.assertIn("unavailable", self.display())
        self.assertNotIn("/3 centres", self.a.status.text)
        self.controller.edit(None)
        self.assertIn("2/3 centres", self.display())
        self.assertEqual(self.fit.GetAttribute("VF:approvalStatus"), "0")

    def test_required_limits_follow_selected_pose_and_wheel(self):
        self.controller.set_active(True)
        tracked = np.eye(4)
        tracked[0, 3] = -3
        slicer.util.updateTransformMatrixFromArray(self.tracked, tracked)
        initial = self.controller.limits()
        text = self.display()
        self.assertEqual(text.count("All 15 foci need"), 2)
        self.assertEqual(self.controller.limits(), initial)
        self.assertGreater(self.controller.required["Planned"].radius, 21)
        self.assertGreater(self.controller.required["Localized"].radius, 24)
        self.assertLess(self.controller.required["Planned"].near, 50)
        self.assertGreater(self.controller.required["Planned"].far, 50)
        self.b.preview_limits.click()
        self.assertEqual(self.controller.limits(), self.controller.required["Localized"])
        self.assertIn("3/3 full patterns", self.b.status.text)
        self.wheel.num_spokes = 6
        self.wheel.spoke_radius = 3
        self.assertIn("All 21 foci need", self.display())
        self.assertGreater(self.controller.required["Localized"].radius, self.controller.limits().radius)
        self.a.choice.setCurrentIndex(self.a.choice.findText("Planned"))
        self.a.preview_limits.click()
        self.assertEqual(self.controller.limits(), self.controller.required["Planned"])
        self.controller.edit(None)
        self.assertEqual(self.controller.limits(), initial)
        self.wheel.distance_units = "cm"
        self.assertIn("Pattern unavailable", self.display())
        self.assertFalse(self.controller.required)
        self.assertTrue(self.a.preview_limits.isHidden())

    def test_rotation_refresh_and_session_isolation(self):
        self.display()
        self.controller.timer.stop()
        slicer.util.updateTransformMatrixFromArray(self.tracked, np.diag([-1., 1, -1, 1]))
        self.assertTrue(self.controller.timer.isActive())
        text = self.display()
        self.assertIn("0/3 centres", text)
        self.assertIn("Axis tilt 180.00", text)
        self.inputs["Photoscan"] = Obj(id="other")
        self.assertNotIn("Axis tilt", self.display())
        self.preview.points = None
        self.assertIn("1/1 centres", self.display())
        self.target.SetNthControlPointPosition(0, 30, 0, 50)
        self.assertTrue(self.controller.timer.isActive())
        self.assertIn("0/1 centres", self.display())
        self.fit.SetAttribute("VF:sessionID", "other")
        self.assertNotIn("0/1 centres", self.display())
        self.session.session.session.attrs["phantom"] = False
        self.assertEqual(self.display(), "")
        self.assertFalse(self.controller.observers)

    def test_wheel_extrema_match_exhaustive_native_patterns(self):
        rng = np.random.default_rng(3)
        xyz = rng.uniform([-60, -40, 10], [20, 50, 140], size=(454, 3))
        for center, spokes, radius in ((True, 4, 1), (False, 1, 2.7), (False, 7, 0.25), (True, 3, 6)):
            self.wheel.center = center
            self.wheel.num_spokes = spokes
            self.wheel.spoke_radius = radius
            exhaustive = PatternBounds.from_foci(pattern_points(self.wheel, xyz, "mm"))
            self.assertEqual(candidate_bounds(self.wheel, xyz, "mm"), exhaustive)
        self.assertIsNone(candidate_bounds(self.wheel, xyz, "m"))

    def test_full_patterns_win_even_when_fewer_centres_fit(self):
        points = np.array([[-19.5, 0, 50.], [19.5, 0, 50.], [19.7, 0, 50.]])
        centred, shifted = np.eye(4), np.eye(4)
        shifted[0, 3] = 2
        self.wheel.spoke_radius = 1.
        self.wheel.num_spokes = 4
        self.wheel.center = True
        limits = Envelope()
        self.assertEqual(limits.best_index(points, [centred, shifted]), 0)
        choices = rank_placements(points, [centred, shifted], limits, self.wheel, "mm")
        self.assertIs(choices[0].pose, shifted)
        self.assertIn("full patterns", choices[0].name)

    def test_pattern_ranking_matches_all_native_foci(self):
        rng = np.random.default_rng(17)
        points = rng.uniform([-20, -20, 25], [20, 20, 120], size=(37, 3))
        poses = [np.eye(4) for _ in range(16)]
        for pose in poses:
            pose[:3, 3] = rng.uniform(-7, 7, size=3)
        poses.append(poses[0].copy())
        limits = Envelope()

        def score(pose):
            xyz = array_points(points, pose)
            margin = limits.margins(xyz)
            foci = pattern_points(self.wheel, xyz, "mm")
            full = (limits.margins(foci) >= 0).all(axis=1)
            return full.sum(), (margin >= 0).sum(), margin.min()

        for center, spokes, radius in ((True, 4, 1.), (False, 1, 5.), (False, 7, 2.5)):
            self.wheel.center = center
            self.wheel.num_spokes = spokes
            self.wheel.spoke_radius = radius
            choices = rank_placements(points, poses, limits, self.wheel, "mm")
            self.assertIs(choices[0].pose, max(poses, key=score))

    def test_refinement_preserves_original_grid_and_caps_work(self):
        from OpenLIFULib.phantom_placement import group_search_options
        from openlifu.virtual_fit import VirtualFitOptions
        options = VirtualFitOptions(pitch_step=5, yaw_step=5)
        refined = group_search_options(options)
        self.assertEqual((refined.pitch_step, refined.yaw_step), (2.5, 2.5))
        self.assertEqual((options.pitch_step, options.yaw_step), (5, 5))
        options.yaw_step = 0.1
        limited = group_search_options(options)
        self.assertEqual((limited.pitch_step, limited.yaw_step), (5, 0.1))

    def test_competing_minima_keep_their_own_pose_and_depth(self):
        vertical = np.eye(4)
        horizontal = np.array([[0., 0, 1, -45], [0, 1, 0, 0], [-1, 0, 0, 45], [0, 0, 0, 1]])
        behind = np.diag([-1., 1, -1, 1])
        points = np.array([[0., 0, 30], [0., 0, 60]])
        choices = rank_placements(points, [horizontal, behind, vertical], Envelope(), self.wheel, "mm")
        self.assertEqual(len(choices), 3)
        self.assertIs(choices[1].pose, vertical)
        self.assertIs(choices[2].pose, horizontal)
        for choice in choices[1:]:
            xyz = array_points(points, choice.pose)
            foci = pattern_points(self.wheel, xyz, "mm")
            self.assertEqual(choice.bounds, PatternBounds.from_foci(foci))
            self.assertTrue((choice.bounds.preview_limits().margins(foci) >= 0).all())
        self.assertEqual(len(rank_placements(points, [behind], Envelope(), self.wheel, "mm")), 1)
        self.assertEqual(len(rank_placements(points, [vertical], Envelope(), None, "mm")), 1)

    def test_blocked_map_is_transient_and_never_a_proposal(self):
        from OpenLIFULib.ear_screen import NoPassingPose
        from OpenLIFULib.phantom_placement import RejectionReview
        from OpenLIFULib.rejected_sites import Rejections
        c = self.controller
        c.set_active(True)
        self.display()
        self.assertEqual(c.mode, "preview")
        hits = np.full((3, 3), np.nan)
        hits[0] = [0, 0, 1]
        stats = Rejections(np.eye(3), np.array([1, 2, 0]), hits, 3, np.array([1]), (8, 0))
        error = NoPassingPose("No sampled pose passed")
        error.review = RejectionReview(self.preview.points.copy(), c.limits(), ("same",), stats)
        with patch.object(c, "action_session", return_value=self.session), patch(
                "OpenLIFULib.phantom_coverage.propose", side_effect=error), patch(
                "OpenLIFULib.phantom_placement.source_key", return_value=("same",)) as key:
            c.search()
            self.assertIn("No sampled pose", self.display())
            self.assertIsNone(c.proposal)
            self.assertTrue(c.use.isHidden())
            self.assertFalse(c.use.enabled)
            view = c.rejected
            self.assertEqual(view.choice.currentText, "Blocked · Preview #2")
            self.assertEqual(len(view.models), 3)
            for model in view.models:
                self.assertFalse(model.GetDisplayNode().GetVisibility2D())
                self.assertFalse(model.GetSelectable() or model.GetSaveWithScene())
                self.assertGreater(model.GetPolyData().GetNumberOfPoints(), 0)
            old = list(view.models)
            view.show.setChecked(False)
            self.display()
            self.assertFalse(view.models)
            self.assertFalse(any(m.GetScene() for m in old))
            self.assertIs(view.review, error.review)
            view.show.setChecked(True)
            self.display()
            self.assertEqual(len(view.models), 3)
            c.set_active(False)
            self.assertFalse(view.models)
            c.set_active(True)
            self.display()
            key.return_value = ("edited housing",)
            view.inspect()
            self.assertIsNone(view.review)
            self.assertFalse(view.models)
            key.return_value = ("same",)
            c.search()
            self.a.spins[0].setValue(25)
            self.display()
            self.assertIsNone(view.review)
            self.assertFalse(view.models)
            self.assertIn("inputs changed", self.a.status.text)

    def test_group_rejection_attaches_only_with_registered_masks(self):
        from openlifu import Transducer
        from openlifu.virtual_fit import VirtualFitOptions
        from OpenLIFULib.ear_screen import NoPassingPose
        from OpenLIFULib.phantom_placement import propose
        import vtk
        options = VirtualFitOptions()
        self.session.get_protocol = lambda: Obj(protocol=Obj(virtual_fit_options=options, focal_pattern=self.wheel))
        sphere = vtk.vtkSphereSource()
        sphere.Update()
        mesh = Obj(GetPolyData=sphere.GetOutput, GetParentTransformNode=lambda: None, GetID=lambda: "mesh")
        array = Transducer(units="mm")
        self.session.get_transducer = lambda: Obj(transducer=Obj(transducer=array), body_model_node=mesh)
        slicer.util.updateVolumeFromArray(self.volume, np.zeros((3, 4, 5)))

        def reject(poses):
            raise NoPassingPose("blocked")

        screen = Obj(filter_poses=reject, key=(), shapes=None, air=True, orbits=True)
        with patch("OpenLIFULib.phantom_placement.get_skin_segmentation", return_value=mesh), patch(
                "openlifu.run_virtual_fit", return_value=[np.eye(4)]), patch(
                "OpenLIFULib.phantom_placement.session_screen", return_value=screen), patch(
                "OpenLIFULib.phantom_placement.inspect_rejections") as diagnose:
            with self.assertRaises(NoPassingPose) as blocked:
                propose(self.session, self.preview.points, Envelope())
            self.assertIsNone(blocked.exception.review)
            diagnose.assert_not_called()
            screen.shapes = True
            with self.assertRaises(NoPassingPose) as blocked:
                propose(self.session, self.preview.points, Envelope())
            review = blocked.exception.review
            self.assertTrue(review.matches(self.session, self.preview.points, Envelope()))
            self.assertIs(review.result, diagnose.return_value)
            sphere.GetOutput().Modified()
            self.assertFalse(review.matches(self.session, self.preview.points, Envelope()))

    def test_reference_ui_keeps_target_identity_and_discards_after_edits(self):
        from OpenLIFULib.phantom_placement import Placement, Proposal, RejectionReview, target_keys
        from OpenLIFULib.reference_fit import Reference
        c = self.controller
        target = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, target)
        target.AddControlPoint(4, 1, 50)
        c.set_active(True)
        self.display()
        points, _, nodes = c.targets(self.session)
        pose = np.eye(4)
        review = RejectionReview(points.copy(), c.limits(), (), None, np.stack([pose]))
        result = Reference(pose.copy(), np.array([0]), 0, 0, 1, False)
        proposal = Proposal(points.copy(), [Placement("Reference", pose)], 1, c.limits(), (),
                            reference=result, target_keys=target_keys(nodes), ear_report="Reference only")
        c.rejected.review = review
        with patch.object(c, "action_session", return_value=self.session), patch(
                "OpenLIFULib.phantom_coverage.propose_reference", return_value=proposal), patch(
                "OpenLIFULib.phantom_placement.source_key", return_value=()), patch(
                "OpenLIFULib.phantom_coverage.append_fit") as add:
            c.search_reference()
            self.assertIs(c.proposal, proposal)
            self.assertIsNone(c.rejected.review)
            self.assertIn("all-target search is still blocked", self.display())
            self.assertEqual(c.use.text, "Add reference fit")
            add.assert_not_called()
            target.SetName("Renamed")
            self.display()
            self.assertIsNone(c.proposal)
            self.assertTrue(c.use.isHidden())
            add.assert_not_called()

    def test_handoff_rechecks_reference_and_rejects_stale_name(self):
        from OpenLIFULib.phantom_placement import Placement, Proposal, append_fit, target_keys
        from OpenLIFULib.reference_fit import Reference
        pose = np.eye(4)
        ref = Reference(pose.copy(), np.array([0]), 0, 0, 1, False)
        nodes = [self.target]
        props = Proposal(np.array([[0., 0., 50.]]), [Placement("Reference", pose)], 1, Envelope(), (),
                         reference=ref, target_keys=target_keys(nodes))
        self.session.get_protocol = lambda: Obj(protocol=Obj(virtual_fit_options=Obj()))
        screen = Obj(air=True, shapes=True, orbits=True)
        with patch("OpenLIFULib.phantom_placement.source_key", return_value=()), patch(
                "OpenLIFULib.phantom_placement.session_screen", return_value=screen), patch(
                "OpenLIFULib.phantom_placement.registered_phantom", return_value=True), patch(
                "OpenLIFULib.phantom_placement._housing", return_value=(None, None)), patch(
                "OpenLIFULib.phantom_placement.check_reference", side_effect=ValueError("blocked")) as check:
            with self.assertRaisesRegex(ValueError, "blocked"):
                append_fit(None, self.session, props, nodes, Envelope())
            self.target.UnsetNthControlPointPosition(0)
            self.assertEqual(self.target.GetNumberOfControlPoints(), 1)
            with self.assertRaisesRegex(ValueError, "defined, single-point"):
                append_fit(None, self.session, props, nodes, Envelope())
            self.target.SetNthControlPointPositionWorld(0, (0., 0., 50.))
            self.target.SetName("Different")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                append_fit(None, self.session, props, nodes, Envelope())
            check.assert_called_once()

    def test_group_fit_uses_median_converts_lps_and_preserves_options(self):
        from OpenLIFULib.phantom_placement import propose
        from OpenLIFULib.steering_geometry import Envelope
        from openlifu.virtual_fit import VirtualFitOptions
        from openlifu import Transducer

        options = VirtualFitOptions()
        transducer = Transducer(units="mm")
        self.session.get_protocol = lambda: Obj(protocol=Obj(virtual_fit_options=options, focal_pattern=self.wheel))
        self.session.get_transducer = lambda: Obj(transducer=Obj(transducer=transducer))
        slicer.util.updateVolumeFromArray(self.volume, np.zeros((2, 3, 4)))
        skin = Obj(GetParentTransformNode=lambda: None, GetID=lambda: "mesh",
                   GetPolyData=lambda: Obj(GetNumberOfPoints=lambda: 5, GetMTime=lambda: 1))
        second = np.eye(4)
        second[0, 3] = -10
        with patch("OpenLIFULib.phantom_placement.get_skin_segmentation", return_value=skin), \
                patch("openlifu.run_virtual_fit", return_value=[np.eye(4), second]) as fit:
            result = propose(self.session, self.preview.points, Envelope())
            self.assertEqual(result.count, 2)
            np.testing.assert_allclose(fit.call_args.kwargs["target_RAS"], [19.5, 0, 50])
            self.assertGreater(fit.call_args.kwargs["options"].top_n_candidates, options.top_n_candidates)
            self.assertEqual(options.top_n_candidates, 4)
            self.assertEqual(result.pose[0, 3], 10)
            self.assertEqual(len(result.choices), 3)
            self.display()  # Establish the session before assigning a search result.
            self.controller.proposal = result
            self.controller.list_placements()
            self.controller.set_active(True)
            self.controller.placements_box.setCurrentIndex(1)
            self.assertEqual(result.selected, 1)
            self.assertEqual(self.controller.display.key, "Proposal")
            self.assertEqual(result.choices[1].bounds.preview_limits(), self.controller.required["Proposal"])
            self.assertTrue(result.matches(self.session, self.preview.points))
            self.wheel.spoke_radius += 0.1
            self.assertFalse(result.matches(self.session, self.preview.points))
            self.wheel.spoke_radius -= 0.1
            self.assertFalse(result.matches(self.session, self.preview.points + 1))
            self.volume.SetOrigin(1, 0, 0)
            self.assertFalse(result.matches(self.session, self.preview.points))
            fit.return_value = []
            with self.assertRaises(ValueError):
                propose(self.session, self.preview.points, Envelope())

    def test_envelope_and_outside_markers_follow_pose_and_visibility(self):
        self.controller.set_active(True)
        self.display()
        view = self.controller.display
        self.assertEqual(view.key, "Localized")
        self.assertEqual(len(view.locations), 1)
        self.assertEqual(self.a.misses.count, 2)
        self.assertFalse(view.envelope.GetSaveWithScene())
        self.assertFalse(view.outside.GetSelectable())
        np.testing.assert_allclose(view.envelope.GetPolyData().GetBounds(), [-20, 20, -20, 20, 30, 110],
                                   atol=1e-5)
        turned = np.array([[0., 0, 1, 1], [0, 1, 0, -2], [-1, 0, 0, 3], [0, 0, 0, 1]])
        slicer.util.updateTransformMatrixFromArray(self.tracked, turned)
        self.display()
        np.testing.assert_allclose(view.envelope.GetPolyData().GetBounds(), [31, 111, -22, 18, -17, 23],
                                   atol=1e-5)
        self.assertEqual(len(view.locations), 3)
        self.a.choice.setCurrentIndex(self.a.choice.findText("Planned"))
        self.display()
        self.assertEqual(self.b.choice.currentText, "Planned")
        self.assertEqual(len(view.locations), 1)
        self.a.spins[0].setValue(25)
        self.display()
        self.assertIsNone(view.outside)
        model = view.envelope
        self.b.show.setChecked(False)
        self.display()
        self.assertFalse(self.a.show.checked)
        self.assertIsNone(model.GetScene())
        self.a.show.setChecked(True)
        self.display()
        self.controller.set_active(False)
        self.assertIsNone(view.envelope)

    def test_unsaved_manual_target_is_counted(self):
        self.preview.points = None
        self.assertIn("1/1 centres", self.display())
        extra = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")
        self.addCleanup(slicer.mrmlScene.RemoveNode, extra)
        extra.AddControlPoint(30, 0, 50)
        self.assertNotIn(extra, self.session.target_nodes)
        self.assertIn("1/2 centres", self.display())
        extra.SetNthControlPointPosition(0, 0, 0, 50)
        self.assertIn("2/2 centres", self.display())

    def test_invalid_transform_and_unsupported_pattern_units(self):
        slicer.util.updateTransformMatrixFromArray(self.fit, np.diag([1., 1, 2, 1]))
        with self.assertRaises(ValueError):
            world_pose(self.fit, Obj(units="mm"))
        self.assertIn("unavailable", self.display())
        self.assertIsNone(pattern_points(self.wheel, self.preview.points, "m"))
