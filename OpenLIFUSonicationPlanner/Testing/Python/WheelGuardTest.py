"""Exercise UI guards without a connected device, a database, or any real solution."""
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

import qt

from OpenLIFULib.solution import SlicerOpenLIFUSolution
from OpenLIFUSonicationControl import OpenLIFUSonicationControlWidget as Control
from OpenLIFUSonicationPlanner import OpenLIFUSonicationPlannerWidget as Planner


class WheelGuardTest(unittest.TestCase):
    def test_legacy_solution_without_dev_helpers(self):
        data = Obj(delays=[[1, 2]], apodizations=[1, 1])
        wrapper = Obj(solution=Obj(solution=data))
        with patch.dict("sys.modules", {"openlifu.plan.solution": None}):
            self.assertFalse(SlicerOpenLIFUSolution.is_multi_focus(wrapper))
            data.delays = [[1, 2], [2, 1]]
            self.assertTrue(SlicerOpenLIFUSolution.is_multi_focus(wrapper))
            data.delays = None
            data.apodizations = [[1, 1], [1, 1]]
            self.assertTrue(SlicerOpenLIFUSolution.is_multi_focus(wrapper))

    def test_simulation_only_and_revocation(self):
        data = Obj(foci=[1, 2], approved=False)
        wrapper = Obj(solution=Obj(solution=data))
        wrapper.is_approved = lambda: SlicerOpenLIFUSolution.is_approved(wrapper)
        wrapper.is_multi_focus = lambda: SlicerOpenLIFUSolution.is_multi_focus(wrapper)
        params = Obj(loaded_solution=wrapper, loaded_session=True)
        ui = Obj(approveButton=qt.QPushButton(), runPushButton=qt.QPushButton(),
                 sendSonicationSolutionToDevicePushButton=qt.QPushButton())
        widget = Obj(ui=ui, workflow_controls=Obj(), logic=Mock())
        with patch("OpenLIFUSonicationPlanner.get_openlifu_data_parameter_node", return_value=params):
            Planner.updateApproveButton(widget)
            self.assertFalse(ui.approveButton.enabled)
            with self.assertRaisesRegex(ValueError, "simulation only"):
                SlicerOpenLIFUSolution.toggle_approval(wrapper)
            self.assertFalse(data.approved)
            data.approved = True
            Planner.updateApproveButton(widget)
            self.assertTrue(ui.approveButton.enabled)
            Planner.updateWorkflowControls(widget)
            self.assertFalse(widget.workflow_controls.can_proceed)
        with patch("OpenLIFUSonicationControl.get_openlifu_data_parameter_node", return_value=params):
            Control.updateSendSonicationSolutionToDevicePushButtonEnabled(widget)
            Control.updateRunEnabled(widget)
            self.assertFalse(ui.sendSonicationSolutionToDevicePushButton.enabled)
            self.assertFalse(ui.runPushButton.enabled)
            with self.assertRaisesRegex(RuntimeError, "single-focus"):
                Control.onRunClicked(widget)
            self.assertFalse(widget.logic.mock_calls)
        SlicerOpenLIFUSolution.toggle_approval(wrapper)
        self.assertFalse(data.approved)
        data.foci = [1]
        SlicerOpenLIFUSolution.toggle_approval(wrapper)
        self.assertTrue(data.approved)
