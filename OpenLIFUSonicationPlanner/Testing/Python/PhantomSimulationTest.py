from dataclasses import replace
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from openlifu import Point, Protocol
from openlifu.bf.focal_patterns import Wheel
from openlifu.sim import SimSetup

from OpenLIFULib.phantom_simulation import (
    default_solver_mode, field_preview_protocol, field_summary, field_window_options,
    prepare_phantom_protocol, select_matching_phantom_target, solver_protocol,
)


class SolverSelectionTest(unittest.TestCase):
    def test_default_only_overrides_phantom(self):
        session = SimpleNamespace(session=SimpleNamespace(session=SimpleNamespace(attrs={})))
        self.assertEqual(default_solver_mode(None), "protocol")
        self.assertEqual(default_solver_mode(session), "protocol")
        session.session.session.attrs["phantom"] = True
        self.assertEqual(default_solver_mode(session), "auto")

    @patch.dict(os.environ, KWAVE_FORCE_CPU="0")
    @patch("openlifu.util.checkgpu.gpu_available", return_value=True)
    @patch("kwave.options.simulation_execution_options.SimulationExecutionOptions")
    @patch("subprocess.run")
    def test_auto_probes_once_and_preserves_preview(self, run, execution, available):
        protocol = Protocol()
        protocol.sim_setup.options = {"gpu": False, "preview_cycles": 32}
        path = execution.return_value.binary_path
        path.is_file.return_value = True
        selected, label = solver_protocol(protocol, "auto")
        self.assertEqual(selected.sim_setup.options, {"gpu": True, "preview_cycles": 32})
        self.assertEqual(protocol.sim_setup.options, {"gpu": False, "preview_cycles": 32})
        self.assertEqual(label, "CUDA")
        execution.assert_called_once_with(is_gpu_simulation=True)
        available.assert_called_once_with()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], [str(path), "--version"])
        self.assertTrue(run.call_args.kwargs["check"])

        for error in (subprocess.TimeoutExpired("cuda", 15), OSError(), subprocess.CalledProcessError(1, "cuda")):
            with self.subTest(error=error):
                run.side_effect = error
                selected, label = solver_protocol(protocol, "auto")
                self.assertFalse(selected.sim_setup.options["gpu"])
                self.assertIn("CPU (OMP)", label)
        path.is_file.return_value = False
        run.reset_mock()
        selected, label = solver_protocol(protocol, "auto")
        self.assertFalse(selected.sim_setup.options["gpu"])
        self.assertIn("missing", label)
        run.assert_not_called()

    @patch.dict(os.environ, KWAVE_FORCE_CPU="0")
    @patch("openlifu.util.checkgpu.gpu_available", return_value=False)
    def test_no_gpu_and_manual_modes(self, available):
        protocol = Protocol()
        protocol.sim_setup.options = {"gpu": True}
        source, label = solver_protocol(protocol, "protocol")
        self.assertIs(source, protocol)
        self.assertIsNone(label)
        cpu, label = solver_protocol(protocol, "cpu")
        self.assertFalse(cpu.sim_setup.options["gpu"])
        self.assertEqual(label, "CPU (OMP)")
        with patch.dict(os.environ, KWAVE_FORCE_CPU="1"):
            forced, label = solver_protocol(protocol, "auto")
            self.assertFalse(forced.sim_setup.options["gpu"])
            self.assertIn("KWAVE_FORCE_CPU", label)
        available.assert_not_called()
        fallback, label = solver_protocol(protocol, "auto")
        self.assertFalse(fallback.sim_setup.options["gpu"])
        self.assertIn("no NVIDIA device", label)
        self.assertTrue(protocol.sim_setup.options["gpu"])
        with self.assertRaises(ValueError):
            solver_protocol(protocol, "bad mode")


class FieldWindowTest(unittest.TestCase):
    def test_preview_is_explicit_and_private(self):
        session = SimpleNamespace(session=SimpleNamespace(session=SimpleNamespace(attrs={"phantom": True})))
        protocol = Protocol(focal_pattern=Wheel())
        protocol.pulse.duration = 100 / protocol.pulse.frequency
        self.assertEqual(field_window_options(session, protocol), (16, 32))
        self.assertEqual(field_window_options(None, protocol), ())
        self.assertEqual(field_window_options(session, Protocol()), ())
        self.assertIs(field_preview_protocol(session, protocol, None), protocol)
        with patch("openlifu.sim.run_simulation", lambda: None):
            with self.assertRaisesRegex(ValueError, "Dev Python"):
                field_preview_protocol(session, protocol, 32)
        with patch("openlifu.sim.run_simulation", lambda preview_cycles=None: None):
            short = field_preview_protocol(session, protocol, 32)
        self.assertEqual(short.sim_setup.options["preview_cycles"], 32)
        self.assertEqual(short.pulse, protocol.pulse)
        with self.assertRaisesRegex(ValueError, "phantom session"):
            field_preview_protocol(None, short, None)
        with self.assertRaisesRegex(ValueError, "phantom session"):
            field_preview_protocol(None, protocol, 16)
        single = replace(short, focal_pattern=Protocol().focal_pattern)
        with self.assertRaisesRegex(ValueError, "phantom session"):
            field_preview_protocol(session, single, None)
        with self.assertRaisesRegex(ValueError, "phantom session"):
            field_preview_protocol(session, single, 16)
        self.assertNotIn("preview_cycles", protocol.sim_setup.options)
        protocol.pulse.duration = 30 / protocol.pulse.frequency
        self.assertEqual(field_window_options(session, protocol), (16,))
        with self.assertRaises(ValueError):
            field_preview_protocol(session, protocol, 32)

    def test_sequential_wheel_summary_uses_loaded_order(self):
        solution = SimpleNamespace(simulation_result=None, sequence=SimpleNamespace(pulse_count=10),
                                   foci=Wheel().get_targets(Point(id="sample", position=[0, 0, 40])))
        summary = field_summary(solution)
        self.assertIn("one focus per pulse", summary)
        self.assertIn("(Center → 0° → 90° → 180° → 270°) × 2", summary)
        self.assertIn("maximum peak", summary)
        self.assertIn("pulse-weighted mean", summary)
        solution.foci = Wheel(center=False).get_targets(Point(position=[0, 0, 40]))
        self.assertIn("(0° → 90° → 180° → 270°) × 2 → 0° → 90°", field_summary(solution))
        solution.sequence.pulse_count = 2
        self.assertNotIn("180°", field_summary(solution))
        solution.foci = [SimpleNamespace(), SimpleNamespace()]
        self.assertIn("1 → 2", field_summary(solution))

    def test_loaded_window_not_next_selection(self):
        import xarray as xr
        ds = xr.Dataset()
        solution = SimpleNamespace(simulation_result=ds)
        self.assertIn("unknown", field_summary(solution))
        for key, values in dict(source_cycles=[16., 16.], requested_cycles=[372., 372.],
                                partial_field=[0, 1], pressure_scale_factor=[2., 3.],
                                unscaled_mainlobe_pnp_MPa=[1., 2.]).items():
            ds[key] = ("focal_point_index", values)
        self.assertIn("Short field preview", field_summary(solution))
        self.assertIn("Before scaling", field_summary(solution))
        ds.partial_field.values[:] = 0
        self.assertIn("Full source window", field_summary(solution))


class PhantomVolumeViewsTest(unittest.TestCase):
    def test_render_hooks_follow_layout_and_respect_custom_passes(self):
        import vtk
        from OpenLIFULib.phantom_simulation import PhantomVolumeViews

        connections = []
        renderers = [vtk.vtkRenderer(), vtk.vtkRenderer()]
        custom = vtk.vtkRenderStepsPass()
        renderers[1].SetPass(custom)

        def widget(i):
            collection = SimpleNamespace(GetFirstRenderer=lambda: renderers[i])
            window = SimpleNamespace(GetRenderers=lambda: collection)
            view = SimpleNamespace(renderWindow=lambda: window)
            return SimpleNamespace(threeDView=lambda: view)

        manager = SimpleNamespace(threeDViewCount=1, threeDWidget=widget,
                                  connect=lambda signal, fn: connections.append(fn),
                                  disconnect=lambda signal, fn: connections.remove(fn))
        views = PhantomVolumeViews()
        self.addCleanup(views.close)
        views.show(manager)
        views.show(manager)
        self.assertEqual(len(connections), 1)
        self.assertEqual(len(views.bindings), 1)
        manager.threeDViewCount = 2
        connections[0](1)
        self.assertEqual(len(views.bindings), 2)
        for renderer in renderers:
            renderer.InvokeEvent(vtk.vtkCommand.StartEvent)
        self.assertTrue(renderers[0].GetPass().IsA("vtkRenderStepsPass"))
        self.assertEqual(renderers[1].GetPass(), custom)
        views.close()
        self.assertFalse(connections)
        renderers[0].InvokeEvent(vtk.vtkCommand.StartEvent)
        self.assertIsNone(renderers[0].GetPass())
        self.assertEqual(renderers[1].GetPass(), custom)

        # On application teardown the last frame must still use ordered passes,
        # but the Python callback must be disconnected.
        views.show(manager)
        renderers[0].InvokeEvent(vtk.vtkCommand.StartEvent)
        views.close(unloading=True)
        self.assertTrue(renderers[0].GetPass().IsA("vtkRenderStepsPass"))
        renderers[0].SetPass(None)
        renderers[0].InvokeEvent(vtk.vtkCommand.StartEvent)
        self.assertIsNone(renderers[0].GetPass())
        self.assertFalse(connections)


class PhantomAnalysisTest(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        from OpenLIFULib.phantom_simulation import planner_analysis_table

        self.solution = SimpleNamespace(pulse=SimpleNamespace(frequency=155000), voltage=10,
                                        get_sequence_dutycycle=lambda: 1., apodizations=np.ones((5, 4)))
        self.attrs = {"phantom": True}
        self.params = SimpleNamespace(
            loaded_session=SimpleNamespace(session=SimpleNamespace(session=SimpleNamespace(attrs=self.attrs))),
            loaded_solution=SimpleNamespace(solution=SimpleNamespace(solution=self.solution)))
        self.frame = pd.DataFrame([
            dict(id="estimated_tx_temperature_rise_C", Param="TX", Value="1.0", Status="", _value=1.,
                 _value_by_focus=None, _warning=False, _error=False),
            dict(id="mainlobe_pnp_MPa", Param="PNP", Value="0.8", Status="", _value=0.8,
                 _value_by_focus=[0.8] * 5, _warning=False, _error=False)])
        self.analysis = SimpleNamespace(sequence_duration_s=10, to_table=lambda: self.frame.copy())
        self.review = lambda: planner_analysis_table(self.analysis, self.params)

    def test_temperature_outside_domain_or_missing(self):
        table = self.review()
        self.assertEqual(table.at[0, "Value"], "N/A")
        self.assertTrue(table.at[0, "_warning"])
        self.assertEqual(table.at[1, "Value"], "0.8")
        self.solution.pulse.frequency = 400000
        self.assertTrue(self.review().equals(self.frame))
        self.analysis.sequence_duration_s = 0.1
        self.assertTrue(self.review().at[0, "_warning"])
        self.analysis.sequence_duration_s = 10
        self.solution.voltage = 1
        self.assertTrue(self.review().at[0, "_warning"])
        self.solution.voltage = 10
        self.frame.at[0, "_value"] = np.nan
        self.assertTrue(self.review().at[0, "_warning"])

    def test_keep_existing_errors_and_nonphantom_table(self):
        self.frame.at[1, "_value_by_focus"][-1] = np.nan
        self.assertTrue(self.review().at[1, "_warning"])
        self.frame.at[1, "_error"] = True
        self.frame.at[1, "Status"] = "error"
        self.assertEqual(self.review().at[1, "Status"], "error")
        self.attrs["phantom"] = False
        self.assertTrue(self.review().equals(self.frame))


class PhantomHandoffTest(unittest.TestCase):
    def setUp(self):
        self.attrs = {"phantom": True}
        self.fit_attrs = {"isVirtualFitResult": "1", "VF:sessionID": "example", "VF:targetID": "middle"}
        self.fit = SimpleNamespace(GetAttribute=self.fit_attrs.get, GetParentTransformNode=lambda: None)
        transform = SimpleNamespace(GetAttribute=lambda key: "vf", GetParentTransformNode=lambda: None,
                                    GetScene=lambda: SimpleNamespace(GetNodeByID=lambda key: self.fit))
        self.array = SimpleNamespace(transform_node=transform, is_matching_transform=lambda fit: fit is self.fit)
        self.targets = [SimpleNamespace(GetName=lambda name=name: name) for name in ("first", "middle")]
        self.session = SimpleNamespace(session=SimpleNamespace(session=SimpleNamespace(attrs=self.attrs)),
                                       transducer_is_valid=lambda: True, get_transducer=lambda: self.array,
                                       get_session_id=lambda: "example",
                                       target_nodes=self.targets.copy())
        self.params = SimpleNamespace(loaded_session=self.session, loaded_solution=None)
        self.selected = []
        self.combo = SimpleNamespace(itemData=self.targets.__getitem__, count=2, setCurrentIndex=self.selected.append)

    def test_new_fit_selects_anchor_once_and_preserves_manual_change(self):
        seen = select_matching_phantom_target(self.params, self.combo, None)
        self.assertEqual(self.selected, [1])
        self.combo.setCurrentIndex(0)
        self.assertEqual(select_matching_phantom_target(self.params, self.combo, seen), seen)
        self.assertEqual(self.selected, [1, 0])

    def test_unloaded_array_and_missing_transform_leave_selection_unchanged(self):
        self.session.transducer_is_valid = lambda: False
        self.session.get_transducer = lambda: self.fail("Attempted to fetch an unloaded array")
        select_matching_phantom_target(self.params, self.combo, None)
        self.session.transducer_is_valid = lambda: True
        self.session.get_transducer = lambda: self.array
        self.array.transform_node = None
        select_matching_phantom_target(self.params, self.combo, None)
        self.assertEqual(self.selected, [])

    def test_inactive_stale_or_ambiguous_fit_does_not_change_selection(self):
        self.attrs["phantom"] = "true"
        select_matching_phantom_target(self.params, self.combo, None)
        self.attrs["phantom"] = True
        self.params.loaded_solution = object()
        select_matching_phantom_target(self.params, self.combo, None)
        self.params.loaded_solution = None
        self.fit_attrs["VF:sessionID"] = "other"
        select_matching_phantom_target(self.params, self.combo, None)
        self.fit_attrs["VF:sessionID"] = "example"
        self.array.is_matching_transform = lambda fit: False
        select_matching_phantom_target(self.params, self.combo, None)
        self.array.is_matching_transform = lambda fit: True
        self.targets[0] = self.targets[1]
        select_matching_phantom_target(self.params, self.combo, None)
        self.assertEqual(self.selected, [])


class PhantomSimulationTest(unittest.TestCase):
    def setUp(self):
        self.grid = SimSetup(x_extent=(-30., 30.), y_extent=(-30., 30.), z_extent=(-4., 60.))
        self.protocol = Protocol(sim_setup=self.grid, focal_pattern=Wheel(center=True, num_spokes=4))
        self.target = Point(position=np.array([0., 0., 35.]), units="mm")
        self.corners = np.array([[[-45.1, -45., -44., -44.], [-19., -19., 19., 19.], [-1.6, 0., 0., 8.]]])
        self.array = SimpleNamespace(units="mm", get_corners=lambda units: self.corners)

    def prepare(self):
        return prepare_phantom_protocol(self.protocol, self.array, self.target)

    def test_asymmetric_array_keeps_grid_alignment_and_never_shrinks(self):
        before = self.grid.get_extent().copy()
        prepared = self.prepare()
        np.testing.assert_array_equal(self.protocol.sim_setup.get_extent(), before)
        np.testing.assert_array_equal(prepared.sim_setup.get_extent(), [[-54, 30], [-30, 30], [-10, 60]])
        self.protocol = prepared
        self.assertIs(self.prepare(), prepared)

    def test_interpolation_margin_and_parity_at_fractional_spacing(self):
        self.grid = replace(self.grid, spacing=0.5, options={"bli_tolerance": 0.1})
        self.protocol = replace(self.protocol, sim_setup=self.grid)
        extent = self.prepare().sim_setup.get_extent()
        self.assertLessEqual(extent[0, 0], -45.1 - 5 * 0.5)
        np.testing.assert_allclose(((extent[:, 1] - extent[:, 0]) / self.grid.spacing) % 2, 0)

    def test_spoke_beyond_grid_is_rejected_even_with_center_inside(self):
        self.target.position = np.array([0., 29.9, 35.])
        with self.assertRaisesRegex(ValueError, "Focus .*outside"):
            self.prepare()

    def test_invalid_tolerance_does_not_reach_solver(self):
        for value in ("0.1", None, 0, 1, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tolerance"):
                self.grid.options["bli_tolerance"] = value
                self.prepare()

    def test_incompatible_units(self):
        self.array.units = "m"
        with self.assertRaisesRegex(ValueError, "matching length units"):
            self.prepare()

    def test_bad_geometry_and_oversized_expansion(self):
        self.corners[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.prepare()
        self.corners[0, 0, 0] = -1000
        with self.assertRaisesRegex(ValueError, "much larger grid"):
            self.prepare()
