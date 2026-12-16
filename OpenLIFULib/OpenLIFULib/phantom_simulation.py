"""Validate the phantom model domain before resampling a volume or starting k-Wave."""
from dataclasses import replace
import math
import os
import subprocess

import numpy as np


class PhantomVolumeViews:
    """Keep VTK's volume and translucent surface passes separate for the pressure preview."""

    def __init__(self):
        self.manager = None
        self.bindings = []

    def show(self, manager):
        if self.manager is not manager:
            self.close()
            self.manager = manager
            manager.connect("layoutChanged(int)", self.update)
        self.update()

    def update(self, *args):
        import vtk

        if self.manager is None:
            return
        for i in range(self.manager.threeDViewCount):
            view = self.manager.threeDWidget(i).threeDView()
            renderer = view.renderWindow().GetRenderers().GetFirstRenderer()
            if renderer is None or any(ref.Get() == renderer for ref, _, _ in self.bindings):
                continue
            # Slicer can reset the renderer's pass on a view update. Supply the
            # standard ordered passes at render time, leaving custom passes alone.
            # Mixing volume rendering with depth peeling leaks the pass on exit
            # in the bundled VTK when a translucent model is also present.
            steps = vtk.vtkRenderStepsPass()

            def before_render(source, event, steps=steps):
                if source.GetPass() is None:
                    source.SetPass(steps)

            ref = vtk.vtkWeakReference()
            ref.Set(renderer)
            tag = renderer.AddObserver(vtk.vtkCommand.StartEvent, before_render)
            self.bindings.append((ref, tag, steps))

    def close(self, *, unloading=False):
        if self.manager is not None:
            self.manager.disconnect("layoutChanged(int)", self.update)
            self.manager = None
        for ref, tag, steps in self.bindings:
            renderer = ref.Get()
            if renderer is not None:
                renderer.RemoveObserver(tag)
                # A final frame may render after module unload, when the volume
                # rendering module is already gone. Leave the owned pass on
                # the renderer for that frame, with no Python callbacks.
                if not unloading and renderer.GetPass() == steps:
                    renderer.SetPass(None)
        self.bindings.clear()


def planner_analysis_table(analysis, params):
    """Expose unavailable phantom estimates instead of giving them a green check."""
    table = analysis.to_table()
    session = params.loaded_session
    if session is None or session.session.session.attrs.get("phantom") is not True:
        return table
    from openlifu.plan.param_constraint import PARAM_STATUS_SYMBOLS

    # Match the installed OpenLIFU model_tx_temperature_rise regression domain.
    # An extrapolation can return a finite number despite being outside this domain.
    supported = False
    if params.loaded_solution is not None and analysis.sequence_duration_s is not None:
        solution = params.loaded_solution.solution.solution
        power = solution.voltage ** 2 * solution.get_sequence_dutycycle() * np.mean(solution.apodizations)
        supported = (380000 <= solution.pulse.frequency <= 420000 and 50 <= power <= 500
                     and 1 <= analysis.sequence_duration_s <= 600)
    for i, row in table.iterrows():
        thermal = row["id"] == "estimated_tx_temperature_rise_C"
        values = row["_value_by_focus"]
        missing = (not np.isfinite(row["_value"]) or
                   (values is not None and not np.isfinite(values).all()))
        if missing or (thermal and not supported):
            table.at[i, "Value"] = "N/A"
            if thermal and not supported:
                table.at[i, "Param"] = "TX temp. out of range"
            if not row["_error"]:
                table.at[i, "_warning"] = True
                table.at[i, "Status"] = PARAM_STATUS_SYMBOLS["warning"]
    return table


def select_matching_phantom_target(params, combo, previous):
    """Follow a new phantom virtual fit once. Keep subsequent manual choices."""
    session = params.loaded_session
    if session is None or session.session.session.attrs.get("phantom") is not True:
        return None
    if params.loaded_solution is not None:
        return previous
    if not session.transducer_is_valid():
        return None
    array = session.get_transducer()
    transform = array.transform_node
    if transform is None:
        return None
    node_id = transform.GetAttribute("matching_transform")
    if not node_id or transform.GetParentTransformNode() or not transform.GetScene():
        return None
    fit = transform.GetScene().GetNodeByID(node_id)
    if (fit is None or fit.GetAttribute("isVirtualFitResult") != "1"
            or fit.GetAttribute("VF:sessionID") != session.get_session_id()
            or fit.GetParentTransformNode() or not array.is_matching_transform(fit)):
        return None
    target = fit.GetAttribute("VF:targetID")
    if not target or (fit, target) == previous:
        return previous
    matches = [i for i in range(combo.count) if combo.itemData(i) is not None
               and combo.itemData(i).GetName() == target]
    if len(matches) != 1 or combo.itemData(matches[0]) not in session.target_nodes:
        return None
    combo.setCurrentIndex(matches[0])
    return fit, target


def default_solver_mode(session):
    if session is not None and session.session.session.attrs.get("phantom") is True:
        return "auto"
    return "protocol"


def cuda_unavailable_reason():
    """Probe the same k-Wave binary used for simulation once per automatic run."""
    if os.environ.get("KWAVE_FORCE_CPU") == "1":
        return "KWAVE_FORCE_CPU is set"
    from openlifu.util.checkgpu import gpu_available
    if not gpu_available():
        return "no NVIDIA device detected"

    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    path = SimulationExecutionOptions(is_gpu_simulation=True).binary_path
    if not path.is_file():
        return "CUDA solver missing"
    try:
        subprocess.run([str(path), "--version"], check=True, capture_output=True, timeout=15,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return "CUDA check timed out"
    except (OSError, subprocess.CalledProcessError):
        return "CUDA solver could not start"
    return None


def solver_protocol(protocol, mode):
    """Resolve the backend before any focus runs, keeping the saved options intact."""
    if mode == "protocol":
        return protocol, None
    if mode not in ("auto", "cpu"):
        raise ValueError("Unknown simulation solver selection.")
    reason = cuda_unavailable_reason() if mode == "auto" else None
    gpu = mode == "auto" and reason is None
    label = "CUDA" if gpu else "CPU (OMP)"
    if reason:
        label += f" · {reason}"
    setup = protocol.sim_setup
    return replace(protocol, sim_setup=replace(setup, options=dict(setup.options, gpu=gpu))), label


def field_window_options(session, protocol):
    """Offer explicit short-source previews only for multi-focus phantom simulations."""
    if (session is None or session.session.session.attrs.get("phantom") is not True
            or protocol is None or protocol.focal_pattern.num_foci() <= 1):
        return ()
    cycles = round(protocol.pulse.duration * protocol.pulse.frequency)
    return tuple(n for n in (16, 32) if n < cycles)


def field_preview_protocol(session, protocol, cycles):
    """Change only this computation's simulation options, keeping the protocol pulse intact."""
    if cycles is None:
        cycles = protocol.sim_setup.options.get("preview_cycles")
    if cycles is None:
        return protocol
    if type(cycles) is not int or cycles not in field_window_options(session, protocol):
        raise ValueError("Short previews require a phantom session with several focus positions and a longer protocol pulse.")
    from inspect import signature
    from openlifu.sim import run_simulation
    if "preview_cycles" not in signature(run_simulation).parameters:
        raise ValueError("Install the matching OpenLIFU Dev Python package for short field previews.")
    options = dict(protocol.sim_setup.options, preview_cycles=cycles)
    return replace(protocol, sim_setup=replace(protocol.sim_setup, options=options))


def sequence_summary(solution):
    """Explain the round-robin weighting used for these independent focus fields."""
    foci = getattr(solution, "foci", None)
    count = getattr(getattr(solution, "sequence", None), "pulse_count", None)
    if not foci or len(foci) < 2 or not count or count < 1:
        return "Separate focus fields · simulation only. Pulse order unavailable."

    # Only display Wheel labels when they come from the saved focus IDs. Older
    # records can lack these labels, so keep the saved order and use indices.
    labels = []
    for index, focus in enumerate(foci):
        suffix = str(getattr(focus, "id", "")).rsplit("_", 1)[-1]
        if suffix == "center" or suffix.endswith(" (Center)"):
            labels.append("Center")
        elif suffix.endswith("deg") and suffix[:-3].isdigit():
            labels.append(suffix[:-3] + "°")
        else:
            labels.append(str(index + 1))
    # Bound the display even when the pulse count is very large.
    passes, extra = divmod(count, len(foci))
    order = " → ".join(labels[:min(count, len(foci))])
    if passes > 1:
        order = f"({order}) × {passes}"
    if passes and extra:
        order += " → " + " → ".join(labels[:extra])
    return (f"Sequential model · one focus per pulse · {count} pulses per train\n"
            f"Modeled order   {order}")


def field_summary(solution):
    """Describe the loaded result, independently of the window selected for the next run."""
    ds = solution.simulation_result
    text = [sequence_summary(solution),
            "Pressure view · maximum peak across separate positions at each voxel. "
            "Intensity · pulse-weighted mean. Widths · mean across individual foci."]
    if ds is not None and {"partial_field", "source_cycles", "requested_cycles"} <= set(ds):
        kind = "Short field preview" if bool(ds.partial_field.any()) else "Full source window"
        text.append(f"{kind} · {float(ds.source_cycles.min()):.2f} carrier cycles minimum per focus "
                    f"of {float(ds.requested_cycles.max()):g} requested. Independent bursts.")
    else:
        text.append("Legacy result · source window unknown.")
    if ds is not None and {"pressure_scale_factor", "unscaled_mainlobe_pnp_MPa"} <= set(ds):
        peaks = ds.unscaled_mainlobe_pnp_MPa
        text.append(f"Before scaling · {float(peaks.min()):.5f}–{float(peaks.max()):.5f} MPa. "
                    "The scaled peaks are normalized model values.")
    return "\n".join(text)


def prepare_phantom_protocol(protocol, array, target):
    """Keep the entire array in the grid without editing the session's saved settings.

    OpenLIFU maps the coordinates of simulation voxels through the transducer
    transform directly. This path therefore requires matching native length units.
    """
    setup = protocol.sim_setup
    if (setup.units != "mm" or setup.units != array.units or target.units != array.units or
            getattr(protocol.focal_pattern, "distance_units", array.units) != array.units):
        raise ValueError("Use matching length units (mm) for the phantom array, grid, target and focal pattern.")
    corners = np.asarray(array.get_corners(units=setup.units), dtype=float)
    if (corners.ndim != 3 or not len(corners) or corners.shape[1:] != (3, 4)
            or not np.isfinite(corners).all()):
        raise ValueError("Invalid phantom array geometry.")
    # k-Wave trims integration points outside the grid. Reserve the off-grid
    # interpolation support from kwave.utils.conversion.tol_star plus one grid cell.
    tolerance = setup.options.get("bli_tolerance", 0.05)
    if not isinstance(tolerance, (float, int)) or not 0 < tolerance < 1:
        raise ValueError("Invalid k-Wave interpolation tolerance.")
    step = setup.spacing
    padding = step * (math.ceil(1 / (math.pi * tolerance)) + 1)
    bounds = setup.get_extent().astype(float)
    if not np.isfinite(bounds).all() or not np.isfinite(step) or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid phantom simulation grid.")
    low, high = bounds.T
    add_low = np.maximum(0, np.ceil((low - corners.min(axis=(0, 2)) + padding) / step))
    add_high = np.maximum(0, np.ceil((corners.max(axis=(0, 2)) + padding - high) / step))
    if np.any(add_low) or np.any(add_high):
        # Preserve the original voxel lattice and parity of each axis.
        add_high += (add_low + add_high) % 2
        low -= step * add_low
        high += step * add_high
        if np.prod((high - low) / step + 1) > 4 * float(np.prod(setup.get_size())):
            raise ValueError("The array needs a much larger grid. Review phantom simulation extents first.")
        setup = replace(setup, x_extent=tuple(bounds[0]), y_extent=tuple(bounds[1]), z_extent=tuple(bounds[2]))
        protocol = replace(protocol, sim_setup=setup)

    foci = protocol.focal_pattern.get_targets(target)
    if not foci:
        raise ValueError("The focal pattern has no focus positions.")
    for index, focus in enumerate(foci, 1):
        point = np.asarray(focus.get_position(units=setup.units))
        if point.shape != (3,) or not np.isfinite(point).all() or not ((low <= point) & (point <= high)).all():
            raise ValueError(f"Focus {index} is invalid or outside the phantom grid. Check the fit and extents.")
    return protocol
