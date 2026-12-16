"""Offline, homogeneous water steering response for the Dev phantom.

Each simulated field is the complex steady carrier response of a single
rectangular source. In uniform water a translation by an integer grid shift
along Y gives the response of the other identical elements in its column.
Only the propagation calculation is shared. Every sampled steering command
gets its own OpenLIFU direct delays, neighbor mixing and coherent sum.
"""
from hashlib import sha256
import json

import numpy as np

VERSION = 1
X = np.arange(-50, 51)
Y = np.arange(-50, 51)
Z = np.arange(12, 101)
RECEIVER_Y = np.arange(-70, 71)
DT = 2e-7
HZ = 155000.
SPEED = 1500.


def fingerprint(array, protocol):
    """Bind the response to the actual configuration. No subject data."""
    from openlifu.xdc.element import sensitivity_at_frequency
    items = [VERSION, array.id, array.units, array.frequency, array.get_positions(units="mm").tolist(),
             [[list(e.get_angle()), list(e.get_size(units="mm")), e.get_sensitivity(HZ)]
              for e in array.elements], sensitivity_at_frequency(array.sensitivity, HZ),
             array.crosstalk_dist, array.crosstalk_frac, list(array.module_invert),
             protocol.pulse.frequency, protocol.pulse.amplitude,
             type(protocol.delay_method).__name__, type(protocol.apod_method).__name__,
             protocol.apod_method.value, type(protocol.seg_method).__name__,
             protocol.seg_method.materials["water"].sound_speed,
             protocol.seg_method.materials["water"].density,
             protocol.seg_method.materials["water"].attenuation]
    return sha256(json.dumps(items, allow_nan=False).encode()).hexdigest()


def validate(array, protocol):
    from openlifu.bf.delay_methods.direct import Direct
    from openlifu.bf.apod_methods.uniform import Uniform
    water = protocol.seg_method.materials["water"]
    if (array.id != "openlifu_2x155" or array.numelements() != 128 or array.units != "mm"
            or array.frequency != HZ or any(array.module_invert)
            or protocol.pulse.frequency != HZ or protocol.pulse.amplitude != 1.
            or type(protocol.delay_method) is not Direct or type(protocol.apod_method) is not Uniform
            or protocol.apod_method.value != 1. or type(protocol.seg_method).__name__ != "UniformWater"
            or water.sound_speed != SPEED or water.density != 1000 or water.attenuation != 0):
        raise ValueError("This water response requires the nominal full 2×155 kHz array and uniform water protocol.")
    return fingerprint(array, protocol)


def columns(array):
    """Group only identical, parallel, translated elements. Never mirror a tilt."""
    groups = {}
    for i, e in enumerate(array.elements):
        x, y, z = e.get_position(units="mm")
        key = x, z, tuple(e.get_angle()), tuple(e.get_size(units="mm")), e.get_sensitivity(HZ)
        groups.setdefault(key, []).append((i, y))
    for group in groups.values():
        representative, offset = min(group, key=lambda row: abs(row[1]))
        shifts = [(i, int(round(y-offset))) for i, y in group]
        if any(abs(y-offset-delta) > 1e-8 or abs(delta) > 20
               for (_, y), (_, delta) in zip(group, shifts)):
            raise ValueError("This geometry does not support integer column translations.")
        yield representative, shifts


def green_response(array, index):
    """Infinite-water carrier solution of the k-Wave pressure sources.

    The additive pressure rate is 2 c / dx times source pressure. Applying
    the outgoing Helmholtz Green function gives i dx^2 exp(-ikr)/(lambda r).
    Distances used below are in mm, with dx = 1 mm.
    """
    from openlifu.sim.kwave_if import get_karray, get_kgrid
    from openlifu.sim.sim_setup import SimSetup
    from scipy.signal import fftconvolve

    sim = SimSetup(spacing=1., x_extent=(-57., 57.), y_extent=(-77., 77.), z_extent=(-13., 111.))
    grid = get_kgrid(sim.get_coords(), dt=DT, t_end=140e-6)
    single = array.copy()
    single.elements = [single.elements[index]]
    element = get_karray(single, translation=[0., 0., -.049])
    weights = element.get_element_grid_weights(grid, 0)
    coords = np.argwhere(weights)
    lo, hi = coords.min(0), coords.max(0)
    source = weights[tuple(slice(a,b+1) for a,b in zip(lo,hi))]
    dest = (X+57, RECEIVER_Y+77, Z+13)
    axes = [np.arange(d[0]-b, d[-1]-a+1, dtype=float) for d,a,b in zip(dest,lo,hi)]
    dist = np.sqrt(sum(p*p for p in np.ix_(*axes)))
    # The kernel includes unused coordinates. Replace its singular sample
    # with the equal-volume cell average for any tiny BLI tails near a receiver.
    dist[dist == 0.] = (3 / (4*np.pi))**(1/3)*2/3
    wave = SPEED * 1000 / HZ
    green = 1j*np.exp(-2j*np.pi*dist/wave)/(wave*dist)
    return fftconvolve(green, source, mode="valid").astype(np.complex64)


def coefficients(array, xyz):
    """Vectorized Direct/Uniform delays, truncated to samples as in calc_output."""
    pos = array.get_positions(units="m")
    distances = np.linalg.norm(np.asarray(xyz)[:, None, :]*.001 - pos[None, :, :], axis=-1)
    times = distances / SPEED
    seconds = times.max(1, keepdims=True) - times
    return np.exp((-2j*np.pi*HZ*DT) * np.floor(seconds / DT))


def mixing(array):
    """Near-neighbor crosstalk, applied once to source amplitudes."""
    pos = array.get_positions(units="m")
    near = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1) <= array.crosstalk_dist
    np.fill_diagonal(near, False)
    from openlifu.xdc.element import sensitivity_at_frequency
    # Native calc_output scales each source before k-Wave distributes its
    # output to neighbors. Rows are emitting sources, columns are receivers.
    scale = sensitivity_at_frequency(array.sensitivity, HZ)
    sensitivity = np.array([e.get_sensitivity(HZ) for e in array.elements]) * scale
    return sensitivity[:, None] * (np.eye(len(pos)) + array.crosstalk_frac * near)


def simulate(array, protocol, report=print):
    """Unscaled rarefaction amplitude at each independently commanded focus, Pa per model volt."""
    validate(array, protocol)
    groups = list(columns(array))
    basis = []
    for i, shifts in groups:
        report("Computing water response for source column", i)
        field = green_response(array, i)
        if (field.shape != (len(X), len(RECEIVER_Y), len(Z)) or not np.isfinite(field).all()
                or field.dtype != np.complex64 or not np.abs(field).max() > 0):
            raise ValueError("Invalid response field.")
        basis.append((field, shifts))
    gain = np.empty((len(X), len(Y), len(Z)), np.float32)
    mix = mixing(array).astype(np.complex64)
    for k, depth in enumerate(Z):
        xyz = np.stack(np.meshgrid(X, Y, [depth], indexing="ij"), axis=-1).reshape(-1, 3)
        command = coefficients(array, xyz).astype(np.complex64)
        weight = (command @ mix).reshape(len(X), len(Y), -1)
        total = np.zeros(weight.shape[:2], np.complex128)
        for field, shifts in basis:
            for i, delta in shifts:
                a = Y[0]-delta-RECEIVER_Y[0]
                total += weight[:, :, i]*field[:, a:a+len(Y), k]
        gain[:, :, k] = np.abs(total)
        if depth % 10 == 0:
            report("Depth (mm), axial and maximum Pa/V", depth, gain[len(X)//2, len(Y)//2, k],
                   gain[:, :, k].max())
    if not np.isfinite(gain).all() or gain.min() < 0 or gain.max() <= 0:
        raise ValueError("Invalid pressure response.")
    return gain
