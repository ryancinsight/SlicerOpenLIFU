"""Pressure at separately commanded foci in uniform water, for offline review only."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.ndimage import map_coordinates

from OpenLIFULib import water_response as water
from OpenLIFULib.reference_fit import _limits
from OpenLIFULib.steering_geometry import Envelope

REFERENCE = 60.  # Fixed model comparison only. Never applied to a device or solution.
LOW = np.array([water.X[0], water.Y[0], water.Z[0]])
HIGH = np.array([water.X[-1], water.Y[-1], water.Z[-1]])
_CACHE = {}


def wheel_offsets(xyz, radius, spokes):
    """Vectorized OpenLIFU Wheel frame, tilted separately at each target."""
    z = np.asarray(xyz, dtype=float)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    z = z / np.where(norm > 0, norm, 1.)
    z = np.where(norm > 0, z, [0., 0., 1.])
    az = -np.arctan2(z[..., 0], z[..., 2])
    x = np.stack([np.cos(az), np.zeros_like(az), np.sin(az)], axis=-1)
    y = np.cross(z, x)
    for theta in 2*np.pi*np.arange(spokes)/spokes:
        yield radius * (x*np.cos(theta) + y*np.sin(theta))


@dataclass(frozen=True)
class PressureEnvelope:
    key: str
    threshold: float
    native: tuple
    spokes: int
    pressure: np.ndarray = field(compare=False, repr=False)
    unit = "MPa"
    best_index = Envelope.best_index

    def __post_init__(self):
        if (not np.isfinite(self.threshold) or not .01 <= self.threshold <= 2.
                or not 0 <= self.spokes <= 16 or self.pressure.shape != tuple(HIGH-LOW+1)
                or not np.isfinite(self.pressure).all() or np.min(self.pressure) < 0
                or np.max(self.pressure) <= 0):
            raise ValueError("Invalid modeled water envelope.")
        self.pressure.setflags(write=False)

    def values(self, points):
        """Trilinear interpolation in array mm. Do not extrapolate beyond the sampled domain."""
        xyz = np.asarray(points, dtype=float)
        if not xyz.size or xyz.shape[-1:] != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite array coordinates.")
        bounds = np.asarray(self.native)
        valid = ((xyz > bounds[:, 0]) & (xyz < bounds[:, 1])).all(axis=-1)
        sample = map_coordinates(self.pressure, (xyz.reshape(-1, 3)-LOW).T, order=1,
                                 mode="constant", cval=0., prefilter=False)
        return np.where(valid, sample.reshape(xyz.shape[:-1]), 0.)

    def margins(self, points):
        return self.values(points) - self.threshold

    def wheel_min(self, xyz, radius):
        value = self.values(xyz)
        if radius:
            if not self.spokes:
                raise ValueError("Missing Wheel geometry.")
            for offset in wheel_offsets(xyz, radius, self.spokes):
                np.minimum(value, self.values(xyz+offset), out=value)
        return value

    def metadata(self):
        return {"response_id": self.key, "pressure_MPa": self.threshold,
                "model_reference_V": REFERENCE, "grid_mm": 1.,
                "domain_mm": [LOW.tolist(), HIGH.tolist()],
                "basis": "2x155 nominal, linear steady water carrier at commanded foci. "
                         "No skull propagation, field calibration or exposure estimate."}

    @cached_property
    def mesh(self):
        """Cap contours at simulation boundaries. No synthetic taper or cylindrical fallback."""
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        # Interpolate at fractional protocol faces before contouring. Compress
        # the ghost layer to the actual boundary to cap even a uniform field.
        axes = []
        for axis, (lo, hi) in zip((water.X, water.Y, water.Z), self.native):
            lo, hi = max(lo, axis[0]), min(hi, axis[-1])
            if lo >= hi:
                return vtk.vtkPolyData()
            axes.append(np.r_[lo, axis[(axis > lo) & (axis < hi)], hi])
        samples = np.meshgrid(*(a-b for a, b in zip(axes, LOW)), indexing="ij")
        p = map_coordinates(self.pressure, samples, order=1, prefilter=False, mode="nearest")
        if self.threshold > p.max():
            return vtk.vtkPolyData()
        image = vtk.vtkImageData()
        image.SetDimensions(*(np.array(p.shape)+2))
        image.SetOrigin(-1., -1., -1.)
        image.GetPointData().SetScalars(numpy_to_vtk(np.pad(p, 1).ravel(order="F"), deep=True))
        surface = vtk.vtkFlyingEdges3D()
        surface.SetInputData(image)
        surface.SetValue(0, self.threshold)
        surface.ComputeScalarsOff()
        surface.Update()
        mesh = surface.GetOutput()
        if mesh.GetNumberOfPoints():
            points = vtk_to_numpy(mesh.GetPoints().GetData())
            for j, axis in enumerate(axes):
                points[:, j] = np.interp(points[:, j], np.arange(len(axis)), axis)
            mesh.GetPoints().Modified()
        return mesh

    def placed_mesh(self, pose):
        import vtk
        transform = vtk.vtkTransform()
        transform.SetMatrix(pose.ravel().tolist())
        move = vtk.vtkTransformPolyDataFilter()
        move.SetInputData(self.mesh)
        move.SetTransform(transform)
        move.Update()
        return move.GetOutput()


def pressure_limits(array, protocol, threshold=.8):
    """One in-memory, source-bound response per application. No disk or protocol changes."""
    from openlifu.bf.focal_patterns import SinglePoint, Wheel
    key = water.validate(array, protocol)
    pattern = protocol.focal_pattern
    if type(pattern) is Wheel and pattern.center and pattern.distance_units == "mm":
        pattern._validate_geometry()
        spokes = pattern.num_spokes
    elif type(pattern) is SinglePoint:
        spokes = 0
    else:
        raise ValueError("The water preview requires a centered Wheel in mm or a single point.")
    native = tuple(map(tuple, _limits(protocol.virtual_fit_options)))
    if key not in _CACHE:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            pressure = water.simulate(array, protocol, report=lambda *args: None) * (REFERENCE * 1e-6)
        _CACHE.clear()
        _CACHE[key] = pressure
    return PressureEnvelope(key, float(threshold), native, spokes, _CACHE[key])
