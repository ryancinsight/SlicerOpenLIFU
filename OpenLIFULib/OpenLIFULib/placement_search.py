"""Search an offline registered phantom surface for one shared array pose.

The cheap passes rank candidates only. Winners must pass the very same
distribution, full Wheel, housing and individual path checks as manual Save.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from OpenLIFULib.placement_region import Fill, NoCoverage, contact_pose
from OpenLIFULib.reference_fit import _limits, _margins, _touches
from OpenLIFULib.steering_geometry import rigid_pose


@dataclass
class PlacementResult:
    pose: np.ndarray
    fill: Fill
    sampled: int
    detailed: int
    baseline: int


def _sites(surface, count):
    # Equal-area directions towards the head centre. Keep only the first skin
    # intersection and the same local plane normal as the drag controller.
    center = surface.points.mean(0)
    extent = np.linalg.norm(np.ptp(surface.points, axis=0)) + 1.
    angle = np.pi * (3 - np.sqrt(5))
    for i in range(count):
        z = (2*i + 1) / count - 1
        r = np.sqrt(1-z*z)
        ray = np.array([r*np.cos(i*angle), r*np.sin(i*angle), z])
        try:
            hit = surface.pick(center + extent*ray, center)
        except ValueError:
            continue
        if hit:
            up = [0., 0., 1.] if abs(hit[1][2]) < .98 else [0., 1., 0.]
            yield contact_pose(*hit, up, 0., np.eye(4))


def _neighbors(surface, frame, step):
    yield frame
    x, y, z, point = frame[:3].T
    for a, b in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
        offset = point + step*(a*x + b*y)
        try:
            hit = surface.pick(offset - 12*z, offset + 12*z)
        except ValueError:
            continue
        if hit and hit[1] @ z > .8:
            yield contact_pose(*hit, y, 0., np.eye(4))


def _rotations(angles):
    a = np.radians(angles)
    turns = np.repeat(np.eye(4)[None], len(a), axis=0)
    turns[:, 0, 0] = turns[:, 1, 1] = np.cos(a)
    turns[:, 0, 1], turns[:, 1, 0] = -np.sin(a), np.sin(a)
    return turns


def _distinct(ranked, count, separation, degrees=20.):
    cosine = np.cos(np.deg2rad(degrees))
    result = []
    for item in sorted(ranked, key=lambda row: row[0], reverse=True):
        p = item[1]
        if all(np.linalg.norm(p[:3, 3]-q[:3, 3]) >= separation or
               abs(p[:3, 0] @ q[:3, 0]) < cosine for _, q in result):
            result.append(item)
            if len(result) == count:
                break
    return result


class _Survey:
    def __init__(self, region, screen, housing, limits, options):
        self.native = _limits(options)
        self.limits = limits
        self.screen, self.housing = screen, housing
        self.inverse = np.linalg.inv(screen.air.affine)
        self.mask = screen.air.labels | screen.shapes.labels | screen.orbits.labels
        vertices = housing.vertices
        self.vertices = vertices[::max(1, len(vertices)//600)]
        # Deterministic volume samples, independent of the target lattice.
        n = min(96, len(region.points))
        self.points = region.points[np.random.default_rng(0).choice(len(region.points), n, replace=False)]
        aperture = screen.aperture
        directions = np.mgrid[-1:2, -1:2].reshape(2, -1)
        boundary = aperture[(aperture[:, :2] @ directions).argmax(0)]
        self.rays = np.vstack([boundary, (boundary+aperture.mean(0))/2, aperture.mean(0)])
        self.sampled = 0

    def shadows_orbit(self, pose):
        # Discard obvious frontal cover before shortlisting. Without this
        # probe, high steering scores above the eyes can crowd out valid sites.
        shadow = getattr(self.housing, "shadow", None)
        if shadow is None:
            return False
        world = self.vertices @ pose[:3, :3].T + pose[:3, 3]
        xyz = world @ shadow.basis.T
        ij = np.floor(xyz[:, :2] / shadow.pixel).astype(int) - shadow.offset
        depth = shadow.maps[.2]
        valid = ((ij >= 0) & (ij < depth.shape)).all(1)
        return bool((depth[tuple(ij[valid].T)] <= xyz[valid, 2]).any())

    def estimate(self, pose, points):
        # Probe for obvious obstructions between the sampled aperture and
        # voxel centres. Missed cells can never grant clearance.
        mat = self.inverse @ pose
        near = self.rays @ mat[:3, :3].T + mat[:3, 3]
        far = points @ self.inverse[:3, :3].T + self.inverse[:3, 3]
        t = np.linspace(0., 1., 17)[:, None, None]
        lines = near[None, :, None, :]*(1-t[..., None]) + far[None, None, :, :]*t[..., None]
        hits = map_coordinates(self.mask, np.moveaxis(lines, -1, 0), order=0, prefilter=False)
        return int((~hits.any(axis=(0, 1))).sum())

    def rank(self, frames, turns, stand, label):
        ranked = []
        for i, frame in enumerate(frames):
            if i % 10 == 0:
                yield f"{label} · {self.sampled:,} poses sampled"
            poses = frame @ turns @ stand
            self.sampled += len(poses)
            xyz = (self.points-poses[:, None, :3, 3]) @ poses[:, :3, :3]
            valid = _margins(xyz, self.limits, self.native, self.screen.radius) > 1e-6
            for pose, ok in zip(poses, valid):
                if not ok.any() or _touches(self.vertices, pose, self.inverse, self.mask):
                    continue
                if self.shadows_orbit(pose):
                    continue
                score = self.estimate(pose, self.points[ok])
                if score:
                    ranked.append(((score, int(ok.sum())), pose))
        return ranked

    def screen_best(self, ranked, count, separation, degrees=20.):
        # Also test the orbital shadow and full aperture, which are not
        # represented by the fast point probes. Spread work across sites.
        points = self.points[:24]
        screened = []
        for i, (score, pose) in enumerate(_distinct(ranked, count*8, separation, degrees)):
            yield f"Checking housing and sample paths · pose {i+1}"
            if self.housing.overlaps(pose):
                continue
            xyz = (points-pose[:3, 3]) @ pose[:3, :3]
            good = _margins(xyz, self.limits, self.native, self.screen.radius) > 1e-6
            passed = 0
            if good.any():
                hits = self.housing.paths.conflicts(self.screen, pose, points[good])
                passed = int((~hits.any(axis=(1, 2))).sum())
            screened.append(((passed, *score), pose))
            if len(screened) == count:
                break
        return screened


def optimize(surface, region, screen, housing, stand, limits, options, diameters, overlap, current):
    """Yield progress between steps. Return the best fully screened sampled fill."""
    if not (screen.shapes and screen.air and screen.orbits and hasattr(limits, "wheel_min")):
        raise ValueError("Require registered ear, air and orbit masks and the water contour.")
    stand = rigid_pose(stand)
    inverse = np.linalg.inv(stand)
    survey = _Survey(region, screen, housing, limits, options)
    ranked = yield from survey.rank(_sites(surface, 1152), _rotations(np.arange(0, 360, 20)),
                                    stand, "Searching the skin")
    coarse = yield from survey.screen_best(ranked, 12, 8.)
    seeds = [p for _, p in _distinct(coarse, 5, 9.)]
    if current is not None:
        seeds.insert(0, rigid_pose(current))
    candidates = coarse.copy()
    for step, twist in ((5., 10.), (2., 4.)):
        frames = (f for p in seeds for f in _neighbors(surface, p @ inverse, step))
        local = yield from survey.rank(frames, _rotations([-twist, 0., twist]), stand, "Refining skin and roll")
        candidates.extend((yield from survey.screen_best(local, 12, step*.7, twist*.9)))
        seeds = [p for _, p in _distinct(candidates, 6, step, twist)]
    finalists = [p for _, p in _distinct(candidates, 7, 2., 3.)]
    # Reserve a separate local pass around a known placement. Small shifts
    # or twists can change clearance at a mask boundary.
    if current is not None:
        frames = _neighbors(surface, rigid_pose(current) @ inverse, 1.25)
        nearby = yield from survey.rank(frames, _rotations(np.arange(-8, 9, 2)), stand, "Fine adjustment")
        nearby = [(score, p) for score, p in nearby if not np.allclose(p, current, atol=1e-6, rtol=0)]
        local = yield from survey.screen_best(nearby, 14, 1., 1.9)
        for _, p in _distinct(local, 4, 1., 2.9):
            if not any(np.allclose(p, q, atol=1e-6, rtol=0) for q in finalists):
                finalists.append(p)
    if current is not None:
        finalists = [rigid_pose(current)] + [p for p in finalists if not np.allclose(p, current, atol=1e-6, rtol=0)]
    best = None
    baseline = 0
    for i, pose in enumerate(finalists):
        yield f"Full coverage and exclusions · {i+1} of {len(finalists)}"
        try:
            fill = region.distribute(pose, limits, options, screen, housing, diameters, overlap)
        except NoCoverage:
            continue
        if current is not None and i == 0:
            baseline = fill.covered
        if best is None or fill.covered > best.fill.covered:
            best = PlacementResult(pose, fill, survey.sampled, len(finalists), baseline)
    if best is None:
        raise ValueError("No sampled pose produced a screened target. Try another starting placement.")
    return best
