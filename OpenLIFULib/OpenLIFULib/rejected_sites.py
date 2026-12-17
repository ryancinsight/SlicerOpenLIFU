"""Read-only diagnostics for rejected registered phantom fits. All units are mm."""
from dataclasses import dataclass

import numpy as np

from OpenLIFULib.steering_geometry import array_points, rigid_pose


@dataclass
class Rejections:
    sites: np.ndarray
    counts: np.ndarray
    ear_hits: np.ndarray
    total: int
    blocked: np.ndarray
    roll_counts: tuple

    def summary(self):
        reached = self.counts > 0
        direct = int(np.sum(reached & np.isfinite(self.ear_hits[:, 0])))
        lines = [f"Rejected scalp sites · {len(reached)} sampled. "
                 f"{reached.sum()} could reach a centre within the estimate.",
                 f"At {direct} of these, a housing vertex lies inside an ear mask.",
                 f"Before exclusions, at most {self.counts.max()}/{self.total} centres fit "
                 "at one standard site. Full Wheels can reduce coverage."]
        if self.blocked.size:
            lines.append("At least one centre is in a no-pass region at every placement.")
        if self.roll_counts:
            tried, eligible = self.roll_counts
            lines.append(f"Seven extra rotations per site (45° steps) · {tried} reached a centre, "
                         f"{eligible} of those passed the housing checks. Paths unverified.")
        return "\n".join(lines)


def _first_hit(vertices, mask, pose, inverse):
    """A vertex strictly inside an occupied cell proves contact. A miss proves nothing."""
    to_grid = inverse @ pose
    indices = vertices @ to_grid[:3, :3].T + to_grid[:3, 3]
    rounded = np.rint(indices).astype(np.int64)
    valid = ((rounded >= 0) & (rounded < mask.labels.shape)
             & (np.abs(indices - rounded) < .5 - 1e-6)).all(axis=1)
    idx = np.flatnonzero(valid)
    occupied = np.flatnonzero(mask.labels[tuple(rounded[idx].T)])
    if occupied.size:
        return pose[:3, :3] @ vertices[idx[occupied[0]]] + pose[:3, 3]
    return None


def _rolled_counts(poses, stand, screen, vertices, limits, solid):
    """Rotate around the skin normal before the standoff. Never create a fit.

    Any subset of vertices can reject on direct contact. Every remaining
    sample goes through the complete housing check, including orbital cover.
    """
    tried = clear = 0
    sites = poses @ np.linalg.inv(stand)
    inverse = np.linalg.inv(screen.shapes.affine)
    air_inverse = np.linalg.inv(screen.air.affine)
    for degrees in range(45, 360, 45):
        a = np.deg2rad(degrees)
        turn = np.eye(4)
        turn[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        for pose in sites @ (turn @ stand):
            if not (limits.margins(array_points(screen.points, pose)) >= 0).any():
                continue
            tried += 1
            if _first_hit(vertices, screen.shapes, pose, inverse) is not None:
                continue
            if _first_hit(vertices, screen.air, pose, air_inverse) is not None:
                continue
            blocked = solid.overlaps(pose) if solid is not None else screen.conflicts(pose)[:, 0].any()
            if not blocked:
                clear += 1
    return tried, clear


def inspect_rejections(screen, poses, standoff, vertices, limits, solid=None):
    """Return contact points on the scalp, not array origins or ranked recommendations."""
    if not len(poses) or len(poses) > 10000 or len(poses) * len(screen.points) > 10_000_000:
        raise ValueError("Search exceeds the rejection review limit or has no samples.")
    stand = rigid_pose(standoff)
    poses = np.stack([rigid_pose(p) for p in poses])
    sites = (poses @ np.linalg.inv(stand))[:, :3, 3]
    vertices = np.asarray(vertices, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError("Missing housing vertices for rejection review.")
    # Only report witnessed hits. Limit the worst-case size of a second pass.
    vertices = vertices[::max(1, (len(vertices) + 119999) // 120000)]
    sample = vertices[::max(1, len(vertices) // 1500)]
    counts = np.zeros(len(poses), dtype=int)
    hits = np.full_like(sites, np.nan)
    inverse = np.linalg.inv(screen.shapes.affine)
    for i, pose in enumerate(poses):
        counts[i] = (limits.margins(array_points(screen.points, pose)) >= 0).sum()
        if not counts[i]:
            continue
        hit = _first_hit(sample, screen.shapes, pose, inverse)
        if hit is None:
            hit = _first_hit(vertices, screen.shapes, pose, inverse)
        if hit is not None:
            hits[i] = hit
    blocked = np.flatnonzero(np.logical_or.reduce([
        mask.membership(screen.points).any(axis=0) for mask in (screen.shapes, screen.air, screen.orbits)]))
    # Keep diagnostic work bounded for large custom searches and previews.
    rotations = ()
    if len(poses) <= 4096 and len(poses) * len(screen.points) <= 2_000_000:
        rotations = _rolled_counts(poses, stand, screen, sample, limits, solid)
    return Rejections(sites.copy(), counts, hits, len(screen.points), blocked, rotations)
