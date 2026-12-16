"""Save a new registered phantom session from a screened stationary placement."""
from contextlib import nullcontext
from copy import deepcopy
from uuid import uuid4

import numpy as np

from OpenLIFULib.steering_geometry import rigid_pose


PLACEMENT = "phantom_surface_placement"
SIZES = "phantom_target_diameters_ras_mm"
REGIONS = ("Draft", "Expansion", "Margin")


def placement_fit_updates(session):
    """Keep all individual fit nodes while deferring repeated selector rebuilds."""
    attrs = getattr(session, "attrs", None) or {}
    if attrs.get("phantom") is True and PLACEMENT in attrs and attrs.get("review_ct_id"):
        from OpenLIFULib.session_load_cache import batch_table_updates
        return batch_table_updates()
    return nullcontext()


def save_placement(db, source, pose, fill, region, diameters, overlap, limits):
    """Preserve the source. Only generated targets get a shared, unapproved pose."""
    from openlifu.db import Session
    from openlifu.geo import ArrayTransform, Point

    if (source.attrs.get("phantom") is not True or not source.attrs.get("review_ct_id")
            or not source.volume_id or not source.protocol_id or not source.transducer_id
            or region not in range(len(REGIONS))):
        raise ValueError("Need a paired phantom, protocol, array and selected region.")
    subject = db.load_subject(source.subject_id)
    saved = db.load_session(subject, source.id)
    if (saved.attrs.get("phantom") is not True or saved.attrs.get("review_ct_id") != source.attrs["review_ct_id"]
            or any(getattr(saved, key) != getattr(source, key)
                   for key in ("subject_id", "volume_id", "protocol_id", "transducer_id"))):
        raise ValueError("Session inputs changed. Reload the registered pair before saving.")
    positions = np.asarray(fill.points, dtype=float)
    widths = np.asarray(diameters, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
            or not np.isfinite(positions).all() or widths.shape != (3,) or not np.isfinite(widths).all()
            or np.any(widths < .1) or np.any(widths > 500.) or not 0 <= overlap < 100):
        raise ValueError("Invalid target geometry. Nothing saved.")
    # Slicer stores world RAS, OpenLIFU array transforms use LPS.
    transform = ArrayTransform(matrix=np.diag([-1., -1., 1., 1.]) @ rigid_pose(pose), units="mm")
    token = uuid4().hex[:10]
    label = REGIONS[region]
    targets = []
    for i, xyz in enumerate(positions, 1):
        name = f"{label}-{token[:6]}-{i:03d}"
        targets.append(Point(id=name, name=name, position=xyz.copy(), dims=("R", "A", "S"), units="mm"))

    attrs = deepcopy(source.attrs)
    attrs[SIZES] = {t.id: widths.tolist() for t in targets}
    attrs[PLACEMENT] = {
        "source_session": source.id, "region": label, "diameters_ras_mm": widths.tolist(),
        "overlap_percent": float(overlap), "region_voxels": fill.total, "in_range_voxels": fill.inside,
        "covered_in_range_voxels": fill.covered, "rejected_centres": fill.rejected,
        **(limits.metadata() if hasattr(limits, "metadata") else {
            "radius_mm": limits.radius, "near_mm": limits.near, "far_mm": limits.far,
            "basis": "Phantom geometry only. Unverified steering and spot estimates.",
        }),
    }
    draft = Session(
        id=f"placement_{token}",
        name=f"Phantom · {label} · {len(targets)} targets · {float(overlap):g}% overlap · {token[:6]}",
        subject_id=subject.id, volume_id=source.volume_id, transducer_id=source.transducer_id,
        protocol_id=source.protocol_id, array_transform=transform, targets=targets,
        virtual_fit_results={t.id: [(False, deepcopy(transform))] for t in targets}, attrs=attrs,
    )
    db.write_session(subject, draft)  # OpenLIFU defaults to ERROR on ID conflict.
    restored = db.load_session(subject, draft.id)
    if (len(restored.targets) != len(targets)
            or not np.array_equal(restored.array_transform.matrix, transform.matrix)
            or any(t.id != expected.id or not np.array_equal(t.position, expected.position)
                   for t, expected in zip(restored.targets, targets))
            or set(restored.virtual_fit_results) != {t.id for t in targets}
            or any(len(rows) != 1 or rows[0][0] is not False
                   or not np.array_equal(rows[0][1].matrix, transform.matrix)
                   for rows in restored.virtual_fit_results.values())):
        raise RuntimeError(f"Could not verify saved placement {draft.id}. Check the new session.")
    return restored
