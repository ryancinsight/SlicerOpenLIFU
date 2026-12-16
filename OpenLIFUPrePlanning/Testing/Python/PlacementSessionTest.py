"""Real database round trips in a disposable directory. No user records."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openlifu.db import Database, Session, Subject
from openlifu.geo import ArrayTransform, Point

from OpenLIFULib.placement_region import Fill
from OpenLIFULib.placement_session import PLACEMENT, SIZES, save_placement
from OpenLIFULib.steering_geometry import Envelope


class PlacementSessionTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Database.initialize_empty_database(Path(folder.name) / "db")
        subject = Subject(id="phantom")
        self.db.write_subject(subject)
        self.source = Session(id="source", subject_id=subject.id, volume_id="mr", protocol_id="protocol",
                              transducer_id="array", targets=[Point(id="old")],
                              attrs={"phantom": True, "review_ct_id": "ct", SIZES: {"old": [1, 1, 1]}},
                              virtual_fit_results={"old": [(True, ArrayTransform(np.eye(4), "mm"))]})
        self.db.write_session(subject, self.source)
        self.file = Path(self.db.get_session_filename(subject.id, self.source.id))
        self.pose = np.eye(4)
        self.pose[:3, 3] = [18, 8, -12]
        self.pose[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        self.fill = Fill(np.array([[-22., 8., -12.], [-23., 9., -11.]]), 1, 100, 50, 40)

    def save(self):
        return save_placement(self.db, self.source, self.pose, self.fill, 1, [8, 8, 11.25], 60, Envelope())

    def test_independent_pose_targets_and_no_approvals(self):
        original = self.file.read_bytes()
        first = self.save()
        second = self.save()
        self.assertNotEqual(first.id, second.id)
        self.assertIn("60% overlap", first.name)
        self.assertEqual(original, self.file.read_bytes())
        self.assertEqual(self.source.attrs[SIZES], {"old": [1, 1, 1]})
        self.assertEqual(first.attrs["review_ct_id"], "ct")
        self.assertEqual(first.attrs[PLACEMENT]["region"], "Expansion")
        self.assertEqual(first.attrs[PLACEMENT]["in_range_voxels"], 50)
        self.assertFalse(first.transducer_tracking_results)
        self.assertEqual(set(first.attrs[SIZES]), {t.id for t in first.targets})
        for target, xyz in zip(first.targets, self.fill.points):
            np.testing.assert_array_equal(target.position, xyz)
            self.assertEqual(tuple(target.dims), ("R", "A", "S"))
            [(approval, transform)] = first.virtual_fit_results[target.id]
            self.assertIs(approval, False)
            np.testing.assert_allclose(np.diag([-1, -1, 1, 1]) @ transform.matrix, self.pose)

    def test_only_saved_placements_coalesce_fit_refreshes(self):
        from OpenLIFULib.placement_session import placement_fit_updates
        from OpenLIFULib.session_load_cache import defer_table_refresh
        calls = []
        def refresh():
            if not defer_table_refresh(refresh):
                calls.append(1)
        saved = self.save()
        with placement_fit_updates(self.source):
            refresh()
            refresh()
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(RuntimeError, "load"):
            with placement_fit_updates(saved):
                for _ in range(230):
                    refresh()
                self.assertEqual(len(calls), 2)
                raise RuntimeError("load")
        self.assertEqual(len(calls), 3)
        refresh()
        self.assertEqual(len(calls), 4)

    def test_bad_inputs_and_conflict_do_not_overwrite(self):
        with patch("OpenLIFULib.placement_session.uuid4") as identifier:
            identifier.return_value.hex = "1234567890"
            self.save()
            with self.assertRaises(ValueError):
                self.save()
        self.pose[0, 0] = 2
        with self.assertRaises(ValueError):
            self.save()
        self.pose = np.eye(4)
        self.source.attrs["review_ct_id"] = "changed"
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(len(self.db.get_session_ids("phantom")), 2)
