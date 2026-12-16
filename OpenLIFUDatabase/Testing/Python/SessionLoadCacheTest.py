"""Offline checks for the session foreground cache."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from OpenLIFULib import session_load_cache as cache


class SessionLoadCacheTest(unittest.TestCase):
    def test_streamed_digest_matches_c_order(self):
        data = np.arange(80 ** 3, dtype=">i2").reshape(80, 80, 80)
        for array in (data, data.T, data[:, ::-1, :], data[::3, :, ::2]):
            with self.subTest(strides=array.strides):
                digest = hashlib.sha256()
                cache._update_array_digest(digest, array)
                self.assertEqual(digest.digest(), hashlib.sha256(array.tobytes(order="C")).digest())

    def test_cache_hit_invalidation_and_corruption(self):
        skinseg = Mock()
        skinseg.__file__ = __file__
        skinseg.compute_foreground_mask.side_effect = lambda a: a > 12
        array = np.arange(45, dtype=np.uint16).reshape(3, 3, 5).T
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOCALAPPDATA=tmp):
            for _ in range(2):
                mask = cache.foreground_mask(array, skinseg)
                self.assertEqual(mask.dtype, np.bool_)
                np.testing.assert_array_equal(mask, array > 12)
            self.assertEqual(skinseg.compute_foreground_mask.call_count, 1)
            array[0, 0, 0] = 50
            np.testing.assert_array_equal(cache.foreground_mask(array, skinseg), array > 12)
            self.assertEqual(skinseg.compute_foreground_mask.call_count, 2)
            path, = Path(tmp).rglob("foreground-v1.bin")
            data = bytearray(path.read_bytes())
            data[-1] ^= 128
            path.write_bytes(data)
            np.testing.assert_array_equal(cache.foreground_mask(array, skinseg), array > 12)
            self.assertEqual(skinseg.compute_foreground_mask.call_count, 3)
