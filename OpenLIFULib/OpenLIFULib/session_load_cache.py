"""Local session load optimizations. No changes to the segmentation algorithm."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import time

import numpy as np

_refreshes = ContextVar("openlifu_table_refreshes", default=None)


@contextmanager
def batch_table_updates():
    pending = {}
    token = _refreshes.set(pending)
    try:
        yield
    finally:
        _refreshes.reset(token)
        for refresh in pending:
            refresh()


def defer_table_refresh(refresh):
    pending = _refreshes.get()
    if pending is None:
        return False
    pending[refresh] = True
    return True


def _update_array_digest(digest, array):
    """Hash C-order voxel bytes without materializing a full strided volume."""
    if not array.size:
        return
    if array.flags.c_contiguous:
        digest.update(memoryview(array).cast("B"))
        return
    with np.nditer(array, order="C", flags=["external_loop", "buffered"],
                   op_flags=["readonly", "contig"], buffersize=65536) as chunks:
        for chunk in chunks:
            digest.update(memoryview(chunk).cast("B"))


def _payload_digest(key, payload):
    digest = hashlib.sha256(key)
    digest.update(payload)
    return digest.digest()


def foreground_mask(array, skinseg):
    """Single-entry per-user cache for the default mask, keyed by exact input and code."""
    start = time.perf_counter()
    compute = skinseg.compute_foreground_mask
    try:
        import scipy
        import skimage
        path = Path(os.environ["LOCALAPPDATA"]) / "OpenLIFU-Dev" / "Cache" / "foreground-v1.bin"
        digest = hashlib.sha256(Path(skinseg.__file__).read_bytes())
        digest.update(repr((array.shape, array.dtype.str, array.strides,
                            np.__version__, scipy.__version__, skimage.__version__)).encode())
        _update_array_digest(digest, array)
        key = digest.digest()
        if path.is_file() and path.stat().st_size == 64 + (array.size + 7) // 8:
            data = path.read_bytes()
            if data[:32] == key and _payload_digest(key, memoryview(data)[64:]) == data[32:64]:
                mask = np.unpackbits(np.frombuffer(data, np.uint8, offset=64),
                                     count=array.size).reshape(array.shape).view(bool)
                logging.info("Reused foreground mask in %.3f s", time.perf_counter() - start)
                return mask
    except Exception:
        logging.warning("Foreground cache unavailable, using original calculation", exc_info=True)
        return compute(array)
    mask = compute(array)
    if mask.dtype == np.bool_ and mask.shape == array.shape:
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = np.packbits(mask)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                f.write(key)
                f.write(_payload_digest(key, payload))
                f.write(payload)
            tmp.replace(path)
            logging.info("Computed and cached foreground mask in %.3f s", time.perf_counter() - start)
        except OSError:
            logging.warning("Could not save foreground cache", exc_info=True)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    return mask
