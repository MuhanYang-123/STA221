"""Shared identities and bounded-memory video access for frozen-model inference."""
import hashlib
import inspect
import json
import mmap
from contextlib import contextmanager
from pathlib import Path
import fcntl

import numpy as np
import tifffile
import torch

LEVELS = [[40., 220.], [80., 350.], [120., 480.], [160., 600.]]


def fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    partial = path.with_name(path.name + '.partial')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False))
    partial.replace(path)


def save_csv(path, rows):
    import csv
    partial = path.with_name(path.name + '.partial')
    with partial.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def release_pages(mapped):
    try:
        mapped._mmap.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        pass


class Reader:
    def __init__(self, path, dtype=None):
        self.path = Path(path)
        self.tif = tifffile.TiffFile(self.path)
        self.shape = tuple(self.tif.series[0].shape)
        self.dtype = self.tif.series[0].dtype
        if (len(self.shape) != 3 or len(self.tif.series) != 1
                or len(self.tif.pages) != self.shape[0]
                or tuple(self.tif.pages[0].shape) != self.shape[1:]):
            self.close()
            raise ValueError('Expected grayscale TYX TIFF, one frame per page: %s' % path)
        if dtype is not None and self.dtype != np.dtype(dtype):
            self.close()
            raise ValueError('Unexpected dtype: %s' % path)
        self.mapped = None
        try:
            self.mapped = tifffile.memmap(self.path, mode='r')
        except (ValueError, OSError):
            pass

    def block(self, start, count):
        if self.mapped is not None:
            result = self.mapped[start:start+count].copy()
            release_pages(self.mapped)
            return result
        return np.stack([self.tif.pages[n].asarray() for n in range(start, start+count)])

    def close(self):
        if getattr(self, 'mapped', None) is not None:
            self.mapped._mmap.close()
        if getattr(self, 'tif', None) is not None:
            self.tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

