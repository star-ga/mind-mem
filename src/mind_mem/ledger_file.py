# Copyright 2026 STARGA, Inc.
"""One lock around the read, the change and the write of a JSON record that several processes change.

The load gate and the weight promotions keep such a record. Up to 5.0.7 each
writer read it, changed its own copy and wrote that back, so of two writers at
one time the second took away the entry of the first with no error.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .mind_filelock import FileLock, LockTimeout
from .private_files import make_dirs

#: How long a writer waits for those before it. Each holds the lock for one read and one write, never for an audit.
LOCK_WAIT_SECONDS = 30.0


@contextmanager
def changing(path: Path) -> Iterator[None]:
    """Hold the lock of the record *path*: read it, change it and write it inside. A missing folder is made.

    Raises :class:`TimeoutError`, an ``OSError``, when the lock stays taken; nothing was read then.
    """
    make_dirs(path.parent)
    lock = FileLock(str(path), timeout=LOCK_WAIT_SECONDS)
    try:
        lock.acquire()
    except LockTimeout as exc:
        raise TimeoutError(f"{path.name} is in use by another process; try again") from exc
    try:
        yield
    finally:
        lock.release()
