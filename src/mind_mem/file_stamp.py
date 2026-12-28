# Copyright 2026 STARGA, Inc.
"""When the stamps of a file can stand for its content.

A new file can get the inode of the one that was deleted before it, and two writes inside one tick of the file clock leave the
same size and the same times. So equal stamps prove nothing for a file that changed a moment ago. An answer that decides what
is served or which folder is trusted is kept only for a file that was at rest when it was read, or beside the digest of its bytes.

Limit: a clock that is set back by more than two seconds can give an old time again. Only a digest does not depend on a clock.
"""

from __future__ import annotations

import hashlib
import os
import time

from .file_share import open_bytes

__all__ = ["REST_NS", "at_rest", "digest_of", "mark", "stamp"]

#: Two seconds cover the coarsest file clock in use (FAT).
REST_NS = 2_000_000_000


def stamp(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """What tells two states of one path apart without reading it."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def at_rest(st: os.stat_result) -> bool:
    """True when the last change is so old that each later one gets another stamp. Ask with a stat from BEFORE the read."""
    return max(st.st_mtime_ns, st.st_ctime_ns) + REST_NS < time.time_ns()


def digest_of(path: str) -> str:
    """The SHA-256 of the bytes of *path*."""
    seen = hashlib.sha256()
    with open_bytes(path) as handle:
        while chunk := handle.read(1 << 20):
            seen.update(chunk)
    return seen.hexdigest()


def mark(path: str) -> tuple[object, ...]:
    """What stands for the content of the regular file *path*: its stamps when it is at rest, else the digest of its bytes.

    Ask before the read, and keep the answer only when the mark is the same after it.
    """
    st = os.stat(path)
    return ("at rest", *stamp(st)) if at_rest(st) else ("bytes", digest_of(path))
