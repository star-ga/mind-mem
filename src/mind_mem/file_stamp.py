# Copyright 2026 STARGA, Inc.
"""When the stamps of a file can stand for its content.

A new file can get the inode of the one that was deleted before it, and two writes inside one tick of the file clock leave the
same size and the same times. So equal stamps prove nothing for a file that changed a moment ago. An answer that decides what
is served, which folder is trusted or what is sealed is kept only for a file that was at rest when it was read.
"""

from __future__ import annotations

import os
import time

__all__ = ["REST_NS", "at_rest", "stamp"]

#: Two seconds cover the coarsest file clock in use (FAT).
REST_NS = 2_000_000_000


def stamp(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """What tells two states of one path apart without reading it."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def at_rest(st: os.stat_result) -> bool:
    """True when the last change is so old that each later one gets another stamp. Ask with a stat from BEFORE the read."""
    return max(st.st_mtime_ns, st.st_ctime_ns) + REST_NS < time.time_ns()
