# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""Open and replace a corpus file through the short refusal Windows gives while another process replaces it.

A writer commits a corpus file with ``os.replace`` under the file's lock. A
reader at a store door holds no such lock, by design: a read never waits for
writers. On POSIX the two never meet, because a replace swaps the name in one
step. On Windows an open of the name while a replace runs is refused with a
sharing violation, and a replace is refused while a reader has the file open.
Both last only as long as the other side's call, so both calls here retry a
sharing violation for a bounded time, judged by the test that
:mod:`mind_mem.mind_filelock` uses for lock contention. After the bound, the
last error is raised as it is: a real denial still names itself. On POSIX the
first error is raised at once, with no wait.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from typing import IO, Callable, TypeVar

from .mind_filelock import _is_lock_contention

_T = TypeVar("_T")

#: How long one open or replace waits through sharing violations, in seconds.
WAIT_BOUND = 2.0
_FIRST_PAUSE = 0.005
_LAST_PAUSE = 0.1


def _waits() -> bool:
    """Whether a sharing violation is waited through: on Windows only."""
    return sys.platform == "win32"


def _through_sharing(call: Callable[[], _T]) -> _T:
    if not _waits():
        return call()
    deadline = time.monotonic() + WAIT_BOUND
    pause = _FIRST_PAUSE
    while True:
        try:
            return call()
        except OSError as exc:
            if not _is_lock_contention(exc) or time.monotonic() + pause > deadline:
                raise
        time.sleep(pause)
        pause = min(pause * 2, _LAST_PAUSE)


def open_corpus(path: str, errors: str = "strict") -> IO[str]:
    """``open(path, "r", encoding="utf-8", errors=errors)`` that waits through a sharing violation on Windows. Reads only."""
    return _through_sharing(lambda: open(path, "r", encoding="utf-8", errors=errors))


def open_corpus_bytes(path: str) -> IO[bytes]:
    """``open(path, "rb")`` that waits through a sharing violation on Windows: a digest or a sealed file. Reads only."""
    return _through_sharing(lambda: open(path, "rb"))


def copy_corpus(src: str, dst: str) -> None:
    """``shutil.copy2(src, dst)`` that waits through a sharing violation on Windows, on either side.

    *src* is read: a live corpus file copied out to a snapshot, a staged
    restore folder, a WAL backup or a preview seed. *dst* is written: in an
    operator restore it is the live corpus file, which a reader can hold open.
    """
    _through_sharing(lambda: shutil.copy2(src, dst))


def replace_corpus(src: str, dst: str) -> None:
    """``os.replace(src, dst)`` that waits through a sharing violation on Windows."""
    _through_sharing(lambda: os.replace(src, dst))
