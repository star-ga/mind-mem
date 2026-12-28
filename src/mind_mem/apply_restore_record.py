# Copyright 2026 STARGA, Inc.
"""Which file locks the running undo's window holds, so a write inside the window does not wait for its own lock.

``mind_filelock.FileLock`` is not re-entrant inside one process. The undo of
an apply (:func:`mind_mem.record_undo.window`) holds the file lock of every
file it rewrites from its plan through its writes; a writer inside that
window takes the lock through :func:`file_lock`, which does not wait for a
lock the window already holds. The RESTORE record, the busy reply and the
window itself moved to :mod:`mind_mem.apply_undo` and :mod:`mind_mem.record_undo`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from .mind_filelock import FileLock

#: Real paths whose file lock the running undo's window holds.
_HELD: ContextVar[frozenset[str]] = ContextVar("mind_mem_restore_held", default=frozenset())


def file_lock(path: str, timeout: float = 10.0) -> AbstractContextManager[Any]:
    """``FileLock(path)``, or nothing when the undo window of this process holds that lock already."""
    return nullcontext() if os.path.realpath(path) in _HELD.get() else FileLock(path, timeout=timeout)


@contextmanager
def held_paths(paths: Iterable[str]) -> Iterator[None]:
    """Mark *paths* as held by the undo window for the length of the block."""
    token = _HELD.set(_HELD.get() | frozenset(os.path.realpath(p) for p in paths))
    try:
        yield
    finally:
        _HELD.reset(token)
