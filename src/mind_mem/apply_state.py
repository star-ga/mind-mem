# Copyright 2026 STARGA, Inc.
"""The rollback lock rule: an operator rollback runs under the same workspace and database locks as an apply.

Up to 5.0.3 this module also wrote ``APPLIED_STATE.json``
(version 1: digests of the landed records and files) and refused a
rollback when any of them changed. Since 5.0.4 the apply seals its undo
journal into the snapshot as ``APPLIED_STATE.json`` version 2
(:mod:`mind_mem.undo_journal`), and the rollback compares each record with
what the apply wrote, digest and write id (:func:`mind_mem.apply_rollback.rollback_applied`).
:func:`holding_apply_locks` runs the rollback, ``mm apply-undo`` and
``mm wal-replay`` under the workspace and database apply locks.
"""

from __future__ import annotations

import functools
import hashlib
import os
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, TypeVar, cast

from .path_redact import redacted_cause

T = TypeVar("T")

#: Seconds a rollback waits for the workspace apply lock.
ROLLBACK_LOCK_WAIT = 30.0
_KEPT_LIVE = ("mind-mem.json", ".spec_binding.json")  # a restore keeps these live (apply_engine._live_config_kept)


def _sha(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _reader(ws: str) -> tuple[Any, bool]:
    """The store to read records from (the Postgres primary, never a replica) and whether it is Postgres."""
    from .apply_engine import _store_for
    from .rollback_rows import _postgres_target

    store = _store_for(ws)
    target = _postgres_target(store)
    return (target if target is not None else store), target is not None


def holding_apply_locks(fn: Callable[..., T], refused: Any = False, wait: float | None = None) -> Callable[..., T]:
    """Run ``fn(ws, ...)`` under the workspace apply lock and the database apply lock; *refused* when either is held.

    *wait* replaces the seconds to wait for each lock (0: take it now or be refused).

    The store starts first: a failed encrypted start raises its cause, and is never reported as a lock.
    """

    @functools.wraps(fn)
    def wrapper(ws: str, *args: Any, **kwargs: Any) -> T:
        from .apply_engine import _get_workspace_lock_path, _store_for
        from .mind_filelock import FileLock, LockTimeout
        from .rollback_rows import APPLY_LOCK_WAIT, _database_apply_lock

        store = _store_for(os.path.realpath(ws))
        for_workspace, for_database = (ROLLBACK_LOCK_WAIT, APPLY_LOCK_WAIT) if wait is None else (wait, wait)
        with ExitStack() as held:
            try:
                held.enter_context(FileLock(_get_workspace_lock_path(os.path.realpath(ws)), timeout=for_workspace))
                held.enter_context(_database_apply_lock(store, for_database))
            except LockTimeout as exc:
                print(f"ERROR: refusing rollback: an apply holds the lock ({redacted_cause(exc, ws)})")
                return cast(T, refused)
            except OSError as exc:
                print(f"ERROR: refusing rollback: the apply lock cannot be taken ({redacted_cause(exc, ws)})")
                return cast(T, refused)
            return fn(ws, *args, **kwargs)

    return wrapper
