# Copyright 2026 STARGA, Inc.
"""An operator rollback holds the write locks of what it restores from its later-write check through the restore.

Up to the 5.0.4 review ``apply_engine.rollback`` checked that nothing the
restore touches changed after the apply (``apply_state.later_write_refusal``)
and then restored, with no lock between the two steps. A door that wrote in
between lost its write, and the rollback reported success:

* Markdown: a decision another door wrote into the restored file was gone
  (the file went back whole), and a new file another door created in a
  snapshotted folder would have been removed as an orphan.
* Postgres: a landed row another door rewrote went back to its before-image.

:func:`restore_window` is entered before the check and left after the
restore:

* Markdown: it holds ``FileLock`` of every file the restore rewrites or
  removes, the lock each door's write of that file takes, and it limits the
  orphan sweep to the files the apply created (``APPLIED_STATE.json``), so a
  file created by another door is never removed.
* Postgres: it holds the write gate (:func:`mind_mem.rollback_rows.write_gate_key`)
  alone; every row write and delete holds it shared in its transaction.

A lock that is not free within ``ROLLBACK_LOCK_WAIT`` refuses the rollback
before anything changes.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from .apply_state import _KEPT_LIVE, ROLLBACK_LOCK_WAIT, _load
from .mind_filelock import FileLock, LockTimeout


def _restored_files(ws: str, snap_dir: str, created: list[str]) -> list[str]:
    """Every file the restore of *snap_dir* rewrites (its manifest) or removes (the files the apply created), sorted."""
    from .block_store import _read_manifest
    from .corpus_registry import is_ledger_target

    manifest = _read_manifest(snap_dir) or {}
    rels = {str(f) for f in manifest.get("files", [])} | set(created)
    paths = []
    for rel in rels:
        if os.path.basename(rel) in _KEPT_LIVE or is_ledger_target(ws, rel):
            continue
        path = os.path.realpath(os.path.join(ws, rel))
        if path.startswith(os.path.realpath(ws) + os.sep) and os.path.isdir(os.path.dirname(path)):
            paths.append(path)
    return sorted(paths)


@contextmanager
def _write_gate(target: Any, wait: float) -> Iterator[None]:
    """Hold the Postgres write gate of *target*'s schema alone (session lock on its own connection)."""
    from .rollback_rows import write_gate_key

    key = write_gate_key(target._schema)
    deadline = time.monotonic() + wait
    with target._get_pool().connection() as conn:
        while not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0]:
            if time.monotonic() >= deadline:
                raise LockTimeout(f"a write on schema {target._schema!r} held the write gate for {wait:.0f}s")
            time.sleep(0.05)
        try:
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


@contextmanager
def restore_window(ws: str, snap_dir: str) -> Iterator[str | None]:
    """Hold what the rollback of *snap_dir* restores against every other door; yields a refusal when a lock is not free."""
    from .apply_state import _reader
    from .snapshot_orphans import only_orphans

    state, _reason = _load(snap_dir)
    created = sorted((state or {}).get("orphans", {}))
    with ExitStack() as held:
        try:
            reader, postgres = _reader(ws)
            if postgres:
                held.enter_context(_write_gate(reader, ROLLBACK_LOCK_WAIT))
            else:
                for path in _restored_files(ws, snap_dir, created):
                    held.enter_context(FileLock(path, timeout=ROLLBACK_LOCK_WAIT))
                held.enter_context(only_orphans(created))
        except (LockTimeout, OSError) as exc:
            yield f"another door holds a lock on what the rollback restores ({exc})"
            return
        yield None
