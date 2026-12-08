# Copyright 2026 STARGA, Inc.
"""The database time of a Postgres row write or delete, for the read-after-write check that follows it.

A governed door reads a record back after it wrote it (:func:`mind_mem.block_cas.write_unchanged`,
:func:`mind_mem.block_cas.delete_unchanged`). On Postgres that read runs outside any lock, so another
door can write the same record in between. The read then holds a record that is not the one written,
and the check must tell a write that was LOST (the row is as it was before) from one that a LATER
write replaced. The store notes the transaction time of its own statement here (``now()``, the same
clock as the row's ``updated_at``); a row stamped after that time was written by someone else later.

Only the door that asked (:func:`collecting`) pays for the extra statement; with no sink open
:func:`note_row_write` and :func:`note_clock` do nothing, not even a query.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any

_SINK: ContextVar[dict[str, Any] | None] = ContextVar("mind_mem_write_version", default=None)


@contextmanager
def collecting() -> Iterator[dict[str, Any]]:
    """Open a sink: the store's write or delete in this context leaves its database time under ``"at"``."""
    sink: dict[str, Any] = {"at": None}
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


def collecting_now() -> bool:
    """Whether a governed door is collecting a write version now (no sink: the write path does no extra work)."""
    return _SINK.get() is not None


def note_row_write(conn: Any, query: Any, block_id: str) -> None:
    """In the write's transaction, after the upsert: note the ``updated_at`` the row now holds (our own, the row is locked).

    *query* selects ``updated_at`` for one id; the store builds it, so this module needs no database driver.
    """
    sink = _SINK.get()
    if sink is None:
        return
    row = conn.execute(query, (block_id,)).fetchone()
    sink["at"] = row[0] if row is not None else None


def note_clock(db: Any) -> None:
    """In the delete's transaction: note the transaction time (a row stamped later was made after this delete)."""
    sink = _SINK.get()
    if sink is None:
        return
    result = db.execute("SELECT now()")
    row = (result if result is not None else db).fetchone()
    sink["at"] = row[0] if row is not None else None


def written_after(record: Any, at: Any) -> bool:
    """True when *record* (as a store read it) was last written strictly after the time *at* noted for our own statement."""
    if at is None or not isinstance(record, dict):
        return False
    stamp = record.get("_updated_at")
    try:
        later = datetime.fromisoformat(str(stamp)) > at if isinstance(at, datetime) else False
    except (TypeError, ValueError):
        return False
    return bool(later)
