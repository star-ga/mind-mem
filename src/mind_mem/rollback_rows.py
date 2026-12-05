# Copyright 2026 STARGA, Inc.
"""An apply rollback puts back only the rows that the apply wrote.

Up to 5.0.3 the Postgres restore ran ``DELETE FROM blocks`` and then
re-inserted the rows of the snapshot. The apply takes a minimal snapshot (the
files it touches), so a failed apply on Postgres emptied the whole store,
and two applies at once on one schema lost every record.

This module holds the three parts of the repair:

* :func:`run_apply` runs one apply under a database-wide apply lock (a
  Postgres advisory lock, which the server releases when the holder dies),
  so two workspace folders on one schema apply one after the other, and the
  second sees the ids the first created before it takes a snapshot.
* :func:`keep_before_image` copies each row into the apply's snapshot before
  the apply first rewrites it, so every row the apply changes can go back.
* :func:`rows_written_by_apply` names the ids the apply's proposal scope
  wrote (its landing ledger), and :func:`restore_only` hands them to the
  store for the length of one restore.
* :func:`restore_rows_in_tx` is the Postgres restore. During an apply it
  touches only the ids the apply wrote: a row the snapshot holds goes back
  to its snapshot content, a row that did not exist at the snapshot is
  removed, and every other row stays as it is. Outside an apply (an
  operator rollback) a scoped snapshot restores only the rows of its files.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

#: Seconds an apply waits for another apply on the same database.
APPLY_LOCK_WAIT = 120.0
#: Seconds a row write or delete waits while an operator rollback holds the write gate.
WRITE_GATE_WAIT = 30.0
#: Snapshot ids tried per apply (the second, then ``-2`` .. ``-<n>``).
MAX_SNAPSHOT_IDS = 99

_ROWS: ContextVar[frozenset[str] | None] = ContextVar("mind_mem_rollback_rows", default=None)
_APPLY: ContextVar[dict[str, Any] | None] = ContextVar("mind_mem_apply_running", default=None)


def create_snapshot(ws: str, ts: str, files_touched: Sequence[str] | None = None) -> str:
    """Create a pre-apply snapshot for rollback under a snapshot id no other apply holds. Returns the snap_dir path.

    The id is *ts*, or ``<ts>-2``, ``<ts>-3`` ... when another apply holds it:
    in this workspace (the folder is created only if absent) or, on Postgres,
    in any folder on the schema (the ``snapshots`` row is inserted only if
    absent). A second apply in the same second never replaces the first
    one's snapshot. Routes through the configured BlockStore.
    """
    from . import apply_engine

    store = apply_engine._store_for(ws)
    applied = os.path.join(ws, "intelligence/applied")
    os.makedirs(applied, exist_ok=True)
    for n in range(1, MAX_SNAPSHOT_IDS + 1):
        snap_id = ts if n == 1 else f"{ts}-{n}"
        snap_dir = os.path.join(applied, snap_id)
        try:
            os.mkdir(snap_dir)
        except FileExistsError:
            continue
        if not _claim_snapshot_row(store, snap_id):
            os.rmdir(snap_dir)  # another folder on the schema holds this id
            continue
        state = _APPLY.get()
        if state is not None:  # the writes of this apply keep their before-images under this snapshot
            state.update(snap_id=snap_id, ws=ws)
        store.snapshot(snap_dir, files_touched=list(files_touched) if files_touched else None)
        return snap_dir
    raise RuntimeError(f"no free snapshot id for {ts} after {MAX_SNAPSHOT_IDS} tries")


def _claim_snapshot_row(store: Any, snap_id: str) -> bool:
    """Insert the ``snapshots`` row of *snap_id* only if absent (Postgres); ``True`` for a file store."""
    target = _postgres_target(store)
    if target is None:
        return True
    from .block_store_postgres import _sql

    target._ensure_schema()
    sql = _sql(
        target._schema,
        "INSERT INTO {s}.snapshots (snap_id, manifest) VALUES (%s, '{{}}'::jsonb) ON CONFLICT (snap_id) DO NOTHING RETURNING snap_id",
    )
    with target._get_pool().connection() as conn, conn.transaction():
        return conn.execute(sql, (snap_id,)).fetchone() is not None


def rows_written_by_apply(receipt: Any) -> frozenset[str] | None:
    """The ids a running apply wrote and its restore puts back; outside an apply, the limit already set (``None``: no limit).

    An id whose stale write the apply had refused is left out: another writer
    changed that record after the apply read it, and its record stays.
    """
    from .admission import PROPOSAL

    state = _APPLY.get()
    if state is None:
        return _ROWS.get()  # an operator rollback keeps the limit its caller set (the ids its apply landed)
    if receipt is None or receipt.kind != PROPOSAL:
        return frozenset()  # the apply failed before its proposal scope opened: it wrote nothing
    return frozenset(receipt.landings.block_ids) - frozenset(state.get("taken", ()))


def note_taken_by_another_writer(block_id: str) -> None:
    """Inside an apply, mark *block_id* as written by another writer after the apply read it (a refused stale write)."""
    state = _APPLY.get()
    if state is not None:
        state.setdefault("taken", set()).add(str(block_id))


def apply_written_ids() -> frozenset[str] | None:
    """Inside a running apply: the ids its restore puts back (store writes and file-op edits); ``None`` outside one."""
    from .admission import current_admission

    state = _APPLY.get()
    if state is None:
        return None
    written = _ROWS.get()  # set by restore_snapshot, whose own RESTAMP scope is the open admission there
    if written is None:
        written = rows_written_by_apply(current_admission()) or frozenset()
    return written | (frozenset(state.get("file_ids", ())) - frozenset(state.get("taken", ())))


def note_file_op_ids(ids: Iterable[str]) -> None:
    """Inside an apply, add the ids of the records a direct file op changed."""
    state = _APPLY.get()
    if state is not None:
        state.setdefault("file_ids", set()).update(str(bid) for bid in ids)


@contextmanager
def restore_only(ids: Iterable[str] | None) -> Iterator[None]:
    """Limit the restores inside the block to *ids* (``None``: no limit)."""
    token = _ROWS.set(None if ids is None else frozenset(ids))
    try:
        yield
    finally:
        _ROWS.reset(token)


def _postgres_target(store: Any) -> Any:
    """The Postgres store under *store* (through replica and encryption wrappers), or ``None``."""
    for _ in range(4):
        if store is None:
            return None
        if callable(getattr(store, "_get_pool", None)) and isinstance(getattr(store, "_schema", None), str):
            return store
        store = getattr(store, "_primary", None) or getattr(store, "_inner", None)
    return None


@contextmanager
def _database_apply_lock(store: Any, wait: float) -> Iterator[None]:
    """Hold the apply lock of the database under *store*; no lock for a file store.

    shortcut: the sharded store is not unwrapped (one lock per shard would be
    needed); upgrade when the sharded store gets an apply path of its own.
    """
    import time

    from .mind_filelock import LockTimeout

    target = _postgres_target(store)
    if target is None:
        yield
        return
    target._ensure_schema()
    key = f"mind_mem.apply:{target._schema}"
    deadline = time.monotonic() + wait
    with target._get_pool().connection() as conn:
        while not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0]:
            if time.monotonic() >= deadline:
                raise LockTimeout(f"another apply on schema {target._schema!r} held the apply lock for {wait:.0f}s")
            time.sleep(0.2)
        try:
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def run_apply(store: Any, apply: Callable[[], tuple[bool, str]], *, wait: float = APPLY_LOCK_WAIT) -> tuple[bool, str]:
    """Run *apply* under the database apply lock, marked as a running apply."""
    from .apply_watch import end_watch
    from .mind_filelock import LockTimeout

    state: dict[str, Any] = {}
    token = _APPLY.set(state)
    try:
        with _database_apply_lock(store, wait):
            return apply()
    except LockTimeout as exc:
        return False, f"Apply refused before any change: {exc}"
    finally:
        _APPLY.reset(token)
        end_watch(state)


def keep_before_image(conn: Any, schema: str, block_id: str) -> None:
    """Inside an apply, copy the row *block_id* into the apply's snapshot before its first rewrite.

    Called in the transaction of ``PostgresBlockStore.write_block``. The
    copy is kept once (the first write wins), so the rollback puts back the
    row as it was before this apply, also when the row is outside the files
    the snapshot names or has no file at all.
    """
    from .block_store_postgres import _sql

    snap_id = (_APPLY.get() or {}).get("snap_id")
    if not snap_id:
        return
    conn.execute(
        _sql(
            schema,
            "INSERT INTO {s}.snapshot_blocks (snap_id, block_id, content, metadata, file_path)"
            " SELECT s.snap_id, b.id, b.content, b.metadata, b.file_path FROM {s}.blocks b"
            " JOIN {s}.snapshots s ON s.snap_id = %s WHERE b.id = %s"
            " ON CONFLICT (snap_id, block_id) DO NOTHING",
        ),
        (snap_id, block_id),
    )


def before_row_write(conn: Any, schema: str, block_id: str) -> None:
    """Inside ``PostgresBlockStore.write_block``: refuse a write that misses its expectation (row locked), then keep the before-image."""
    from .block_cas import check_row_expect, current_expectation, lock_row

    hold_write_gate(conn, schema)
    if current_expectation(block_id) is not None:
        check_row_expect(lock_row(conn, schema, block_id), block_id)
    keep_before_image(conn, schema, block_id)


def before_row_delete(cur: Any, schema: str, block_id: str) -> None:
    """Inside ``PostgresBlockStore.delete_block``: hold the write gate, then refuse a delete that misses its expectation (row locked)."""
    from .block_cas import check_row_expect, current_expectation, lock_row

    hold_write_gate(cur, schema)  # a rollback's restore window holds it alone
    if current_expectation(block_id) is not None:
        check_row_expect(lock_row(cur.connection, schema, block_id), block_id)


def write_row(conn: Any, schema: str, block_id: str, sql: Any, params: Any) -> None:
    """The row write of ``PostgresBlockStore.write_block`` in its transaction; inside an apply the result is noted."""
    from .apply_writes import note_row_write

    before_row_write(conn, schema, block_id)
    conn.execute(sql, params)
    note_row_write(conn, schema, block_id)


def write_gate_key(schema: str) -> str:
    """The advisory lock every row write and delete holds shared, and an operator rollback holds alone."""
    return f"mind_mem.write:{schema}"


def hold_write_gate(db: Any, schema: str, wait: float = WRITE_GATE_WAIT) -> None:
    """In a write's transaction: wait (at most *wait* seconds) while a rollback holds the write gate.

    *db* is what the write itself runs its statements on: the connection
    (``write_block``) or the cursor (``delete_block``), so the gate needs no
    call that a store or a test double of that path does not make.
    """
    import time

    from .mind_filelock import LockTimeout

    deadline = time.monotonic() + wait
    sql = "SELECT pg_try_advisory_xact_lock_shared(hashtextextended(%s, 0))"
    while True:
        result = db.execute(sql, (write_gate_key(schema),))
        row = (result if result is not None else db).fetchone()  # a connection returns a cursor; a cursor may return None
        if row is not None and row[0]:
            return
        if time.monotonic() >= deadline:
            raise LockTimeout(f"a rollback on schema {schema!r} held the write gate for {wait:.0f}s")
        time.sleep(0.05)


def snapshot_manifest(files: list[str], snap_id: str, files_touched: Sequence[str] | None) -> dict[str, Any]:
    """The manifest of a Postgres snapshot: its files and, for a minimal snapshot, its scope."""
    manifest: dict[str, Any] = {"files": files, "version": 2, "snap_id": snap_id}
    if files_touched:
        manifest["scope"] = sorted(set(files_touched))
    return manifest


def restore_rows_in_tx(conn: Any, schema: str, snap_id: str) -> None:
    """Put the snapshot rows back inside the caller's transaction, touching only what this restore owns."""
    from .block_store_postgres import _active_from_status_sql, _sql

    upsert = _sql(
        schema,
        "INSERT INTO {s}.blocks (id, file_path, content, metadata, active)"
        " SELECT sb.block_id, COALESCE(NULLIF(sb.file_path, ''), sb.metadata->>'_source_file', ''),"
        "        sb.content, sb.metadata, {expr}"
        # Derived, not TRUE: a literal re-activated a block quarantined after the snapshot.
        " FROM {s}.snapshot_blocks sb WHERE sb.snap_id = %s AND {only}"
        " ON CONFLICT (id) DO UPDATE SET file_path = EXCLUDED.file_path, content = EXCLUDED.content,"
        "     metadata = EXCLUDED.metadata, active = EXCLUDED.active, updated_at = NOW()",
        expr=_active_from_status_sql(table="sb"),
        only=_sql(schema, "sb.block_id = ANY(%s)") if _ROWS.get() is not None else _sql(schema, "TRUE"),
    )
    ids = _ROWS.get()
    if ids is not None:
        _restore_written(conn, schema, snap_id, sorted(ids), upsert)
        return
    manifest = conn.execute(_sql(schema, "SELECT manifest FROM {s}.snapshots WHERE snap_id = %s"), (snap_id,)).fetchone()[0] or {}
    scope = manifest.get("scope") if isinstance(manifest, dict) else None
    if scope:
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks WHERE file_path = ANY(%s)"), (list(scope),))
    else:  # a whole-store snapshot: the restore is a whole-store rewind
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks"))
    conn.execute(upsert, (snap_id,))


def _restore_written(conn: Any, schema: str, snap_id: str, ids: list[str], upsert: Any) -> None:
    """Restore the rows *ids* that an apply wrote; leave every other row alone."""
    from .apply_writes import later_rows, note_kept
    from .block_store_postgres import _sql

    later = set(note_kept(later_rows(conn, schema, ids))) if _APPLY.get() is not None else set()
    ids = [bid for bid in ids if bid not in later]  # another door wrote it after the apply: its row stays
    if not ids:
        return
    in_snapshot = {
        str(row[0])
        for row in conn.execute(
            _sql(schema, "SELECT block_id FROM {s}.snapshot_blocks WHERE snap_id = %s AND block_id = ANY(%s)"), (snap_id, ids)
        ).fetchall()
    }
    # Every row the apply rewrote has its before-image in the snapshot
    # (keep_before_image), so a written id with no copy was created by the apply.
    created = [bid for bid in ids if bid not in in_snapshot]
    if created:
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks WHERE id = ANY(%s)"), (created,))
    conn.execute(upsert, (snap_id, sorted(in_snapshot)))
