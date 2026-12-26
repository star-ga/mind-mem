# Copyright 2026 STARGA, Inc.
"""An apply rollback puts back only the rows that the apply wrote.

Up to 5.0.3 a failed apply on Postgres emptied the whole store (``DELETE FROM
blocks``, then the rows of a minimal snapshot), and two applies at once on one
schema lost every record. This module holds:

* :func:`run_apply` runs one apply under a database-wide apply lock (an
  advisory lock the server releases when the holder dies), so two folders on
  one schema apply one after the other. The sharded store has none: refused.
* :func:`before_row_write` / :func:`before_row_delete`: inside every row
  write and delete, the write gate, the row lock, the door's expectation
  check and, inside an op of an apply, the undo journal capture
  (:mod:`mind_mem.undo_journal_pg`).
* :func:`restore_rows_in_tx`, the explicit rewind of ``store.restore``. An
  apply undo never uses it (:mod:`mind_mem.record_undo`).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ._fault_points import fire
from .path_redact import public_cause

#: Seconds an apply waits for another apply on the same database.
APPLY_LOCK_WAIT = 120.0
#: Seconds a row write or delete waits while an operator rollback holds the write gate.
WRITE_GATE_WAIT = 30.0
#: Snapshot ids tried per apply (the second, then ``-2`` .. ``-<n>``).
MAX_SNAPSHOT_IDS = 99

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
        if state is not None:  # the writes of this apply journal their before-images under this snapshot
            from .undo_journal import open_journal

            state.update(snap_id=snap_id, ws=ws)
            open_journal(ws, snap_id)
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


def _postgres_target(store: Any) -> Any:
    """The Postgres store under *store* (through replica and encryption wrappers), or ``None``."""
    for _ in range(4):
        if store is None:
            return None
        if callable(getattr(store, "_get_pool", None)) and isinstance(getattr(store, "_schema", None), str):
            return store
        store = getattr(store, "_primary", None) or getattr(store, "_inner", None)
    return None


def _sharded(store: Any) -> bool:
    """Whether *store*, or a store it wraps, is the sharded Postgres store (by class name: it has no production importer)."""
    for _ in range(4):
        if any(cls.__name__ == "ShardedPostgresBlockStore" for cls in type(store).__mro__):
            return True
        store = getattr(store, "_primary", None) or getattr(store, "_inner", None)
    return False


@contextmanager
def _database_apply_lock(store: Any, wait: float) -> Iterator[None]:
    """Hold the apply lock of the database under *store*; no lock for a file store.

    The sharded store has no apply lock (one per shard would be needed): refused before any change.
    """
    import time

    from .mind_filelock import LockTimeout

    if _sharded(store):
        raise LockTimeout("the sharded store has no apply lock")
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
    from .mind_filelock import LockTimeout

    state: dict[str, Any] = {}
    token = _APPLY.set(state)
    try:
        with _database_apply_lock(store, wait):
            return apply()
    except LockTimeout as exc:
        return False, f"Apply refused before any change: {public_cause(exc)}"
    finally:
        _APPLY.reset(token)


def before_row_write(conn: Any, schema: str, block_id: str) -> None:
    """Inside ``PostgresBlockStore.write_block``: write gate, row lock, expectation check, then the apply's journal capture."""
    from .block_cas import check_row_expect, current_expectation, lock_row, refuse_unconditional
    from .undo_journal_pg import _snap_id, capture_before

    refuse_unconditional(block_id)
    hold_write_gate(conn, schema)
    if current_expectation(block_id) is not None or _snap_id() is not None:
        row = lock_row(conn, schema, block_id)
        check_row_expect(row, block_id)
        capture_before(conn, schema, block_id, row)  # inside an op: the before-image at the apply's first write of the row


def before_row_delete(cur: Any, schema: str, block_id: str) -> None:
    """Inside ``PostgresBlockStore.delete_block``: write gate, row lock, expectation check, journal capture (the delete leaves ABSENT)."""
    from .block_cas import check_row_expect, current_expectation, lock_row, refuse_unconditional
    from .block_store_postgres import _sql
    from .undo_journal_pg import _snap_id, capture_before

    refuse_unconditional(block_id)
    hold_write_gate(cur, schema)  # a rollback's restore window holds it alone
    snap_id = _snap_id()
    if current_expectation(block_id) is None and snap_id is None:
        return
    row = lock_row(cur.connection, schema, block_id)
    check_row_expect(row, block_id)
    capture_before(cur.connection, schema, block_id, row)
    if snap_id is not None and row is not None:  # the delete follows in this transaction: the apply leaves the row absent
        sql = "UPDATE {s}.apply_undo SET wrote_digest = '', wrote_xmin = '' WHERE snap_id = %s AND block_id = %s"
        cur.connection.execute(_sql(schema, sql), (snap_id, block_id))


def write_row(conn: Any, schema: str, block_id: str, sql: Any, params: Any) -> None:
    """The row write of ``PostgresBlockStore.write_block`` in its transaction; inside an op the row it leaves is journaled."""
    from .undo_journal_pg import capture_after
    from .write_version import collecting_now, note_row_write

    before_row_write(conn, schema, block_id)
    conn.execute(sql, params)
    if collecting_now():
        from .block_store_postgres import _sql

        note_row_write(conn, _sql(schema, "SELECT updated_at FROM {s}.blocks WHERE id = %s"), block_id)
    capture_after(conn, schema, block_id)
    fire("after_row_write")  # inside the write's transaction: a crash here lands nothing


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


#: The scope of a snapshot of the whole store. A snapshot of some files lists them instead.
WHOLE_STORE = "*"


def snapshot_manifest(files: list[str], snap_id: str, files_touched: Sequence[str] | None) -> dict[str, Any]:
    """The manifest of a Postgres snapshot: its files and its scope, a list of files or :data:`WHOLE_STORE`."""
    scope: list[str] | str = sorted(set(files_touched)) if files_touched else WHOLE_STORE
    return {"files": files, "version": 2, "snap_id": snap_id, "scope": scope}


def _snapshot_scope(manifest: Any, schema: str, snap_id: str) -> list[str] | None:
    """The files that a rewind clears first, or ``None`` for the whole store; refused when *manifest* does not say.

    A claimed id whose process ended before its snapshot has an empty
    manifest, and up to 5.0.6 a snapshot of the whole store looked like a
    5.0.3 snapshot of a few files. Neither proves that the rows it does not hold may go.
    """
    scope = manifest.get("scope") if isinstance(manifest, dict) else None
    if scope == WHOLE_STORE:
        return None
    if isinstance(scope, list) and scope and all(isinstance(path, str) and path for path in scope):
        return scope
    from .block_create import BlockStoreError

    # snap_id is a checked path component, but a quote is legal in one: doubled, as SQL wants it
    mark = f"""UPDATE "{schema}".snapshots SET manifest = manifest || '{{"scope":"*"}}' WHERE snap_id = '{snap_id.replace("'", "''")}'"""
    raise BlockStoreError(
        f"snapshot {snap_id!r} does not say what it covers, so a rewind could remove rows that it does not hold; nothing was"
        f" changed. Only if you took it of the whole store and it is complete, mark it with `{mark}` and run the rewind again"
    )


def restore_rows_in_tx(conn: Any, schema: str, snap_id: str) -> None:
    """The explicit rewind (``PostgresBlockStore.restore`` under a RESTORE admission): put the snapshot rows back.

    A scoped snapshot rewinds only the rows of its files; a snapshot that is
    marked :data:`WHOLE_STORE` rewinds the whole store; any other is refused.
    No apply undo calls this since 5.0.4 (the undo takes before-images from
    the apply's journal, ``record_undo``).
    """
    from .block_store_postgres import _active_from_status_sql, _sql

    upsert = _sql(
        schema,
        "INSERT INTO {s}.blocks (id, file_path, content, metadata, active)"
        " SELECT sb.block_id, COALESCE(NULLIF(sb.file_path, ''), sb.metadata->>'_source_file', ''),"
        "        sb.content, sb.metadata, {expr}"
        # Derived, not TRUE: a literal re-activated a block quarantined after the snapshot.
        " FROM {s}.snapshot_blocks sb WHERE sb.snap_id = %s"
        " ON CONFLICT (id) DO UPDATE SET file_path = EXCLUDED.file_path, content = EXCLUDED.content,"
        "     metadata = EXCLUDED.metadata, active = EXCLUDED.active, updated_at = NOW()",
        expr=_active_from_status_sql(table="sb"),
    )
    manifest = conn.execute(_sql(schema, "SELECT manifest FROM {s}.snapshots WHERE snap_id = %s"), (snap_id,)).fetchone()[0]
    scope = _snapshot_scope(manifest, schema, snap_id)
    if scope is None:
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks"))
    else:
        conn.execute(_sql(schema, "DELETE FROM {s}.blocks WHERE file_path = ANY(%s)"), (scope,))
    conn.execute(upsert, (snap_id,))
