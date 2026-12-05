# Copyright 2026 STARGA, Inc.
"""Read-change-write doors write a block only while the stored record still equals what they read.

``update_field``, ``append_list_item``, ``supersede_decision`` and the
restamp doors read a block, change it and write the whole block back. A
record another writer changed between the read and the write was replaced by
the stale copy, and the caller was told the write succeeded.

:func:`write_unchanged` takes the digest of the record as the door read it
(:func:`read_for_write`). It writes only when the stored record still has
that digest and raises :class:`StaleBlockError` otherwise:

* On Postgres the check runs inside the write's own transaction, on the row
  locked with ``SELECT ... FOR UPDATE`` (:func:`check_row_unchanged`, called
  from ``PostgresBlockStore.write_block``), so no writer can come between.
* On the Markdown store the check runs inside ``MarkdownBlockStore.write_block``,
  under the file lock the write itself holds (:func:`check_file_unchanged`).
  Up to the 5.0.4 review it ran before that lock, under the create lock only:
  a door that read a record while a failed apply's restore held the file
  lock passed the check, waited, and then wrote the failed apply's version
  back over the restore. The create lock, which ``create_block`` and every
  door here hold, still orders the doors among themselves.

The digest covers every content field, lists and maps included
(:func:`record_digest`).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from .block_create import BlockStoreError

_EXPECT: ContextVar[tuple[str, str] | None] = ContextVar("mind_mem_cas_expect", default=None)
_LOCAL = threading.Lock()


class StaleBlockError(BlockStoreError, ValueError):
    """The stored record changed after the door read it; nothing was written."""

    def __init__(self, block_id: str) -> None:
        super().__init__(f"block {block_id!r} changed after it was read; the write was refused, read it again")
        self.block_id = block_id


def _canon(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_canon(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return " ".join(str(value).split())


def record_fields(block: Mapping[str, Any]) -> dict[str, Any]:
    """Every content field of *block* (lists and maps included), normalised; empty values are left out."""
    return {str(k): _canon(v) for k, v in block.items() if not str(k).startswith("_") and v not in (None, "", [], {}, ())}


def record_digest(block: Mapping[str, Any]) -> str:
    """The digest of every content field of *block*."""
    text = json.dumps(record_fields(block), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def read_for_write(store: Any, block_id: str) -> tuple[dict[str, Any] | None, str]:
    """Read *block_id* for a later :func:`write_unchanged`. Returns ``(block, digest)``; ``(None, "")`` when absent."""
    block = store.get_by_id(block_id)
    return block, record_digest(block) if block is not None else ""


def _postgres(store: Any) -> bool:
    from .rollback_rows import _postgres_target

    return _postgres_target(store) is not None


@contextmanager
def _create_lock(store: Any, block_id: str) -> Iterator[None]:
    """The Markdown create lock of *block_id*'s file; a process lock for a store without one."""
    from .block_store import _resolve_block_file
    from .mind_filelock import FileLock

    workspace = getattr(store, "_workspace", None)
    target = _resolve_block_file(workspace, block_id) if isinstance(workspace, str) else None
    with FileLock(target + ".create") if target else _LOCAL:
        yield


def _refused(block_id: str) -> StaleBlockError:
    """The refusal of a stale write; inside an apply the id is marked so its rollback keeps the other writer's record."""
    from .rollback_rows import note_taken_by_another_writer

    note_taken_by_another_writer(block_id)
    return StaleBlockError(block_id)


def ensure_unchanged(store: Any, block_id: str, seen: str) -> None:
    """Raise :class:`StaleBlockError` when *block_id* no longer has the digest *seen*. Writes nothing.

    A door that writes other records before its read-change-write calls this
    first, so a stale read stops it before any write.
    """
    if read_for_write(store, block_id)[1] != seen:
        raise _refused(block_id)


def write_unchanged(store: Any, block: dict[str, Any], seen: str) -> str:
    """Write *block* only if its stored record still has the digest *seen*. Returns the id.

    Raises :class:`StaleBlockError` when the record changed or was removed
    after the read; the store is then left as it is.
    """
    block_id = str(block.get("_id") or "")
    token = _EXPECT.set((block_id, seen))
    try:
        with nullcontext() if _postgres(store) else _create_lock(store, block_id):
            if not _postgres(store) and read_for_write(store, block_id)[1] != seen:
                raise StaleBlockError(block_id)  # early: a store without the in-write check is served by this one alone
            return str(store.write_block(block))  # checked again inside the write, under its own lock
    except StaleBlockError:
        raise _refused(block_id) from None
    except BlockStoreError as exc:
        if isinstance(exc.__cause__, StaleBlockError):
            raise _refused(block_id) from None
        raise
    finally:
        _EXPECT.reset(token)


def check_file_unchanged(store: Any, path: str, block_id: str) -> None:
    """Inside a Markdown write, under the file lock of *path*: refuse when the record no longer has the digest the door read."""
    expect = _EXPECT.get()
    if expect is None or expect[0] != block_id:
        return
    from .block_parser import get_by_id, parse_file

    stored = get_by_id(parse_file(path), block_id) if os.path.isfile(path) else None
    if stored is None:  # a record the store holds in another of its files
        stored = store.get_by_id(block_id)
    if stored is None or record_digest(stored) != expect[1]:
        raise StaleBlockError(block_id)


def check_row_unchanged(conn: Any, schema: str, block_id: str) -> None:
    """Inside a Postgres write: lock the row and refuse when it no longer has the digest the door read."""
    expect = _EXPECT.get()
    if expect is None or expect[0] != block_id:
        return
    import psycopg

    from .block_store_postgres import _row_to_block, _sql

    sql = _sql(schema, "SELECT id, file_path, content, metadata, created_at, updated_at, active FROM {s}.blocks WHERE id = %s FOR UPDATE")
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        row = cur.execute(sql, (block_id,)).fetchone()
    if row is None or record_digest(_row_to_block(dict(row))) != expect[1]:
        raise StaleBlockError(block_id)
