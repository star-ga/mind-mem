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
  Up to 5.0.3 it ran before that lock, under the create lock only:
  a door that read a record while a failed apply's restore held the file
  lock passed the check, waited, and then wrote the failed apply's version
  back over the restore. The create lock, which ``create_block`` and every
  door here hold, still orders the doors among themselves.

The digest covers every content field, lists and maps included
(:func:`record_digest`).

One expectation type serves every door (5.0.4): :data:`ABSENT` for a
create-only write (``create_block``) or the digest the door read
(:func:`write_unchanged`, :func:`delete_unchanged`). The store checks it
inside the write or the delete, under that operation's own lock
(:func:`check_file_expect`, :func:`check_row_expect`).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from .block_create import BlockExistsError, BlockStoreError, WriteVerificationError, verify_readback
from .read_own_write import get_by_id_current
from .write_version import collecting, written_after

_EXPECT: ContextVar[tuple[str, str] | None] = ContextVar("mind_mem_cas_expect", default=None)
#: The expectation of a create-only write: no record is stored under the id.
ABSENT = "<absent>"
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


def door_read(store: Any, block_id: str) -> str | None:
    """The digest a delete door reads before :func:`delete_unchanged`; ``None`` for a store with no read (a test double)."""
    return read_for_write(store, block_id)[1] if callable(getattr(store, "get_by_id", None)) else None


def read_for_write(store: Any, block_id: str) -> tuple[dict[str, Any] | None, str]:
    """Read *block_id* for a later :func:`write_unchanged`. Returns ``(block, digest)``; ``(None, "")`` when absent."""
    from .read_own_write import get_by_id_current

    block = get_by_id_current(store, block_id)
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
    """The refusal of a stale write (nothing was written, so the apply's undo journal holds no write of it)."""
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
            with collecting() as version:
                written = str(store.write_block(block))  # checked again inside the write, under its own lock
            try:
                verify_readback(store, block)  # the primary holds what was written (a dropped or altered write is refused)
            except WriteVerificationError:
                # Postgres reads back outside the write's lock: a LATER write of another door is not a lost one of ours.
                held = get_by_id_current(store, block_id)
                # a later stamp alone is no proof (a stamp-only touch bumps it): the content must be neither the old nor ours
                if held is None or not (written_after(held, version["at"]) and record_digest(held) not in (seen, record_digest(block))):
                    raise
            return written
    except StaleBlockError:
        raise _refused(block_id) from None
    except BlockStoreError as exc:
        if isinstance(exc.__cause__, StaleBlockError):
            raise _refused(block_id) from None
        raise
    finally:
        _EXPECT.reset(token)


@contextmanager
def expecting(block_id: str, expect: str) -> Iterator[None]:
    """The next write or delete of *block_id* in this context is checked against *expect* (:data:`ABSENT` or a digest)."""
    token = _EXPECT.set((str(block_id), expect))
    try:
        yield
    finally:
        _EXPECT.reset(token)


def current_expectation(block_id: str) -> str | None:
    """The expectation set for *block_id* in this context, or ``None``."""
    expect = _EXPECT.get()
    return expect[1] if expect is not None and expect[0] == str(block_id) else None


#: Set to ``1`` (by the door tests, :func:`strict_doors`): a store write or delete with no expectation raises.
STRICT_ENV = "MIND_MEM_STRICT_DOORS"


class UnconditionalWriteError(BlockStoreError):
    """Strict door mode: a write or delete carried no expectation (neither create-only nor compare-and-set)."""

    def __init__(self, block_id: str) -> None:
        super().__init__(f"block {block_id!r}: a write or delete with no expectation in strict door mode")
        self.block_id = block_id


@contextmanager
def strict_doors() -> Iterator[None]:
    """Strict door mode for this process and its children: every unconditional store write or delete raises."""
    old = os.environ.get(STRICT_ENV)
    os.environ[STRICT_ENV] = "1"
    try:
        yield
    finally:
        os.environ.pop(STRICT_ENV) if old is None else os.environ.__setitem__(STRICT_ENV, old)


def refuse_unconditional(block_id: str) -> None:
    """In strict door mode, raise :class:`UnconditionalWriteError` when *block_id*'s write or delete has no expectation."""
    if current_expectation(block_id) is None and os.environ.get(STRICT_ENV) == "1":
        raise UnconditionalWriteError(block_id)


def _check(block_id: str, expect: str, stored: Mapping[str, Any] | None) -> None:
    if expect == ABSENT:
        if stored is not None:
            raise BlockExistsError(block_id)
    elif stored is None or record_digest(stored) != expect:
        raise StaleBlockError(block_id)


def check_file_expect(store: Any, path: str, block_id: str) -> None:
    """Inside a Markdown write or delete, under the file lock of *path*: refuse when the record does not meet the expectation."""
    refuse_unconditional(block_id)
    expect = current_expectation(block_id)
    if expect is None:
        return
    from .block_lookup import get_by_id_in_file

    # Neither read parses a file whose text does not name the id (a full parse of every file made each create O(corpus)).
    stored = get_by_id_in_file(path, block_id) if os.path.isfile(path) else None
    if stored is None:  # a record the store holds in another of its files
        stored = store.get_by_id(block_id)
    _check(block_id, expect, stored)


def lock_row(conn: Any, schema: str, block_id: str) -> dict[str, Any] | None:
    """Lock the row *block_id* (``FOR UPDATE``) in the caller's transaction and return it with its ``row_xmin``; ``None`` if absent."""
    import psycopg

    from .block_store_postgres import _sql

    sql = _sql(
        schema,
        "SELECT id, file_path, content, metadata, created_at, updated_at, active, xmin::text AS row_xmin"
        " FROM {s}.blocks WHERE id = %s FOR UPDATE",
    )
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        row = cur.execute(sql, (block_id,)).fetchone()
    return None if row is None else dict(row)


def check_row_expect(row: Mapping[str, Any] | None, block_id: str) -> None:
    """Inside a Postgres write or delete, on the row locked by :func:`lock_row`: refuse when it does not meet the expectation."""
    expect = current_expectation(block_id)
    if expect is None:
        return
    from .block_store_postgres import _row_to_block

    stored = None if row is None else _row_to_block({k: v for k, v in row.items() if k != "row_xmin"})
    _check(block_id, expect, stored)


@dataclass(frozen=True)
class DeleteResult:
    """What :func:`delete_unchanged` did: ids removed, ids refused (changed since the read), ids already absent."""

    removed: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()
    missing: tuple[str, ...] = field(default=())


def _verify_gone(store: Any, block_id: str, deleted_at: Any = None, seen: str | None = None) -> None:
    """Read-after-delete: refuse when the primary still holds *block_id* after a delete that reported it removed.

    A record another door made again after the delete (stamped later than *deleted_at*) is that door's, not ours.
    """
    if not callable(getattr(store, "get_by_id", None)):  # a store with no read (a test double) cannot be read back
        return
    held = get_by_id_current(store, block_id)
    remade = bool(seen) and written_after(held, deleted_at) and held is not None and record_digest(held) != seen
    if held is not None and not remade:  # a stamp-only touch of the record we deleted is not a new record
        raise WriteVerificationError(f"read-after-write: {block_id!r} is still in the store after its delete")


def delete_unchanged(store: Any, seen: Mapping[str, str | None]) -> DeleteResult:
    """Delete each id of *seen* only if its stored record still has the digest the door read. Never skips with no word.

    The caller holds the DELETE admission that covers the ids. The check runs
    inside ``delete_block``, under its own lock (file lock, row lock). A
    refused id stays as the other writer left it and is named in ``refused``.

    shortcut: one ``delete_block`` per id (a Markdown file is spliced once per
    id); upgrade to one splice per file when a door deletes thousands at once.
    """
    removed: list[str] = []
    refused: list[str] = []
    missing: list[str] = []
    for block_id, digest in seen.items():
        # An encrypted store opened every file for that read. Its delete would scan the sealed ones, and take each for a broken
        # file. On the other stores the delete is asked: it names a Markdown file that nobody can decode.
        if digest == "" and hasattr(store, "_inner"):
            missing.append(str(block_id))
            continue
        try:  # None: a store with no read; "": the door read no record, so the store checks it is still absent
            with expecting(str(block_id), ABSENT if digest == "" else digest) if digest is not None else nullcontext():
                with collecting() as version:
                    gone = store.delete_block(str(block_id))
                if gone:
                    _verify_gone(store, str(block_id), version["at"], digest)
                    removed.append(str(block_id))
                else:
                    missing.append(str(block_id))
        except (StaleBlockError, BlockExistsError):  # changed, or made again, after the door's read
            refused.append(str(_refused(str(block_id)).block_id))
        except WriteVerificationError as exc:  # stop the batch, and name what this call already removed
            raise WriteVerificationError(f"{exc}; already removed in this call: {removed or 'none'}") from exc
        except BlockStoreError as exc:
            if not isinstance(exc.__cause__, (StaleBlockError, BlockExistsError)):
                exc.add_note(f"already removed in this call: {removed or 'none'}")
                raise
            refused.append(str(_refused(str(block_id)).block_id))
        except Exception as exc:  # a receipt that failed after its delete: the caller learns what is gone
            exc.add_note(f"already removed in this call: {removed or 'none'}")
            raise
    return DeleteResult(tuple(removed), tuple(refused), tuple(missing))
