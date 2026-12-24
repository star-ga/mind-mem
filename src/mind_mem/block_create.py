# Copyright 2026 STARGA, Inc.
"""Create-only block writes and read-after-write verification.

``BlockStore.write_block`` persists *or replaces*. A caller that picks an id
by "read the highest, add one" and then calls it can therefore destroy the
record another writer landed under the same id between the read and the
write, and still be told that it succeeded.

This module adds the one primitive every id-minting door needs, the write
that only creates:

* :func:`create_block` writes a block under its ``_id`` and raises
  :class:`BlockExistsError` when a block with that id is already stored. It
  never replaces a record. The store itself decides, under its own lock or
  its own unique key, so the answer holds across processes, threads and,
  for Postgres, across hosts and workspace folders that share one database.
* :func:`land_batch` repeats "pick free ids, create" until every block has
  landed, moving to the next id each time another writer took one.
* :func:`verify_readback` reads a stored block back by its id and compares
  every field that was written before the caller reports success.

The backend classes gain ``create_block`` by inheriting the mixins below, so
the behaviour sits in one place and no backend file grows.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from .admission import AdmissionReceipt, current_admission, require_admission
from .block_provenance import extract_provenance
from .mind_filelock import FileLock

_FALLBACK_LOCK = threading.Lock()


class BlockStoreError(Exception):
    """Raised when a storage operation fails in a BlockStore implementation.

    Re-exported by ``mind_mem.block_store`` so callers can catch
    ``mind_mem.block_store.BlockStoreError`` regardless of which backend is
    active.  ``PostgresBlockStore`` imports and raises this same class. It is
    defined here so the backend mixins below can raise it without importing
    ``block_store``, which imports them.
    """


class BlockExistsError(BlockStoreError):
    """A create-only write found a block already stored under the id."""

    def __init__(self, block_id: str) -> None:
        super().__init__(f"block {block_id!r} already exists; a create-only write never replaces it")
        self.block_id = block_id


class IdSpaceExhausted(BlockStoreError):
    """A door has no free id left in its id space (a day's ``NNN`` run); nothing more was written."""


class WriteVerificationError(BlockStoreError):
    """The record read back by its id is missing or differs from what was written."""


def _admit(block: Mapping[str, Any]) -> AdmissionReceipt:
    block_id = block.get("_id")
    if not block_id:
        raise ValueError("block is missing '_id'; cannot write")
    return require_admission(str(block_id), status=block.get("Status"), provenance=extract_provenance(block))


@contextmanager
def _claim(block: Mapping[str, Any]) -> Iterator[str]:
    """Admit the write of *block*; if the store then refuses it (the id is taken, or the write fails), it is not a landing.

    ``require_admission`` records a landing when it admits, which is before the
    store decides. A claim that loses must not stay in the audit trail as a
    landed id: the record that holds the id was landed by its own writer.
    """
    receipt = _admit(block)
    block_id = str(block["_id"])
    try:
        yield block_id
    except BaseException:
        receipt.landings.discard(block_id)
        raise


def undo_landing_on_error(write: Callable[..., str]) -> Callable[..., str]:
    """Wrap a ``write_block``: when it raises, the landing its admission recorded is taken back.

    A refused write (a stale read-change-write, a failed transaction) wrote
    nothing. Left in the ledger, its id was read by the failed-apply restore
    as a row the apply created, and that restore deleted the record another
    writer holds under the id.
    """

    @functools.wraps(write)
    def wrapper(self: Any, block: dict[str, Any], *args: Any, **kwargs: Any) -> str:
        receipt = current_admission()
        block_id = str(block.get("_id") or "") if isinstance(block, Mapping) else ""
        held = receipt.landings.count(block_id) if receipt is not None else 0
        try:
            return write(self, block, *args, **kwargs)
        except BaseException:
            if receipt is not None and receipt.landings.count(block_id) > held:
                receipt.landings.discard(block_id)
            raise

    return wrapper


def held_now(store: Any, block_id: str) -> dict[str, Any] | None:
    """The record that holds *block_id* now; a store that caches its file list reads that list again first."""
    refresh = getattr(store, "invalidate_cache", None)
    if callable(refresh):
        refresh()
    from .read_own_write import get_by_id_current

    return get_by_id_current(store, block_id)


def create_block(store: Any, block: dict[str, Any]) -> str:
    """Write *block* only if its id is free. Returns the id.

    Raises :class:`BlockExistsError` when the id is taken. A store without a
    native ``create_block`` (a test double, a third-party backend) is served
    by a probe-then-write under one process-wide lock: safe for writers in
    this process, and not a cross-process guarantee. Its ``write_block``
    enforces the admission receipt, as every ``BlockStore`` must.
    """
    native = getattr(store, "create_block", None)
    if callable(native):
        return str(native(block))
    block_id = str(block.get("_id") or "")
    if not block_id:
        raise ValueError("block is missing '_id'; cannot write")
    from .block_cas import ABSENT, expecting

    with _FALLBACK_LOCK, expecting(block_id, ABSENT):  # a real store checks ABSENT again under its own write lock
        if store.get_by_id(block_id) is not None:
            raise BlockExistsError(block_id)
        return str(store.write_block(block))


def _norm(value: Any) -> str:
    return " ".join(str(value).split())


def _written_fields(block: Mapping[str, Any]) -> dict[str, str]:
    """The scalar content fields of *block*, whitespace-normalised: what a store must hand back."""
    return {k: _norm(v) for k, v in block.items() if not str(k).startswith("_") and isinstance(v, (str, int, float, bool))}


def block_digest(block: Mapping[str, Any]) -> str:
    """A short digest of the content fields of *block* (names and normalised values)."""
    return hashlib.sha256(json.dumps(sorted(_written_fields(block).items()), ensure_ascii=True).encode("utf-8")).hexdigest()[:16]


def check_readback(
    record_id: str, written: Mapping[str, Any], stored: Mapping[str, Any] | None, *, escape: Any = None, kept: Any = None
) -> str:
    """Compare every field of *written* with the record read back as *stored*. Returns the digest of *stored*.

    The one read-after-write check every governed door calls, whatever holds
    the record (a block store, a SQLite table, a file). Raises
    :class:`WriteVerificationError` when nothing came back or a written field
    holds another value. *escape* maps a value to the form a store may keep
    instead (the Markdown store escapes each line that it reads as structure);
    *kept* ``(name, value, stored)`` accepts that escaped value when the store
    holds it in another shape (the Markdown store keeps later lines as raw lines).
    """
    if stored is None:
        raise WriteVerificationError(f"read-after-write: {record_id!r} is not in the store")
    for name, expected in _written_fields(written).items():
        accepted = {expected, _norm(shape := written[name] if escape is None else escape(str(written[name])))}
        if _norm(stored.get(name, "")) not in accepted and not (kept is not None and kept(name, shape, stored)):
            raise WriteVerificationError(f"read-after-write: {record_id!r} holds a different {name} than the one written")
    return block_digest(stored)


def verify_readback(store: Any, block: Mapping[str, Any]) -> str:
    """Read *block* back by its id and compare every field written. Returns the digest of the stored record.

    Raises :class:`WriteVerificationError` when the id resolves to nothing or
    to a record that lacks a field of the block or holds another value for it.
    A store may escape a value on write (a line that starts a new block), so
    the stored value is also accepted when it equals the escaped form. The
    Markdown store keeps the second and later lines of a value (and a field
    whose name its parser does not read as a key) as raw lines of the block;
    such a value is accepted when every one of its lines is there, in order.
    """
    from .block_store import _neutralise_value
    from .read_own_write import get_by_id_current

    block_id = str(block.get("_id") or "")
    return check_readback(block_id, block, get_by_id_current(store, block_id), escape=_neutralise_value, kept=_kept_as_raw_lines)


def _kept_as_raw_lines(name: str, value: Any, stored: Mapping[str, Any]) -> bool:
    """True when the record holds *value* as the parser itself reads a ``name: value`` line: that field, and the raw lines in order.

    The parser decides (no second copy of its rules): a later line is a continuation or a raw
    line, and an empty first line makes the field an empty list (an empty field reads as absent).
    """
    from .block_parser import parse_blocks

    alone = parse_blocks(f"[KEPT-0]\n{name}: {value}\n")
    if len(alone) != 1 or _norm(stored.get(name) or "") != _norm(alone[0].get(name) or ""):
        return False
    raw = iter(_norm(line) for line in stored.get("_unparsed") or ())
    return all(any(_norm(line) == held for held in raw) for line in alone[0].get("_unparsed") or ())


def create_verified(store: Any, block: dict[str, Any]) -> str:
    """Create *block* only if its id is free, then read it back. Returns the digest of the stored record."""
    create_block(store, block)
    return verify_readback(store, block)


def verify_text_block(path: str, block_text: str, *, read: Callable[[str], list[dict[str, Any]]]) -> str:
    """Read the block *block_text* back from the file *path* by its id and compare every field. Returns the digest.

    The read-after-write of a door that appends a rendered block to a file
    (the session summaries) instead of writing through a block store. *read* is the reader of a started store.
    """
    from .block_parser import parse_blocks

    written = parse_blocks(block_text)[0]
    block_id = str(written.get("_id") or "")
    found = [b for b in read(path) if str(b.get("_id")) == block_id]
    if len(found) > 1:
        raise WriteVerificationError(f"read-after-write: {block_id!r} is held by {len(found)} blocks in {os.path.basename(path)}")
    return check_readback(block_id, written, found[0] if found else None, kept=_kept_as_raw_lines)


def stored_digest(workspace: str, block_id: str) -> str:
    """The digest of the record *block_id* as the workspace's store holds it now (``""`` when absent)."""
    from .read_own_write import get_by_id_current
    from .storage import get_block_store

    stored = get_by_id_current(get_block_store(workspace), block_id)
    return block_digest(stored) if stored is not None else ""


def create_or_none(store: Any, block: dict[str, Any]) -> str | None:
    """:func:`create_verified`, or ``None`` when another record holds the id (that record is left as it is)."""
    try:
        return create_verified(store, block)
    except BlockExistsError:
        return None


def land_batch(
    store: Any,
    pending: Sequence[Any],
    plan: Callable[[Sequence[Any]], Sequence[tuple[Any, dict[str, Any]]]],
    scope: Callable[[list[str]], AbstractContextManager[Any]],
    *,
    max_rounds: int = 32,
    readback: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Create one block per item of *pending* under ids that are free, whoever else writes.

    Each round calls ``plan(pending)``, which reads the store as it is now
    and returns ``(item, block)`` pairs with ids that look free (an item it
    leaves out is final: a duplicate, or an exhausted id space). The blocks
    are created inside ``scope(ids)`` (the caller's admission scope) with
    :func:`create_block`. When another writer has taken an id in the
    meantime, the round ends, the blocks that landed stay, and the items not
    yet landed go back to ``plan`` with a fresh view of the store. Nothing is
    ever replaced and no block is written twice. Every landed block is read
    back (:func:`create_verified`); *readback*, when given, receives
    ``{id: digest of the stored record}``. Returns the landed blocks.
    """
    landed: list[dict[str, Any]] = []
    for _ in range(max_rounds):
        if not pending:
            return landed
        pairs = list(plan(pending))
        if not pairs:
            return landed
        done = 0
        with scope([str(block["_id"]) for _, block in pairs]):
            for _item, block in pairs:
                try:
                    digest = create_verified(store, block)
                except BlockExistsError:
                    break
                if readback is not None:
                    readback[str(block["_id"])] = digest
                landed.append(block)
                done += 1
        if done == len(pairs):
            return landed
        pending = [item for item, _ in pairs[done:]]
    raise BlockStoreError(f"could not find free ids after {max_rounds} rounds; {len(pending)} item(s) not written")


# ---------------------------------------------------------------------------
# Backend mixins: each backend class inherits the one that fits it.
# ---------------------------------------------------------------------------


def _expect_absent(block_id: str) -> AbstractContextManager[None]:
    from .block_cas import ABSENT, expecting

    return expecting(block_id, ABSENT)


class MarkdownCreateMixin:
    """``create_block`` for the Markdown backend: check and write under one lock."""

    def create_block(self, block: dict[str, Any]) -> str:
        from .block_store import _BLOCK_ID_RE, _locate_block_in_text, _read_corpus_for_edit, _resolve_block_file

        with _claim(block) as block_id:
            if not _BLOCK_ID_RE.match(block_id):
                raise ValueError(f"invalid block id: {block_id!r}")
            target = _resolve_block_file(self._workspace, block_id)  # type: ignore[attr-defined]
            if target is None:
                raise ValueError(f"no canonical file mapping for block id {block_id!r}")
            # A lock path of its own: write_block takes FileLock(target) itself and
            # that lock is not re-entrant inside one process.
            with FileLock(target + ".create"):
                text = _read_corpus_for_edit(target) if os.path.isfile(target) else ""
                if _locate_block_in_text(text, block_id) is not None:
                    raise BlockExistsError(block_id)
                with _expect_absent(block_id):  # checked again by write_block under the file lock
                    return str(self.write_block(block))  # type: ignore[attr-defined]


class PostgresCreateMixin:
    """``create_block`` for Postgres: one INSERT that does nothing on a taken id."""

    def create_block(self, block: dict[str, Any]) -> str:
        with _claim(block):
            return self._insert_new(block)

    def _insert_new(self, block: dict[str, Any]) -> str:
        from .admissibility import is_admissible_status
        from .block_store_postgres import _block_to_row, _sql
        from .rollback_rows import hold_write_gate
        from .undo_journal_pg import capture_after, capture_before

        self._ensure_schema()  # type: ignore[attr-defined]
        block_id, file_path, content, metadata_json = _block_to_row(block)
        sql = _sql(
            self._schema,  # type: ignore[attr-defined]
            "INSERT INTO {s}.blocks (id, file_path, content, metadata, active, updated_at)"
            " VALUES (%s, %s, %s, %s::jsonb, %s, NOW())"
            " ON CONFLICT (id) DO NOTHING RETURNING id",
        )
        params = (block_id, file_path, content, metadata_json, is_admissible_status(block.get("Status")))
        pool = self._get_pool()  # type: ignore[attr-defined]
        try:
            with pool.connection() as conn, conn.transaction():
                hold_write_gate(conn, self._schema)  # type: ignore[attr-defined]  # waits while an undo holds the gate
                row = conn.execute(sql, params).fetchone()
                if row is not None:  # inside an op of an apply: journaled as created (before-image ABSENT)
                    capture_before(conn, self._schema, block_id, None)  # type: ignore[attr-defined]
                    capture_after(conn, self._schema, block_id)  # type: ignore[attr-defined]
        except Exception as exc:
            raise BlockStoreError(f"create_block failed for {block_id!r}: {exc}") from exc
        if row is None:
            raise BlockExistsError(block_id)
        return str(block_id)


class PrimaryCreateMixin:
    """``create_block`` for a read replica adapter: the write goes to the primary."""

    def create_block(self, block: dict[str, Any]) -> str:
        with _claim(block):
            return create_block(self._primary, block)  # type: ignore[attr-defined]


class InnerCreateMixin:
    """``create_block`` for the encrypted wrapper: hold the key for the target, delegate."""

    def create_block(self, block: dict[str, Any]) -> str:
        with _claim(block) as block_id, self._keyed_target(block_id):  # type: ignore[attr-defined]
            return create_block(self._inner, block)  # type: ignore[attr-defined]


class ShardedCreateMixin:
    """``create_block`` for the sharded Postgres store: route like ``write_block``."""

    def create_block(self, block: dict[str, Any], *, tenant_id: str | None = None, namespace: str | None = None) -> str:
        with _claim(block):
            tid = tenant_id or str(block.get("_tenant") or self._default_tenant)  # type: ignore[attr-defined]
            ns = namespace or str(block.get("_namespace") or self._default_namespace)  # type: ignore[attr-defined]
            shard = self._router.shard_for(tid, ns)  # type: ignore[attr-defined]
            return create_block(self._stores[shard.index], block)  # type: ignore[attr-defined]
