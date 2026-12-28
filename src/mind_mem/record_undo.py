# Copyright 2026 STARGA, Inc.
"""The one undo of an apply: record by record from its undo journal, never a whole file, never a snapshot copy.

Up to 5.0.3 five paths undid an apply, each its own way
(``restore_records``, ``undo_wal_entry``, ``replay_wal_entry``, the legacy
replay, the whole-file ``MarkdownBlockStore.restore`` and the Postgres
``_restore_written``), and each round's repair reached only some of them.
The failed apply, the busy-window retry, the crash replay and the operator
rollback now all call :func:`undo_records`.

1. **Plan**, under the window locks (Markdown: the file lock of every file in
   the journal, sorted; Postgres: the write gate alone). For each journal
   record read the live state and decide:

   * live equals ``before``: done, nothing to do;
   * live is what the apply wrote (same digest, same write id) and no other
     writer wrote it between two writes of the apply: restore;
   * anything else: keep, with a reason (``changed``, ``removed``,
     ``rewritten_same_content``, ``foreign_between``, ``wid_unknown``,
     ``duplicate_id``: the file holds the id two times, so which one to
     restore is not known; ``absent_wid_unknown``: the apply removed the
     record, and with no tombstone write id a door's later create and delete
     look the same).

2. Mode ``best_effort`` (failed apply, busy retry, crash replay) restores
   what it can. Mode ``all_or_none`` (operator rollback) refuses and writes
   nothing when any record is kept, or when a file of the journal holds any
   id two times.
3. **Execute**: Markdown splices each record through ``_atomic_write`` (new
   write ids; the undo's writes are not apply writes, so not journaled);
   Postgres runs one transaction.
4. A file the apply created is removed only when it then holds no record and
   only whitespace; otherwise it is kept and named.

Records outside the journal are never read for writing, never spliced and
never named as reinstated. A Markdown journal names each file relative to the
workspace; a path that leaves the workspace of the call is never written and
is named ``outside_workspace``. On Postgres the execute step locks each
row again and checks the decision again in its one transaction; a decision
that moved rolls it back and raises :class:`UndoWindowBusy`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

from ._fault_points import fire
from .observability import get_logger
from .path_redact import public_cause
from .record_gaps import digest as gap_digest
from .record_gaps import gaps, is_gap
from .record_gaps import name as gap_name
from .record_gaps import splice as splice_gap
from .undo_journal import Journal, Record

_log = get_logger("record_undo")
BEST_EFFORT, ALL_OR_NONE = "best_effort", "all_or_none"
OUTSIDE = "outside_workspace"
#: Seconds the undo waits for each lock of its window.
UNDO_LOCK_WAIT = 30.0


class UndoWindowBusy(RuntimeError):
    """The undo could not take its locks in time, or (Postgres) a row moved after its plan; nothing was written.

    The text says only that; each door says what stays pending (a failed apply's undo does, a refused rollback does not).
    """


@dataclass(frozen=True)
class UndoResult:
    """What an undo did: ids put back, ids removed (the apply's creations), ids kept with a reason, files kept."""

    restored: tuple[str, ...] = ()
    withdrawn: tuple[str, ...] = ()
    kept: dict[str, str] = field(default_factory=dict)
    kept_files: tuple[str, ...] = ()
    refused: bool = False
    done: tuple[str, ...] = ()

    @property
    def ids(self) -> list[str]:
        return sorted(set(self.restored) | set(self.withdrawn))


def _gap_decision(rec: Record, live: str | None) -> str:
    """A gap goes back only while its live text is exactly what the apply wrote."""
    if gap_digest(live) == gap_digest(rec.before):
        return "done"
    if rec.foreign:
        return "foreign_between"
    return "restore" if gap_digest(live) == rec.wrote else "changed"


def _md_decision(rec: Record, live_seg: str | None, live_wid: str) -> str:
    from .apply_writes import _digest

    if is_gap(rec.block_id):
        return _gap_decision(rec, live_seg)
    if _digest(live_seg) == _digest(rec.before):
        return "done"
    if rec.foreign:
        return "foreign_between"
    if live_seg is None:  # an absent record has no write id, so "the apply removed it" is not told from a door's delete
        return "absent_wid_unknown" if rec.wrote == "" else "removed"
    if _digest(live_seg) != rec.wrote:
        return "changed"
    if not live_wid or not rec.wrote_wid:
        return "wid_unknown"
    return "restore" if live_wid == rec.wrote_wid else "rewritten_same_content"


def _pg_decision(rec: Record, row: dict[str, Any] | None) -> str:
    from .undo_journal_pg import row_digest

    live = row_digest(row)
    before = "" if rec.before is None else row_digest({"id": rec.block_id, **rec.before})
    if live == before and (row is None) == (rec.before is None):
        return "done"
    if rec.foreign:
        return "foreign_between"
    if row is None:  # no xmin on an absent row; kept and named until a delete leaves a tombstone write id
        return "absent_wid_unknown" if rec.wrote == "" else "removed"
    if live != rec.wrote:
        return "changed"
    xmin = str(row.get("row_xmin") or "")
    if not xmin or not rec.wrote_wid:
        return "wid_unknown"
    return "restore" if xmin == rec.wrote_wid else "rewritten_same_content"


def resolved(ws: str, journal: Journal) -> tuple[Journal, dict[str, str], list[str]]:
    """*journal* with each file path resolved against the real workspace *ws*.

    Returns ``(journal, kept, kept_files)``: a record or created file whose path leaves *ws* is
    dropped from the journal, never written, and named (``outside_workspace``).
    """
    root = os.path.realpath(ws)

    def full(where: str) -> str | None:
        path = os.path.realpath(os.path.join(root, where))
        return path if path.startswith(root + os.sep) else None

    records: dict[tuple[str, str], Record] = {}
    kept: dict[str, str] = {}
    for (where, bid), rec in journal.records.items():
        path = full(where) if where else ""
        if path is None:
            kept[gap_name(where, bid) if is_gap(bid) else bid] = OUTSIDE
            continue
        records[(path, bid)] = replace(rec, where=path) if path else rec
    created = {c: full(c) for c in journal.created_files}
    trails = {path: n for path, n in ((full(w), n) for w, n in journal.trails.items()) if path}
    out = replace(journal, records=records, created_files=frozenset(p for p in created.values() if p), trails=trails)
    return out, kept, sorted(c for c, p in created.items() if p is None)


@contextmanager
def window(ws: str, journal: Journal, target: Any) -> Iterator[None]:
    """Hold every lock the undo of *journal* (resolved) writes under; raise :class:`UndoWindowBusy` when one is not free in time.

    On an encrypted workspace each sealed file is unsealed after its lock is held, and sealed again at exit.
    """
    from .apply_restore_record import held_paths
    from .mind_filelock import FileLock, LockTimeout
    from .rollback_window import _write_gate, unsealed

    paths = sorted({where for where, _bid in journal.records if where} | set(journal.created_files))
    with ExitStack() as held:
        try:
            for path in paths:
                if os.path.isdir(os.path.dirname(path)):
                    held.enter_context(FileLock(path, timeout=UNDO_LOCK_WAIT))
            if target is not None and any(where == "" for where, _bid in journal.records):
                held.enter_context(_write_gate(target, UNDO_LOCK_WAIT))
        except (LockTimeout, OSError) as exc:
            held.close()
            raise UndoWindowBusy(f"the undo could not take its locks ({public_cause(exc)}); nothing was written") from exc
        held.enter_context(held_paths(paths))
        held.enter_context(unsealed(ws, paths))
        yield


def _read(path: str) -> str:
    from .block_store import _read_corpus_for_edit

    return _read_corpus_for_edit(path) if os.path.isfile(path) else ""


def plan(ws: str, journal: Journal, target: Any) -> dict[tuple[str, str], str]:
    """Inside :func:`window`: the decision for each journal record (``restore``, ``done`` or a keep reason)."""
    from . import write_ids
    from .apply_writes import record_segments
    from .block_cas import lock_row

    out: dict[tuple[str, str], str] = {}
    from .apply_text_ops import duplicate_ids

    by_file: dict[str, list[Record]] = {}
    for rec in journal.records.values():
        by_file.setdefault(rec.where, []).append(rec)
    for where, recs in sorted(by_file.items()):
        if where == "":
            if target is None:
                out.update({("", r.block_id): "wid_unknown" for r in recs})
                continue
            with target._get_pool().connection() as conn:
                for rec in recs:
                    out[("", rec.block_id)] = _pg_decision(rec, lock_row(conn, target._schema, rec.block_id))
            continue
        text = _read(where)
        segments, wids = {**record_segments(text), **gaps(text)}, write_ids.read(where)
        doubled = duplicate_ids(text)
        for rec in recs:
            decision = _md_decision(rec, segments.get(rec.block_id), wids.get(rec.block_id, ""))
            out[(where, rec.block_id)] = "duplicate_id" if rec.block_id in doubled else decision
    return out


def _doubled_elsewhere(ws: str, journal: Journal) -> dict[str, str]:
    """Each id that a file of *journal* holds two times and its snapshot copy did not: a double that came after the snapshot."""
    from .apply_text_ops import duplicate_ids

    files = sorted({where for where, _bid in journal.records if where})
    root = os.path.realpath(ws)
    copies = os.path.join(root, "intelligence", "applied", journal.snap_id)
    out: dict[str, str] = {}
    for where in files:
        before = _doubled_in_copy(os.path.join(copies, os.path.relpath(where, root)))
        out.update({bid: "duplicate_id" for bid in sorted(duplicate_ids(_read(where)) - before)})
    return out


def _doubled_in_copy(path: str) -> set[str]:
    """The ids that a snapshot copy holds two times, opened when it is sealed. A copy that cannot be read excuses no id."""
    from .apply_text_ops import duplicate_ids
    from .sealed_text import text_of
    from .storage.refusal import StoreRefused

    try:
        return duplicate_ids(text_of(path)) if os.path.isfile(path) else set()
    except (OSError, ValueError, StoreRefused) as exc:
        _log.warning("undo_copy_not_read", file=os.path.basename(path), reason=public_cause(exc))
        return set()


def _withdraw(text: str, block_id: str) -> str:
    """*text* without the record *block_id* and the one blank separator line an append put before it."""
    from .block_store import _locate_block_in_text

    loc = _locate_block_in_text(text, block_id)
    if loc is None:
        return text
    start, end, _old = loc
    lines = text.split("\n")
    start -= 1 if start > 0 and not lines[start - 1].strip() else 0
    del lines[start:end]
    out = "\n".join(lines)
    return out if not out or out.endswith("\n") else out + "\n"


def _execute_md(where: str, recs: list[Record], trail: int | None) -> list[str]:
    """Put back the records, then the gaps, of one file; returns the gaps that have no place in it any more."""
    from .block_store import _atomic_write
    from .record_restore import _splice

    text = _read(where)
    records = [rec for rec in recs if not is_gap(rec.block_id)]
    for rec in records:
        text = _splice(text, rec.block_id, rec.before) if rec.before is not None else _withdraw(text, rec.block_id)
    unplaced = []
    for rec in recs:
        if is_gap(rec.block_id):
            spliced = splice_gap(text, rec.block_id, rec.before)
            unplaced += [rec.block_id] if spliced is None else []
            text = text if spliced is None else spliced
    if trail is not None and any(rec.before is None for rec in records) and text.strip():
        text = text.rstrip("\n") + "\n" * trail  # a withdrawn append leaves the separator it added: whitespace only
    _atomic_write(where, text)  # the window holds this file's lock
    return unplaced


def _execute_pg(target: Any, recs: list[Record]) -> None:
    """One transaction: lock each row again, decide again, write only a ``restore``; else roll back and raise busy."""
    import json

    from .block_cas import lock_row
    from .block_store_postgres import _active_from_status_sql, _sql

    insert = (
        "INSERT INTO {s}.blocks (id, file_path, content, metadata, active, created_at, updated_at)"
        " SELECT b.id, b.file_path, b.content, b.metadata, {expr}, COALESCE(b.created_at, NOW()), COALESCE(b.updated_at, NOW())"
        " FROM (SELECT %s AS id, %s AS file_path, %s AS content, %s::jsonb AS metadata,"
        " %s::timestamptz AS created_at, %s::timestamptz AS updated_at) b"
    )
    update = " ON CONFLICT (id) DO UPDATE SET file_path = EXCLUDED.file_path, content = EXCLUDED.content,"
    update += " metadata = EXCLUDED.metadata, active = EXCLUDED.active, updated_at = EXCLUDED.updated_at"  # the before time
    expr = _active_from_status_sql(table="b")
    upsert = _sql(target._schema, insert + update, expr=expr)
    put_back = _sql(target._schema, insert + " ON CONFLICT (id) DO NOTHING RETURNING id", expr=expr)
    with target._get_pool().connection() as conn, conn.transaction():
        for rec in recs:
            row = lock_row(conn, target._schema, rec.block_id)
            if _pg_decision(rec, row) != "restore":  # another writer, with no write gate, wrote it after the plan
                raise UndoWindowBusy(f"record {rec.block_id} changed after the undo's plan; nothing was written")
            if rec.before is None:
                conn.execute(_sql(target._schema, "DELETE FROM {s}.blocks WHERE id = %s"), (rec.block_id,))
                continue
            meta = rec.before.get("metadata")
            params = (
                rec.block_id,
                rec.before.get("file_path") or "",
                rec.before.get("content"),
                json.dumps(meta) if meta is not None else None,
                rec.before.get("created_at"),
                rec.before.get("updated_at"),
            )
            if row is None and conn.execute(put_back, params).fetchone() is None:
                raise UndoWindowBusy(f"record {rec.block_id} was made again after the undo's plan; nothing was written")
            if row is not None:
                conn.execute(upsert, params)


def _created_files(journal: Journal) -> tuple[list[str], list[str]]:
    """``(removed, kept)``: a file the apply created goes only when it holds no record and only whitespace."""
    from .apply_writes import record_segments

    removed, kept = [], []
    for path in sorted(journal.created_files):
        if not os.path.isfile(path):
            continue
        text = _read(path)
        if text.strip() or record_segments(text):
            kept.append(path)
            continue
        os.remove(path)
        removed.append(path)
    return removed, kept


def undo_records(
    ws: str,
    journal: Journal,
    mode: str,
    *,
    target: Any = None,
    scope: Callable[[UndoResult], AbstractContextManager[Any]] | None = None,
) -> UndoResult:
    """Undo the apply of *journal* (module text). *scope* opens the RESTORE admission with the plan, before any write.

    Raises :class:`UndoWindowBusy` when a lock is not free in time, or (Postgres) when a row moved
    after the plan; nothing was written then.
    """
    journal, kept, outside_files = resolved(ws, journal)
    root = os.path.realpath(ws)

    def named(key: tuple[str, str]) -> str:
        return gap_name(os.path.relpath(key[0], root).replace(os.sep, "/"), key[1]) if is_gap(key[1]) else key[1]  # one name on every OS

    with window(ws, journal, target):
        decisions = plan(ws, journal, target)
        fire("undo_plan")
        restore = [journal.records[k] for k, d in sorted(decisions.items()) if d == "restore"]
        kept.update({named(k): d for k, d in sorted(decisions.items()) if d not in ("restore", "done")})
        if mode == ALL_OR_NONE:
            kept.update(_doubled_elsewhere(ws, journal))
        done = tuple(sorted(k[1] for k, d in decisions.items() if d == "done" and not is_gap(k[1])))
        restored = tuple(sorted(r.block_id for r in restore if r.before is not None and not is_gap(r.block_id)))
        withdrawn = tuple(sorted(r.block_id for r in restore if r.before is None and not is_gap(r.block_id)))
        preview = UndoResult(restored, withdrawn, kept, tuple(outside_files), mode == ALL_OR_NONE and bool(kept), done)
        if preview.refused:
            return preview
        with scope(preview) if scope is not None else nullcontext():
            by_file: dict[str, list[Record]] = {}
            for rec in restore:
                by_file.setdefault(rec.where, []).append(rec)
            for where, recs in sorted(by_file.items()):
                if where == "":
                    _execute_pg(target, recs)
                else:
                    kept.update({named((where, g)): "gap_unplaced" for g in _execute_md(where, recs, journal.trails.get(where))})
                fire("undo_file")
            _removed, kept_files = _created_files(journal)
            kept_files = sorted(kept_files + outside_files)
    if kept or kept_files:
        _log.warning("undo_kept_records", snap_id=journal.snap_id, kept=sorted(kept), kept_files=kept_files)
    return UndoResult(restored, withdrawn, kept, tuple(kept_files), False, done)
