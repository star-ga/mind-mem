# Copyright 2026 STARGA, Inc.
"""The one undo of an apply: record by record from its undo journal, never a whole file, never a snapshot copy.

Up to the 5.0.4 review five paths undid an apply, each its own way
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
     ``rewritten_same_content``, ``foreign_between``, ``wid_unknown``).

2. Mode ``best_effort`` (failed apply, busy retry, crash replay) restores
   what it can. Mode ``all_or_none`` (operator rollback) refuses and writes
   nothing when any record is kept.
3. **Execute**: Markdown splices each record through ``_atomic_write`` (new
   write ids; the undo's writes are not apply writes, so not journaled);
   Postgres runs one transaction.
4. A file the apply created is removed only when it then holds no record and
   only whitespace; otherwise it is kept and named.

Records outside the journal are never read for writing, never spliced and
never named as reinstated.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from ._fault_points import fire
from .observability import get_logger
from .undo_journal import Journal, Record

_log = get_logger("record_undo")
BEST_EFFORT, ALL_OR_NONE = "best_effort", "all_or_none"
#: Seconds the undo waits for each lock of its window.
UNDO_LOCK_WAIT = 30.0


class UndoWindowBusy(RuntimeError):
    """The undo could not take its locks in time; nothing was written and the undo stays pending."""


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


def _md_decision(rec: Record, live_seg: str | None, live_wid: str) -> str:
    from .apply_writes import _digest

    if _digest(live_seg) == _digest(rec.before):
        return "done"
    if rec.foreign:
        return "foreign_between"
    if live_seg is None:
        return "restore" if rec.wrote == "" else "removed"  # the apply removed it and no writer made it again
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
    if row is None:
        return "restore" if rec.wrote == "" else "removed"  # the apply removed it and no writer made it again
    if live != rec.wrote:
        return "changed"
    xmin = str(row.get("row_xmin") or "")
    if not xmin or not rec.wrote_wid:
        return "wid_unknown"
    return "restore" if xmin == rec.wrote_wid else "rewritten_same_content"


@contextmanager
def window(ws: str, journal: Journal, target: Any) -> Iterator[None]:
    """Hold every lock the undo of *journal* writes under; raise :class:`UndoWindowBusy` when one is not free in time."""
    from .apply_restore_record import held_paths
    from .mind_filelock import FileLock, LockTimeout
    from .rollback_window import _write_gate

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
            raise UndoWindowBusy(f"the undo could not take its locks ({exc})") from exc
        held.enter_context(held_paths(paths))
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
        segments, wids = record_segments(_read(where)), write_ids.read(where)
        for rec in recs:
            out[(where, rec.block_id)] = _md_decision(rec, segments.get(rec.block_id), wids.get(rec.block_id, ""))
    return out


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


def _execute_md(where: str, recs: list[Record], trail: int | None) -> None:
    from .block_store import _atomic_write
    from .record_restore import _splice

    text = _read(where)
    for rec in recs:
        text = _splice(text, rec.block_id, rec.before) if rec.before is not None else _withdraw(text, rec.block_id)
    if trail is not None and any(rec.before is None for rec in recs) and text.strip():
        text = text.rstrip("\n") + "\n" * trail  # a withdrawn append leaves the separator it added: whitespace only
    _atomic_write(where, text)  # the window holds this file's lock


def _execute_pg(target: Any, recs: list[Record]) -> None:
    import json

    from .block_store_postgres import _active_from_status_sql, _sql

    upsert = _sql(
        target._schema,
        "INSERT INTO {s}.blocks (id, file_path, content, metadata, active)"
        " SELECT b.id, b.file_path, b.content, b.metadata, {expr} FROM (SELECT %s AS id, %s AS file_path,"
        " %s AS content, %s::jsonb AS metadata) b"
        " ON CONFLICT (id) DO UPDATE SET file_path = EXCLUDED.file_path, content = EXCLUDED.content,"
        " metadata = EXCLUDED.metadata, active = EXCLUDED.active, updated_at = NOW()",
        expr=_active_from_status_sql(table="b"),
    )
    with target._get_pool().connection() as conn, conn.transaction():
        for rec in recs:
            if rec.before is None:
                conn.execute(_sql(target._schema, "DELETE FROM {s}.blocks WHERE id = %s"), (rec.block_id,))
                continue
            meta = rec.before.get("metadata")
            params = (
                rec.block_id,
                rec.before.get("file_path") or "",
                rec.before.get("content"),
                json.dumps(meta) if meta is not None else None,
            )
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

    Raises :class:`UndoWindowBusy` when a lock is not free in time; nothing was written then.
    """
    with window(ws, journal, target):
        decisions = plan(ws, journal, target)
        restore = [journal.records[k] for k, d in sorted(decisions.items()) if d == "restore"]
        kept = {k[1]: d for k, d in sorted(decisions.items()) if d not in ("restore", "done")}
        done = tuple(sorted(k[1] for k, d in decisions.items() if d == "done"))
        restored = tuple(sorted(r.block_id for r in restore if r.before is not None))
        withdrawn = tuple(sorted(r.block_id for r in restore if r.before is None))
        preview = UndoResult(restored, withdrawn, kept, (), mode == ALL_OR_NONE and bool(kept), done)
        if preview.refused:
            return preview
        with scope(preview) if scope is not None else nullcontext():
            by_file: dict[str, list[Record]] = {}
            for rec in restore:
                by_file.setdefault(rec.where, []).append(rec)
            for where, recs in sorted(by_file.items()):
                _execute_pg(target, recs) if where == "" else _execute_md(where, recs, journal.trails.get(where))
                fire("undo_file")
            _removed, kept_files = _created_files(journal)
    if kept or kept_files:
        _log.warning("undo_kept_records", snap_id=journal.snap_id, kept=sorted(kept), kept_files=kept_files)
    return UndoResult(restored, withdrawn, kept, tuple(kept_files), False, done)
