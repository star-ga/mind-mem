# Copyright 2026 STARGA, Inc.
"""What a running apply wrote, record by record, so its restore never puts a record back over a later write.

Up to the 5.0.4 review a failed apply put back the before-image of every
record it wrote. A record another door rewrote after the apply wrote it (a
CAS write that passed its stale check, during the post-check subprocesses)
went back to its state before the apply, the other door had been told its
write succeeded, and nothing said so.

During an apply every write notes the digest of the record as the apply left
it, under the write's own lock:

* Markdown: :func:`note_file_write` runs in ``block_store._atomic_write``,
  which every corpus writer calls while it holds the file's lock. It notes
  each record the write changes, and it journals the same digests into the
  apply's open WAL entry before the file is replaced, so a crash replay can
  tell the apply's records from records written after the crash.
* Postgres: :func:`note_row_write` runs in the write's transaction, after the
  upsert, on the row the transaction holds. With the digest it keeps the
  row's ``xmin`` (the transaction that wrote it), so a later write of the
  same content by another door still differs. On Markdown such a write is
  reported by the door itself (:mod:`mind_mem.apply_watch`).

The restore asks :func:`later_in_text` (Markdown, under the file lock) and
:func:`later_rows` (Postgres, on rows locked ``FOR UPDATE``) which of the
records the apply wrote no longer hold what it wrote. Those records stay as
the other door left them; :func:`note_kept` names them, the RESTORE record
carries them (:func:`later_writes`, read before the restore) and the reply of
the failed apply names them (:func:`with_kept_note`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from typing import Any

from .apply_created import note_created
from .apply_watch import later_by_doors, watch_records

_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")
_NEXT = re.compile(r"^\[[A-Z]+-")
#: Ids named in a reply; the RESTORE record holds them all.
_MAX_NAMED = 20


def _state() -> dict[str, Any] | None:
    from .rollback_rows import _APPLY

    return _APPLY.get()


def record_segments(text: str) -> dict[str, str]:
    """Each record's text in *text*, by id, in one pass (the boundary rules of ``_locate_block_in_text``)."""
    lines = text.split("\n")
    out: dict[str, str] = {}
    bid, start = None, 0
    for i, line in enumerate(lines + ["[END-OF-TEXT]"]):
        ends = line.startswith("[") and bool(_NEXT.match(line.strip())) and line.strip().endswith("]")
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator):
            out.setdefault(bid, "\n".join(lines[start : i + 1 if separator else i]))
            bid = None
        match = _HEADER.match(line.strip()) if line.startswith("[") else None
        if match and i < len(lines):
            bid, start = match.group(1), i
    return out


def _digest(segment: str | None) -> str:
    """The digest of one record's text: trailing blank and ``---`` lines left out; ``""`` for an absent record."""
    if segment is None:
        return ""
    lines = segment.split("\n")
    while lines and (not lines[-1].strip() or lines[-1].startswith("---")):
        lines.pop()
    return hashlib.sha256("\n".join(line.rstrip() for line in lines).encode("utf-8")).hexdigest()[:32]


def note_file_write(path: str, text: str) -> None:
    """Before *text* replaces the ``.md`` file *path* (whose lock the caller holds): mark pending 5.0.3 entries; in an apply, note it."""
    if not path.endswith(".md"):
        return
    from .wal_legacy import mark_door_write

    mark_door_write(path, text)  # a pending 5.0.3 entry of this file learns that a door wrote it after its op
    state = _state()
    if state is None:
        return
    real = os.path.realpath(path)
    try:
        with open(real, encoding="utf-8") as handle:
            before = record_segments(handle.read())
    except FileNotFoundError:
        before = {}
        note_created(real)  # a file this apply creates: its failed-apply sweep may remove it
    after = record_segments(text)
    changed = {bid: _digest(after.get(bid)) for bid in set(before) | set(after) if before.get(bid) != after.get(bid)}
    if not changed:
        return
    state.setdefault("wrote", {}).update({(real, bid): digest for bid, digest in changed.items()})
    watch_records(real, set(changed))  # a later same-content write of these records by another door is reported back
    _journal(state.get("wal_entry"), real, changed, state.get("watch_token"))


def _journal(entry_path: str | None, real: str, changed: dict[str, str], watch: str | None) -> None:
    """Add *changed* (and the apply's watch, where doors report later writes of them) to the open WAL entry of *real*."""
    if not entry_path or not os.path.isfile(entry_path):
        return
    with open(entry_path, encoding="utf-8") as handle:
        entry = json.load(handle)
    workspace = os.path.dirname(os.path.dirname(entry_path))
    if entry.get("status") != "pending" or os.path.realpath(os.path.join(workspace, str(entry.get("target", "")))) != real:
        return
    entry.setdefault("records", {}).update(changed)
    if watch:
        entry["watch"] = watch  # a crash replay keeps each record a door wrote after this op, same content or not
    tmp = entry_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(entry, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, entry_path)


def open_wal_entry(entry_path: str) -> None:
    """Inside an apply, name the WAL entry its next writes journal into (``WAL.begin``)."""
    state = _state()
    if state is not None:
        state["wal_entry"] = entry_path


def _row_digest(row: dict[str, Any] | None) -> str:
    """The row's content digest and the id of the transaction that wrote it (``xmin``): a later same-content write differs."""
    from .block_cas import record_digest
    from .block_store_postgres import _row_to_block

    if row is None:
        return ""
    fields = dict(row)
    xmin = fields.pop("row_xmin", "")
    return f"{record_digest(_row_to_block(fields))}:{xmin}"


def _select_rows(conn: Any, schema: str, ids: list[str], lock: bool) -> dict[str, dict[str, Any]]:
    import psycopg

    from .block_store_postgres import _sql

    sql = (
        "SELECT id, file_path, content, metadata, created_at, updated_at, active, xmin::text AS row_xmin FROM {s}.blocks WHERE id = ANY(%s)"
    )
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        rows = cur.execute(_sql(schema, sql + (" FOR UPDATE" if lock else "")), (ids,)).fetchall()
    return {str(row["id"]): row for row in rows}


def note_row_write(conn: Any, schema: str, block_id: str) -> None:
    """Inside an apply and the write's transaction, after the upsert: note the row as the apply left it."""
    state = _state()
    if state is not None:
        row = _select_rows(conn, schema, [str(block_id)], False).get(str(block_id))
        state.setdefault("wrote", {})[("", str(block_id))] = _row_digest(row)


def _wrote(ids: Iterable[str], where: str) -> dict[str, str]:
    wrote = (_state() or {}).get("wrote", {})
    return {bid: wrote[(where, bid)] for bid in ids if (where, bid) in wrote}


def later_in_text(path: str, live: str, ids: Iterable[str]) -> set[str]:
    """The ids of *ids* the apply wrote into *path* whose record in *live* is no longer what it wrote."""
    real = os.path.realpath(path)
    wrote = _wrote(ids, real)
    if not wrote:
        return set()
    segments = record_segments(live)
    by_doors = later_by_doors(real)  # written again by another door, also with the same text
    return {bid for bid, digest in wrote.items() if _digest(segments.get(bid)) != digest or bid in by_doors}


def later_rows(conn: Any, schema: str, ids: Iterable[str]) -> set[str]:
    """The ids of *ids* whose row (locked ``FOR UPDATE`` here) is no longer what the apply wrote."""
    wrote = _wrote(ids, "")
    if not wrote:
        return set()
    rows = _select_rows(conn, schema, sorted(wrote), True)
    return {bid for bid, digest in wrote.items() if _row_digest(rows.get(bid)) != digest}


def later_writes(ws: str, ids: Iterable[str] | None) -> list[str]:
    """Read before a restore: the ids of *ids* that another door wrote after the apply wrote them."""
    state = _state()
    if state is None or ids is None:
        return []
    ids = set(ids)
    out: set[str] = set()
    by_file: dict[str, set[str]] = {}
    for where, bid in state.get("wrote", {}):
        if bid in ids:
            by_file.setdefault(where, set()).add(bid)
    for where, bids in by_file.items():
        if where == "":
            out |= _later_rows_read(ws, bids)
            continue
        try:
            with open(where, encoding="utf-8") as handle:
                live = handle.read()
        except FileNotFoundError:
            live = ""
        out |= later_in_text(where, live, bids)
    return note_kept(out)


def _later_rows_read(ws: str, ids: set[str]) -> set[str]:
    from .apply_engine import _store_for
    from .rollback_rows import _postgres_target

    target = _postgres_target(_store_for(ws))
    wrote = _wrote(ids, "")
    if target is None or not wrote:
        return set()
    with target._get_pool().connection() as conn:
        rows = _select_rows(conn, target._schema, sorted(wrote), False)
    return {bid for bid, digest in wrote.items() if _row_digest(rows.get(bid)) != digest}


def note_kept(ids: Iterable[str]) -> list[str]:
    """Inside an apply: these records stay as another door wrote them; its restore leaves them. Returns them, sorted."""
    from .rollback_rows import note_taken_by_another_writer

    kept = sorted(set(ids))
    state = _state()
    if state is not None and kept:
        state.setdefault("kept", set()).update(kept)
        for bid in kept:
            note_taken_by_another_writer(bid)
    return kept


def kept_ids() -> list[str]:
    """The ids the running apply's restores left as another door wrote them."""
    return sorted((_state() or {}).get("kept", ()))


def with_kept_note(message: str) -> str:
    """*message*, naming each record a failed apply's restore left as another door wrote it."""
    kept = kept_ids()
    if not kept:
        return message
    named = ", ".join(kept[:_MAX_NAMED]) + (f" and {len(kept) - _MAX_NAMED} more" if len(kept) > _MAX_NAMED else "")
    return f"{message}; kept, not rolled back, because another door wrote them after this apply: {named}"
