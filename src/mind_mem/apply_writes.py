# Copyright 2026 STARGA, Inc.
"""The capture hook of every Markdown corpus write: the apply's undo journal and the records' write ids, under the write's lock.

``block_store._atomic_write`` calls :func:`note_file_write` for every ``.md``
file it replaces, while the caller holds that file's lock. For each record
whose text the write changes (and each id the caller names), in this order:

1. inside an op of a running apply, the journal line (before-image at the
   apply's first write of the record, digest and write id it leaves) is
   written and fsynced (:func:`mind_mem.undo_journal.capture_file`);
2. the record gets a new write id (:mod:`mind_mem.write_ids`);
3. the caller replaces the file.

:func:`note_kept`, :func:`kept_ids` and :func:`with_kept_note` name the records
an undo left as another writer wrote them.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from typing import Any

from ._fault_points import fire
from .record_diff import write_parts
from .record_gaps import boundary_lines, is_gap
from .record_gaps import digest as gap_digest

_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")
_NEXT = re.compile(r"^\[[A-Z]+-")
#: Ids named in a reply; the RESTORE record holds them all.
_MAX_NAMED = 20


def _state() -> dict[str, Any] | None:
    from .rollback_rows import _APPLY

    return _APPLY.get()


def record_segments(text: str) -> dict[str, str]:
    """Each record's text in *text*, by id, in one pass (the boundary rules of ``_locate_block_in_text``)."""
    lines, indices = boundary_lines(text)  # only lines starting with "[" or "---" move a boundary
    out: dict[str, str] = {}
    bid, start = None, 0
    for i in [*indices, len(lines)]:
        line = lines[i] if i < len(lines) else "[END-OF-TEXT]"
        ends = line.startswith("[") and bool(_NEXT.match(line.strip())) and line.strip().endswith("]")
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator):
            out.setdefault(bid, "\n".join(lines[start : i + 1 if separator else i]))
            bid = None
        match = _HEADER.match(line.strip()) if line.startswith("[") else None
        if match and i < len(lines):
            bid, start = match.group(1), i
    return out


class UnreadableBeforeImage(RuntimeError):
    """Inside an apply, the live file could not be read before a write; the write did not run."""


def digest_of(key: str, value: str | None) -> str:
    """The digest of a record segment, or of a gap's exact text (:mod:`mind_mem.record_gaps`)."""
    return gap_digest(value) if is_gap(key) else _digest(value)


def _digest(segment: str | None) -> str:
    """The digest of one record's text: trailing blank and ``---`` lines left out; ``""`` for an absent record."""
    if segment is None:
        return ""
    lines = segment.split("\n")
    while lines and (not lines[-1].strip() or lines[-1].startswith("---")):
        lines.pop()
    return hashlib.sha256("\n".join(line.rstrip() for line in lines).encode("utf-8")).hexdigest()[:32]


def note_file_write(path: str, text: str, stamp: Iterable[str] = ()) -> None:
    """Before *text* replaces the ``.md`` file *path* (whose lock the caller holds): journal the changed records, then stamp ids."""
    if not path.endswith(".md"):
        return
    from . import undo_journal, write_ids

    real = os.path.realpath(path)
    try:
        with open(real, encoding="utf-8") as handle:
            before_text, existed = handle.read(), True
    except FileNotFoundError:
        before_text, existed = "", False
    except (OSError, ValueError) as exc:
        if undo_journal.in_op_span():  # an apply write never runs on a before-image it could not read
            raise UnreadableBeforeImage(f"the apply cannot read {real} before it writes it ({exc}); nothing was written") from exc
        before_text, existed = "", os.path.exists(real)  # outside an apply: the write ids become unknown (conservative)
    stamp = tuple(stamp)
    # Only the tails from the last header both texts share are scanned (record_diff): seeding a file stays linear.
    before, after, gaps_before, gaps_after = write_parts(before_text, text, stamp)  # gaps: the text between records too
    changed = {bid for bid in before.keys() | after.keys() if before.get(bid) != after.get(bid)} | (set(stamp) & after.keys())
    moved = {key for key in gaps_before.keys() | gaps_after.keys() if gaps_before.get(key) != gaps_after.get(key)}
    if not changed and not moved and existed:
        return
    new_wids = {bid: write_ids.new_id() for bid in sorted(changed & after.keys())}
    trail = len(before_text) - len(before_text.rstrip("\n"))
    journaled = {**new_wids, **{key: "" for key in moved}}
    live = write_ids.read(real)
    undo_journal.capture_file(real, existed, {**before, **gaps_before}, {**after, **gaps_after}, live, journaled, trail)  # (1) fsynced
    fire("after_journal")
    write_ids.stamp(real, new_wids, changed - after.keys())  # (2) write ids; (3) the caller replaces the file
    fire("after_stamp")


def note_kept(ids: Iterable[str]) -> list[str]:
    """Inside an apply: these records stay as another door wrote them; its restore leaves them. Returns them, sorted."""
    kept = sorted(set(ids))
    state = _state()
    if state is not None and kept:
        state.setdefault("kept", set()).update(kept)
    return kept


def kept_ids() -> list[str]:
    """The ids the running apply's restores left as another door wrote them."""
    return sorted((_state() or {}).get("kept", ()))


def note_replay_failed(notes: Iterable[str]) -> None:
    """Inside an apply: each journal its replay closed with a failure; the apply's reply names them."""
    state = _state()
    if state is not None:
        state.setdefault("replay_failed", []).extend(notes)


def with_pending_note(ws: str, message: str) -> str:
    """*message*, naming each failed close of the apply's replay, then each refused 5.0.3 WAL entry and pending undo journal
    of *ws* (loud until the operator settles it)."""
    from .record_integrity import _pending_writes

    message += "".join(f"; {note}" for note in (_state() or {}).get("replay_failed", ()))
    try:
        rows = _pending_writes(ws)
    except (OSError, ValueError) as exc:  # the reply says the check could not run; it never claims nothing is pending
        return f"{message}; pending write-ahead entries could not be read ({exc})"
    if not rows:
        return message
    named = "; ".join(_settle_with(ws, row) for row in rows[:_MAX_NAMED])
    return f"{message}; still pending (`mm wal-status {ws}` shows each): {named}"


def _settle_with(ws: str, row: dict[str, Any]) -> str:
    """The commands that settle one pending row, each with the arguments it takes: ``mm apply-undo`` takes a snapshot, not a file."""
    entry, keep = str(row.get("entry")), f"`mm wal-resolve {ws} {row.get('entry')} --keep-live`"
    if row.get("kind") == "undo_journal" and row.get("snapshot"):
        return f"{entry}: `mm apply-undo {ws} {row['snapshot']}` or {keep}"
    restore = " or --restore id=<digest> (from mm wal-status)" if row.get("kind") == "per_op" else ""
    if restore and row.get("status") == "unreadable":  # a WAL entry with no copy that can be read: --restore does not apply
        return f"WAL entry {entry} cannot be read: {keep}"
    return f"{entry}: {keep}{restore}"


def unreadable_steps(ws: str) -> list[str]:
    """Each WAL entry file of *ws* that cannot be read, by its file name, with the one step that settles it."""
    from .record_integrity import _pending_writes

    return [_settle_with(ws, row) for row in _pending_writes(ws) if row.get("kind") == "per_op" and row.get("status") == "unreadable"]


def with_kept_note(message: str) -> str:
    """*message*, naming each record a failed apply's undo left as another writer wrote it."""
    kept = kept_ids()
    if not kept:
        return message
    named = ", ".join(kept[:_MAX_NAMED]) + (f" and {len(kept) - _MAX_NAMED} more" if len(kept) > _MAX_NAMED else "")
    return f"{message}; kept, not rolled back, because another door wrote them after this apply: {named}"
