# Copyright 2026 STARGA, Inc.
"""A pending WAL entry that 5.0.3 wrote goes back the old way only while no other door wrote its file since.

A 5.0.4 entry journals the digest of each record its op writes (``records``),
so a crash replay puts back only those records (``record_restore.replay_wal_entry``).
A 5.0.3 entry has no such list. Up to the 5.0.4 review such an entry was
counted as replayed while none of the crashed op's records went back, and
then (5.0.4 review, round 6) it went back whole over another door's rewrite
of the crashed op's own record: only the records the op does not name were
compared.

:func:`replay_legacy_entry` puts the file back from the entry's copy (or
removes a file the op created), as 5.0.3 did, only when no door wrote the
file after the entry began. Three checks say so, each under the file lock:

* every record of the file that the op does not name (its ``target`` and the
  records of its ``patch``) is as the copy holds it;
* no door wrote the file since: every write of a ``.md`` file marks each
  pending 5.0.3 entry of that file, under the write's own file lock
  (:func:`mark_door_write`, called from ``block_store._atomic_write``), so a
  rewrite of the op's own record, also one with the same content, is seen;
* the file was last written within :data:`OP_WRITE_WINDOW` of the entry's
  ``timestamp``, so a write made before this release ran (and so never
  marked) is not undone either.

Otherwise the replay refuses, writes the reason, which names the file, into
the entry (``replay_refused``) and leaves it pending for the operator.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

from .mind_filelock import FileLock
from .observability import get_logger

_log = get_logger("wal_legacy")
#: Seconds after its entry began within which a crashed op wrote its file (an op waits at most twice the 10 s file-lock limit).
OP_WRITE_WINDOW = 30.0
_WAL_DIR = ".mind-mem-wal"
_MARK = "door_writes"


def _wal_dir_of(real: str) -> str | None:
    """The WAL folder of the workspace that holds the file *real* (the nearest one above it), or None."""
    folder = os.path.dirname(real)
    for _ in range(8):
        candidate = os.path.join(folder, _WAL_DIR)
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent
    return None


def _legacy_entries(folder: str, real: str) -> list[tuple[str, dict[str, Any]]]:
    """Each pending 5.0.3 entry (no ``records``) in *folder* whose target is *real*, with its file."""
    out = []
    for name in sorted(n for n in os.listdir(folder) if n.endswith(".json")):
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as handle:
                entry = json.load(handle)
        except (OSError, ValueError):
            continue  # the replay reports an unreadable entry itself
        if not isinstance(entry, dict) or entry.get("status") != "pending" or "records" in entry:
            continue
        if os.path.realpath(os.path.join(os.path.dirname(folder), str(entry.get("target", "")))) == real:
            out.append((path, entry))
    return out


def mark_door_write(path: str, text: str) -> None:
    """Before *text* replaces the ``.md`` file *path* (whose lock the caller holds): mark each pending 5.0.3 entry of it."""
    from .apply_writes import record_segments

    real = os.path.realpath(path)
    folder = _wal_dir_of(real)
    entries = _legacy_entries(folder, real) if folder else []
    if not entries:
        return
    try:
        with open(real, encoding="utf-8") as handle:
            before = record_segments(handle.read())
    except (OSError, ValueError):
        before = {}
    after = record_segments(text)
    changed = sorted(bid for bid in set(before) | set(after) if before.get(bid) != after.get(bid)) or ["(no record changed)"]
    for entry_path, entry in entries:
        _rewrite(entry_path, {**entry, _MARK: sorted(set(entry.get(_MARK) or []) | set(changed))})


def _rewrite(entry_path: str, entry: dict[str, Any]) -> None:
    tmp = entry_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(entry, handle, indent=2)
    os.replace(tmp, entry_path)


def _written_late(entry: dict[str, Any], target: str) -> str:
    """Why *target* was written after its crashed op could have written it; "" when it was not."""
    if not os.path.isfile(target):
        return ""
    try:
        began = datetime.fromisoformat(str(entry.get("timestamp"))).timestamp()
    except (TypeError, ValueError):
        return "the entry has no readable timestamp, so a later write cannot be ruled out"
    late = os.path.getmtime(target) - began
    return f"the file was last written {late:.0f}s after this entry began" if late > OP_WRITE_WINDOW else ""


def _named_ids(entry: dict[str, Any]) -> set[str]:
    """The records the entry's op names: its target and each record of its patch."""
    from .record_restore import record_ids

    try:
        op = json.loads(str(entry.get("content") or "{}"))
    except ValueError:
        return set()
    if not isinstance(op, dict):
        return set()
    named = {str(op["target"])} if op.get("target") else set()
    return named | set(record_ids(str(op.get("patch") or "")))


def _others(text: str, named: set[str]) -> dict[str, str]:
    from .apply_writes import _digest, record_segments

    return {bid: _digest(segment) for bid, segment in record_segments(text).items() if bid not in named}


def _refuse(entry_path: str, entry: dict[str, Any], reason: str) -> bool:
    entry = {**entry, "replay_refused": reason}
    _rewrite(entry_path, entry)
    _log.error("wal_replay_refused", entry_id=entry.get("id"), reason=reason)
    return False


def replay_legacy_entry(wal: Any, entry_id: str, entry_path: str, entry: dict[str, Any], target: str) -> bool:
    """Replay a pending 5.0.3 entry of the ``.md`` file *target*. True: put back and closed; False: refused, entry kept."""
    from .block_store import _atomic_write
    from .record_restore import _read

    backup = os.path.join(wal.wal_dir, str(entry["backup"])) if entry.get("backup") else ""
    named = _named_ids(entry)
    with FileLock(target):
        try:
            with open(entry_path, encoding="utf-8") as handle:
                entry = json.load(handle)  # again, under the lock: a door's mark made since the first read counts
            live = _read(target)
            before = _read(backup) if backup and os.path.isfile(backup) else ""
        except (OSError, ValueError) as exc:
            return _refuse(entry_path, entry, f"a file of this entry cannot be read ({exc})")
        was, now = _others(before, named), _others(live, named)
        others = {bid for bid in set(was) | set(now) if was.get(bid) != now.get(bid)}
        others |= set(entry.get(_MARK) or [])  # a door wrote the file since: the op's own records too
        if others:
            names = ", ".join(sorted(others)[:20])
            why = f"another door wrote records of {entry.get('target')} after this 5.0.3 entry began ({names})"
            return _refuse(entry_path, entry, why + "; a whole-file restore would undo them")
        late = _written_late(entry, target)
        if late:
            return _refuse(entry_path, entry, f"{entry.get('target')}: {late}; a whole-file restore could undo another door's write")
        if backup and os.path.isfile(backup):
            _atomic_write(target, before)
        elif os.path.isfile(target):
            os.remove(target)  # the op created the file, and no other door wrote a record into it
    wal.commit(entry_id)  # closes the entry and removes its copy
    return True
