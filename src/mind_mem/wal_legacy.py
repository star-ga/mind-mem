# Copyright 2026 STARGA, Inc.
"""A pending WAL entry that 5.0.3 wrote goes back the old way only while no other door wrote its file since.

A 5.0.4 entry journals the digest of each record its op writes (``records``),
so a crash replay puts back only those records (``record_restore.replay_wal_entry``).
A 5.0.3 entry has no such list. Up to the 5.0.4 review such an entry was
counted as replayed while none of the crashed op's records went back.

:func:`replay_legacy_entry` puts the file back from the entry's copy (or
removes a file the op created), as 5.0.3 did, when every record of the file
that the op does not name (its ``target`` and the records of its ``patch``)
is as the copy holds it. Otherwise another door wrote the file after the
entry began, and a whole-file restore would undo that write: the replay
refuses, writes the reason into the entry (``replay_refused``) and leaves it
pending for the operator.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .mind_filelock import FileLock
from .observability import get_logger

_log = get_logger("wal_legacy")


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
    tmp = entry_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(entry, handle, indent=2)
    os.replace(tmp, entry_path)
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
            live = _read(target)
            before = _read(backup) if backup and os.path.isfile(backup) else ""
        except ValueError as exc:
            return _refuse(entry_path, entry, f"a file of this entry cannot be read ({exc})")
        was, now = _others(before, named), _others(live, named)
        others = {bid for bid in set(was) | set(now) if was.get(bid) != now.get(bid)}
        if others:
            names = ", ".join(sorted(others)[:20])
            why = f"another door wrote records of {entry.get('target')} after this 5.0.3 entry began ({names})"
            return _refuse(entry_path, entry, why + "; a whole-file restore would undo them")
        if backup and os.path.isfile(backup):
            _atomic_write(target, before)
        elif os.path.isfile(target):
            os.remove(target)  # the op created the file, and no other door wrote a record into it
    wal.commit(entry_id)  # closes the entry and removes its copy
    return True
