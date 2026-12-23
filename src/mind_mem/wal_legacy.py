# Copyright 2026 STARGA, Inc.
"""A pending per-op WAL entry (written by 5.0.3, or by a 5.0.4 build before the undo journal) is never written back automatically.

Up to 5.0.3 a crash replay copied the entry's backup over its whole target
file, so a record another door wrote into that file after the crash was gone.
Earlier designs tried heuristics (a door mark, a 30-second window);
a writer that did not mark the entry (5.0.3 code still running, a raw
writer) defeated them (B25 residual).

The strict rule (:func:`replay_legacy_entry`), under the file lock:

* the live file equals the entry's copy (every record and the text outside
  the records; for an entry with no copy, the file is absent): nothing of the
  op landed, so the entry closes with no write;
* otherwise the entry is refused: ``replay_refused`` names the differing
  records, and the entry and its copy stay pending.

The operator settles a refused entry with ``mm wal-status`` and ``mm
wal-resolve`` (:mod:`mind_mem.wal_resolve`), each a compare-and-set.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .file_share import replace_file
from .mind_filelock import FileLock
from .observability import get_logger
from .path_redact import public_cause

_log = get_logger("wal_legacy")


def _read_text(path: str) -> str | None:
    """The text of *path* (``None`` when absent), a sealed file opened with its key; raises on an undecodable file."""
    from .sealed_text import text_of

    return text_of(path) if os.path.isfile(path) else None


def backup_of(wal_dir: str, entry: dict[str, Any]) -> str:
    return os.path.join(wal_dir, str(entry["backup"])) if entry.get("backup") else ""


def differing(live: str | None, copy: str | None) -> list[str]:
    """The ids whose record differs between *live* and *copy* (``(text outside the records)`` when only that differs)."""
    from .apply_writes import record_segments

    if live == copy:
        return []
    a, b = record_segments(live or ""), record_segments(copy or "")
    ids = sorted(bid for bid in a.keys() | b.keys() if a.get(bid) != b.get(bid))
    return ids or ["(text outside the records)"]


def _rewrite(entry_path: str, entry: dict[str, Any]) -> None:
    tmp = entry_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(entry, handle, indent=2)
    replace_file(tmp, entry_path)


def replay_legacy_entry(wal: Any, entry_id: str, entry_path: str, entry: dict[str, Any], target: str) -> bool:
    """The strict rule (module text). True: nothing of the op landed and the entry is closed; False: refused, entry kept."""
    backup = backup_of(wal.wal_dir, entry)
    with FileLock(target):
        try:
            live = _read_text(target)
            copy = _read_text(backup) if backup else None
        except (OSError, ValueError) as exc:
            reason = f"a file of this entry cannot be read ({public_cause(exc)})"
        else:
            ids = differing(live, copy)
            if not ids:
                wal.commit(entry_id)  # closes the entry and removes its copy; nothing is written to the target
                return True
            reason = (
                f"{entry.get('target')} differs from this entry's copy in {', '.join(ids[:20])}; it is never written back"
                " automatically: settle it with mm wal-status and mm wal-resolve"
            )
        _rewrite(entry_path, {**entry, "replay_refused": reason})
    _log.error("wal_replay_refused", entry_id=entry_id, reason=reason)
    return False
