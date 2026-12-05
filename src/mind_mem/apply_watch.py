# Copyright 2026 STARGA, Inc.
"""A running apply learns of each later Markdown write of a record it wrote, also one with the same content.

The restore of a failed apply keeps a record whose text is no longer what the
apply wrote (:mod:`mind_mem.apply_writes`). Up to the 5.0.4 review that
digest was the only sign: another door that wrote the same content again
left the same text, so the restore put the before-image back over a write
that door had been told succeeded. On Postgres the row's ``xmin`` (the
transaction that wrote it) now tells the two writes apart.

A Markdown record has no such field, so the doors say it:

* While an apply runs, it lists each Markdown record it wrote in a watch file
  ``<workspace>/.mind-mem-wal/<token>.watch`` (:func:`watch_records`, under
  the file lock of its write).
* Every Markdown ``write_block`` outside an apply looks, under the file lock
  of its own write, for a watch file that names its record and adds the id to
  that apply's ``<token>.later`` file (:func:`note_door_write`).
* The restore keeps each record named there (:func:`later_by_doors`), and the
  apply removes both files when it ends (:func:`end_watch`).

The file lock orders the two sides: a door write that the watch file does not
name came before the apply wrote that record.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

from .observability import get_logger

_log = get_logger("apply_watch")
#: The folder of the WAL entries: outside every snapshot and orphan sweep.
WATCH_DIR = ".mind-mem-wal"


def _state() -> dict[str, Any] | None:
    from .rollback_rows import _APPLY

    return _APPLY.get()


def _paths(state: dict[str, Any]) -> tuple[str, str] | None:
    ws, token = state.get("ws"), state.get("watch_token")
    if not ws or not token:
        return None
    base = os.path.join(ws, WATCH_DIR, token)
    return base + ".watch", base + ".later"


def watch_records(real_path: str, ids: set[str]) -> None:
    """Inside an apply, under the file lock of its write of *real_path*: list *ids* in the apply's watch file."""
    state = _state()
    if state is None or not ids or not state.get("ws"):
        return
    state.setdefault("watch_token", f"apply-{os.getpid()}-{uuid.uuid4().hex[:12]}")
    watched = state.setdefault("watched", {})
    watched.setdefault(real_path, set()).update(ids)
    watch, _later = _paths(state)  # type: ignore[misc]
    os.makedirs(os.path.dirname(watch), exist_ok=True)
    tmp = watch + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({path: sorted(bids) for path, bids in watched.items()}, handle)
    os.replace(tmp, watch)


def note_door_write(ws: str, path: str, block_id: str) -> None:
    """After a Markdown ``write_block`` outside an apply, under its file lock: tell each apply that wrote the record."""
    from .mind_filelock import FileLock

    if _state() is not None:
        return  # the apply's own write
    folder = os.path.join(ws, WATCH_DIR)
    try:
        names = sorted(name for name in os.listdir(folder) if name.endswith(".watch"))
    except (FileNotFoundError, NotADirectoryError):
        return
    real = os.path.realpath(path)
    for name in names:
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                watched = json.load(handle)
        except FileNotFoundError:
            continue  # that apply ended
        except ValueError as exc:  # never half-written (os.replace); the write itself has landed, so say so and go on
            _log.warning("apply_watch_unreadable", watch=name, reason=str(exc))
            continue
        if str(block_id) not in watched.get(real, ()):
            continue
        later = os.path.join(folder, name[: -len(".watch")] + ".later")
        with FileLock(later), open(later, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"file": real, "id": str(block_id)}) + "\n")


def later_by_doors(real_path: str) -> set[str]:
    """The ids of records in *real_path* that another door wrote after this apply wrote them."""
    state = _state()
    paths = _paths(state) if state is not None else None
    if paths is None or not os.path.isfile(paths[1]):
        return set()
    with open(paths[1], encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["id"]) for row in rows if row.get("file") == real_path}


def end_watch(state: dict[str, Any]) -> None:
    """When the apply ends: remove its watch file and its later file."""
    for path in _paths(state) or ():
        if os.path.isfile(path):
            os.remove(path)
