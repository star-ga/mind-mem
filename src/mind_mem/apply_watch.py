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

A crash leaves both files in place, and the doors go on reporting into them.
Each WAL entry names its apply's watch (``watch``), so the crash replay keeps a
record a door wrote after the crash also when that door wrote the same content
(:func:`doors_after`); the replay removes both files with the apply's last
pending entry (:func:`drop_watch_if_done`).
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

from .observability import get_logger

_log = get_logger("apply_watch")
#: The folder of the WAL entries: outside every snapshot and orphan sweep.
WATCH_DIR = ".mind-mem-wal"
#: The shape of a watch token (:func:`watch_records`); a WAL entry naming anything else names no file here.
_TOKEN = re.compile(r"^apply-\d+-[0-9a-f]{12}\Z")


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


def doors_after(folder: str, token: Any, real_path: str) -> set[str]:
    """The ids of records in *real_path* that another door wrote after the apply *token* wrote them.

    Raises ``ValueError`` for a token of the wrong shape or an unreadable later
    file: a caller that cannot tell which records a door wrote must not put any back.
    """
    if token is None:
        return set()
    if not _TOKEN.match(str(token)):
        raise ValueError(f"the watch name {str(token)[:60]!r} is not one an apply writes")
    later = os.path.join(folder, f"{token}.later")
    if not os.path.isfile(later):
        return set()
    with open(later, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["id"]) for row in rows if row.get("file") == real_path}


def later_by_doors(real_path: str) -> set[str]:
    """The ids of records in *real_path* that another door wrote after this apply wrote them."""
    state = _state()
    if state is None or not state.get("ws") or not state.get("watch_token"):
        return set()
    return doors_after(os.path.join(state["ws"], WATCH_DIR), state["watch_token"], real_path)


def drop_watch_if_done(folder: str, token: Any) -> None:
    """After a crash replay closed an entry of the apply *token*: remove its watch files once no entry of it is pending."""
    if token is None or not _TOKEN.match(str(token)):
        return
    for name in sorted(n for n in os.listdir(folder) if n.endswith(".json")):
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                if json.load(handle).get("watch") == token:
                    return  # another entry of that apply still waits for its replay
        except (OSError, ValueError):
            return  # an entry that cannot be read may be of that apply: keep its watch
    for suffix in (".watch", ".later"):
        path = os.path.join(folder, f"{token}{suffix}")
        if os.path.isfile(path):
            os.remove(path)


def end_watch(state: dict[str, Any]) -> None:
    """When the apply ends: remove its watch file and its later file."""
    for path in _paths(state) or ():
        if os.path.isfile(path):
            os.remove(path)
