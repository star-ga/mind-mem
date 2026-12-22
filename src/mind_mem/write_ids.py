# Copyright 2026 STARGA, Inc.
"""A write id for every record write on the Markdown store, so a same-content write is still a new write.

Postgres gives every row write an id of its own: the row's ``xmin`` (the
transaction that wrote it), stamped by every writer, 5.0.3 code and raw SQL
included. A Markdown file has nothing of the kind, so up to 5.0.3 a
door that wrote a record again with the same text looked like no write at
all, and an undo put the record back over it.

This module keeps, per corpus file, a sidecar map ``{record id: write id}``
under ``<workspace>/.mind-mem-wal/wid/<sha256(relpath)[:32]>.json``. That
folder is outside every snapshot and sweep, as the WAL folder is.

* Every write of a ``.md`` file stamps a new random id (``uuid4``, never a
  counter, so a lost sidecar update can never make an old id appear again)
  on each record whose text it changes and on each id the caller names
  (``block_store._atomic_write(stamp=...)``). It runs under the file lock the
  write holds, after the apply journal line and before the file is replaced.
* The sidecar is written atomically (temp file and ``os.replace``) with no
  fsync. Every loss order is conservative: a missing entry reads as "write id
  unknown", and an undo then keeps the record and names it.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Mapping

from .file_share import open_text, replace_file
from .observability import get_logger

_log = get_logger("write_ids")
_WAL_DIR = ".mind-mem-wal"
_WID_DIR = "wid"
#: Folder levels searched upward from a corpus file for its workspace's WAL folder.
_MAX_DEPTH = 8


def ensure_wal_dir(folder: str) -> None:
    """Make the workspace WAL folder *folder* with a ``.gitignore`` of ``*``: a workspace kept in git never commits it."""
    os.makedirs(folder, exist_ok=True)
    ignore = os.path.join(folder, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w", encoding="utf-8") as handle:
            handle.write("# mind-mem write-ahead entries, undo journals and write ids: local state, never committed\n*\n")


def new_id() -> str:
    """A new write id: 128 random bits as hex."""
    return uuid.uuid4().hex


def _workspace_of(real: str) -> str | None:
    """The workspace that holds the file *real*: the nearest folder above it with a WAL folder, or ``None``."""
    folder = os.path.dirname(real)
    for _ in range(_MAX_DEPTH):
        if os.path.isdir(os.path.join(folder, _WAL_DIR)):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent
    return None


def sidecar_path(path: str) -> str | None:
    """The sidecar file of the corpus file *path*; ``None`` when no workspace WAL folder is above it."""
    real = os.path.realpath(path)
    ws = _workspace_of(real)
    if ws is None:
        return None
    rel = os.path.relpath(real, ws).replace(os.sep, "/")
    return os.path.join(ws, _WAL_DIR, _WID_DIR, hashlib.sha256(rel.encode("utf-8")).hexdigest()[:32] + ".json")


def read(path: str) -> dict[str, str]:
    """The write ids of the records of *path* (``{}`` when unknown). The caller holds the file lock for a stable answer."""
    side = sidecar_path(path)
    if side is None or not os.path.isfile(side):
        return {}
    try:
        with open_text(side) as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:  # unreadable: every id unknown, so an undo keeps and names the records
        _log.warning("write_ids_unreadable", file=side, reason=str(exc))
        return {}
    ids = data.get("ids") if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in ids.items()} if isinstance(ids, dict) else {}


def stamp(path: str, stamped: Mapping[str, str], dropped: Iterable[str] = ()) -> None:
    """Under the file lock of *path*: set the write id of each record in *stamped*; drop the ids in *dropped*."""
    dropped = set(dropped)
    if not stamped and not dropped:
        return
    side = sidecar_path(path)
    if side is None:
        return  # no workspace WAL folder yet: ids stay unknown, which every reader treats conservatively
    ids = {k: v for k, v in read(path).items() if k not in dropped}
    ids.update({str(k): str(v) for k, v in stamped.items()})
    os.makedirs(os.path.dirname(side), exist_ok=True)
    tmp = f"{side}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"file": os.path.basename(path), "ids": ids}, handle, sort_keys=True)
    replace_file(tmp, side)
