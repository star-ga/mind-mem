# Copyright 2026 STARGA, Inc.
"""Whether an undo journal in the WAL folder may settle anything: it is data from disk, not a record of this process.

A settle and an undo write where the journal says: a receipt and a sealed state
in its snapshot folder, a status in its proposal file, records in its corpus
files. So before any of them, :func:`why_refused` asks that the journal names
this workspace, that its proposal file is one of the workspace, that each of
its paths resolves inside of it, and that its snapshot id is the plain name of one folder. A journal that
fails settles nothing and stays: ``mm wal-status`` names the reason, and
``mm wal-resolve <workspace> <journal> --keep-live`` closes it with no write.

Every release that writes these journals (5.0.4 and later) puts the workspace
in the header, so one without it was not written by a release. A workspace
folder that was moved or copied while a journal was pending has the old name in
it: the records are to be looked at, and the journal closed by hand.

A per-op entry of 5.0.3 lies in the same folder: :func:`entry_refusal` asks that its names are plain ones too.
"""

from __future__ import annotations

import os
from typing import Any

from .undo_journal import Journal

NO_WORKSPACE = "the journal names no workspace"
OTHER_WORKSPACE = "the journal is of another workspace folder"
SNAPSHOT = "the journal names a snapshot that is not one plain folder name"
LINKED = "the snapshot folder of the journal is a link"
SOURCE = "the journal names a file that is no proposal file of this workspace"
OUTSIDE = "the journal names a file outside of the workspace"


def _inside(root: str, path: str) -> bool:
    try:
        return os.path.realpath(path).startswith(root + os.sep)
    except ValueError:  # a NUL in it: no file has that name
        return False


def is_plain_name(name: Any) -> bool:
    """Whether *name* is the name of one folder or file on every system: the rule of a snapshot id that a caller gives."""
    from .block_store import validate_snap_id

    try:
        return isinstance(name, str) and bool(validate_snap_id(name))
    except ValueError:
        return False


def _is_proposal_file(root: str, source: Any) -> bool:
    """Both sides are resolved: ``intelligence`` may be a link of the operator to another volume."""
    from .apply_engine import PROPOSED_FILES

    try:
        return isinstance(source, str) and os.path.realpath(source) in {
            os.path.realpath(os.path.join(root, name)) for name in PROPOSED_FILES
        }
    except ValueError:  # a NUL in it: no file has that name
        return False


def names_outside(ws: str, journal: Journal) -> str:
    """:data:`OUTSIDE` when a record, a created file or a file line of *journal* resolves out of *ws*, else an empty text."""
    root = os.path.realpath(ws)
    paths = {where for where, _bid in journal.records if where} | set(journal.created_files) | set(journal.trails)
    return "" if all(_inside(root, os.path.join(root, path)) for path in paths) else OUTSIDE


def why_refused(ws: str, journal: Journal) -> str:
    """Why *journal*, read from the WAL folder of *ws*, may settle nothing; an empty text when it may. Reads only."""
    root, named = os.path.realpath(ws), journal.header.get("ws")
    if not named:
        return NO_WORKSPACE
    if not isinstance(named, str) or not os.path.isabs(named) or "\0" in named or os.path.realpath(named) != root:
        return OTHER_WORKSPACE
    if not is_plain_name(journal.header.get("snap_id")):
        return SNAPSHOT
    if os.path.islink(os.path.join(root, "intelligence", "applied", journal.snap_id)):
        return LINKED
    source = journal.header.get("source_file")
    if source and not _is_proposal_file(root, source):
        return SOURCE
    return names_outside(root, journal)


def entry_refusal(entry_path: str, entry: dict[str, Any]) -> str:
    """Why the per-op entry of *entry_path* (5.0.3 and older) may settle nothing: its id is its file name, its copy lies beside it."""
    if entry.get("id") != os.path.basename(entry_path).removesuffix(".json"):
        return "the entry names another entry than its file"
    if entry.get("backup") and not is_plain_name(entry["backup"]):
        return "the entry names a copy outside of the WAL folder"
    return ""


def close_hint(path: str) -> str:
    entry = os.path.basename(path)
    return f"nothing was written; look at `mm wal-status`, then close it with `mm wal-resolve <workspace> {entry} --keep-live`"
