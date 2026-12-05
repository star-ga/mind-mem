# Copyright 2026 STARGA, Inc.
"""Record utilities of the Markdown store: record ids, one record's text, splicing one record in or out.

Up to the 5.0.4 review this module also rebuilt files from snapshot or WAL
copies (``merge_records``, ``restore_records``, ``undo_wal_entry``,
``replay_wal_entry``). Those paths are replaced by the one undo
(:mod:`mind_mem.record_undo`), which takes before-images from the apply's
undo journal and never copies a file.
"""

from __future__ import annotations

import os
import re

from .observability import get_logger

_log = get_logger("record_restore")
_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")


def record_ids(text: str) -> list[str]:
    """The ids of the records in *text*, in file order (a repeated id once)."""
    seen: dict[str, None] = {}
    for line in text.split("\n"):
        match = _HEADER.match(line.strip())
        if match and line.startswith("["):
            seen.setdefault(match.group(1), None)
    return list(seen)


def _segment(text: str, block_id: str) -> str | None:
    from .block_store import _locate_block_in_text

    loc = _locate_block_in_text(text, block_id)
    return None if loc is None else loc[2]


def _splice(text: str, block_id: str, segment: str | None) -> str:
    """*text* with the record *block_id* replaced by *segment* (``None``: removed; absent: appended)."""
    from .block_store import _locate_block_in_text

    loc = _locate_block_in_text(text, block_id)
    if loc is None:
        if segment is None:
            return text
        body = text.rstrip("\n")
        return (body + "\n\n" if body else "") + segment.strip("\n") + "\n"
    start, end, _old = loc
    lines = text.split("\n")
    lines[start:end] = [] if segment is None else segment.split("\n")
    out = "\n".join(lines)
    return out if not out or out.endswith("\n") else out + "\n"


def changed_records(before: str, after: str) -> set[str]:
    """The ids whose record text differs between *before* and *after* (added and removed ones included)."""
    return {bid for bid in set(record_ids(before)) | set(record_ids(after)) if _segment(before, bid) != _segment(after, bid)}


def _read(path: str) -> str:
    from .block_store import _read_corpus_for_edit

    return _read_corpus_for_edit(path) if os.path.isfile(path) else ""


def orphan_removable(ws: str, rel: str) -> bool:
    """Whether the orphan sweep of a failed apply may remove *rel*: never a ledger, a lock file or a file holding a record."""
    from .corpus_registry import is_ledger_path, is_ledger_target

    path = os.path.join(ws, rel)
    if is_ledger_path(rel) or is_ledger_target(ws, rel):
        return False
    if not path.endswith(".md") or not os.path.isfile(path):
        return True
    try:
        return not record_ids(_read(path))  # a file another door wrote a record into stays
    except ValueError:
        return False
