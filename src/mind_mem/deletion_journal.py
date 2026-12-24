# Copyright 2026 STARGA, Inc.
"""The journal of deleted blocks, ``memory/deleted_blocks.jsonl``: one JSON line for each block that a delete removed.

A line holds the id, the time and the whole removed text, so that a deletion can be taken back by hand. The text of a
block that stood in a sealed file is sealed in the line (:func:`mind_mem.sealed_values.seal_value`), with the key of that
file; the id and the time stay readable. A passphrase rotation re-seals it. :func:`deleted_blocks` reads the journal.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any

from .file_share import read_text
from .sealed_text import write_lock
from .sealed_values import is_value, open_value, seal_value

__all__ = ["JOURNAL", "deleted_blocks", "record_deletion"]

JOURNAL = os.path.join("memory", "deleted_blocks.jsonl")


def record_deletion(workspace: str, block_id: str, content: str, key: Any) -> None:
    """Append the line of the block *block_id* with its text *content*, sealed with *key*, the key of its file (``None``: plain).

    The caller holds the lock of that file.
    """
    path = os.path.join(workspace, JOURNAL)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    entry = {
        "block_id": block_id,
        "deleted_at": datetime.now(timezone.utc).isoformat(),
        "content": seal_value(content, key),
    }
    with write_lock(path), open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def deleted_blocks(workspace: str) -> Iterator[dict[str, Any]]:
    """Each line of the journal, the oldest first, with its text opened.

    Raises:
        StoreRefused: the text of a line is sealed, and there is no key or the key does not open it.
    """
    from .storage.corpus_files import start_reader

    key: Any = None
    try:
        lines = read_text(os.path.join(workspace, JOURNAL)).splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        if is_value(entry["content"]) and key is None:
            key = getattr(getattr(start_reader(workspace), "__self__", None), "_em", None)
        yield {**entry, "content": open_value(entry["content"], key, workspace)}
