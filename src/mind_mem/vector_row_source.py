# Copyright 2026 STARGA, Inc.
"""The rows of the local vector index, and the source each one names.

One builder writes the row of a block for both vector producers
(``VectorBackend.index`` and ``rebuild_index``), so each local row holds the
block id, the file it came from and the digest of its current content
(:func:`mind_mem.recall_vector.source_content_digest`).

A build gives one row to one block id: a block whose id an earlier block of
the same build holds gets no row. The count is stored in the index, logged
with file and id (never the text), and reported by ``index_status``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from .observability import get_logger, metrics

_log = get_logger("vector_row_source")

#: Key, in the local index and in the sqlite-vec metadata, of the count of blocks left out as duplicate ids.
DUPLICATE_KEY = "duplicate_ids"


def vector_row(block: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    """The row of *block* in a local vector index; *text* is the embedded text where the producer keeps it."""
    from .recall import get_block_type, get_excerpt
    from .recall_vector import source_content_digest

    bid = str(block.get("_id", "?"))
    row: dict[str, Any] = {
        "_id": bid,
        "type": get_block_type(bid),
        "excerpt": get_excerpt(block),
        "file": block.get("_source_file", "?"),
        "line": block.get("_line", 0),
        "status": block.get("Status", ""),
        "date": block.get("Date", ""),
        "source_digest": source_content_digest(block),
    }
    if text is not None:
        row["text"] = text
    return row


def unique_blocks(blocks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """*blocks* with each id's first block only, and the count left out; each left-out block is logged by file and id."""
    seen: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    for block in blocks:
        bid = str(block.get("_id", ""))
        if bid in seen:
            _log.warning("vector_duplicate_id", block_id=bid, file=str(block.get("_source_file", "?")), kept_file=seen[bid])
            metrics.inc("vector_duplicate_ids")
            continue
        seen[bid] = str(block.get("_source_file", "?"))
        kept.append(block)
    return kept, len(blocks) - len(kept)


def stored_duplicates(workspace: str) -> int:
    """The count of blocks the last vector build left out as duplicate ids, from the index each local form keeps."""
    from .recall_vector import local_index_file

    try:
        with open(os.path.join(workspace, "mind-mem.json"), encoding="utf-8") as fh:
            recall_cfg = json.load(fh).get("recall") or {}
    except (OSError, ValueError, AttributeError):
        recall_cfg = {}
    count = 0
    try:
        with open(local_index_file(workspace, recall_cfg.get("index_path", ".mind-mem-vectors")), encoding="utf-8") as fh:
            index = json.load(fh)
        if isinstance(index, dict):
            count = max(count, int(index.get(DUPLICATE_KEY) or 0))
    except (OSError, ValueError, TypeError):
        pass
    db = os.path.join(workspace, recall_cfg.get("sqlite_vec_db") or os.path.join(".mind-mem-index", "recall.db"))
    if os.path.isfile(db):
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                row = conn.execute("SELECT value FROM vec_meta_info WHERE key = ?", (DUPLICATE_KEY,)).fetchone()
            count = max(count, int(row[0])) if row else count
        except (sqlite3.Error, ValueError, TypeError):
            pass
    return count


__all__ = ["DUPLICATE_KEY", "stored_duplicates", "unique_blocks", "vector_row"]
