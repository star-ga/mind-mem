# Copyright 2026 STARGA, Inc.
"""Id handling for detector findings written by :mod:`mind_mem.intel_scan`.

A finding (``C-``, ``DREF-``) takes the next daily id when the scan starts.
Another scan, or another workspace folder on the same database, may have
taken that id by the time the block is written. The write is create-only
(:func:`mind_mem.block_create.create_block`), so it fails instead of
replacing the other record, and :func:`renumber_findings` gives the findings
that did not land new ids from a fresh read of the store.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _block_text(block):
    """A block rendered flat enough for the "already recorded?" substring test.

    Not the storage renderer — this is only ever read back by the
    duplicate checks below, which ask whether a phrase appears anywhere in
    what the corpus already holds.
    """
    parts = [f"[{block.get('_id', '')}]"]
    for key, value in block.items():
        if key.startswith("_"):
            continue
        if isinstance(value, (list, tuple)):
            parts.append(f"{key}:")
            parts.extend(f"- {item}" for item in value)
        else:
            parts.append(f"{key}: {value}")
    return "\n".join(parts)


def renumber_findings(store: Any, pending: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(finding, copy under a free id)`` for each finding, counting on from the highest stored id of its day."""
    prefix, today = str(pending[0]["_id"]).split("-")[:2]
    stamp = f"{prefix}-{today}-"
    top = 0
    for block in store.get_all(active_only=False):
        tail = str(block.get("_id") or "")[len(stamp) :]
        if str(block.get("_id") or "").startswith(stamp) and tail.isdigit():
            top = max(top, int(tail))
    return [(item, {**item, "_id": f"{stamp}{top + n + 1:03d}"}) for n, item in enumerate(pending)]
