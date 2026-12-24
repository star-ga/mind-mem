# Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
"""The rows of a remote vector store (Qdrant, Pinecone), bound to the blocks their files hold now.

A remote row is a copy made at the build: its status may be old. The request
to the store therefore carries no status filter, and each row is bound to its
current block below the door (:func:`~mind_mem.vector_row_source.bind_rows`),
which decides ``active_only``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .observability import get_logger
from .vector_row_source import bind_rows

_log = get_logger("vector_remote_rows")

#: The most rows that one remote search fetches; past it, an answer with fewer rows than its limit says so.
REMOTE_FETCH_LIMIT = 2048
#: How much each fetch widens the one before it, when too few of its rows bound.
REMOTE_FETCH_STEP = 4


def remote_bound(
    workspace: str, fetch: Callable[[int], list[dict[str, Any]]], limit: int, leg: str, *, active_only: bool
) -> list[dict[str, Any]]:
    """The first *limit* rows of a remote store that bind, nearest first.

    The request carries no status filter: a row's own status is a copy, and the
    current block decides *active_only* once the row is bound. So that dead rows
    do not take the slots, the fetch widens in steps (``fetch(k)`` returns the
    first *k* rows) until *limit* rows bind, the store has no more, or *k*
    reaches :data:`REMOTE_FETCH_LIMIT`. A reply that ends there with fewer rows
    says so: its ``degraded`` marker holds the sentence and ``rows_withheld``
    the count of the rows that did not bind.
    """
    if limit <= 0:
        return []
    kept: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    sources: dict[Any, Any] = {}
    k, cap = limit, max(limit, REMOTE_FETCH_LIMIT)
    while True:
        found = fetch(k)
        fresh = [row for row in found if (row.get("_id"), row.get("_source_file")) not in seen]
        seen.update((row.get("_id"), row.get("_source_file")) for row in fresh)
        kept += bind_rows(workspace, fresh, leg, sources, active_only=active_only)
        if len(kept) >= limit or len(found) < k:
            return kept[:limit]
        if k >= cap:
            break
        k = min(k * REMOTE_FETCH_STEP, cap)
    from .hybrid_recall import RecallResults

    _log.warning("vector_remote_fetch_bound", leg=leg, limit=limit, fetched=k, bound=len(kept))
    marked = RecallResults(kept)
    left = len(seen) - len(kept)
    setattr(marked, "rows_withheld", left)  # noqa: B010 - a runtime field of this carrier only
    said = f"The vector store was read up to its first {k} rows; {left} of them belong to blocks that changed or are not active"
    marked.degraded = {"leg": "vector", "reason": "remote_fetch_limit", "message": f"{said}, so fewer rows than asked came back"}
    return marked


def _remote_row(bid: Any, fields: dict[str, Any], score: float, type_key: str) -> dict[str, Any]:
    """The row of a remote hit, with the source keys of its stored fields for the bind."""
    row = {"_id": bid, "type": fields.get(type_key, "unknown"), "score": round(score, 4), "excerpt": fields.get("excerpt", "")}
    row.update(file=fields.get("file", "?"), line=fields.get("line", 0), status=fields.get("status", ""))
    source = fields.get("_source_file") or fields.get("file")
    return {**row, "_source_file": source, "_source_digest": fields.get("source_digest"), "_remote_vector": True}


def _qdrant_row(hit: Any) -> dict[str, Any]:
    return _remote_row(hit.payload.get("_id", "?"), hit.payload, hit.score, "type")


def _pinecone_row(hit: dict[str, Any]) -> dict[str, Any]:
    return _remote_row(hit.get("_id", "?"), hit.get("fields", {}), hit.get("_score", 0.0), "block_type")


__all__ = ["REMOTE_FETCH_LIMIT", "REMOTE_FETCH_STEP", "remote_bound"]
