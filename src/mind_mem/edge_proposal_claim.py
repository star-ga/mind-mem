# Copyright 2026 STARGA, Inc.
"""Claim a row in ``edge_proposals`` without losing a retry that changed the content.

The base id of an edge proposal names the edge tuple. Sending the same tuple
again with the same confidence and validity window is a retry: no new row,
and the caller is told so. Sending it with other content is a different
proposal: it gets its own row under an id that also names the content, so the
first row is never replaced and the changed content is never dropped.
"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import AbstractContextManager
from typing import Any

_INSERT = (
    "INSERT OR IGNORE INTO edge_proposals "
    "(proposal_id, subject, predicate, object, source_block_id, status, confidence, valid_from, valid_until, metadata) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _content_key(confidence: float, valid_from: str | None, valid_until: str | None) -> tuple[float, str | None, str | None]:
    return (float(confidence), valid_from, valid_until)


def claim_edge_row(conn: sqlite3.Connection, lock: AbstractContextManager[Any], base_id: str, row: tuple[Any, ...]) -> tuple[str, bool]:
    """Insert *row* (the ``_INSERT`` columns after the id) and return ``(proposal_id, created)``.

    ``created`` is False when a row with the same tuple and the same content
    is already stored: the call was a retry, and ``proposal_id`` is that row.
    """
    confidence, valid_from, valid_until = row[5], row[6], row[7]
    wanted = _content_key(confidence, valid_from, valid_until)
    with lock:
        if conn.execute(_INSERT, (base_id, *row)).rowcount == 1:
            conn.commit()
            return base_id, True
        stored = conn.execute("SELECT confidence, valid_from, valid_until FROM edge_proposals WHERE proposal_id = ?", (base_id,)).fetchone()
        if stored is not None and _content_key(stored[0], stored[1], stored[2]) == wanted:
            return base_id, False
        digest = hashlib.sha256(f"{base_id}\x00{wanted!r}".encode()).hexdigest()[:16]
        changed_id = f"EP-{digest}"
        created = conn.execute(_INSERT, (changed_id, *row)).rowcount == 1
        conn.commit()
        return changed_id, created


def stage_entity_merge(kg: Any, winner_id: str, loser_id: str, rationale: str, metadata: Any) -> tuple[Any, bool]:
    """Stage an entity-merge proposal; return ``(proposal, duplicate)``.

    The id of a merge proposal names its endpoint pair, so a pair has one
    proposal. Sending the pair again with the same rationale is a retry
    (``duplicate`` is True). Sending it with another rationale is refused by
    ``propose_entity_merge``, so the changed text is never dropped silently.
    """
    from .knowledge_graph import _entity_merge_proposal_id

    known = kg.get_entity_merge_proposal(_entity_merge_proposal_id(winner_id.strip(), loser_id.strip())) is not None
    return kg.propose_entity_merge(winner_id, loser_id, rationale=rationale, metadata=metadata), known
