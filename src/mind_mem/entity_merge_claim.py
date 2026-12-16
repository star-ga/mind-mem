# Copyright 2026 STARGA, Inc.
"""Stage an entity-merge proposal: the duplicate decision and the insert are one step.

The id of a merge proposal names its endpoint pair, so a pair has one
proposal. Up to 5.0.3 the stored rationale was read *before* the
``INSERT OR IGNORE``: two processes could both read "no row", one insert
landed, the other was ignored, and the second caller got a success reply that
carried the first caller's rationale. The instance lock did not help, because
each MCP call opens its own graph.

Here the store decides. The ``INSERT OR IGNORE`` runs on the primary key of
``entity_merge_proposals``; its row count says whether this call created the
row. Only when it did not is the stored row read, and it already holds the
winner's committed text: the same rationale is a retry (``created`` False),
another rationale is refused with a reason. Nothing is dropped without a word.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .approval_identity import stamp_graph_proposer
from .block_create import WriteVerificationError, check_readback

if TYPE_CHECKING:
    from .knowledge_graph import EntityMergeProposal

_INSERT = (
    "INSERT OR IGNORE INTO entity_merge_proposals (proposal_id, winner_id, loser_id, rationale, status, metadata) VALUES (?, ?, ?, ?, ?, ?)"
)


def _checked(winner_id: Any, loser_id: Any, rationale: Any) -> tuple[str, str, str]:
    from .knowledge_graph import EntityMergeError

    if not isinstance(winner_id, str) or not winner_id.strip():
        raise EntityMergeError("winner_id must be a non-empty entity id")
    if not isinstance(loser_id, str) or not loser_id.strip():
        raise EntityMergeError("loser_id must be a non-empty entity id")
    winner, loser = winner_id.strip(), loser_id.strip()
    if winner == loser:
        raise EntityMergeError("winner_id and loser_id must be distinct")
    if not isinstance(rationale, str) or sum(not char.isspace() for char in rationale) < 8:
        raise EntityMergeError("entity merge rationale must be at least 8 non-whitespace characters")
    return winner, loser, rationale.strip()


def claim_entity_merge(
    kg: Any, winner_id: str, loser_id: str, rationale: str, metadata: Mapping[str, Any] | None
) -> tuple[EntityMergeProposal, bool, str]:
    """Stage the proposal; return ``(proposal, created, digest of the record read back)``.

    Raises :class:`~mind_mem.knowledge_graph.EntityMergeError` for an invalid
    request and for a pair whose stored proposal holds another rationale.
    """
    from .knowledge_graph import PROPOSAL_STAGED, EntityMergeError, _entity_merge_proposal_id

    winner, loser, text = _checked(winner_id, loser_id, rationale)
    proposal_id = _entity_merge_proposal_id(winner, loser)
    meta = json.dumps(stamp_graph_proposer(metadata), separators=(",", ":"), sort_keys=True, default=str)
    row = (proposal_id, winner, loser, text, PROPOSAL_STAGED, meta)
    with kg._lock:
        found = kg._conn.execute("SELECT id FROM entities WHERE id IN (?, ?)", (winner, loser)).fetchall()
        if {str(r["id"]) for r in found} != {winner, loser}:
            raise EntityMergeError("winner_id and loser_id must name existing entities")
        created = kg._conn.execute(_INSERT, row).rowcount == 1
        kg._conn.commit()
    proposal = kg.get_entity_merge_proposal(proposal_id)
    if proposal is None:  # nothing came back: the read-after-write check fails, as check_readback says it
        raise WriteVerificationError(f"read-after-write: {proposal_id!r} is not in the store")
    if not created and proposal.rationale != text:
        raise EntityMergeError(f"{proposal_id} already exists with another rationale; the pair has one proposal. Nothing was stored.")
    stored = {"winner_id": proposal.winner_id, "loser_id": proposal.loser_id, "rationale": proposal.rationale}
    digest = check_readback(proposal_id, {"winner_id": winner, "loser_id": loser, "rationale": text}, stored)
    return proposal, created, digest


def readable_entity_sources(kg: Any, entity: str, scope: Any) -> list[str] | None:
    """Source blocks of *entity* when it exists and every one is servable, else ``None``.

    An entity with no recorded source block cannot be shown to derive from
    anything the caller may read, so it counts as unreadable.
    """
    with kg._lock:
        exists = kg._conn.execute("SELECT 1 FROM entities WHERE id = ?", (entity,)).fetchone()
        rows = kg._conn.execute("SELECT DISTINCT source_block_id FROM edges WHERE subject = ? OR object = ?", (entity, entity)).fetchall()
    sources = [str(row[0]) for row in rows if row[0]]
    if exists is None or not sources or not all(scope.allows(b) for b in sources):
        return None
    return sources
