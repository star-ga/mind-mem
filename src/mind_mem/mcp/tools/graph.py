"""Knowledge-graph + causal-graph MCP tools.

Extracted from ``mcp_server.py`` per docs/v3.2.0-mcp-decomposition-plan.md
(PR-3 slice, graph domain). Two surfaces land here:

* ``graph_add_edge`` / ``graph_query`` / ``graph_stats`` — typed
  knowledge-graph edges + N-hop traversal + aggregate stats.
* ``traverse_graph`` — causal-dependency graph navigation for
  impact analysis on block IDs.

**The two committing doors open a governance scope (5.0.2).** An edge is
served content, and ``graph_add_edge`` and ``approve_edge`` were both
landing one with all three ledgers unmoved. ``KnowledgeGraph.add_edge``
is now the choke point that refuses an unadmitted write, and these two
doors are what open the scope: one ``admit_edge`` each, keyed on the
``edge_id`` being committed, with the origin marker in metadata — so the
chain records that an admin bypassed review, which is the fact an audit
needs. ``propose_edge`` and ``reject_edge`` open nothing: neither lands
an edge.

Both doors opened ``admit_proposal`` when the scopes first landed. That
receipt authorises **every** id it is asked about at the one tier that
mints ``ACTIVE``, so committing an edge carried ambient authority over
the whole corpus; ``admit_edge`` covers the edge and nothing else. For
``approve_edge`` the scope's subject moved with it — from the staged
proposal's id to the ``edge_id`` it commits, with ``proposal_id`` kept
in the record's metadata, so the chain still names which proposal was
approved while the receipt names what was written.
"""

from __future__ import annotations

import json
import os
import re as _re_mod
import sqlite3
from typing import Any

from mind_mem import causal_confidence as _causal
from mind_mem.approval_identity import bound_identity, graph_approval_refusal
from mind_mem.entity_merge_claim import readable_entity_sources as _readable_entity_sources
from mind_mem.spec_binding import SpecBindingCorruptedError

from ..infra.constants import MCP_SCHEMA_VERSION
from ..infra.observability import _is_db_locked, _sqlite_busy_error, mcp_tool_observe
from ..infra.replies import caller_text, failed, governance_refusal
from ..infra.workspace import _check_workspace, _workspace
from ._helpers import _kg_path, _read_scope_or_denied, _workspace_view_denied, get_logger, metrics

_log = get_logger("mcp_server")


@mcp_tool_observe
def graph_add_edge(
    subject: str,
    predicate: str,
    object: str,
    source_block_id: str,
    confidence: float = 1.0,
) -> str:
    """Record a typed relationship in the knowledge graph — DIRECT admin write.

    This is the admin-scoped bypass of the HITL propose→approve flow: it commits
    straight to the source-of-truth ``edges`` table. The committed edge is
    stamped ``metadata.origin = "direct_admin"`` so it is auditable as a direct
    admin write and distinguishable from an ``approve_edge`` (HITL-reviewed)
    edge. Operators who want review-gated typed-edge writes use ``propose_edge``
    → ``approve_edge`` instead; user-scope ingestion routes through the
    ``graph_ingest`` signal-staging + approval path. The origin marker is forced
    here and cannot be overridden by the caller.

    Governed since 5.0.2: one ``admit_edge`` scope per edge, keyed on
    the deterministic ``edge_id``, carrying ``origin="direct_admin"`` in
    the record. That is what an audit needs to read — not that an edge
    appeared, but that an admin put it there without review. A refused
    authorisation is reported as a refusal and writes no edge.
    """
    from mind_mem.knowledge_graph import EDGE_ORIGIN_DIRECT_ADMIN, KnowledgeGraph, Predicate, edge_id

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    if not isinstance(subject, str) or not subject.strip():
        return json.dumps({"error": "subject must be a non-empty string"})
    if not isinstance(object, str) or not object.strip():
        return json.dumps({"error": "object must be a non-empty string"})
    if len(subject) > 512 or len(object) > 512:
        return json.dumps({"error": "entity names must be ≤512 chars"})
    try:
        pred = Predicate.from_str(predicate)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if pred.value == "same_as":
        return json.dumps({"error": "SAME_AS edges require propose_entity_merge and admin approval"})

    # Outside the scope, exactly as ``delete_memory_item`` keeps its
    # routing refusals outside one: an edge this door cannot even name
    # must mint no authorisation record.
    try:
        eid = edge_id(subject, pred, object, source_block_id)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    from mind_mem.governance_gate import GovernanceBypassError, get_gate

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        with get_gate(ws).admit_edge(
            edge_id=eid,
            content=f"{subject}\t{pred.value}\t{object}\t{source_block_id}",
            actor="",
            metadata={
                "door": "mcp.graph_add_edge",
                "origin": EDGE_ORIGIN_DIRECT_ADMIN,
                "predicate": pred.value,
                "source_block_id": str(source_block_id),
            },
        ):
            edge = kg.add_edge(
                subject,
                pred,
                object,
                source_block_id=source_block_id,
                confidence=float(confidence),
                metadata={"origin": EDGE_ORIGIN_DIRECT_ADMIN},
            )
    except ValueError as exc:
        return json.dumps({"error": caller_text("mcp_graph_add_edge_failed", exc)})
    except (GovernanceBypassError, SpecBindingCorruptedError) as exc:
        return governance_refusal("mcp_graph_add_edge_refused", "edge", exc, edge_id=eid)
    finally:
        kg.close()
    return json.dumps({**edge.as_dict(), "_schema_version": "1.0"}, indent=2)


@mcp_tool_observe
def propose_edge(
    subject: str,
    predicate: str,
    object: str,
    source_block_id: str,
    confidence: float = 1.0,
) -> str:
    """Stage a typed knowledge-graph edge as an HITL proposal (user-scope).

    The ONLY user-reachable typed-edge write path. Nothing touches the
    source-of-truth ``edges`` table: the triple lands in the separate
    ``edge_proposals`` table (status ``staged``) and is committed only by an
    explicit operator ``approve_edge`` call. A restaged tuple says ``duplicate``;
    the reply carries the stored row's digest, read back after the write.
    """
    from mind_mem.edge_proposal_claim import edge_reply
    from mind_mem.knowledge_graph import KnowledgeGraph, Predicate

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    if not isinstance(subject, str) or not subject.strip():
        return json.dumps({"error": "subject must be a non-empty string"})
    if not isinstance(object, str) or not object.strip():
        return json.dumps({"error": "object must be a non-empty string"})
    if len(subject) > 512 or len(object) > 512:
        return json.dumps({"error": "entity names must be ≤512 chars"})
    if not isinstance(source_block_id, str) or not source_block_id.strip():
        return json.dumps({"error": "source_block_id is required for provenance"})
    try:
        pred = Predicate.from_str(predicate)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if pred.value == "same_as":
        return json.dumps({"error": "SAME_AS edges require propose_entity_merge and admin approval"})

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposal, created = kg.propose_edge_ex(
            subject,
            pred,
            object,
            source_block_id=source_block_id,
            confidence=float(confidence),
            metadata=_proposer_metadata(ws, (source_block_id.strip(),)),
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    finally:
        kg.close()
    written = {"subject": subject, "predicate": pred.value, "object": object, "confidence": float(confidence)}
    return json.dumps(edge_reply(proposal, created, **written), indent=2)


@mcp_tool_observe
def approve_edge(proposal_id: str) -> str:
    """Commit a staged typed-edge proposal to the graph (ADMIN-scope).

    The sole committer of the HITL flow: resolves both endpoints, writes the
    edge (idempotent) stamped ``metadata.origin = "hitl_approved"``, and marks
    the proposal ``applied``. A rejected proposal cannot be approved. This is an
    explicit operator signal — the source-of-truth edges table is never modified
    without it.

    Governed since 5.0.2: the approval runs inside one ``admit_edge``
    scope named after the ``edge_id`` it commits, with the staged
    ``proposal_id`` in the record's metadata — so the chain says both
    what was written and which decision released it. An unknown or
    already-rejected proposal is refused **before** the scope opens, so
    an approval that cannot happen mints no authorisation.

    Separation of duties: the approver (the identity the transport bound)
    must not be ``metadata.proposer``, the principal ``propose_edge``
    stamped; a self-approval is refused before the scope opens too
    (:func:`mind_mem.approval_identity.graph_approval_refusal`).
    """
    from mind_mem.knowledge_graph import EDGE_ORIGIN_HITL_APPROVED, PROPOSAL_REJECTED, KnowledgeGraph, edge_id

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    if not isinstance(proposal_id, str) or not proposal_id.strip():
        return json.dumps({"error": "proposal_id must be a non-empty string"})

    pid = proposal_id.strip()
    from mind_mem.governance_gate import GovernanceBypassError, get_gate

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        # Resolve first, outside the scope: the id the receipt names is
        # derived from the proposal's own tuple, and a proposal that
        # cannot be approved must not leave an authorisation behind. The
        # same checks run again inside ``approve_edge`` — this one is
        # about what the record may claim, not about correctness there.
        prop = kg.get_edge_proposal(pid)
        if prop is None:
            return json.dumps({"error": f"unknown edge proposal: {pid!r}"})
        if prop.status == PROPOSAL_REJECTED:
            return json.dumps({"error": f"cannot approve a rejected proposal: {pid!r}"})
        if refusal := graph_approval_refusal(prop.metadata, bound_identity(), pid):
            return json.dumps({"error": refusal, "proposal_id": pid})
        eid = edge_id(prop.subject, prop.predicate, prop.object, prop.source_block_id)
        with get_gate(ws).admit_edge(
            edge_id=eid,
            content=f"{prop.subject}\t{prop.predicate.value}\t{prop.object}\t{prop.source_block_id}",
            actor="",
            metadata={
                "door": "mcp.approve_edge",
                "origin": EDGE_ORIGIN_HITL_APPROVED,
                "proposal_id": pid,
                "predicate": prop.predicate.value,
                "source_block_id": prop.source_block_id,
            },
        ):
            edge = kg.approve_edge(pid, approver=bound_identity())
    except KeyError as exc:
        return json.dumps({"error": f"unknown edge proposal: {exc}"})
    except ValueError as exc:
        return json.dumps({"error": caller_text("mcp_approve_edge_failed", exc)})
    except (GovernanceBypassError, SpecBindingCorruptedError) as exc:
        return governance_refusal("mcp_approve_edge_refused", "approval", exc, proposal_id=pid)
    finally:
        kg.close()
    return json.dumps(
        {"approved": pid, **edge.as_dict(), "_schema_version": "1.0"},
        indent=2,
    )


@mcp_tool_observe
def reject_edge(proposal_id: str) -> str:
    """Reject a staged typed-edge proposal (ADMIN-scope). No edge is written.

    Marks the proposal ``rejected``. An already-applied proposal cannot be
    rejected (its edge is committed); rejecting an already-rejected proposal is
    idempotent.
    """
    from mind_mem.knowledge_graph import KnowledgeGraph

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    if not isinstance(proposal_id, str) or not proposal_id.strip():
        return json.dumps({"error": "proposal_id must be a non-empty string"})

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposal = kg.reject_edge(proposal_id.strip())
    except KeyError as exc:
        return json.dumps({"error": f"unknown edge proposal: {exc}"})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    finally:
        kg.close()
    return json.dumps({**proposal.as_dict(), "_schema_version": "1.0"}, indent=2)


def _proposer_metadata(ws: str, derives_from: tuple[str, ...] = ()) -> dict[str, Any]:
    """Provenance stamped on a staged proposal.

    * ``proposer_view`` -- the namespace roots the proposer could read when it
      staged the proposal. Free text (subject / object / rationale) may come
      from any of them, so another viewer is shown the proposal only when it
      can read all of them too. An unbound (operator) proposer could read
      everything, so its proposals carry every root.
    * ``derives_from`` -- block ids the proposal is derived from.

    ``proposer`` is the graph store's own stamp (the bound principal only).
    """
    from mind_mem.read_authz import CallerUnresolved, caller_principal, readable_namespace_roots

    try:
        principal = caller_principal()
    except CallerUnresolved:
        return {}
    meta: dict[str, Any] = {"proposer_view": list(readable_namespace_roots(ws, principal))}
    if derives_from:
        meta["derives_from"] = sorted(set(derives_from))
    return meta


_PROVENANCE_KEYS = ("proposer", "proposer_party", "proposer_view", "derives_from")


def _proposal_visible(scope: Any, proposal: Any, *, blocks: tuple[str, ...]) -> bool:
    """May the caller see this staged proposal?

    * a whole-view caller sees everything;
    * a caller always sees the proposals it staged itself;
    * a proposal stamped with the proposer's view is shown to another caller
      only if that caller can read every namespace the proposer could, and
      every block the proposal cites or derives from is servable to it;
    * a legacy proposal (no stamp) is shown only when it cites blocks and all
      of them are servable; an entity merge staged by someone else, which
      cites no block, is not shown to a restricted caller.
    """
    if scope.whole:
        return True
    meta = proposal.metadata if isinstance(proposal.metadata, dict) else {}
    if scope.principal and meta.get("proposer") == scope.principal:
        return True
    derived = tuple(b for b in (*blocks, *(meta.get("derives_from") or ())) if isinstance(b, str))
    view = meta.get("proposer_view")
    if isinstance(view, list):
        from mind_mem.read_authz import roots_readable

        return roots_readable(scope.workspace, view, scope.principal) and all(scope.allows(b) for b in derived)
    return bool(blocks) and all(scope.allows(b) for b in blocks)


def _proposal_dict(scope: Any, proposal: Any) -> dict[str, Any]:
    """The proposal as served: who staged it is shown only to them and whole views."""
    out: dict[str, Any] = proposal.as_dict()
    meta = out.get("metadata")
    if scope.whole or not isinstance(meta, dict):
        return out
    own = bool(scope.principal) and meta.get("proposer") == scope.principal
    if own:
        return out
    out["metadata"] = {k: v for k, v in meta.items() if k not in _PROVENANCE_KEYS}
    return out


@mcp_tool_observe
def list_edge_proposals(status: str = "staged", limit: int = 64) -> str:
    """List typed-edge proposals, optionally filtered by status (user-scope).

    ``status`` is one of ``staged`` / ``applied`` / ``rejected`` / ``all``
    (default ``staged`` — the operator review queue). Read-only: the source-of-
    truth graph is never touched. Returns proposals in deterministic
    (proposal-id lex) order.
    """
    from mind_mem.knowledge_graph import (
        PROPOSAL_APPLIED,
        PROPOSAL_REJECTED,
        PROPOSAL_STAGED,
        KnowledgeGraph,
    )

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied

    valid_status = {PROPOSAL_STAGED, PROPOSAL_APPLIED, PROPOSAL_REJECTED, "all"}
    if status not in valid_status:
        return json.dumps({"error": f"status must be one of {sorted(valid_status)}"})
    if not (1 <= limit <= 256):
        return json.dumps({"error": "limit must be in [1, 256]"})

    if not os.path.isfile(_kg_path(ws)):
        return json.dumps(
            {"status": status, "count": 0, "proposals": [], "_schema_version": "1.0"},
            indent=2,
        )

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposals = kg.list_edge_proposals(status=None if status == "all" else status)
    finally:
        kg.close()
    proposals = [p for p in proposals if _proposal_visible(scope, p, blocks=(p.source_block_id,))][:limit]
    return json.dumps(
        {
            "status": status,
            "count": len(proposals),
            "proposals": [_proposal_dict(scope, p) for p in proposals],
            "_schema_version": "1.0",
        },
        indent=2,
    )


@mcp_tool_observe
def propose_entity_merge(winner_id: str, loser_id: str, rationale: str) -> str:
    """Stage an explicit winner/loser ``SAME_AS`` proposal (user-scope)."""
    from mind_mem.entity_merge_claim import claim_entity_merge
    from mind_mem.knowledge_graph import EntityMergeError, KnowledgeGraph

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    if not all(isinstance(value, str) and value.strip() for value in (winner_id, loser_id)):
        return json.dumps({"error": "winner_id and loser_id must be non-empty entity ids"})
    if not isinstance(rationale, str):
        return json.dumps({"error": "rationale must be a string"})
    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    kg = KnowledgeGraph(_kg_path(ws))
    try:
        sources: list[str] = []
        if scope.restricted and not scope.whole:
            # A restricted caller may name an entity only if it derives from
            # blocks the caller may read. Every other pair -- existing but
            # unreadable, or absent -- gets the one answer a missing entity
            # gets, so the error text cannot be used to probe the graph.
            winner, loser = winner_id.strip(), loser_id.strip()
            if winner == loser:
                return json.dumps({"error": "winner_id and loser_id must be distinct"})
            if sum(not char.isspace() for char in rationale) < 8:
                return json.dumps({"error": "entity merge rationale must be at least 8 non-whitespace characters"})
            for entity in (winner, loser):
                entity_sources = _readable_entity_sources(kg, entity, scope)
                if entity_sources is None:
                    return json.dumps({"error": "winner_id and loser_id must name existing entities"})
                sources.extend(entity_sources)
        proposal, created, digest = claim_entity_merge(kg, winner_id, loser_id, rationale, _proposer_metadata(ws, tuple(sources)))
    except (EntityMergeError, ValueError) as exc:
        return json.dumps({"error": str(exc)})
    finally:
        kg.close()
    dup = {} if created else {"duplicate": True}
    return json.dumps({**proposal.as_dict(), **dup, "verified": True, "record_digest": digest, "_schema_version": "1.0"}, indent=2)


@mcp_tool_observe
def list_entity_merge_proposals(status: str = "staged", limit: int = 64) -> str:
    """List governed entity-equivalence proposals (user-scope)."""
    from mind_mem.knowledge_graph import (
        MERGE_REVERSED,
        PROPOSAL_APPLIED,
        PROPOSAL_REJECTED,
        PROPOSAL_STAGED,
        KnowledgeGraph,
    )

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    valid = {PROPOSAL_STAGED, PROPOSAL_APPLIED, PROPOSAL_REJECTED, MERGE_REVERSED, "all"}
    if status not in valid:
        return json.dumps({"error": f"status must be one of {sorted(valid)}"})
    if not isinstance(limit, int) or not (1 <= limit <= 256):
        return json.dumps({"error": "limit must be in [1, 256]"})
    if not os.path.isfile(_kg_path(ws)):
        return json.dumps({"status": status, "count": 0, "proposals": [], "_schema_version": "1.0"}, indent=2)
    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposals = kg.list_entity_merge_proposals(status=None if status == "all" else status)
    finally:
        kg.close()
    proposals = [p for p in proposals if _proposal_visible(scope, p, blocks=())][:limit]
    return json.dumps(
        {"status": status, "count": len(proposals), "proposals": [_proposal_dict(scope, p) for p in proposals], "_schema_version": "1.0"},
        indent=2,
    )


@mcp_tool_observe
def approve_entity_merge(proposal_id: str) -> str:
    """Approve a staged entity-equivalence proposal (admin-scope).

    The approver must not be the stamped ``metadata.proposer``; a
    self-approval is refused before the scope opens, as in ``approve_edge``.
    """
    from mind_mem.governance_gate import GovernanceBypassError, get_gate
    from mind_mem.knowledge_graph import (
        PROPOSAL_REJECTED,
        EntityMergeError,
        KnowledgeGraph,
        _validate_entity_merge_identity,
        edge_id,
    )

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    if not isinstance(proposal_id, str) or not proposal_id.strip():
        return json.dumps({"error": "proposal_id must be a non-empty string"})
    pid = proposal_id.strip()
    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposal = kg.get_entity_merge_proposal(pid)
        if proposal is None:
            return json.dumps({"error": f"unknown entity merge proposal: {pid!r}"})
        if proposal.status == PROPOSAL_REJECTED:
            return json.dumps({"error": f"cannot approve a rejected proposal: {pid!r}"})
        if refusal := graph_approval_refusal(proposal.metadata, bound_identity(), pid):
            return json.dumps({"error": refusal, "proposal_id": pid})
        _validate_entity_merge_identity(pid, proposal)
        content = f"{proposal.winner_id}\tSAME_AS\t{proposal.loser_id}\t{proposal.rationale}"
        with get_gate(ws).admit_edge(
            edge_id=edge_id(proposal.winner_id, "same_as", proposal.loser_id, pid),
            content=content,
            actor="",
            metadata={
                "door": "mcp.approve_entity_merge",
                "operation": "entity_merge",
                "proposal_id": pid,
                "winner_id": proposal.winner_id,
                "loser_id": proposal.loser_id,
            },
        ):
            updated = kg.approve_entity_merge(pid, approver=bound_identity())
    except (EntityMergeError, KeyError, ValueError) as exc:
        return json.dumps({"error": caller_text("mcp_approve_entity_merge_failed", exc)})
    except (GovernanceBypassError, SpecBindingCorruptedError) as exc:
        return governance_refusal("mcp_approve_entity_merge_refused", "entity merge approval", exc, proposal_id=pid)
    finally:
        kg.close()
    return json.dumps({"approved": pid, **updated.as_dict(), "_schema_version": "1.0"}, indent=2)


@mcp_tool_observe
def reverse_entity_merge(proposal_id: str) -> str:
    """Retract an approved entity-equivalence edge (admin-scope)."""
    from mind_mem.governance_gate import GovernanceBypassError, get_gate
    from mind_mem.knowledge_graph import (
        PROPOSAL_APPLIED,
        EntityMergeError,
        KnowledgeGraph,
        _validate_entity_merge_identity,
        edge_id,
    )

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    if not isinstance(proposal_id, str) or not proposal_id.strip():
        return json.dumps({"error": "proposal_id must be a non-empty string"})
    pid = proposal_id.strip()
    kg = KnowledgeGraph(_kg_path(ws))
    try:
        proposal = kg.get_entity_merge_proposal(pid)
        if proposal is None:
            return json.dumps({"error": f"unknown entity merge proposal: {pid!r}"})
        if proposal.status != PROPOSAL_APPLIED:
            return json.dumps({"error": "only an applied entity merge can be reversed"})
        _validate_entity_merge_identity(pid, proposal)
        with get_gate(ws).admit_edge(
            edge_id=edge_id(proposal.winner_id, "same_as", proposal.loser_id, pid),
            content=f"REVERSE\t{proposal.winner_id}\tSAME_AS\t{proposal.loser_id}",
            actor="",
            metadata={
                "door": "mcp.reverse_entity_merge",
                "operation": "entity_merge_reverse",
                "proposal_id": pid,
                "winner_id": proposal.winner_id,
                "loser_id": proposal.loser_id,
            },
        ):
            updated = kg.reverse_entity_merge(pid)
    except (EntityMergeError, KeyError, ValueError) as exc:
        return json.dumps({"error": caller_text("mcp_reverse_entity_merge_failed", exc)})
    except (GovernanceBypassError, SpecBindingCorruptedError) as exc:
        return governance_refusal("mcp_reverse_entity_merge_refused", "entity merge reversal", exc, proposal_id=pid)
    finally:
        kg.close()
    return json.dumps({"reversed": pid, **updated.as_dict(), "_schema_version": "1.0"}, indent=2)


@mcp_tool_observe
def entity_add_observation(entity: str, fact: str) -> str:
    """Append an accreted fact to an entity's observation list (ADMIN-scope).

    Writes the ``entities.observations`` field (a deduplicated, lex-sorted JSON
    list of per-entity facts). Requires the v4 ``entity_observations`` flag.
    Facts are stored order- and duplicate-independent, so re-adding the same
    fact is a deterministic no-op. Admin-scoped because it mutates the entity
    registry.
    """
    from mind_mem.compliance.text_screen import TextRefused, TextScreen
    from mind_mem.knowledge_graph import KnowledgeGraph
    from mind_mem.v4.feature_flags import FeatureDisabledError

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    if not isinstance(entity, str) or not entity.strip():
        return json.dumps({"error": "entity must be a non-empty string"})
    if not isinstance(fact, str) or not fact.strip():
        return json.dumps({"error": "fact must be a non-empty string"})
    if len(entity) > 512:
        return json.dumps({"error": "entity name must be ≤512 chars"})

    try:
        fact = TextScreen(ws).texts({"entity": entity, "fact": fact}, target="entity.observation", fixed=("entity",))["fact"]
    except TextRefused as exc:
        return json.dumps({"error": str(exc)})

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        observations = kg.entities.add_observation(entity, fact)
    except FeatureDisabledError as exc:
        return json.dumps({"error": str(exc)})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    finally:
        kg.close()
    return json.dumps(
        {"entity": entity, "observations": observations, "count": len(observations), "_schema_version": "1.0"},
        indent=2,
    )


def _has_observations_column(kg_path: str) -> bool:
    """Whether the graph's ``entities`` table has the observations column.

    Opened read-only, so asking cannot create a table or a column.
    """
    try:
        con = sqlite3.connect(f"file:{kg_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(entities)")}
    except sqlite3.Error:
        return False
    finally:
        con.close()
    return "observations" in cols


@mcp_tool_observe
def entity_observations(entity: str) -> str:
    """Return an entity's accreted observation facts (user-scope, read-only).

    Reads the lex-ordered ``entities.observations`` list. Never mints a registry
    row; unknown / never-observed entities return ``[]``. Requires the v4
    ``entity_observations`` flag.
    """
    from mind_mem.knowledge_graph import KnowledgeGraph
    from mind_mem.v4.feature_flags import FeatureDisabledError, require_enabled

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    # The entity graph is built from every namespace and its rows are not
    # namespace-attributed: only a caller whose view is the workspace may read it.
    denied = _workspace_view_denied(ws)
    if denied is not None:
        return denied

    if not isinstance(entity, str) or not entity.strip():
        return json.dumps({"error": "entity must be a non-empty string"})
    if len(entity) > 512:
        return json.dumps({"error": "entity name must be ≤512 chars"})

    empty = json.dumps({"entity": entity, "observations": [], "count": 0, "_schema_version": "1.0"}, indent=2)
    if not os.path.isfile(_kg_path(ws)):
        return empty

    # A read must not migrate the schema it reads: ``observations`` runs
    # ``migrate_observations`` (ALTER TABLE ... ADD COLUMN), a write to the
    # shared graph store. A graph without the column has never recorded an
    # observation, so the answer is [] once the flag check has passed; the
    # migration happens on the write path (entity_add_observation), not here.
    try:
        require_enabled("entity_observations")
    except FeatureDisabledError as exc:
        return json.dumps({"error": str(exc)})
    if not _has_observations_column(_kg_path(ws)):
        return empty

    kg = KnowledgeGraph(_kg_path(ws))
    try:
        observations = kg.entities.observations(entity)
    except FeatureDisabledError as exc:
        return json.dumps({"error": str(exc)})
    finally:
        kg.close()
    return json.dumps(
        {"entity": entity, "observations": observations, "count": len(observations), "_schema_version": "1.0"},
        indent=2,
    )


@mcp_tool_observe
def graph_query(
    entity: str,
    depth: int = 1,
    predicate: str = "",
    direction: str = "outgoing",
    limit: int = 64,
    resolve_same_as: bool = False,
) -> str:
    """N-hop traversal from *entity*."""
    from mind_mem.knowledge_graph import KnowledgeGraph, Predicate

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    # The entity graph is built from every namespace and its rows are not
    # namespace-attributed: only a caller whose view is the workspace may read it.
    denied = _workspace_view_denied(ws)
    if denied is not None:
        return denied

    if not isinstance(entity, str) or not entity.strip():
        return json.dumps({"error": "entity must be a non-empty string"})
    if len(entity) > 512:
        return json.dumps({"error": "entity name must be ≤512 chars"})
    if not (1 <= depth <= 8):
        return json.dumps({"error": "depth must be in [1, 8]"})
    if not (1 <= limit <= 256):
        return json.dumps({"error": "limit must be in [1, 256]"})
    pred_obj = None
    if predicate.strip():
        try:
            pred_obj = Predicate.from_str(predicate)
        except ValueError as exc:
            return json.dumps({"error": str(exc)})
    if direction not in {"outgoing", "incoming", "both"}:
        return json.dumps({"error": "direction must be 'outgoing' / 'incoming' / 'both'"})

    # A read must not mint the entity it looks up: ``neighbors`` resolves its
    # start through ``EntityRegistry.resolve``, which INSERTs an unknown
    # name. An unknown entity (or no graph at all) has no neighbours, so
    # answer that without opening a write path -- graph_stats does the same
    # for a missing graph file.
    kg_file = _kg_path(ws)
    neighbours: list = []
    if os.path.isfile(kg_file):
        kg = KnowledgeGraph(kg_file)
        try:
            if kg.entities.lookup(entity) is not None:
                neighbours = kg.neighbors(
                    entity,
                    depth=depth,
                    predicate=pred_obj,
                    direction=direction,
                    max_results=limit,
                    resolve_same_as=resolve_same_as,
                )
        except ValueError as exc:
            return json.dumps({"error": str(exc)})
        finally:
            kg.close()
    return json.dumps(
        {
            "entity": entity,
            "depth": depth,
            "direction": direction,
            "resolve_same_as": bool(resolve_same_as),
            "neighbors": neighbours,
            "_schema_version": "1.0",
        },
        indent=2,
    )


@mcp_tool_observe
def graph_stats() -> str:
    """Aggregated knowledge-graph stats for the active workspace."""
    from mind_mem.knowledge_graph import KnowledgeGraph

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err
    # The entity graph is built from every namespace and its rows are not
    # namespace-attributed: only a caller whose view is the workspace may read it.
    denied = _workspace_view_denied(ws)
    if denied is not None:
        return denied

    kg_file = _kg_path(ws)
    if not os.path.isfile(kg_file):
        return json.dumps(
            {"entities": 0, "edges": 0, "predicates": {}, "orphan_entities": 0, "_schema_version": "1.0"},
            indent=2,
        )
    kg = KnowledgeGraph(kg_file)
    try:
        stats = kg.stats().as_dict()
    finally:
        kg.close()
    return json.dumps({**stats, "_schema_version": "1.0"}, indent=2)


def _visible_chains(chains: list[list[str]], scope: Any, root: str) -> list[list[str]]:
    """Cut each causal chain at its first unreadable block, dropping duplicates."""
    cut: list[list[str]] = []
    for chain in chains:
        kept: list[str] = []
        for node in chain:
            if not scope.allows(node):
                break
            kept.append(node)
        if kept and kept not in cut:
            cut.append(kept)
    return cut or [[root]]


@mcp_tool_observe
def traverse_graph(block_id: str, depth: int = 2, direction: str = "both") -> str:
    """Navigate the causal dependency graph from a block.

    When ``retrieval.multi_hop.uncertainty.enabled`` is true in
    ``mind-mem.json`` (default false), the envelope additionally carries
    propagated confidence: ``upstream.chain_confidence`` per causal chain
    and a ``confidence`` field on each ``downstream.reachable_nodes``
    entry. Both are purely additive — with the flag off the response is
    byte-for-byte what it has always been.
    """
    if not _re_mod.match(r"^[A-Z]+-[a-zA-Z0-9_.-]+$", block_id):
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": f"Invalid block_id format: {block_id}",
            }
        )

    depth = max(1, min(depth, 5))

    if direction not in ("upstream", "downstream", "both"):
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": f"Invalid direction: {direction}. Use 'upstream', 'downstream', or 'both'.",
            }
        )

    ws = _workspace()
    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    try:
        from mind_mem.causal_graph import CausalGraph
        from mind_mem.graph_recall import is_uncertainty_enabled, resolve_chain_decay

        from ..infra.config import _load_config

        cg = CausalGraph(ws)

        cfg = _load_config(ws)
        propagate_uncertainty = is_uncertainty_enabled(cfg)
        chain_decay = resolve_chain_decay(cfg)
        edge_weights: dict[tuple[str, str], float] = _causal.edge_weights(cg) if propagate_uncertainty else {}

        result: dict[str, Any] = {
            "_schema_version": MCP_SCHEMA_VERSION,
            "block_id": block_id,
            "direction": direction,
            "depth": depth,
        }

        # A root the caller cannot read is walked as a root with no edges, so a
        # denied id and a missing id answer alike. For a readable root every
        # edge, chain and node that touches an unreadable block is dropped
        # before it is walked, not after.
        walk = scope.allows(block_id)
        if direction in ("upstream", "both"):
            chains = cg.causal_chain(block_id, max_depth=depth) if walk else [[block_id]]
            deps = cg.dependencies(block_id) if walk else []
            if scope.restricted:
                chains = _visible_chains(chains, scope, block_id)
                deps = scope.keep(deps, key=lambda e: e.target_id)
            result["upstream"] = {
                "direct_dependencies": [
                    {
                        "target": e.target_id,
                        "edge_type": e.edge_type,
                        "weight": e.weight,
                    }
                    for e in deps
                ],
                "causal_chains": chains,
            }
            if propagate_uncertainty:
                result["upstream"]["chain_confidence"] = _causal.chain_confidences(chains, edge_weights, chain_decay)

        if direction in ("downstream", "both"):
            dependents = scope.keep(cg.dependents(block_id), key=lambda e: e.source_id) if walk else []
            downstream_nodes: list[dict] = []
            visited: set[str] = {block_id}
            current_layer = [block_id]
            for d in range(depth):
                next_layer: list[str] = []
                for node_id in current_layer:
                    node_deps = scope.keep(cg.dependents(node_id), key=lambda e: e.source_id) if walk else []
                    for e in node_deps:
                        if e.source_id not in visited:
                            visited.add(e.source_id)
                            next_layer.append(e.source_id)
                            downstream_nodes.append(
                                {
                                    "block_id": e.source_id,
                                    "depends_on": node_id,
                                    "edge_type": e.edge_type,
                                    "depth": d + 1,
                                }
                            )
                current_layer = next_layer
                if not current_layer:
                    break

            if propagate_uncertainty and downstream_nodes:
                conf_by_id = _causal.downstream_confidences(block_id, downstream_nodes, edge_weights, chain_decay)
                for node in downstream_nodes:
                    node["confidence"] = conf_by_id.get(str(node.get("block_id")), 0.0)

            result["downstream"] = {
                "direct_dependents": [
                    {
                        "source": e.source_id,
                        "edge_type": e.edge_type,
                        "weight": e.weight,
                    }
                    for e in dependents
                ],
                "reachable_nodes": downstream_nodes,
            }

        if scope.whole:
            # edge / node / stale totals span every namespace
            result["graph_summary"] = cg.summary()

        metrics.inc("mcp_traverse_graph")
        _log.info("mcp_traverse_graph", block_id=block_id, direction=direction, depth=depth)
        return json.dumps(result, indent=2, default=str)

    except ImportError:
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": "causal_graph module not available",
                "block_id": block_id,
            },
            indent=2,
        )
    except sqlite3.OperationalError as exc:
        if _is_db_locked(exc):
            return _sqlite_busy_error()
        raise
    except (OSError, ValueError) as exc:
        error = failed("traverse_graph_failed", "Graph traversal failed", exc, block_id=block_id)
        return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": error, "block_id": block_id}, indent=2)


def register(mcp) -> None:
    """Wire the graph tools onto *mcp*."""
    mcp.tool(graph_add_edge)
    mcp.tool(propose_edge)
    mcp.tool(approve_edge)
    mcp.tool(reject_edge)
    mcp.tool(list_edge_proposals)
    mcp.tool(propose_entity_merge)
    mcp.tool(list_entity_merge_proposals)
    mcp.tool(approve_entity_merge)
    mcp.tool(reverse_entity_merge)
    mcp.tool(entity_add_observation)
    mcp.tool(entity_observations)
    mcp.tool(graph_query)
    mcp.tool(graph_stats)
    mcp.tool(traverse_graph)
