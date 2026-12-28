# Copyright 2026 STARGA, Inc.
"""Which edges of a graph a reader may see: the one filter of each door that shows them.

An edge of the knowledge graph is text that came out of a block, its *source block*. It is shown while that block
is served: present in the corpus, admitted now, and in the read scope of the caller. A block that is deleted,
quarantined or revoked takes its edges out of each answer in the same moment, and nothing has to rewrite the graph.

* :func:`admitted_source_ids` -- the ids that count as served for one caller, over the root and each namespace.
* :class:`GraphSources` -- the filter of one read. ``graph.sources = GraphSources(workspace)`` puts it on a
  :class:`~mind_mem.knowledge_graph.KnowledgeGraph`, and each read of that graph then passes it.
* :class:`ReviewSources` -- the filter of the lists of staged proposals.
* :func:`withdrawn_ids` -- for the causal graph, whose nodes are block ids and can name a block that never was here.

An edge that names no source block is shown as before. A ``same_as`` edge names the approved merge and no block, so
it follows its two entities.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING, Any

from .block_parser import BLOCK_HEADER_RE

if TYPE_CHECKING:
    from .knowledge_graph import Edge, KnowledgeGraph

__all__ = ["GraphSources", "ReviewSources", "admitted_source_ids", "withdrawn_ids"]

_SAME_AS = "same_as"


def admitted_source_ids(workspace: str, principal: str | None) -> frozenset[str]:
    """The ids of the blocks that a read by *principal* may rest on. ``None`` is the operator, who reads each namespace."""
    from .namespace_retrieval import admitted_namespace_blocks, operator_blocks
    from .read_authz import is_bound

    if is_bound(principal):
        return frozenset(admitted_namespace_blocks(workspace, principal) or ())
    return frozenset(operator_blocks(workspace)[0])


class GraphSources:
    """The filter of one read of the graph. The corpus is read at the first edge that needs an answer.

    Args:
        workspace: The workspace of the graph.
        principal: The bound caller, ``None`` for the operator.
        ids: The served ids, when the caller has them already.
    """

    def __init__(self, workspace: str, principal: str | None = None, ids: Iterable[str] | None = None) -> None:
        self._workspace = workspace
        self._principal = principal
        self._given = None if ids is None else frozenset(ids)
        self._hidden: dict[str, bool] = {}

    @classmethod
    def of_scope(cls, scope: Any) -> GraphSources:
        """The filter for the caller of a :class:`~mind_mem.read_authz.ReadScope`."""
        return cls(scope.workspace, scope.principal, scope.servable)

    @cached_property
    def ids(self) -> frozenset[str]:
        return admitted_source_ids(self._workspace, self._principal) if self._given is None else self._given

    def served(self, source_block_id: object) -> bool:
        """May an edge that cites *source_block_id* be shown? One that cites nothing may."""
        source = str(source_block_id or "").strip()
        return not source or source in self.ids

    def note(self, source_block_id: str) -> dict[str, Any]:
        """The reply fields of a write of an edge that no door shows, empty for one that is shown."""
        if self.served(source_block_id):
            return {}
        why = f"no door shows this edge: {source_block_id!r} names no block that is served to you"
        if not BLOCK_HEADER_RE.match(f"[{str(source_block_id).strip()}]"):
            why += ", and no block can have this id. Cite the id of a block"
        return {"shown": False, "shown_reason": why}

    def shows(self, graph: KnowledgeGraph, subject: str, predicate: str, object_: str, source_block_id: object) -> bool:
        """May this edge be shown?"""
        if predicate == _SAME_AS:
            return not self.hides_entity(graph, subject) and not self.hides_entity(graph, object_)
        return self.served(source_block_id)

    def keep(self, graph: KnowledgeGraph, edges: Iterable[Edge]) -> list[Edge]:
        """The edges of *edges* that may be shown."""
        return [edge for edge in edges if self.shows(graph, edge.subject, edge.predicate.value, edge.object, edge.source_block_id)]

    def hides_entity(self, graph: KnowledgeGraph, entity_id: str) -> bool:
        """True for an entity that only edges of withdrawn blocks name: the name is their text. One with no edge stays."""
        if entity_id not in self._hidden:
            with graph._lock:
                rows = graph._conn.execute(
                    "SELECT source_block_id FROM edges WHERE (subject = ? OR object = ?) AND predicate != ? GROUP BY source_block_id",
                    (entity_id, entity_id, _SAME_AS),
                ).fetchall()
            self._hidden[entity_id] = bool(rows) and not any(self.served(row[0]) for row in rows)
        return self._hidden[entity_id]

    def counts(self, graph: KnowledgeGraph) -> tuple[int, dict[str, int], int]:
        """``(entities, edges by predicate, entities without an edge)`` of what may be shown."""
        with graph._lock:
            entities = {str(row[0]) for row in graph._conn.execute("SELECT id FROM entities")}
            rows = graph._conn.execute("SELECT subject, predicate, object, source_block_id FROM edges").fetchall()
        predicates: dict[str, int] = {}
        touched: set[str] = set()
        shown: set[str] = set()
        for subject, predicate, object_, source in rows:
            touched.update((subject, object_))
            if self.shows(graph, subject, predicate, object_, source):
                shown.update((subject, object_))
                predicates[predicate] = predicates.get(predicate, 0) + 1
        return len(entities - (touched - shown)), predicates, len(entities - touched)


class ReviewSources(GraphSources):
    """The filter of the review queue. A proposal may cite a block that no corpus holds yet, and a reviewer has to see
    that; the text of one whose block was deleted or withdrawn is not shown."""

    @cached_property
    def _withdrawn(self) -> frozenset[str]:
        return withdrawn_ids(self._workspace)

    def served(self, source_block_id: object) -> bool:
        return str(source_block_id or "").strip() not in self._withdrawn


def withdrawn_ids(workspace: str) -> frozenset[str]:
    """The ids of blocks that the corpus holds and does not serve, or that a delete took away.

    The deletion journal of the store names the deleted ones; one that is back in the corpus counts as it is there.
    """
    from .namespace_retrieval import operator_blocks

    served, held = operator_blocks(workspace)
    return frozenset((held - served.keys()) | (_deleted_ids(workspace) - held))


def _deleted_ids(workspace: str) -> set[str]:
    """The ids that the deletion journal of the store names: a file beside a Markdown corpus, a table of PostgreSQL."""
    from .deletion_journal import EVER, read_journal
    from .storage import _MARKDOWN_BACKENDS, _backend_name, get_block_store

    store = None if _backend_name(workspace) in _MARKDOWN_BACKENDS else get_block_store(workspace)
    return {entry.block_id for entry in read_journal(workspace, store, since=EVER)}
