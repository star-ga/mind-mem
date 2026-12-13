# Copyright 2026 STARGA, Inc.
"""Claim corroboration over independent source lineages.

A claim ``(subject, predicate, object)`` can be asserted by many blocks.
Each independent block is one witness. A block *derived* from another
block (a summary, a distillation, a transformed view) is not a new
witness: it repeats the evidence of its parent. This module counts a
claim's sources by **lineage**:

* blocks joined by ``derived_from`` edges, directly or through a chain,
  in either direction, form one lineage group;
* every lineage group is one source, and it keeps the strongest
  confidence of its members;
* a cycle of ``derived_from`` edges is one group and never loops (the
  grouping is a union-find, not a walk).

Lineage has two stores: ``derived_from`` edges in the knowledge graph,
and ``derived_from`` edges recorded through
:func:`mind_mem.block_lineage.add_block_edge` (the documented door for a
summary or a distillation). :func:`block_derivation_pairs` reads the
second one, read-only, when the caller has a workspace.

Stdlib only at import time and a leaf module: :mod:`mind_mem.knowledge_graph`
imports it, never the reverse. Every output is sorted, so the same edges
give the same answer on any machine and in any row order.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import quote

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .knowledge_graph import Edge

__all__ = ["DERIVED_FROM", "Corroboration", "block_derivation_pairs", "lineage_roots", "source_lineage"]

#: Predicate value of a lineage edge (``Predicate.DERIVED_FROM``).
DERIVED_FROM = "derived_from"


def lineage_roots(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Map every node in *pairs* to the root of its lineage group.

    The root is the lexicographically smallest member, so the grouping is
    a function of the edge *set*, not of edge order. Union-find with path
    halving: a cycle joins its members once and terminates.
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in pairs:
        a, b = find(left), find(right)
        if a != b:
            low, high = (a, b) if a < b else (b, a)
            parent[high] = low
    return {node: find(node) for node in sorted(parent)}


def block_derivation_pairs(workspace: Optional[str], allowed: Optional[frozenset[str]] = None) -> list[tuple[str, str]]:
    """``(derived, source)`` block-id pairs recorded by ``block_lineage.add_block_edge``.

    Read-only: the graph database is opened with ``mode=ro`` and never
    created, so a read on a workspace with no lineage store writes
    nothing. No workspace, no database or no ``kind`` column (a store
    older than typed lineage) gives ``[]``. When *allowed* is given, an
    edge whose deriving block is outside it is ignored, the same rule the
    knowledge-graph edges follow.
    """
    if not workspace:
        return []
    from .lineage_kinds import kind_pairs  # late imports: keep this module a leaf
    from .retrieval_graph import graph_db_path

    path = graph_db_path(workspace)
    if not os.path.isfile(path):
        return []
    try:
        conn = sqlite3.connect(f"file:{quote(path, safe='/')}?mode=ro", uri=True, timeout=5)
        try:
            rows = kind_pairs(conn, DERIVED_FROM)  # every explicit kind of a pair, not only the row's first
        finally:
            conn.close()
    except sqlite3.Error:  # absent table or column, or an unreadable store: no lineage known
        return []
    return sorted({(str(src), str(dst)) for src, dst in rows if allowed is None or str(src) in allowed})


def source_lineage(
    edges: Iterable["Edge"],
    *,
    entity_key: Callable[[str], str],
    allowed: Optional[frozenset[str]] = None,
    block_pairs: Iterable[tuple[str, str]] = (),
) -> Optional[dict[str, str]]:
    """Map each source block in *edges* to its lineage group, or ``None``.

    Lineage comes from the ``derived_from`` edges among *edges* (their
    endpoints are entity ids) and from *block_pairs* (block ids, from
    :func:`block_derivation_pairs`); every id is folded with *entity_key*
    so the two stores join. When *allowed* is given, a lineage edge
    asserted by a block outside it is ignored: an inadmissible edge must
    not move a visible score. ``None`` (no lineage edge at all) is the
    free path: :meth:`Corroboration.from_edges` then groups by block.
    """
    materialised = list(edges)
    pairs = sorted(
        {
            (edge.subject, edge.object)
            for edge in materialised
            if edge.predicate.value == DERIVED_FROM and (allowed is None or edge.source_block_id in allowed)
        }
        | {(entity_key(src), entity_key(dst)) for src, dst in block_pairs}
    )
    if not pairs:
        return None
    roots = lineage_roots(pairs)
    grouped: dict[str, str] = {}
    for block in sorted({edge.source_block_id for edge in materialised}):
        root = roots.get(entity_key(block))
        if root is not None:
            grouped[block] = root
    return grouped


@dataclass(frozen=True)
class Corroboration:
    """How many independent sources assert one claim, and how strongly.

    ``corroborated_confidence`` combines the per-source confidences as
    independent evidence for the same claim (``1 - prod(1 - c_i)``): two
    sources at 0.6 outrank one source at 0.8, and no amount of
    corroboration can exceed 1.0. Inputs are sorted before the product so
    the floating-point result is a function of the *set* of confidences,
    not of row order — the same claim scores identically on any machine.

    It is a **combiner, not a calibration**: it says how much independent
    support a claim has, not what fraction of such claims turn out true.
    Fitting that mapping to outcomes is the conformal-calibration work
    tracked separately; naming this one honestly is what keeps the two
    from being confused.
    """

    subject: str
    predicate: str
    object: str
    source_block_ids: tuple[str, ...]
    confidences: tuple[float, ...]

    @property
    def sources(self) -> int:
        """Independent sources (lineage groups) asserting this claim."""
        return len(self.source_block_ids)

    @property
    def corroborated_confidence(self) -> float:
        """Independent-evidence combination of the per-source confidences."""
        remaining = 1.0
        for value in self.confidences:
            remaining *= 1.0 - value
        return round(1.0 - remaining, 6)

    @classmethod
    def from_edges(
        cls,
        claim: tuple[str, str, str],
        edges: list["Edge"],
        *,
        lineage: Optional[Mapping[str, str]] = None,
    ) -> "Corroboration":
        """Build from the rows of one claim.

        Deduplicates by source: one block asserting a claim twice is one
        source, or a repeated document would manufacture corroboration out
        of nothing. With *lineage* (block id -> lineage group, from
        :func:`source_lineage`), every block of one ``derived_from`` group
        is also one source. Each source keeps its strongest confidence;
        on a tie the smallest block id represents the group, so
        ``source_block_ids`` is deterministic.
        """
        best: dict[tuple[str, str], tuple[float, str]] = {}
        for edge in edges:
            block = edge.source_block_id
            root = lineage.get(block) if lineage else None
            group = ("block", block) if root is None else ("lineage", root)
            current = best.get(group)
            if current is None or edge.confidence > current[0] or (edge.confidence == current[0] and block < current[1]):
                best[group] = (edge.confidence, block)
        chosen = sorted((block, confidence) for confidence, block in best.values())
        return cls(
            subject=claim[0],
            predicate=claim[1],
            object=claim[2],
            source_block_ids=tuple(block for block, _ in chosen),
            confidences=tuple(sorted(confidence for _, confidence in chosen)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "sources": self.sources,
            "source_block_ids": list(self.source_block_ids),
            "corroborated_confidence": self.corroborated_confidence,
        }
