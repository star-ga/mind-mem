# Copyright 2026 STARGA, Inc.
"""Only a ``derived_from`` edge joins two sources into one lineage.

Two independent blocks may be tied by any other relation (agreement,
citation, contradiction, replacement). None of those makes one block a
copy of the other, so the pair still counts as two sources. The
positive control is the same pair tied by ``derived_from``: one source.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterator

import pytest

from mind_mem import knowledge_graph as kgmod
from mind_mem.knowledge_graph import KnowledgeGraph, Predicate

BLOCK_A = "D-20261212-601"
BLOCK_B = "D-20261212-602"
CLAIM = ("starga", "depends_on", "mindc")
RUNTIME_ONLY = ("cites", "related")
# same_as is not an ordinary edge: only the governed merge door writes it (checked below).
OTHER_PREDICATES = [p.value for p in Predicate if p.value not in ("derived_from", "same_as")] + list(RUNTIME_ONLY)


@pytest.fixture()
def graph(admitted, monkeypatch) -> Iterator[KnowledgeGraph]:
    monkeypatch.setattr(kgmod, "_RUNTIME_PREDICATES", dict(kgmod._RUNTIME_PREDICATES))
    for name in RUNTIME_ONLY:
        Predicate.register(name)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        kg = KnowledgeGraph(str(Path(td) / "kg.db"))
        try:
            yield kg
        finally:
            kg.close()


def _two_sources_tied_by(kg: KnowledgeGraph, predicate: str) -> None:
    kg.add_edge(*CLAIM, source_block_id=BLOCK_A, confidence=0.6)
    kg.add_edge(*CLAIM, source_block_id=BLOCK_B, confidence=0.6)
    kg.add_edge(BLOCK_B, predicate, BLOCK_A, source_block_id=BLOCK_B, confidence=0.9)


def _sources(kg: KnowledgeGraph) -> tuple[int, int]:
    one = kg.corroboration_of(*CLAIM)
    indexed = kg.corroboration_index()[(one.subject, one.predicate, one.object)]
    return one.sources, indexed.sources


def test_every_predicate_is_covered() -> None:
    assert len(OTHER_PREDICATES) == len(set(OTHER_PREDICATES)) >= 11
    assert {"supports", "contradicts", "supersedes", "cites", "related"} <= set(OTHER_PREDICATES)


def test_same_as_is_refused_at_the_plain_edge_door(graph: KnowledgeGraph) -> None:
    from mind_mem.knowledge_graph import EntityMergeError

    with pytest.raises(EntityMergeError):
        graph.add_edge(BLOCK_B, "same_as", BLOCK_A, source_block_id=BLOCK_B)


def test_derived_from_edge_is_one_source_control(graph: KnowledgeGraph) -> None:
    _two_sources_tied_by(graph, "derived_from")
    assert _sources(graph) == (1, 1)


@pytest.mark.parametrize("predicate", OTHER_PREDICATES)
def test_other_predicate_leaves_two_sources(graph: KnowledgeGraph, predicate: str) -> None:
    _two_sources_tied_by(graph, predicate)
    assert _sources(graph) == (2, 2)


def test_other_predicate_in_block_lineage_store_is_not_read_as_lineage(admitted, tmp_path) -> None:
    """The workspace store path: block_lineage holds only derived_from, and a graph there reads it."""
    from mind_mem.block_lineage import add_block_edge
    from mind_mem.init_workspace import init

    ws = str(tmp_path / "ws")
    init(ws)
    add_block_edge(ws, BLOCK_B, BLOCK_A, "derived_from")
    kg = KnowledgeGraph(os.path.join(ws, "memory", "knowledge_graph.db"))
    try:
        kg.add_edge(*CLAIM, source_block_id=BLOCK_A, confidence=0.6)
        kg.add_edge(*CLAIM, source_block_id=BLOCK_B, confidence=0.6)
        assert _sources(kg) == (1, 1)  # control: the workspace lineage is read here
    finally:
        kg.close()
