# Copyright 2026 STARGA, Inc.
"""Corroboration counts independent lineages, not derived copies.

A block derived from another block (a summary, a distillation, a
transformed view) repeats its parent's evidence. It is not a second
witness. Every block in one ``derived_from`` lineage therefore counts as
ONE source, and the group keeps its strongest confidence.

Each test holds a positive control: two unrelated blocks still count as
two, so a collapse below is the lineage rule and not a constructor that
always returns one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterator

import pytest

from mind_mem.knowledge_graph import KnowledgeGraph

BLOCK_A = "D-20261212-001"
BLOCK_B = "D-20261212-002"
BLOCK_C = "D-20261212-003"
BLOCK_D = "D-20261212-004"
CLAIM = ("starga", "depends_on", "mindc")


@pytest.fixture()
def graph(admitted) -> Iterator[KnowledgeGraph]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        kg = KnowledgeGraph(str(Path(td) / "kg.db"))
        try:
            yield kg
        finally:
            kg.close()


def _assert_claim(kg: KnowledgeGraph, block: str, confidence: float) -> None:
    kg.add_edge(CLAIM[0], CLAIM[1], CLAIM[2], source_block_id=block, confidence=confidence)


def _derive(kg: KnowledgeGraph, child: str, parent: str) -> None:
    kg.add_edge(child, "derived_from", parent, source_block_id=child)


class TestLineageIsOneSource:
    def test_unrelated_blocks_are_two_sources(self, graph: KnowledgeGraph) -> None:
        _assert_claim(graph, BLOCK_A, 0.6)
        _assert_claim(graph, BLOCK_B, 0.6)
        assert graph.corroboration_of(*CLAIM).sources == 2
        assert graph.corroboration_index()[CLAIM].sources == 2

    def test_direct_derivation_is_one_source(self, graph: KnowledgeGraph) -> None:
        _assert_claim(graph, BLOCK_A, 0.6)
        _assert_claim(graph, BLOCK_B, 0.9)
        _derive(graph, BLOCK_B, BLOCK_A)
        found = graph.corroboration_of(*CLAIM)
        assert found.sources == 1
        # The group keeps its strongest member, never a combination of both.
        assert found.confidences == (0.9,)
        assert found.source_block_ids == (BLOCK_B,)
        assert found.corroborated_confidence == 0.9
        assert graph.corroboration_index()[CLAIM] == found

    def test_chain_is_one_source(self, graph: KnowledgeGraph) -> None:
        for block in (BLOCK_A, BLOCK_B, BLOCK_C):
            _assert_claim(graph, block, 0.5)
        _derive(graph, BLOCK_C, BLOCK_B)
        _derive(graph, BLOCK_B, BLOCK_A)
        found = graph.corroboration_of(*CLAIM)
        assert found.sources == 1
        # Equal confidences: the tie breaks on the smallest block id.
        assert found.source_block_ids == (BLOCK_A,)
        assert graph.corroboration_index()[CLAIM].sources == 1
        assert CLAIM in {(c.subject, c.predicate, c.object) for c in graph.single_source_claims()}

    def test_chain_through_a_non_asserting_ancestor(self, graph: KnowledgeGraph) -> None:
        """Two summaries of one original share a lineage even when the original is silent."""
        _assert_claim(graph, BLOCK_B, 0.6)
        _assert_claim(graph, BLOCK_C, 0.7)
        _derive(graph, BLOCK_B, BLOCK_A)
        _derive(graph, BLOCK_C, BLOCK_A)
        assert graph.corroboration_of(*CLAIM).sources == 1

    def test_cycle_terminates_and_counts_once(self, graph: KnowledgeGraph) -> None:
        _assert_claim(graph, BLOCK_A, 0.4)
        _assert_claim(graph, BLOCK_B, 0.8)
        _derive(graph, BLOCK_A, BLOCK_B)
        _derive(graph, BLOCK_B, BLOCK_A)
        found = graph.corroboration_of(*CLAIM)
        assert found.sources == 1
        assert found.confidences == (0.8,)

    def test_an_independent_block_still_adds(self, graph: KnowledgeGraph) -> None:
        _assert_claim(graph, BLOCK_A, 0.6)
        _assert_claim(graph, BLOCK_B, 0.6)
        _assert_claim(graph, BLOCK_D, 0.6)
        _derive(graph, BLOCK_B, BLOCK_A)
        found = graph.corroboration_of(*CLAIM)
        assert found.sources == 2
        assert found.source_block_ids == (BLOCK_A, BLOCK_D)

    def test_result_is_deterministic(self, graph: KnowledgeGraph) -> None:
        for block in (BLOCK_C, BLOCK_A, BLOCK_D, BLOCK_B):
            _assert_claim(graph, block, 0.5)
        _derive(graph, BLOCK_D, BLOCK_C)
        first = graph.corroboration_index()
        second = graph.corroboration_index()
        assert first == second
        assert list(first) == sorted(first)
        assert first[CLAIM].source_block_ids == (BLOCK_A, BLOCK_B, BLOCK_C)


class TestProjection:
    def test_a_hidden_lineage_edge_does_not_change_a_visible_count(self, graph: KnowledgeGraph) -> None:
        """A derived_from edge asserted by an inadmissible block must not move a visible score."""
        _assert_claim(graph, BLOCK_A, 0.6)
        _assert_claim(graph, BLOCK_B, 0.6)
        graph.add_edge(BLOCK_B, "derived_from", BLOCK_A, source_block_id=BLOCK_D)
        visible = graph.corroboration_index(source_block_ids=[BLOCK_A, BLOCK_B])
        assert visible[CLAIM].sources == 2
        # Positive control: with the asserting block admitted, the lineage applies.
        admitted = graph.corroboration_index(source_block_ids=[BLOCK_A, BLOCK_B, BLOCK_D])
        assert admitted[CLAIM].sources == 1


BLOCK_E = "D-20261212-005"
_IDS = {"a": BLOCK_A, "b": BLOCK_B, "c": BLOCK_C, "d": BLOCK_D, "e": BLOCK_E}


def _derive_all(kg: KnowledgeGraph, pairs: str) -> None:
    for pair in pairs.split():
        _derive(kg, _IDS[pair[0]], _IDS[pair[1]])


class TestLineageShapes:
    """Edge orders that a one-step lookup or a raw-endpoint union gets wrong."""

    @pytest.mark.parametrize(
        ("pairs", "asserted"),
        [
            ("bc db de ea", "ac"),  # a long chain reached through two branches
            ("ad bd ca cd da", "ab"),  # a cycle with a diamond
            ("ab bc cd de", "ae"),  # a straight chain, deepest pair
            ("ed dc cb ba", "ae"),  # the same chain, reverse insertion order
            ("ae be ce de", "ad"),  # a star
        ],
    )
    def test_one_connected_lineage_is_one_source(self, graph: KnowledgeGraph, pairs: str, asserted: str) -> None:
        _derive_all(graph, pairs)
        for key in asserted:
            _assert_claim(graph, _IDS[key], 0.6)
        assert graph.corroboration_of(*CLAIM).sources == 1
        assert graph.corroboration_index()[CLAIM].sources == 1

    def test_two_separate_lineages_stay_two_sources(self, graph: KnowledgeGraph) -> None:
        _derive_all(graph, "ab cd")  # control: same shape budget, two components
        for key in "ac":
            _assert_claim(graph, _IDS[key], 0.6)
        assert graph.corroboration_of(*CLAIM).sources == 2


class TestBlockLineageStore:
    """``derived_from`` recorded through ``block_lineage.add_block_edge`` is lineage too."""

    @pytest.fixture()
    def workspace(self, tmp_path: Path, admitted) -> str:
        from mind_mem.init_workspace import init

        ws = str(tmp_path / "ws")
        init(ws)
        return ws

    def _graph(self, ws: str) -> KnowledgeGraph:
        from mind_mem.knowledge_graph import default_db_path

        return KnowledgeGraph(default_db_path(ws))

    def test_a_block_lineage_derivation_is_one_source(self, workspace: str) -> None:
        from mind_mem.block_lineage import add_block_edge

        kg = self._graph(workspace)
        try:
            _assert_claim(kg, BLOCK_A, 0.6)
            _assert_claim(kg, BLOCK_B, 0.6)
            assert kg.corroboration_of(*CLAIM).sources == 2  # control: no derivation yet
            add_block_edge(workspace, BLOCK_B, BLOCK_A, "derived_from")
            assert kg.workspace == workspace
            assert kg.corroboration_of(*CLAIM).sources == 1
            assert kg.corroboration_index()[CLAIM].sources == 1
            # An edge asserted by a block outside the admitted set moves nothing.
            assert kg.corroboration_index(source_block_ids={BLOCK_A})[CLAIM].sources == 1
            assert kg.corroboration_index(source_block_ids={BLOCK_A, BLOCK_B})[CLAIM].sources == 1
        finally:
            kg.close()

    def test_a_derivation_by_an_unadmitted_block_moves_no_visible_score(self, workspace: str) -> None:
        from mind_mem.block_lineage import add_block_edge

        for parent in (BLOCK_A, BLOCK_B):  # C is derived from both: it would join A and B
            add_block_edge(workspace, BLOCK_C, parent, "derived_from")
        kg = self._graph(workspace)
        try:
            _assert_claim(kg, BLOCK_A, 0.6)
            _assert_claim(kg, BLOCK_B, 0.6)
            assert kg.corroboration_index()[CLAIM].sources == 1  # control: C is visible, A and B are one lineage
            assert kg.corroboration_index(source_block_ids={BLOCK_A, BLOCK_B})[CLAIM].sources == 2
        finally:
            kg.close()

    def test_other_lineage_kinds_are_not_derivations(self, workspace: str) -> None:
        from mind_mem.block_lineage import add_block_edge

        add_block_edge(workspace, BLOCK_B, BLOCK_A, "cites")
        kg = self._graph(workspace)
        try:
            _assert_claim(kg, BLOCK_A, 0.6)
            _assert_claim(kg, BLOCK_B, 0.6)
            assert kg.corroboration_of(*CLAIM).sources == 2
        finally:
            kg.close()

    def test_the_read_creates_no_lineage_store(self, workspace: str) -> None:
        from mind_mem.corroboration import block_derivation_pairs
        from mind_mem.retrieval_graph import graph_db_path

        assert block_derivation_pairs(workspace) == [] and not Path(graph_db_path(workspace)).exists()
        assert block_derivation_pairs(None) == []

    def test_a_graph_outside_a_workspace_has_none(self, graph: KnowledgeGraph) -> None:
        assert graph.workspace is None
