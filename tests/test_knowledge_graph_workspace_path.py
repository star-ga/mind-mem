# Copyright 2026 STARGA, Inc.
"""A graph knows its workspace only at ``<ws>/memory/knowledge_graph.db``.

Any other path has no workspace, so no ``block_lineage`` store is read
for it: a lineage that belongs to another folder must not group its blocks.
"""

from __future__ import annotations

import os

import pytest

from mind_mem.block_lineage import add_block_edge
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph

BLOCK_A = "D-20261212-701"
BLOCK_B = "D-20261212-702"
CLAIM = ("starga", "depends_on", "mindc")


def _workspace(tmp_path) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    add_block_edge(ws, BLOCK_B, BLOCK_A, "derived_from")
    return ws


def _sources(path: str) -> tuple[object, int]:
    kg = KnowledgeGraph(path)
    try:
        kg.add_edge(*CLAIM, source_block_id=BLOCK_A, confidence=0.6)
        kg.add_edge(*CLAIM, source_block_id=BLOCK_B, confidence=0.6)
        one = kg.corroboration_of(*CLAIM)
        indexed = kg.corroboration_index()[(one.subject, one.predicate, one.object)]
        assert one.sources == indexed.sources
        return kg.workspace, one.sources
    finally:
        kg.close()


def test_default_path_reads_the_workspace_lineage_control(admitted, tmp_path) -> None:
    ws = _workspace(tmp_path)
    assert _sources(os.path.join(ws, "memory", "knowledge_graph.db")) == (ws, 1)


@pytest.mark.parametrize("relative", [("other", "knowledge_graph.db"), ("memory", "other.db")])
def test_other_path_in_workspace_reads_no_lineage(admitted, tmp_path, relative) -> None:
    ws = _workspace(tmp_path)
    os.makedirs(os.path.join(ws, relative[0]), exist_ok=True)
    assert _sources(os.path.join(ws, *relative)) == (None, 2)


def test_memory_named_folder_outside_a_workspace_has_no_lineage(admitted, tmp_path) -> None:
    _workspace(tmp_path)
    stray = tmp_path / "stray" / "memory"
    stray.mkdir(parents=True)
    # name and parent both match the default shape, so the workspace would be tmp/stray: it holds no store
    workspace, sources = _sources(str(stray / "knowledge_graph.db"))
    assert sources == 2
    assert workspace == str(tmp_path / "stray")
