# Copyright 2026 STARGA, Inc.
"""A typed lineage edge keeps the weight its caller gave, stored as a real number."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path: Path) -> str:
    ws = tmp_path / "ws"
    ws.mkdir()
    return str(ws)


def _weight(workspace: str, src: str, dst: str) -> tuple[object, str]:
    from mind_mem.retrieval_graph import _connect

    conn = _connect(workspace)
    try:
        row = conn.execute("SELECT weight, typeof(weight) FROM co_retrieval WHERE mem1_id = ? AND mem2_id = ?", (src, dst)).fetchone()
    finally:
        conn.close()
    assert row is not None, "positive control: the edge row was written"
    return row[0], row[1]


def test_an_edge_keeps_a_fractional_weight(workspace: str) -> None:
    from mind_mem.block_lineage import add_block_edge

    add_block_edge(workspace, "D-20260101-001", "D-20260101-002", "derived_from", weight=0.25, origin_project="p")
    assert _weight(workspace, "D-20260101-001", "D-20260101-002") == (0.25, "real")


def test_an_integer_weight_is_stored_as_a_real_number(workspace: str) -> None:
    from mind_mem.block_lineage import add_block_edge

    add_block_edge(workspace, "D-20260101-003", "D-20260101-004", "cites", weight=2, origin_project="p")
    assert _weight(workspace, "D-20260101-003", "D-20260101-004") == (2.0, "real")


def test_a_weight_that_is_not_a_number_is_refused_and_writes_no_edge(workspace: str) -> None:
    from mind_mem.block_lineage import add_block_edge
    from mind_mem.retrieval_graph import _connect

    with pytest.raises(ValueError):
        add_block_edge(workspace, "D-20260101-005", "D-20260101-006", "cites", weight="heavy", origin_project="p")  # type: ignore[arg-type]
    conn = _connect(workspace)
    try:
        assert conn.execute("SELECT COUNT(*) FROM co_retrieval WHERE mem1_id = 'D-20260101-005'").fetchone()[0] == 0
    finally:
        conn.close()
