"""The graph over a PostgreSQL store: a deleted block shows no text of its proposal, and a row without a source file is read.

It uses a disposable database that the caller names, and a schema of its own.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.infra.workspace import use_workspace

DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "").strip()
pytestmark = pytest.mark.skipif(not DSN, reason="set MIND_MEM_TEST_PG_DSN with a disposable PostgreSQL database")

GONE, LIVE = "D-20260101-001", "D-20260101-002"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch) -> Iterator[str]:
    psycopg = pytest.importorskip("psycopg")
    from mind_mem.governance_gate import get_gate
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    schema, root = f"mm_graph_{uuid.uuid4().hex[:12]}", str(tmp_path / "ws")
    init(root)
    config = Path(root) / "mind-mem.json"
    settings = json.loads(config.read_text(encoding="utf-8"))
    settings["block_store"] = {"backend": "postgres", "dsn": DSN, "schema": schema}
    config.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    try:
        with get_gate(root).admit_proposal(proposal_id="TEST-GRAPH-PG", content="[]", actor="pytest"):
            for block_id in (GONE, LIVE):
                get_block_store(root).write_block({"_id": block_id, "Status": "active", "Statement": f"about {block_id}"})
            with KnowledgeGraph(default_db_path(root)) as graph:
                graph.add_edge("gateway", "depends_on", "codename", source_block_id=GONE)
                graph.add_edge("gateway", "depends_on", "redis", source_block_id=LIVE)
        yield root
    finally:
        with psycopg.connect(DSN, autocommit=True) as conn:
            conn.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {s} CASCADE").format(s=psycopg.sql.Identifier(schema)))


def _tool(ws: str, name: str, **arguments) -> dict:
    from mind_mem.mcp.tools import graph

    with use_workspace(ws):
        return json.loads(getattr(graph, name)(**arguments))


def test_a_deleted_block_is_in_no_answer_of_the_graph(ws: str) -> None:
    from mind_mem.causal_graph import CausalGraph
    from mind_mem.graph_sources import withdrawn_ids
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    assert _tool(ws, "propose_edge", subject="nightfall", predicate="part_of", object="x", source_block_id=GONE)["status"] == "staged"
    CausalGraph(ws).add_edge(LIVE, GONE, "depends_on")
    assert {row["entity"] for row in _tool(ws, "graph_query", entity="gateway")["neighbors"]} == {"codename", "redis"}
    with use_workspace(ws):
        assert json.loads(delete_memory_item(GONE, rationale="the owner asked"))["status"] == "deleted"
    assert withdrawn_ids(ws) == {GONE}
    assert {row["entity"] for row in _tool(ws, "graph_query", entity="gateway")["neighbors"]} == {"redis"}
    assert "nightfall" not in json.dumps(_tool(ws, "list_edge_proposals"))
    assert GONE not in json.dumps(_tool(ws, "traverse_graph", block_id=LIVE))
