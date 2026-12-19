# Copyright 2026 STARGA, Inc.
"""``memory://`` URIs and ``build_context`` (``v4.agent_ergonomics``), entered through the MCP tool."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
from _ergonomics_ws import BLOCKS, make_workspace, set_flag, tree_digest, workspace_env

from mind_mem.causal_graph import EDGE_DEPENDS_ON, CausalGraph

os.environ.setdefault("HF_HUB_OFFLINE", "1")

D1, D2, DQ, T1 = "D-20261201-001", "D-20261201-002", "D-20261201-003", "T-20261201-001"
D4 = "D-20261201-004"
LINKED = (*BLOCKS, (D4, f"Ledger retention follows memory://block/{D1} and memory://block/{DQ}.", "active", "retention"))


@pytest.fixture
def ws(tmp_path: Path) -> str:
    workspace = make_workspace(tmp_path, blocks=LINKED)
    graph = CausalGraph(workspace)
    graph.add_edge(D2, D1, EDGE_DEPENDS_ON)
    graph.add_edge(T1, D2, EDGE_DEPENDS_ON)
    graph.add_edge(D2, DQ, EDGE_DEPENDS_ON)  # an edge to a withheld block is never walked
    del graph
    gc.collect()  # the graph's own connections checkpoint on close; settle them before any digest
    return workspace


def _call(workspace: str, **kwargs) -> dict:
    from mind_mem.mcp.tools.ergonomics import build_context

    with workspace_env(workspace):
        return json.loads(build_context(**kwargs))


def _ids(bundle: dict) -> list[str]:
    return [b["id"] for b in bundle["blocks"]]


def test_block_uri_walks_governed_edges_both_ways_with_citations(ws: str) -> None:
    bundle = _call(ws, uri=f"memory://block/{D2}", depth=1)
    assert bundle["found"] is True
    assert _ids(bundle) == [D2, D1, T1]
    root, dep, task = bundle["blocks"]
    assert root["uri"] == f"memory://block/{D2}" and root["hop"] == 0 and "via" not in root
    assert dep["via"] == {"from": f"memory://block/{D2}", "edge": EDGE_DEPENDS_ON}
    assert task["via"]["edge"] == f"{EDGE_DEPENDS_ON} (inbound)"
    from mind_mem.block_cas import record_digest
    from mind_mem.ergonomics.corpus import admitted_blocks

    digests = {b["_id"]: record_digest(b) for b in admitted_blocks(ws, surface="test")}
    assert all(b["evidence_hash"] == digests[b["id"]] for b in bundle["blocks"])


def test_body_links_are_followed_and_withheld_targets_are_not(ws: str) -> None:
    bundle = _call(ws, uri=f"memory://block/{D4}", depth=1)
    assert _ids(bundle) == [D4, D1]
    assert bundle["blocks"][1]["via"]["edge"] == "memory link"
    assert DQ not in _ids(bundle)
    assert "drop the ledger" not in json.dumps(bundle)


def test_a_withheld_block_is_unresolvable_and_answers_like_a_missing_one(ws: str) -> None:
    withheld = _call(ws, uri=f"memory://block/{DQ}", depth=3)
    missing = _call(ws, uri="memory://block/D-20991231-999", depth=3)
    assert withheld["found"] is False and withheld["blocks"] == []
    per_call = ("uri", "served")
    assert {k: v for k, v in withheld.items() if k not in per_call} == {k: v for k, v in missing.items() if k not in per_call}
    assert withheld["served"]["served_digest"] == missing["served"]["served_digest"]  # each call has its own row; both served nothing
    assert "drop the ledger" not in json.dumps(_call(ws, uri="memory://entity/ledger", depth=3, limit=50))


def test_entity_and_topic_uris_resolve_lexically(ws: str) -> None:
    assert _ids(_call(ws, uri="memory://topic/retention", depth=0)) == [D4]
    entity = _call(ws, uri="memory://entity/billing%20ledger", depth=0)
    assert _ids(entity) == [D1, D2, T1]


def test_depth_and_limit_bound_the_bundle(ws: str) -> None:
    assert _ids(_call(ws, uri=f"memory://block/{D1}", depth=0)) == [D1]
    two = _call(ws, uri=f"memory://block/{D1}", depth=2, limit=2)
    assert len(two["blocks"]) == 2 and two["truncated"] is True
    assert _ids(_call(ws, uri=f"memory://block/{D1}", depth=2)) == [D1, D2, D4, T1]


def test_a_read_scope_refusal_makes_a_block_unresolvable(ws: str) -> None:
    from mind_mem.ergonomics.uris import build_context

    bundle = build_context(ws, f"memory://block/{D2}", depth=1, allows=lambda bid: bid != D1)
    assert _ids(bundle) == [D2, T1]
    assert build_context(ws, f"memory://block/{D1}", allows=lambda bid: bid != D1)["found"] is False


def test_a_malformed_uri_is_refused(ws: str) -> None:
    for uri in ("block/D-1", "memory://person/x", "memory://block/", "http://block/D-1"):
        assert "not a memory URI" in _call(ws, uri=uri)["error"] or "names nothing" in _call(ws, uri=uri)["error"]


def test_off_the_tool_refuses_and_reads_nothing(ws: str) -> None:
    set_flag(ws, False)
    before = tree_digest(ws)
    body = _call(ws, uri=f"memory://block/{D2}")
    assert body["error"].startswith("agent ergonomics are off")
    after = tree_digest(ws)
    assert [k for k in set(after) | set(before) if after.get(k) != before.get(k)] == []


def test_building_a_bundle_writes_only_its_served_row(ws: str) -> None:
    from mind_mem.recall_digests import served_set_digest
    from mind_mem.served_ledger import HEAD_RELPATH, LEDGER_RELPATH, read_served_runs, row_hash

    before, rows_before = tree_digest(ws), len(read_served_runs(ws))
    bundle = _call(ws, uri="memory://topic/billing", depth=3, limit=50)
    after = tree_digest(ws)
    changed = sorted(k for k in set(after) | set(before) if after.get(k) != before.get(k))
    # The served row and its head, plus the SQLite sidecars of reading the governed head (as every recall reads it).
    reads = ("memory/hash_chain_v2.db-wal", "memory/hash_chain_v2.db-shm")
    assert all(k.replace(os.sep, "/") in (LEDGER_RELPATH, HEAD_RELPATH, *reads) for k in changed), changed
    rows = read_served_runs(ws)
    assert len(rows) == rows_before + 1
    assert list(rows[-1].ids) == _ids(bundle) and rows[-1].served_digest == served_set_digest(_ids(bundle))
    served = bundle["served"]
    assert (served["served_seq"], served["served_row_hash"]) == (rows[-1].seq, row_hash(rows[-1]))
    assert served["served_digest"] == rows[-1].served_digest and served["served_proof"] == "recorded"


def _served_recall(workspace: str, *, hook: bool = True) -> dict:
    import asyncio

    from mind_mem.mcp.server import mcp

    saved = list(mcp.middleware)
    if not hook:
        mcp.middleware[:] = [m for m in saved if type(m).__name__ != "AgentErgonomics"]
    try:
        with workspace_env(workspace):
            result = asyncio.run(mcp.call_tool("recall", {"query": "billing ledger", "limit": 5}))
    finally:
        mcp.middleware[:] = saved
    body = json.loads(result.content[0].text)
    assert json.loads(result.structured_content["result"]) == body
    body.pop("query_id", None)  # per-call fields: the id, and the attestation's sequence and its row hash
    for key in ("served_seq", "served_row_hash"):
        body.get("attestation", {}).pop(key, None)
    return body


def test_served_recall_rows_carry_their_block_uri_when_on(ws: str) -> None:
    on = _served_recall(ws)
    plain = _served_recall(ws, hook=False)
    assert on["results"], on
    for row in on["results"]:
        assert row["uri"] == f"memory://block/{row['_id']}"
    stripped = {**on, "results": [{k: v for k, v in r.items() if k != "uri"} for r in on["results"]]}
    assert stripped == plain


def test_served_recall_is_unchanged_when_off(ws: str) -> None:
    set_flag(ws, False)
    off = _served_recall(ws)
    assert all("uri" not in row for row in off["results"])
    assert off == _served_recall(ws, hook=False)
