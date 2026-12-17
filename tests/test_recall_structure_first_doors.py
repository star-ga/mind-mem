"""Structure-first recall through the served doors, and the chat citation scope (roadmap L5667, L5671).

The OFF goldens below were produced on the base commit 9f93229e (the head before this feature) with the
same fixture; a served character changed there turns the test red.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

import mind_mem._recall_core as recall_core
import mind_mem.recall_structure_first as sf
from mind_mem._recall_core import recall
from mind_mem.chat_memory import chat_with_memory
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index

QUERY = "gate rollout supersession admission"
BODY = (
    "# Decisions\n\n## Supersession admission\n\n[D-20260901-001]\nType: Decision\nStatement: gate the rollout step\nStatus: active\n\n"
    "## Coffee\n\n[D-20260901-002]\nType: Decision\nStatement: gate the rollout step for supersession admission rules\nStatus: active\n\n"
)
# Golden from base 9f93229e: (id, score, line) of recall(QUERY), flag absent.
BASE_RECALL = [("D-20260901-002", 3.9632, 12), ("D-20260901-001", 0.7791, 5)]
# Golden from base 9f93229e: the chat report when an existing block is cited but was not retrieved.
BASE_CHAT = {
    "answer": "no record found",
    "ooe": ["D-20260901-002"],
    "rejected": True,
    "unresolved": [],
    "warnings": ["citation(s) outside the recalled evidence: D-20260901-002"],
}


@pytest.fixture
def ws(tmp_path):
    root = str(tmp_path / "ws")
    os.makedirs(root)
    init(root)
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "w", encoding="utf-8") as fh:
        fh.write(BODY)
    yield root
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def _config(ws, retrieval, stamp, **extra):
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg.pop("retrieval", None)
    if retrieval is not None:
        cfg["retrieval"] = retrieval
    cfg.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    os.utime(path, (stamp, stamp))
    recall_core._config_cache.clear()
    recall_core._config_mtime.clear()


def _ids(hits):
    return [h["_id"] for h in hits]


def _chat(ws):
    def generator(_req):
        return "Claim [[D-20260901-001]] and [[D-20260901-002]]."

    def only_first(w, q, n):
        return [h for h in recall(w, q, limit=n) if h["_id"] == "D-20260901-001"]

    out = chat_with_memory(
        ws,
        "gate rollout",
        generator=generator,
        recall_fn=only_first,
        resolver=lambda b: b in ("D-20260901-001", "D-20260901-002"),
        on_invalid="reject",
    )
    return {
        "answer": out.answer,
        "ooe": list(out.report.out_of_evidence),
        "rejected": out.rejected,
        "unresolved": list(out.report.unresolved),
        "warnings": list(out.warnings),
    }


# --- OFF paths equal the value pinned from the base commit ------------------


@pytest.mark.parametrize("retrieval", [None, {"structure_first": {"enabled": False}}, {"structure_first": {"scope_citations": "yes"}}])
def test_flag_absent_recall_and_chat_equal_the_base_golden(ws, retrieval):
    _config(ws, retrieval, 7_100_001)
    assert [(h["_id"], h["score"], h["line"]) for h in recall(ws, QUERY, limit=5)] == BASE_RECALL
    assert _chat(ws) == BASE_CHAT


def test_golden_control_changes_when_the_flag_is_on(ws):
    _config(ws, {"structure_first": {"enabled": True, "boost": 6.0, "scope_citations": True}}, 7_100_002)
    assert [(h["_id"], h["score"], h["line"]) for h in recall(ws, QUERY, limit=5)] != BASE_RECALL
    assert _chat(ws) != BASE_CHAT


# --- chat citations scoped to the retrieved set (opt in) -------------------


def test_scoped_citations_reject_a_block_that_exists_but_was_not_retrieved(ws):
    seen: list[str] = []

    def resolver(block_id: str) -> bool:
        seen.append(block_id)
        return True  # every id "exists"; the scope must still reject the unseen one

    _config(ws, {"structure_first": {"scope_citations": True}}, 7_100_003)
    result = chat_with_memory(
        ws,
        "deploys",
        generator=lambda _req: "Claim [[T-20260301-001]].",
        recall_fn=lambda *_a: [{"_id": "D-20260301-001", "excerpt": "Deploys run on Friday", "score": 1.0}],
        resolver=resolver,
        on_invalid="reject",
    )
    assert result.rejected is True
    assert "T-20260301-001" in result.report.unresolved
    assert "T-20260301-001" not in seen


def test_scoped_citations_leave_advisory_mode_alone(ws):
    _config(ws, {"structure_first": {"scope_citations": True}}, 7_100_004)
    result = chat_with_memory(
        ws,
        "gate rollout",
        generator=lambda _req: "Claim [[D-20260901-002]].",
        recall_fn=lambda *_a: [{"_id": "D-20260901-001", "excerpt": "gate", "score": 1.0}],
        resolver=lambda b: True,
        require_in_evidence=False,
        on_invalid="reject",
    )
    assert result.report.unresolved == ()  # explicit legacy advisory mode keeps its meaning


# --- the indexed leg (scan and FTS doors both run the leg once) -------------


def _fill(ws):
    """Unrelated blocks, so FTS term weights are above zero (a boost multiplies the score)."""
    block = "## Filler {n}\n\n[D-20260901-1{n:02d}]\nType: Decision\nStatement: unrelated note {n} about lunch menus\nStatus: active\n\n"
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write("".join(block.format(n=n) for n in range(8)))


def _indexed(ws, retrieval, stamp):
    _fill(ws)
    _config(ws, retrieval, stamp, recall={"backend": "sqlite", "knee_cutoff": False})
    build_index(ws)


def test_indexed_recall_runs_the_leg_and_flag_off_does_not(ws, monkeypatch):
    calls: list[int] = []
    real = sf.apply_structure_first
    monkeypatch.setattr(sf, "apply_structure_first", lambda results, **k: calls.append(1) or real(results, **k))
    _indexed(ws, None, 7_100_005)
    flat = recall(ws, QUERY, limit=5)
    assert calls == [] and _ids(flat)[0] == "D-20260901-002"  # OFF: no leg call, flat order
    _config(ws, {"structure_first": {"enabled": True, "boost": 6.0}}, 7_100_006, recall={"backend": "sqlite", "knee_cutoff": False})
    boosted = recall(ws, QUERY, limit=5)
    assert calls == [1] and _ids(boosted)[0] == "D-20260901-001"  # once, not twice


def test_indexed_restrict_mode_drops_other_sections(ws):
    _indexed(ws, {"structure_first": {"enabled": True, "mode": "restrict", "top_k": 1}}, 7_100_007)
    assert _ids(recall(ws, QUERY, limit=5)) == ["D-20260901-001"]


def _wire_recall():
    from mind_mem.mcp.server import mcp

    return {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}["recall"]


def test_the_registered_mcp_recall_tool_runs_the_leg_on_an_indexed_workspace(ws, monkeypatch):
    from mind_mem.mcp.infra.workspace import use_workspace

    tool = _wire_recall()
    _fill(ws)
    _config(ws, {"structure_first": {"enabled": True, "boost": 6.0}}, 7_100_008)
    build_index(ws)
    monkeypatch.setattr("mind_mem.recall_cache._RACY_WINDOW_NS", 0)
    calls: list[int] = []
    real = sf.apply_structure_first
    monkeypatch.setattr(sf, "apply_structure_first", lambda results, **k: calls.append(1) or real(results, **k))
    with use_workspace(ws):
        payload = json.loads(tool(QUERY, limit=5, backend="bm25"))
    assert payload["backend"] == "sqlite", payload.get("backend")  # the FTS door, not the scan leg
    assert calls == [1]
    assert _ids(payload["results"])[0] == "D-20260901-001"


def test_the_registered_mcp_recall_tool_ranks_only_sections_the_agent_may_read(ws, monkeypatch):
    """ORDER guard on the MCP door: the leg runs after the agent ACL filter (restrict mode, hidden section wins the query)."""
    import mind_mem.mcp.tools.recall as recall_tool_module
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.infra.workspace import use_workspace

    tool = _wire_recall()
    acl = {
        "default_policy": "read",
        "agents": {
            "alice": {"namespaces": ["shared"], "read": ["shared"], "write": []},
            "bob": {"namespaces": ["shared", "agents/bob"], "read": ["shared", "agents/bob"], "write": []},
        },
    }
    files = {
        "mind-mem-acl.json": json.dumps(acl),
        os.path.join("shared", "decisions", "DECISIONS.md"): (
            "# Decisions\n\n## Gate notes\n\n[SHARED-1]\nType: Decision\nStatement: gate the step\nStatus: active\n\n"
            "## Lunch\n\n[SHARED-2]\nType: Decision\nStatement: lunch menu rollout\nStatus: active\n\n"
        ),
        os.path.join("agents", "bob", "decisions", "DECISIONS.md"): (
            "# Private\n\n## Supersession admission gate rollout\n\n[BOB-1]\nType: Decision\n"
            "Statement: supersession admission gate rollout plan\nStatus: active\n\n"
        ),
    }
    for rel, text in files.items():
        path = os.path.join(ws, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    _fill(ws)
    _config(
        ws,
        {"structure_first": {"enabled": True, "mode": "restrict", "top_k": 1}},
        7_100_009,
        recall={"backend": "sqlite", "knee_cutoff": False},
    )
    build_index(ws)
    monkeypatch.setattr("mind_mem.recall_cache._RACY_WINDOW_NS", 0)
    # The index leaks BOB-1 to alice (a call made for bob); the ACL filter after it is the guard under test.
    real = recall_tool_module.fts_query
    monkeypatch.setattr(recall_tool_module, "fts_query", lambda w, q, **kw: real(w, q, **{**kw, "agent_id": "bob"}))
    with use_workspace(ws), bind_current_agent("alice"):
        payload = json.loads(tool(QUERY, limit=5, backend="bm25"))
    assert payload["backend"] == "sqlite", payload
    assert _ids(payload["results"]) == ["SHARED-1"], payload["results"]
