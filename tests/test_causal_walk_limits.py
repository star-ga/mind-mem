"""The causal graph gives an answer of a bounded size that names each limit it met, and no withdrawn block."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from mind_mem.causal_graph import CausalGraph
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools.graph import traverse_graph

CHAINS, BLOCKS, ANSWER = 256, 1_000, 262_144  # the documented limits


def _store(ws: Path, edges: list[tuple[str, str]]) -> str:
    """The edges straight into the table: a governed write for each one costs more than the walk under test."""
    CausalGraph(str(ws))
    with sqlite3.connect(ws / ".mind-mem-index" / "causal.db") as db:
        db.executemany("INSERT INTO causal_edges (source_id, target_id, edge_type) VALUES (?, ?, 'depends_on')", edges)
    return str(ws)


def _layers(width: int, depth: int, pad: str = "") -> list[tuple[str, str]]:
    """Each block of a layer depends on each block of the next one; TOP depends on the first layer."""
    name = [[f"D-L{level}-{at:03d}{pad}" for at in range(width)] for level in range(depth)]
    edges = [("D-TOP", first) for first in name[0]]
    return edges + [(one, other) for near, far in zip(name, name[1:]) for one in near for other in far]


def _traverse(ws: str, block_id: str, **arguments) -> tuple[dict, str]:
    with use_workspace(ws):
        text = traverse_graph(block_id=block_id, **arguments)
    return json.loads(text), text


@pytest.fixture(autouse=True)
def _user(monkeypatch) -> None:
    monkeypatch.delenv("MIND_MEM_SCOPE", raising=False)


def test_a_dense_graph_gives_a_short_answer_that_names_the_limit(tmp_path: Path) -> None:
    ws = _store(tmp_path, _layers(8, 4))
    start = time.monotonic()
    out, text = _traverse(ws, "D-TOP", depth=5)
    assert time.monotonic() - start < 10
    assert len(text) <= ANSWER
    assert len(out["upstream"]["causal_chains"]) == CHAINS
    assert out["limits_met"]["causal_chains"] == CHAINS


def test_a_whole_answer_names_no_limit(tmp_path: Path) -> None:
    out, _text = _traverse(_store(tmp_path, _layers(3, 3)), "D-TOP", depth=5)
    assert len(out["upstream"]["causal_chains"]) == 27
    assert "limits_met" not in out


def test_a_wide_block_gives_a_cut_list_that_names_the_limit(tmp_path: Path) -> None:
    ws = _store(tmp_path, [(f"D-W-{at:05d}", "D-HUB") for at in range(BLOCKS + 5)])
    out, text = _traverse(ws, "D-HUB", depth=1, direction="downstream")
    assert set(out["limits_met"]) >= {"direct_dependents", "reachable_nodes"}
    assert len(out["downstream"]["reachable_nodes"]) <= BLOCKS
    assert len(text) <= ANSWER


def test_long_ids_meet_the_limit_of_the_answer(tmp_path: Path) -> None:
    out, text = _traverse(_store(tmp_path, _layers(7, 4, pad="x" * 900)), "D-TOP", depth=5)
    assert len(text) <= ANSWER
    assert out["limits_met"]["answer_chars"] == ANSWER
    assert out["upstream"]["causal_chains"]


def test_the_edges_that_one_walk_reads_are_limited(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import causal_walk

    monkeypatch.setattr(causal_walk, "MAX_STEPS", 40)
    out, _text = _traverse(_store(tmp_path, _layers(10, 5)), "D-TOP", depth=5)
    assert out["limits_met"]["steps"] == 40


def test_each_direction_has_a_budget_of_its_own(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import causal_walk

    monkeypatch.setattr(causal_walk, "MAX_STEPS", 20)
    ws = _store(tmp_path, [*[("D-TOP", f"D-UP-{at:03d}") for at in range(30)], ("D-DOWN", "D-TOP")])
    out, _text = _traverse(ws, "D-TOP")
    assert [node["block_id"] for node in out["downstream"]["reachable_nodes"]] == ["D-DOWN"]
    assert out["limits_met"]["steps"] == 20


def test_the_paths_that_wait_are_limited(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import causal_walk

    ws = _store(tmp_path, _layers(12, 3))
    walk = causal_walk.Walk(ws)
    walk.chains("D-TOP", 1)
    monkeypatch.setattr(causal_walk, "MAX_STEPS", 11)
    walk._seen.update({key: edges for key, edges in walk._seen.items()})
    assert walk.chains("D-TOP", 1) and walk.report()["limits_met"]["steps"] == 11


def test_the_command_and_the_review_name_a_limit(tmp_path: Path) -> None:
    from mind_mem import mm_cli, review_evidence

    ws = _store(tmp_path, _layers(8, 4))
    text = mm_cli._render_inspect_text({"_id": "D-TOP"}, mm_cli._build_provenance(ws, "D-TOP"))
    assert f"the limit of {CHAINS} causal chains was met" in text
    notes: list[str] = []
    assert len(review_evidence._provenance(ws, "D-TOP", notes)[2]) <= CHAINS
    assert review_evidence.CHAIN_DEPTH < 3 or notes == [f"provenance is cut at the limit of {CHAINS} causal chains"]


def test_the_order_is_that_of_the_library_walk(tmp_path: Path) -> None:
    from mind_mem import causal_walk

    edges = [("D-A", "D-B"), ("D-A", "D-C"), ("D-B", "D-D"), ("D-C", "D-D"), ("D-D", "D-E"), ("D-C", "D-F")]
    ws = _store(tmp_path, edges)
    for depth in range(1, 6):
        assert causal_walk.Walk(ws).chains("D-A", depth) == CausalGraph(ws).causal_chain("D-A", max_depth=depth)


def _block(block_id: str, status: str = "active") -> str:
    return f"[{block_id}]\nDate: 2026-01-01\nStatus: {status}\nStatement: a text\n\n---\n\n"


def test_a_withdrawn_or_deleted_block_is_in_no_list(tmp_path: Path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli
    from mind_mem.init_workspace import init
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    init(str(tmp_path))
    top, held, gone, live = (f"D-20260101-00{n}" for n in range(1, 5))
    corpus = _block(top) + _block(held, "quarantined") + _block(gone) + _block(live)
    (tmp_path / "decisions" / "DECISIONS.md").write_text(corpus, encoding="utf-8")
    ws = _store(tmp_path, [(top, held), (top, gone), (top, live), (held, live), ("D-NOWHERE", top), (held, top)])
    assert gone in _traverse(ws, top)[1]
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with use_workspace(ws):
        assert json.loads(delete_memory_item(gone, rationale="the owner asked"))["status"] == "deleted"
    monkeypatch.delenv("MIND_MEM_SCOPE")
    out, text = _traverse(ws, top)
    assert held not in text and gone not in text
    assert out["upstream"]["causal_chains"] == [[top, live]]
    assert [node["block_id"] for node in out["downstream"]["reachable_nodes"]] == ["D-NOWHERE"]  # an id no corpus held stays
    assert _traverse(ws, held)[0]["upstream"] == {"direct_dependencies": [], "causal_chains": [[held]]}
    provenance = mm_cli._build_provenance(ws, top)
    assert [edge["target_id"] for edge in provenance["dependencies"]] == [live]
