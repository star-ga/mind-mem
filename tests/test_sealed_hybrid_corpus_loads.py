"""Each corpus load of the hybrid pipeline opens a sealed file with the workspace's passphrase.

The graph, typed-graph and entity legs read the corpus themselves, and they
must read the same corpus as the scan leg: a sealed file is opened with the
passphrase, from the workspace that recall serves. These cells check the
blocks each load hands on, not the name of the call that loads them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, SEALED_ID, make_workspace, seal

from mind_mem import graph_recall, kg_fusion
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.knowledge_graph import default_db_path

ON = {"enabled": True}
CONFIG = {"retrieval": {"multi_hop": ON, "kg_fusion": ON, "entity_prefetch": ON}}


@pytest.fixture
def sealed_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path)
    seal(ws)
    assert (ws / "tasks" / "TASKS.md").read_bytes()[:4] != b"[T-2"  # the task file is sealed on disk
    return str(ws)


def _ids(blocks: Any) -> list[str]:
    return sorted(str(b.get("_id")) for b in blocks or [])


def test_the_shared_corpus_load_holds_the_sealed_block(sealed_ws: str) -> None:
    assert _ids(HybridBackend(CONFIG)._load_corpus_if_needed("q", sealed_ws)) == sorted([PLAIN_ID, SEALED_ID])


def _capture(monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> list[Any]:
    seen: list[Any] = []

    def fake(results: list[dict], all_blocks: list[dict], *args: Any, **kwargs: Any) -> list[dict]:
        seen.append(all_blocks)
        return results

    monkeypatch.setattr(module, name, fake)
    return seen


def test_the_graph_leg_loads_the_sealed_block_itself(sealed_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capture(monkeypatch, graph_recall, "graph_expand")
    HybridBackend(CONFIG)._maybe_graph_expand("q", sealed_ws, [{"_id": PLAIN_ID, "score": 1.0}])
    assert [_ids(blocks) for blocks in seen] == [sorted([PLAIN_ID, SEALED_ID])]


def test_the_typed_graph_leg_loads_the_sealed_block_itself(sealed_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.knowledge_graph import KnowledgeGraph

    with KnowledgeGraph(default_db_path(sealed_ws)):
        pass  # an empty graph file, so the leg runs
    seen = _capture(monkeypatch, kg_fusion, "kg_expand")
    HybridBackend(CONFIG)._maybe_kg_expand("q", sealed_ws, [{"_id": PLAIN_ID, "score": 1.0}])
    assert [_ids(blocks) for blocks in seen] == [sorted([PLAIN_ID, SEALED_ID])]
