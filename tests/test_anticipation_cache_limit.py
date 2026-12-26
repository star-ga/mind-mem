# Copyright 2026 STARGA, Inc.
"""A bundle recorded for a small limit does not answer a larger one.

The anticipation cache ranks only the blocks of its bundles, and a bundle holds
the answer of one call, cut to that call's limit. Such a bundle says nothing
about the blocks after the cut. A shorter answer than its limit is complete and
may still serve.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem import prefetch

QUERY = "zebrafish husbandry"


def _hits(count: int) -> list[dict]:
    return [{"_id": f"D-20260101-{n:03d}", "Statement": f"zebrafish husbandry note {n}"} for n in range(count)]


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch):
    # A file written just now sits in the racy-timestamp window, which makes the
    # corpus state unnameable and bypasses every cache.
    monkeypatch.setattr("mind_mem.recall_cache._RACY_WINDOW_NS", 0)
    prefetch.reset_cache()
    yield
    prefetch.reset_cache()


def _lookup(cache: prefetch.AnticipationCache, limit: int) -> prefetch.AnticipationDecision:
    config = prefetch.NovelTermGateConfig(novel_ratio_threshold=1.0, min_corpus_stems=1)
    return cache.lookup("ws", QUERY, limit=limit, gate_config=config, head="head")


def test_a_full_bundle_does_not_answer_a_larger_limit() -> None:
    cache = prefetch.AnticipationCache()
    cache.record("ws", "recall", _hits(3), head="head", limit=3)
    same = _lookup(cache, 3)
    assert same.serve_from_cache and len(same.served) == 3, "positive control: the bundle does serve"
    assert _lookup(cache, 2).serve_from_cache, "a smaller limit is covered"
    larger = _lookup(cache, 10)
    assert not larger.serve_from_cache
    assert larger.served == ()


def test_a_bundle_shorter_than_its_limit_answers_a_larger_one() -> None:
    cache = prefetch.AnticipationCache()
    cache.record("ws", "recall", _hits(3), head="head", limit=10)
    decision = _lookup(cache, 40)
    assert decision.serve_from_cache and len(decision.served) == 3


def _workspace(tmp_path: Path) -> str:
    from mind_mem.init_workspace import init
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl
    from mind_mem.sqlite_index import build_index

    ws = str(tmp_path / "ws")
    init(ws)
    with open(Path(ws) / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as fh:
        for n in range(12):
            fh.write(f"\n[D-20260101-{n:03d}]\nStatement: zebrafish husbandry note {n}\nStatus: active\n\n---\n")
    config = {
        "recall": {"vector_enabled": False},
        "cache": {"enabled": False, "anticipation": {"enabled": True, "min_corpus_stems": 1, "novel_ratio_threshold": 1.0}},
    }
    build_index(ws)
    # One-time lazy table creation in recall.db, with the feature still off.
    with use_workspace(ws):
        _recall_impl("warm-up", limit=1, backend="bm25")
    (Path(ws) / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    return ws


def test_recall_with_a_larger_limit_reads_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _workspace(tmp_path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with use_workspace(ws):
        first = json.loads(_recall_impl(QUERY, limit=3))
        same = json.loads(_recall_impl(QUERY, limit=3))
        larger = json.loads(_recall_impl(QUERY, limit=10))

    assert first["count"] == 3 and first["backend"] != "anticipation_cache"
    assert same["backend"] == "anticipation_cache", "positive control: the bundle does serve"
    assert larger["backend"] != "anticipation_cache"
    assert larger["count"] == 10
