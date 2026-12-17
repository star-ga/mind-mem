"""The cross-encoder pair count stays bounded on the expanded-query path.

Each expanded variant runs its own sub-search with a wide candidate pool
(``retrieve_wide_k``). The rerank depth for that sub-search used to be
resolved against that wide pool, and the depth is floored at the limit it
is resolved against, so every variant reranked the whole pool (200 pairs)
instead of the configured depth (50 by default). The depth is now resolved
once against the caller's limit and handed to every variant, so the total
number of scored pairs is ``variants * depth``.
"""

from __future__ import annotations

import pytest

from mind_mem.hybrid_recall import HybridBackend, resolve_rerank_depth

VARIANTS = ["q", "q alternative", "q rephrased"]
#: Dedup is off only because the synthetic hits share one Type, and the type
#: cap would collapse them and hide the depth arithmetic under test.
CE_ON = {
    "vector_enabled": True,
    "cross_encoder": {"enabled": True},
    "retrieval": {"reranker_ensemble": {"enabled": True}},
    "dedup": {"enabled": False},
    "query_expansion": {"enabled": True, "auto_enable": False},
}
CE_OFF = {**CE_ON, "cross_encoder": {"enabled": False, "auto_enable": False}, "retrieval": {}}


class _Recorder:
    """A reranker stand-in that records how many pairs it was asked to score."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def rerank(self, query, candidates, *, top_k=10, blend_weight=0.6):
        self.seen.append(len(candidates))
        return list(candidates)[:top_k]


def _hits(n: int, base: float) -> list[dict]:
    return [{"_id": f"B-{i:03d}", "score": base - i * 0.001, "excerpt": f"text {i}"} for i in range(n)]


@pytest.fixture
def build(monkeypatch):
    def _build(config, reranker):
        hb = HybridBackend(config=config)
        hb._vector_available = True
        legs: list[int] = []

        def fake_bm25(self, query, workspace, limit=10, **kwargs):
            legs.append(limit)
            return _hits(min(limit, 200), 11.0)

        def fake_vec(self, query, workspace, limit=10, **kwargs):
            return _hits(min(limit, 200), 0.9)[::-1]

        monkeypatch.setattr(HybridBackend, "_bm25_search", fake_bm25)
        monkeypatch.setattr(HybridBackend, "_vector_search", fake_vec)
        monkeypatch.setattr(HybridBackend, "_admit", lambda self, hits, ws, **kw: hits)
        monkeypatch.setattr("mind_mem.hybrid_recall.live_statuses", lambda ws: {})
        monkeypatch.setattr("mind_mem.query_expansion.expand_queries", lambda query, **kw: list(VARIANTS))

        import mind_mem.cross_encoder_reranker as ce_mod
        import mind_mem.rerank_ensemble as re_mod

        monkeypatch.setattr(re_mod, "create_ensemble", lambda cfg: reranker)
        monkeypatch.setattr(ce_mod.CrossEncoderReranker, "is_available", staticmethod(lambda: False))
        return hb, legs

    return _build


def test_each_variant_reranks_the_default_depth_not_the_wide_pool(build):
    rec = _Recorder()
    hb, _ = build(CE_ON, rec)

    out = hb.search("q", "/ws", limit=10)

    depth = resolve_rerank_depth(CE_ON, 10)
    assert depth == 50
    assert rec.seen == [depth] * len(VARIANTS), rec.seen
    assert sum(rec.seen) <= len(VARIANTS) * depth
    assert len(out) == 10


def test_a_configured_depth_is_honoured_by_every_variant(build):
    rec = _Recorder()
    hb, _ = build({**CE_ON, "rerank_depth": 30}, rec)

    hb.search("q", "/ws", limit=10)

    assert rec.seen == [30] * len(VARIANTS), rec.seen


def test_an_explicit_depth_from_the_caller_reaches_every_variant(build):
    rec = _Recorder()
    hb, _ = build(CE_ON, rec)

    hb.search("q", "/ws", limit=10, rerank_depth=25)

    assert rec.seen == [25] * len(VARIANTS), rec.seen


def test_the_single_variant_path_is_bounded_too(build):
    rec = _Recorder()
    hb, _ = build(CE_ON, rec)

    hb._search_expanded(["q"], "/ws", limit=10)

    assert rec.seen == [50], rec.seen


def test_the_depth_never_drops_below_the_callers_limit(build):
    rec = _Recorder()
    hb, _ = build({**CE_ON, "rerank_depth": 5}, rec)

    out = hb.search("q", "/ws", limit=20)

    assert rec.seen == [20] * len(VARIANTS), rec.seen
    assert len(out) == 20


def test_with_no_reranker_the_legs_and_the_response_are_unchanged(build):
    hb, legs = build(CE_OFF, None)

    out = hb.search("q", "/ws", limit=10)

    assert legs == [200] * len(VARIANTS), legs
    assert len(out) == 10
