# Copyright 2026 STARGA, Inc.
"""The Raw-RAG selection step: windows, tie-break, top-k, reranking, budget, golden fixture."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.raw_rag_select import (  # noqa: E402
    DEFAULT_CONFIG,
    SelectionError,
    fit_budget,
    load_config,
    make_windows,
    select,
    top_k,
    window_spans,
)

VOCAB = ("garden", "trip", "Lisbon", "piano", "sister", "deadline", "coffee", "beagle", "museum", "rent", "bike", "exam", "soup")
FIXTURE_CONFIG = {"first_stage_k": 6, "final_k": 3, "context_token_budget": 10_000}


def _turns(n: int = 40) -> list[dict]:
    return [
        {
            "id": f"D{1 + i // 10}:{1 + i % 10}",
            "time": f"2024-0{1 + i // 10}-01",
            "speaker": "Ana" if i % 2 else "Ben",
            "text": " ".join(VOCAB[(i * 7 + j * 3) % len(VOCAB)] for j in range(3 + i % 5)),
        }
        for i in range(n)
    ]


def _scores(windows):
    first = [(w.index * 37) % 11 * 1000 for w in windows]
    rerank = {w.index: (w.index * 53) % 17 for w in windows}
    return first, rerank


# Committed golden table: the fixture's windows (16 tokens, 4 overlap) and what the selection keeps.
GOLDEN = {
    "n_windows": 23,
    "first_stage": [8, 19, 5, 16, 2, 13],
    "reranked": [8, 16, 5],
    "selected": [8, 16, 5],
}


def test_window_boundaries_first_last_short_and_overlap():
    assert window_spans(0, 256, 32) == []
    assert window_spans(100, 256, 32) == [(0, 100)]
    assert window_spans(256, 256, 32) == [(0, 256)]
    assert window_spans(257, 256, 32) == [(0, 256), (224, 257)]
    spans = window_spans(1000, 256, 32)
    assert spans[0] == (0, 256) and spans[-1][1] == 1000
    assert all(b[0] - a[0] == 224 and a[1] - b[0] == 32 for a, b in zip(spans, spans[1:]))


@pytest.mark.parametrize("size,overlap", [(256, 256), (256, -1), (0, 0)])
def test_an_invalid_split_is_refused(size, overlap):
    with pytest.raises(SelectionError):
        window_spans(10, size, overlap)


def test_ties_break_by_window_index_ascending_and_k_cuts():
    assert top_k({3: 5, 1: 5, 2: 9, 0: 5}, 3) == [2, 0, 1]
    assert top_k({0: 1}, 0) == []


def test_a_float_score_is_refused_not_rounded():
    with pytest.raises(SelectionError, match="not an integer"):
        top_k({0: 0.5}, 1)


def test_windows_name_the_turns_they_cover():
    windows = make_windows(_turns(), 16, 4)
    assert windows[0].turn_ids[0] == "D1:1"
    assert all(w.n_tokens <= 16 for w in windows)
    tokens = sum(len(f"[{t['time']}] {t['speaker']}: {t['text']}".split()) for t in _turns())
    assert windows[-1].end == tokens


def test_the_fixture_selection_matches_the_committed_golden_table():
    windows = make_windows(_turns(), 16, 4)
    first, rerank = _scores(windows)
    got = select(windows, first, rerank, FIXTURE_CONFIG)
    assert len(windows) == GOLDEN["n_windows"]
    assert {k: got[k] for k in ("first_stage", "reranked", "selected")} == {k: GOLDEN[k] for k in ("first_stage", "reranked", "selected")}


def test_the_reranker_changes_the_order():
    windows = make_windows(_turns(), 16, 4)
    first, rerank = _scores(windows)
    got = select(windows, first, rerank, FIXTURE_CONFIG)
    assert got["reranked"] != got["first_stage"][: FIXTURE_CONFIG["final_k"]]


def test_selection_output_is_integer_only_and_byte_stable():
    windows = make_windows(_turns(), 16, 4)
    first, rerank = _scores(windows)
    a = json.dumps(select(windows, first, rerank, FIXTURE_CONFIG), sort_keys=True).encode()
    b = json.dumps(select(windows, list(first), dict(reversed(list(rerank.items()))), FIXTURE_CONFIG), sort_keys=True).encode()
    assert a == b and hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()


def test_the_budget_keeps_rank_order_and_stops_at_the_first_window_that_does_not_fit():
    windows = make_windows(_turns(), 16, 4)
    assert fit_budget([3, 1, 2], windows, 32) == [3, 1]
    assert fit_budget([3, 1, 2], windows, 15) == []


def test_a_missing_rerank_score_is_refused():
    windows = make_windows(_turns(), 16, 4)
    first, rerank = _scores(windows)
    del rerank[GOLDEN["first_stage"][0]]
    with pytest.raises(SelectionError, match="no reranker score"):
        select(windows, first, rerank, FIXTURE_CONFIG)


def test_the_committed_config_fixes_the_published_parameters():
    config, digest = load_config(DEFAULT_CONFIG)
    assert (config["window_tokens"], config["overlap_tokens"], config["first_stage_k"], config["final_k"]) == (256, 32, 128, 15)
    assert len(digest) == 64
    windows = make_windows(_turns(400), config["window_tokens"], config["overlap_tokens"])
    assert all(b.start - a.start == 224 for a, b in zip(windows, windows[1:]))
