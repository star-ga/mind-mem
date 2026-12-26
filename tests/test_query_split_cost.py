"""The cost of splitting a multi-hop question stays in line with its length.

Every time limit here is a multiple of a control of the same length made of
ordinary words, so a slow machine slows both sides alike.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from mind_mem.query_planner import _SPLIT_PATTERNS, decompose_query

_HEAD = "compare harbour"
_TAIL = "sensor shared protocol"
_RUNS = {"spaces": " ", "tabs": "\t", "newlines": "\n", "mixed": " \n"}


def _padded(unit: str, size: int = 8000) -> str:
    return _HEAD + unit * (size // len(unit)) + _TAIL


def _words(size: int = 8000) -> str:
    return _HEAD + " " + "ab " * (size // 3) + _TAIL


def _seconds(call: Callable[[], object], repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("unit", _RUNS.values(), ids=_RUNS.keys())
def test_a_long_white_space_run_splits_as_fast_as_words(unit: str) -> None:
    padded, control = _padded(unit, 4000), _words(4000)
    limit = 20 * _seconds(lambda: decompose_query(control))
    assert _seconds(lambda: decompose_query(padded), repeats=3) < limit


@pytest.mark.parametrize("unit", _RUNS.values(), ids=_RUNS.keys())
def test_each_split_pattern_reads_a_long_run_one_time(unit: str) -> None:
    """The patterns themselves are linear, whether or not a caller collapsed the run first."""
    padded, control = _padded(unit, 4000), _words(4000)
    for name, pattern in _SPLIT_PATTERNS:
        limit = 20 * _seconds(lambda: pattern.search(control))
        assert _seconds(lambda: pattern.search(padded), repeats=3) < limit, name


def test_a_padded_question_splits_like_the_plain_one() -> None:
    plain = "what did the harbour team report after the sensor protocol changed"
    padded = plain.replace(" after ", "  \n\t after      ")
    assert decompose_query(padded)[1:] == decompose_query(plain)[1:]
    assert len(decompose_query(plain)) == 3


def test_a_question_past_the_split_length_is_kept_whole() -> None:
    query = ("the harbour sensor failed after the protocol change " * 150).strip()
    assert 2000 < len(query) <= 8192
    assert decompose_query(query) == [query]


def test_recall_with_a_long_white_space_run_costs_as_much_as_words(tmp_path) -> None:
    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.init_workspace import init

    workspace = str(tmp_path / "ws")
    init(workspace)
    with open(tmp_path / "ws" / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write("\n[D-20261201-001]\nType: decision\nDate: 2026-12-01\nStatus: active\nStatement: harbour sensor uses green\n")
    backend = HybridBackend({})
    backend.search("harbour sensor", workspace)  # the first call pays for imports and the index
    limit = 20 * _seconds(lambda: backend.search(_words(), workspace), repeats=3)
    assert _seconds(lambda: backend.search(_padded(" "), workspace), repeats=3) < limit
