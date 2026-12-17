# Copyright 2026 STARGA, Inc.
"""The default-gate rule against the Raw-RAG baseline, and coverage versus utilization."""

from __future__ import annotations

import os
import sys
from fractions import Fraction

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.raw_rag_gate import (  # noqa: E402
    GateError,
    beats,
    coverage_utilization,
    decide,
    load_split,
    non_regression,
    pair,
    split_of,
    three_ways,
    upper_tail,
)
from benchmarks.raw_rag_select import make_windows, select  # noqa: E402


def test_the_exact_one_sided_tail_in_integers():
    assert upper_tail(5, 5) == (1, 32)
    assert upper_tail(9, 11) == (55 + 11 + 1, 2048)
    assert upper_tail(0, 4) == (16, 16)


def test_the_rule_is_one_sided_and_strictly_below_alpha():
    assert beats(5, 0)  # 1/32 < 1/20
    assert not beats(4, 0)  # 1/16 is not below 1/20
    assert beats(9, 2) and not beats(2, 9)  # swapping b and c flips the verdict
    assert not beats(0, 0)
    assert not beats(9, 2, Fraction(1, 100))


def test_the_runs_must_hold_the_same_questions():
    with pytest.raises(GateError, match="same questions"):
        pair({"q1": True}, {"q1": True, "q2": False})


def test_the_decision_publishes_every_cell():
    out = decide({"a": True, "b": True, "c": False, "d": False}, {"a": True, "b": False, "c": True, "d": False})
    assert (out["b"], out["c"], out["both_correct"], out["both_wrong"], out["n"]) == (1, 1, 1, 1, 4)
    assert out["candidate_beats_baseline"] is False and out["p_one_sided"] == 0.75


def _fixture_runs():
    """Per question: the gold turn sits in one window; the baseline keeps 15 reranked windows."""
    turns = [{"id": f"T{i}", "time": "2024-01-01", "speaker": "A", "text": f"fact number {i} about item {i % 7}"} for i in range(300)]
    windows = make_windows(turns, 16, 4)
    config = {"first_stage_k": 40, "final_k": 15, "context_token_budget": 10_000}
    baseline, third = {}, {}
    for q in range(60):
        gold = windows[(q * 11) % len(windows)].turn_ids[0]
        first = [((w.index * (q + 3)) % 29) * 10 + (50 if gold in w.turn_ids else 0) for w in windows]
        rerank = {w.index: (w.index * 7 + q) % 13 + (5 if gold in w.turn_ids else 0) for w in windows}
        got = select(windows, first, rerank, config)
        keep = got["selected"]
        covered = lambda ids: gold in {t for i in ids for t in windows[i].turn_ids}  # noqa: E731
        baseline[f"q{q}"] = covered(keep)
        third[f"q{q}"] = covered(keep[: len(keep) // 3])
    return baseline, third


def test_positive_control_a_baseline_cut_to_a_third_of_its_context_fails_the_rule():
    baseline, third = _fixture_runs()
    out = decide(third, baseline)
    assert out["c"] > 0 and out["candidate_beats_baseline"] is False


def test_positive_control_the_baseline_against_itself_reports_no_win():
    baseline, _ = _fixture_runs()
    out = decide(baseline, baseline)
    assert (out["b"], out["c"]) == (0, 0) and out["candidate_beats_baseline"] is False


def test_non_regression_uses_a_margin_declared_up_front():
    cand = {"a": False, "b": False, "c": True}
    base = {"a": True, "b": True, "c": True}
    assert non_regression(cand, base, 2)["passes"] is True
    assert non_regression(cand, base, 1)["passes"] is False
    with pytest.raises(GateError):
        non_regression(cand, base, -1)


def test_coverage_and_utilization_are_reported_apart():
    rows = [
        {"gold_turn_ids": ["D1:1"], "context_turn_ids": ["D1:1", "D1:2"], "correct": True},
        {"gold_turn_ids": ["D1:1", "D2:1"], "context_turn_ids": ["D1:1"], "correct": True},
        {"gold_turn_ids": ["D3:1"], "context_turn_ids": ["D3:1"], "correct": False},
        {"gold_turn_ids": [], "context_turn_ids": [], "correct": False},
    ]
    assert coverage_utilization(rows) == {"n_with_gold": 3, "covered": 2, "coverage": 0.666667, "covered_correct": 1, "utilization": 0.5}


def test_the_frozen_split_names_dev_and_held_out():
    split = load_split()
    assert split_of("LoCoMo", "conv-30", split) == "held-out" and split_of("LoCoMo", "conv-26", split) == "dev"
    assert split_of("LongMemEval-S", split["lme_heldout_question_ids"][0], split) == "held-out"
    with pytest.raises(GateError):
        split_of("LoCoMo", "conv-99", split)
    groups = three_ways([{"split": "dev"}, {"split": "held-out"}, {"split": "held-out"}])
    assert [len(groups[k]) for k in ("full", "dev", "held-out")] == [3, 1, 2]
