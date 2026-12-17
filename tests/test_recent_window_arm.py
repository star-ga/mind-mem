# Copyright 2026 STARGA, Inc.
"""Opt-in A/B arm: the recent window as its own lane (default off).

Recency is today a score multiplier inside recall. The arm puts the last N
blocks of the active session into the context unscored, in time order, and
takes the top K only from the older blocks. When the active session holds
fewer than N blocks the arm leaves the ranked list as it is.
"""

from __future__ import annotations

import pytest

from mind_mem.evidence_packer import pack_evidence
from mind_mem.recent_window import RecentWindowError, apply_recent_window, recent_window_blocks


def _b(dia: str, text: str | None = None, score: float = 1.0) -> dict:
    return {"DiaID": dia, "excerpt": text or f"turn {dia}", "speaker": "Emma", "score": score, "Date": "2024-01-01"}


#: Corpus: session 1 has 3 turns, session 2 (the active, latest) has 4.
CORPUS = [_b("D1:1"), _b("D1:2"), _b("D1:3"), _b("D2:1"), _b("D2:2"), _b("D2:3"), _b("D2:4")]

#: Ranked recall output (score order), mixing old and recent blocks.
RANKED = [_b("D2:4", score=9.0), _b("D1:2", score=8.0), _b("D2:1", score=7.0), _b("D1:3", score=6.0), _b("D1:1", score=5.0)]


def _dias(hits: list[dict]) -> list[str]:
    return [h["DiaID"] for h in hits]


def test_window_is_the_last_n_blocks_of_the_latest_session_in_time_order() -> None:
    assert _dias(recent_window_blocks(CORPUS, 2)) == ["D2:3", "D2:4"]
    assert _dias(recent_window_blocks(list(reversed(CORPUS)), 3)) == ["D2:2", "D2:3", "D2:4"]


def test_arm_puts_window_first_unscored_then_top_k_older_blocks_only() -> None:
    out = apply_recent_window(RANKED, CORPUS, n=2, k=2)
    assert _dias(out) == ["D2:3", "D2:4", "D1:2", "D1:3"]
    assert all(h["recent_window"] is True for h in out[:2])
    assert all(h["score"] == 0.0 for h in out[:2])
    assert all("recent_window" not in h for h in out[2:])
    # The inputs are not mutated.
    assert "recent_window" not in RANKED[0] and RANKED[0]["score"] == 9.0


def test_older_blocks_exclude_the_whole_active_session_not_only_the_window() -> None:
    # D2:1 is in the active session but outside the window: it is not an older block.
    out = apply_recent_window(RANKED, CORPUS, n=2, k=10)
    assert "D2:1" not in _dias(out)
    assert _dias(out) == ["D2:3", "D2:4", "D1:2", "D1:3", "D1:1"]


def test_negative_control_session_shorter_than_n_leaves_the_ranked_list_unchanged() -> None:
    out = apply_recent_window(RANKED, CORPUS, n=5, k=2)
    assert out == RANKED
    assert out is not RANKED


def test_positive_control_arm_changes_the_packed_context() -> None:
    off = pack_evidence(RANKED[:4], query_type="single-hop")
    on = pack_evidence(apply_recent_window(RANKED, CORPUS, n=2, k=2), query_type="single-hop")
    assert on != off
    assert "D2:3" in on and "D2:3" not in off


def test_negative_control_packed_context_unchanged_when_session_shorter_than_n() -> None:
    off = pack_evidence(RANKED, query_type="single-hop")
    on = pack_evidence(apply_recent_window(RANKED, CORPUS, n=5, k=2), query_type="single-hop")
    assert on == off


@pytest.mark.parametrize("n,k", [(0, 2), (-1, 2), (2, -1)])
def test_bad_sizes_are_refused(n: int, k: int) -> None:
    with pytest.raises(RecentWindowError):
        apply_recent_window(RANKED, CORPUS, n=n, k=k)


def test_blocks_without_a_dialogue_id_are_refused() -> None:
    with pytest.raises(RecentWindowError):
        recent_window_blocks([{"excerpt": "x"}], 1)
