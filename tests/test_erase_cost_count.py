# Copyright 2026 STARGA, Inc.
"""What one erase reads, counted (not timed).

An erase reads every served corpus two times: once for the plan and once for
the late pass. When the plan reaches a derived block, one more read of the
corpora that hold a planned id checks the tombstone writes before the source
goes. A batch pays these reads one time for all its ids. A retire delete reads
no corpus and no edge table.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_derivation_closure import S, T, _append, _blk, ws  # noqa: F401
from test_erase_class_and_bounds import _gate_delete

LONE = "D-20260101-661"


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    from mind_mem import derivation_closure, derivation_corpora

    counts = {"corpus_copies": 0, "edge_index": 0}
    real_copies, real_edges = derivation_corpora.corpus_copies, derivation_closure._edge_index

    def copies(*args: Any, **kwargs: Any) -> Any:
        counts["corpus_copies"] += 1
        return real_copies(*args, **kwargs)

    def edges(*args: Any, **kwargs: Any) -> Any:
        counts["edge_index"] += 1
        return real_edges(*args, **kwargs)

    monkeypatch.setattr(derivation_corpora, "corpus_copies", copies)
    monkeypatch.setattr(derivation_closure, "_edge_index", edges)
    return counts


def test_a_single_erase_reads_the_corpora_three_times(ws: str, reads: dict[str, int]) -> None:  # noqa: F811
    _gate_delete(ws, (S,))
    assert reads["corpus_copies"] == 3, reads


def test_an_erase_that_reaches_no_derived_block_reads_the_corpora_two_times(ws: str, reads: dict[str, int]) -> None:  # noqa: F811
    _append(ws, "decisions/DECISIONS.md", _blk(LONE, "a source nothing derives from"))
    _gate_delete(ws, (LONE,))
    assert reads["corpus_copies"] == 2, reads


def test_a_batch_of_three_ids_reads_the_corpora_three_times(ws: str, reads: dict[str, int]) -> None:  # noqa: F811
    _append(ws, "decisions/DECISIONS.md", _blk(LONE, "a third source"))
    _gate_delete(ws, (S, T, LONE))
    assert reads["corpus_copies"] == 3, reads


def test_a_retire_delete_reads_no_corpus_and_no_edge_table(ws: str, reads: dict[str, int]) -> None:  # noqa: F811
    from mind_mem import compaction

    signal = "SIG-20200101-001"
    _append(ws, "intelligence/SIGNALS.md", _blk(signal, "an old resolved signal", status="resolved", date="2020-01-01"))
    assert compaction.compact_signals(ws, days=30) == [f"Removed signal {signal} (resolved)"]
    assert reads == {"corpus_copies": 0, "edge_index": 0}, reads
