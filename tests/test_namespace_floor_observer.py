# Copyright 2026 STARGA, Inc.
"""The floor-stage view used by namespace floor calibration (M3)."""

from __future__ import annotations

import copy
from typing import Any

from mind_mem.namespace_floor_observer import observe_floor_stage, observing_floor_stage
from mind_mem.namespace_retrieval import filter_search_hits

_HITS = [
    {"_id": "a", "score": 3.0, "_source_file": "decisions/DECISIONS.md"},
    {"_id": "b", "score": 0.5, "_source_file": "notes/x.md"},
]
_FLOORED = {"recall": {"namespace_properties": {"decisions": {"relevance_floor": 1.0}}}}


def test_unbound_the_stage_is_untouched_and_nothing_is_observed() -> None:
    hits = copy.deepcopy(_HITS)
    observe_floor_stage(hits)
    assert hits == _HITS
    assert filter_search_hits(copy.deepcopy(_HITS), None) == _HITS


def test_a_bound_observer_sees_the_candidates_before_any_floor() -> None:
    seen: list[list[dict[str, Any]]] = []
    with observing_floor_stage(seen.append):
        kept = filter_search_hits(copy.deepcopy(_HITS), _FLOORED)
    assert [[h["_id"] for h in batch] for batch in seen] == [["a", "b"]]
    assert kept == filter_search_hits(copy.deepcopy(_HITS), _FLOORED)


def test_the_observer_cannot_change_what_recall_keeps() -> None:
    def vandal(hits: list[dict[str, Any]]) -> None:
        for hit in hits:
            hit["score"] = -1.0
        hits.clear()

    hits = copy.deepcopy(_HITS)
    with observing_floor_stage(vandal):
        kept = filter_search_hits(hits, None)
    assert kept == _HITS and hits == _HITS


def test_the_binding_ends_with_the_block_even_on_error() -> None:
    seen: list[Any] = []
    try:
        with observing_floor_stage(seen.append):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    observe_floor_stage(copy.deepcopy(_HITS))
    assert seen == []
