# Copyright 2026 STARGA, Inc.
"""A relation signal escapes the tag delimiter in a registered predicate, so the tag list reads back whole."""

from __future__ import annotations

import pytest

from mind_mem import knowledge_graph
from mind_mem.graph_ingest import RelationTriple, relations_to_signals


def test_a_registered_predicate_with_a_comma_and_a_percent_is_escaped_in_its_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(knowledge_graph, "_RUNTIME_PREDICATES", {})  # the registration stays inside this test
    knowledge_graph.Predicate.register("relies,on%")
    (signal,) = relations_to_signals([RelationTriple("canary", "relies,on%", "ring", "D-20260101-001", 0.5)])
    assert "predicate=relies%2Con%25" in signal["structure"]["tags"]
    assert "relies,on%" in signal["text"]
