# Copyright 2026 STARGA, Inc.
"""The whole signal an ingest pass builds for one relation and for one entity, field by field."""

from __future__ import annotations

from mind_mem.entity_ingest import entities_to_signals
from mind_mem.graph_ingest import RelationTriple, current_schema_version, relations_to_signals


def test_a_relation_signal_holds_every_field() -> None:
    got = relations_to_signals([RelationTriple("canary, ring", "depends_on", "deploy%", "D-20260101-001", 0.25)])
    assert got == [
        {
            "line": 0,
            "type": "relation",
            "text": "Relation proposed: canary, ring depends_on deploy% (from D-20260101-001, confidence 0.25)",
            "pattern": "auto-capture-relation",
            "confidence": "medium",
            "priority": "P2",
            "derived_from": ["D-20260101-001"],
            "structure": {
                "subject": "canary, ring",
                "object": "deploy%",
                "tags": [
                    "graph-edge",
                    "auto-ingest",
                    "predicate=depends_on",
                    "source-block=D-20260101-001",
                    "edge-confidence=0.25",
                    f"schema-version={current_schema_version()}",
                ],
            },
        }
    ]
    assert relations_to_signals([]) == []


def test_an_entity_signal_holds_every_field_and_a_hundred_character_excerpt() -> None:
    long = "x" * 99 + "yz"
    got = entities_to_signals(
        [
            {"entity_type": "tool", "slug": "redis", "source_pattern": "tool-mention", "excerpt": long, "source_ids": ("D-1", "D-2")},
            {"entity_type": "person", "slug": "ann", "source_pattern": "p", "excerpt": "short"},
        ],
        "memory/x.md",
    )
    common = {"line": 0, "type": "entity", "pattern": "auto-capture-entity", "confidence": "medium", "priority": "P2"}
    assert got == [
        {
            **common,
            "text": f"New tool detected: TOOL-redis (via tool-mention) — {'x' * 99}y",
            "derived_from": ("D-1", "D-2"),
            "structure": {"subject": "TOOL-redis", "object": "tool", "tags": ["entity-tool", "auto-ingest"]},
        },
        {
            **common,
            "text": "New person detected: PER-ann (via p) — short",
            "derived_from": (),
            "structure": {"subject": "PER-ann", "object": "person", "tags": ["entity-person", "auto-ingest"]},
        },
    ]
