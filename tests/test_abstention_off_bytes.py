# Copyright 2026 STARGA, Inc.
"""Abstention off: the MCP recall answer is the answer of the code before the feature, byte for byte.

The goldens were taken from commit 4fd4c7f0 (before abstention) with this
fixture, the same queries and the same scoring instant. ``query_id`` is random
per call. The attestation is compared on the fields that depend only on the
query and the served results: its config hash covers config keys that later
features added, so it is not part of the claim.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from tests._abstention_fixture import make_workspace

GOLDEN_BASE = "4fd4c7f0"
INSTANT = "2026-06-01"
#: query -> (sha256 of the envelope without query_id and attestation, count, attestation fields)
GOLDEN: dict[str, tuple[str, int, dict[str, Any]]] = {
    "frost telemetry": (
        "f74e959a14e13a83427b9fff60454114e808371808093909c30efc46439a122a",
        0,
        {
            "legs_ran": ["bm25"],
            "query_hash": "5e7322f53a3dfafacb3828c73df48ea1e64c727c1f346921b4fed7ad68c721b7",
            "result_count": 0,
            "results_digest": "18396d9f3353eeeabe62f7927a28a5b29f8899a10f7031e1481cd71dc97624bb",
        },
    ),
    "quartz": (
        "58a1886dba5d667879803aed1eb6f4121d05e2affe065a8594344b61b0409dce",
        1,
        {
            "legs_ran": ["bm25"],
            "query_hash": "2e0181404ae04de4ae4b802c9e65869151ea6c8a91ea4ee211b4e3d12b3359bc",
            "result_count": 1,
            "results_digest": "c3b62a7d95f61e742d23b93b233149c0828d749ce4b6de72fb8f753e746e18ce",
        },
    ),
    "release decision customer": (
        "903484c4e2cd0d1682788cd320fe92bbee3cd0ae493cb3876effb56bf28a1793",
        10,
        {
            "legs_ran": ["bm25"],
            "query_hash": "9c9bd32774173c895bcfe7fb302d5a75174633f6c211010389ef2bcacbc4f1e2",
            "result_count": 10,
            "results_digest": "91c9faa49b8f4bec69046d9d49a54aabf6aa6073483b15922dbeb1264924e333",
        },
    ),
    "team budget": (
        "82bce78d2e544658747c1d572b55399a71f8c086d2a8f1126ea6367c524f64ee",
        10,
        {
            "legs_ran": ["bm25"],
            "query_hash": "dc520a6dcf964899d7ec08111a8a68232f5aa7e664289302d50cec8bfbeb9518",
            "result_count": 10,
            "results_digest": "49e937d2a138d5fcd5b3d707070d26513d4f330bd678e0d7c9f5c877542bcb81",
        },
    ),
}


@pytest.fixture(scope="module")
def door(tmp_path_factory: pytest.TempPathFactory) -> Any:
    import mind_mem.mcp.tools.recall as mcp_recall
    from mind_mem import recall_cache

    ws = make_workspace(str(tmp_path_factory.mktemp("abst-off")))
    patch = pytest.MonkeyPatch()
    patch.setattr(mcp_recall, "_workspace", lambda: ws)
    recall_cache.reset_singleton()
    try:
        yield mcp_recall
    finally:
        recall_cache.reset_singleton()
        patch.undo()


def _split(raw: str) -> tuple[dict[str, Any], dict[str, Any]]:
    envelope = json.loads(raw)
    envelope.pop("query_id", None)
    return envelope, envelope.pop("attestation")


@pytest.mark.parametrize("query", sorted(GOLDEN))
def test_the_off_answer_equals_the_answer_before_the_feature(door: Any, query: str) -> None:
    envelope, attestation = _split(door._recall_impl(query, limit=10, backend="bm25", scoring_instant=INSTANT))
    digest, count, fields = GOLDEN[query]
    assert "abstention" not in envelope
    assert envelope["count"] == count
    assert hashlib.sha256(json.dumps(envelope, sort_keys=True).encode()).hexdigest() == digest, GOLDEN_BASE
    assert {key: attestation[key] for key in fields} == fields


def test_asking_for_a_verdict_changes_the_answer_only_by_the_field(door: Any) -> None:
    """Positive control: the same query with an intended use adds the field and keeps the rest."""
    envelope, _ = _split(door._recall_impl("team budget", limit=10, backend="bm25", scoring_instant=INSTANT, intended_use="summary"))
    assert envelope.pop("abstention")["band"] in ("act", "proceed_with_caution", "do_not_act")
    assert hashlib.sha256(json.dumps(envelope, sort_keys=True).encode()).hexdigest() == GOLDEN["team budget"][0]
