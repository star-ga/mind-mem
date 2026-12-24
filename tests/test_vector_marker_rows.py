# Copyright 2026 STARGA, Inc.
"""The marker of a vector answer says only what a caller may know.

A block that changed after the vector build is said (its row stays out until
the next build). A block that is gone from its file is not: a marker for it
would tell that the block existed. When a leg failed too, the answer keeps
both markers and both sentences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _search_exits import CHANGES, QUERY, _config, make

from mind_mem import _recall_core, vector_row_source
from mind_mem.hybrid_recall import HybridBackend, RecallResults
from mind_mem.recall_vector import VectorBackend


def _reasons(marker: Any) -> list[str]:
    return str((marker or {}).get("reason", "")).split(",")


def _markers(root: str) -> dict[str, Any]:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    config = _config(root)
    with use_workspace(root):
        envelope = json.loads(_recall_impl(QUERY, backend="auto"))
    return {
        "VectorBackend.search": getattr(VectorBackend(config).search(root, QUERY, 10), "degraded", None),
        "HybridBackend.search": getattr(HybridBackend.from_config({"recall": config}).search(QUERY, root, limit=10), "degraded", None),
        "recall()": getattr(_recall_core.recall(root, QUERY, limit=10), "degraded", None),
        "MCP recall": envelope.get("degraded"),
    }


@pytest.mark.parametrize("backend", ["local", "hybrid"])
def test_a_block_gone_from_its_file_gives_no_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    root = make(tmp_path, monkeypatch, backend)
    CHANGES["remove"](root)
    for door, marker in _markers(root).items():
        assert vector_row_source.CHANGED not in _reasons(marker), (door, marker)
        assert vector_row_source.CHANGED_SENTENCE not in str(marker), (door, marker)


@pytest.mark.parametrize("backend", ["local", "hybrid"])
def test_a_block_that_changed_is_said_at_every_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    root = make(tmp_path, monkeypatch, backend)
    CHANGES["edit"](root)
    for door, marker in _markers(root).items():
        if backend == "hybrid" and door == "recall()":
            continue  # the core recall answers a hybrid setting with its word search here: no vector row, nothing to say
        assert vector_row_source.CHANGED in _reasons(marker), (door, marker)


def test_the_changed_marker_stands_beside_the_marker_of_a_leg_that_failed() -> None:
    failed = RecallResults([{"_id": "D-20260101-003"}])
    failed.degraded = {"leg": "bm25", "reason": "unavailable", "message": "The word search was not used"}
    marked = vector_row_source.all_withheld(failed, withheld=1, changed=1)
    assert set(_reasons(marked.degraded)) == {"unavailable", vector_row_source.CHANGED}
    said = str(marked.degraded.get("message"))
    assert "The word search was not used" in said and vector_row_source.CHANGED_SENTENCE.rstrip(".") in said
