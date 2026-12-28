# Copyright 2026 STARGA, Inc.
"""A block that left the active state after the index build is not served under ``active_only``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.mcp.tools import recall as recall_tool
from mind_mem.recall import recall

KEPT, CHANGED = "D-20260301-001", "D-20260301-002"


def _write(root: str, status: str) -> None:
    text = "".join(f"[{i}]\nDate: 2026-03-01\nStatus: {s}\nStatement: zebra note\n\n" for i, s in ((KEPT, "active"), (CHANGED, status)))
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")


def _stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> str:
    """A workspace whose index still says ``active`` for a block that now has *status*."""
    root = str(tmp_path / "ws")
    init(root)
    _write(root, "active")
    path = Path(root, "mind-mem.json")
    config = {"backend": "sqlite", "knee_cutoff": False, "auto_build_index": False}
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "recall": config}), encoding="utf-8")
    sqlite_index.build_index(root)
    _write(root, status)
    monkeypatch.setattr(recall_tool, "_workspace", lambda: root)
    return root


def _ids(hits: list[dict[str, Any]]) -> set[str]:
    return {h["_id"] for h in hits}


DOORS = {
    "recall": lambda root, only: recall(root, "zebra", limit=10, active_only=only),
    "hybrid": lambda root, only: HybridBackend({"auto_build_index": False}).search("zebra", root, limit=10, active_only=only),
    "tool": lambda _root, only: json.loads(recall_tool._recall_impl("zebra", limit=10, backend="bm25", active_only=only))["results"],
}


@pytest.mark.parametrize("door", DOORS)
def test_a_replaced_block_is_not_served_as_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    root = _stale(tmp_path, monkeypatch, "superseded")
    assert _ids(DOORS[door](root, True)) == {KEPT}


@pytest.mark.parametrize("door", DOORS)
def test_a_quarantined_block_is_not_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    root = _stale(tmp_path, monkeypatch, "quarantined")
    assert _ids(DOORS[door](root, False)) == {KEPT}
