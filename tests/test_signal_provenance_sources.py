# Copyright 2026 STARGA, Inc.
"""A signal that carries its own provenance still names every source it was given, and its provenance fields."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _signal(text: str, derived: Any, provenance: dict[str, str]) -> dict[str, Any]:
    return {"line": 3, "type": "decision", "text": text, "pattern": ".*", "derived_from": derived, "provenance": provenance}


def _landed(ws: str) -> dict[str, dict[str, Any]]:
    return {str(b.get("Excerpt")): b for b in parse_file(os.path.join(ws, "intelligence", "SIGNALS.md"))}


@pytest.mark.parametrize(
    "provenance",
    [{"content_source": "user"}, {"actor_id": "agent-7"}, {"actor_id": "agent-7", "content_source": "user"}],
    ids=["last-field", "first-field", "both"],
)
def test_a_signal_with_its_own_provenance_names_every_source(ws: str, provenance: dict[str, str]) -> None:
    from mind_mem.capture import append_signals

    sources = ["content_source", "actor_id", "D-20260101-001"]
    assert append_signals(ws, [_signal("we decided to use the ring", sources, provenance)], "2026-01-01") == 1
    block = _landed(ws)["we decided to use the ring"]
    assert block.get("DerivedFrom") == ", ".join(sources)
    if "content_source" in provenance:
        assert block.get("ContentSource") == "user"
    if "actor_id" in provenance:
        assert block.get("ActorId") == "agent-7"


def test_a_signal_with_provenance_and_no_source_names_none(ws: str) -> None:
    from mind_mem.capture import append_signals

    append_signals(ws, [_signal("we decided on nothing", None, {"content_source": "user"})], "2026-01-01")
    block = _landed(ws)["we decided on nothing"]
    assert "DerivedFrom" not in block and block.get("ContentSource") == "user"


def test_a_signal_landed_with_an_empty_date_still_names_its_sources(ws: str) -> None:
    from mind_mem.capture import append_signals

    assert append_signals(ws, [_signal("we decided on the date", ["D-20260101-002"], {})], "") == 1
    assert _landed(ws)["we decided on the date"].get("DerivedFrom") == "D-20260101-002"
