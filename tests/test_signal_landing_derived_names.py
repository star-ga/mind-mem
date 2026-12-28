# Copyright 2026 STARGA, Inc.
"""A landed signal names every source it was given, whatever the text of the source and whatever else the signal holds."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

#: Sources whose text is also a field name, a part of the date, id or path, a key of the signal, or a provenance name.
TRICKY = ["Date", "2026", "SIG", "subject", "text", "content", "Source", "memory", "derived_from", "D-20260101-001"]


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _signal(text: str, derived: Any) -> dict[str, Any]:
    return {
        "line": 3,
        "type": "decision",
        "text": text,
        "pattern": ".*",
        "confidence": "high",
        "priority": "P1",
        "structure": {"subject": "we", "object": "redis", "tags": ["database"]},
        "derived_from": derived,
    }


def _landed(ws: str) -> dict[str, Any]:
    return {str(b.get("Excerpt")): b.get("DerivedFrom") for b in parse_file(os.path.join(ws, "intelligence", "SIGNALS.md"))}


@pytest.mark.parametrize("provenance", [None, {"actor_id": "agent-7", "content_source": "user"}], ids=["bare", "provenance"])
def test_every_given_source_is_named_whatever_its_text(ws: str, provenance: Any) -> None:
    from mind_mem.capture import append_signals

    signals = [_signal("we decided to use redis", TRICKY), _signal("we decided on the ring", (7, "B-2", 7))]
    assert append_signals(ws, signals, "2026-01-01", provenance=provenance) == 2
    landed = _landed(ws)
    assert landed["we decided to use redis"] == ", ".join(TRICKY)
    assert landed["we decided on the ring"] == "7, B-2"


def test_the_open_derivation_comes_first_and_a_signal_with_no_source_names_none(ws: str) -> None:
    from mind_mem.capture import append_signals
    from mind_mem.derivation_closure import deriving_from

    with deriving_from(["D-20260101-009", "Date"]):
        append_signals(ws, [_signal("we decided to cache", ["Date", "D-20260101-010"])], "2026-01-01")
    append_signals(ws, [_signal("we decided nothing", None), _signal("we decided again", [])], "2026-01-01")
    landed = _landed(ws)
    assert landed["we decided to cache"] == "D-20260101-009, Date, D-20260101-010"
    assert landed["we decided nothing"] is None and landed["we decided again"] is None
