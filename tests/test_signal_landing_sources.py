# Copyright 2026 STARGA, Inc.
"""A landed signal names every source its producer gave, in order, as text."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

D1, D2, D3 = "D-20260101-001", "D-20260101-002", "D-20260101-003"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _landed_sources(ws: str, sources: list[object]) -> str:
    from mind_mem.capture import land_signals

    text = "We decided that the archive is kept for ninety days."
    signal = {"line": 1, "type": "decision", "text": text, "pattern": ".*", "derived_from": sources}
    landed = land_signals(ws, [signal], "2026-12-04").landed
    assert len(landed) == 1, "positive control: the signal landed"
    stored = [b for b in parse_file(os.path.join(ws, "intelligence", "SIGNALS.md")) if b.get("_id") == landed[0]["_id"]]
    return str(stored[0].get("DerivedFrom", ""))


def test_every_source_of_a_signal_is_named_in_order(ws: str) -> None:
    assert _landed_sources(ws, [D3, D1, D2, D1]) == f"{D3}, {D1}, {D2}"


def test_a_source_that_is_not_text_is_named_as_text(ws: str) -> None:
    assert _landed_sources(ws, [D1, 42]) == f"{D1}, 42"
