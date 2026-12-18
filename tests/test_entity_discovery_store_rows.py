# Copyright 2026 STARGA, Inc.
"""Entity discovery over a row store whose rows carry an odd id: none at all, or a number.

A row with no id still yields its proposal, with no source id, and a numeric id is named as text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mind_mem import storage
from mind_mem.init_workspace import init

TEXT_1 = "we adopted https://github.com/acme/anchorlib for parsing and for several other long reasons that run on"
TEXT_2 = "we also adopted https://github.com/acme/ringlib for the ring and for many other long reasons here"


class _Rows:
    """A row store: every block is a row, and its cells come back as stored."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]


def _proposals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from mind_mem import dream_cycle

    ws = str(tmp_path / "ws")
    init(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _Rows(rows))
    return {p.slug: p for p in dream_cycle.pass_entity_discovery(ws)}


def test_a_row_with_no_id_yields_a_proposal_with_no_source_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = _proposals(tmp_path, monkeypatch, [{"Statement": TEXT_1, "Status": "active", "Type": "decision"}])
    assert found["anchorlib"].source_ids == ()
    assert found["anchorlib"].source_file == "store"


def test_a_numeric_row_id_is_named_as_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = _proposals(tmp_path, monkeypatch, [{"_id": 7, "Statement": TEXT_2, "Status": "active", "Type": "decision"}])
    assert found["ringlib"].source_ids == ("7",)
    assert found["ringlib"].source_file == "7"
