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


LONG = "w" * 40
D1, D2 = "D-20260102-001", "D-20260102-002"
TEXT_LONG = f"we adopted https://github.com/acme/{LONG} for parsing and for several other long reasons that run on"
TEXT_TRACKED = "the tracked https://github.com/acme/trackedlib is already an entity of this workspace"


def _row(block_id: str, statement: str) -> dict[str, Any]:
    return {
        "_id": block_id,
        "_source_file": "decisions/DECISIONS.md",
        "Type": "Decision",
        "Date": "2026-01-02",
        "Statement": statement,
        "Status": "active",
    }


STORE_ROWS = [_row(D1, TEXT_LONG), _row(D2, TEXT_2), _row("TOOL-trackedlib", TEXT_TRACKED)]


def _check_every_field(found: dict[str, Any]) -> None:
    assert "trackedlib" not in found, "a tracked entity was proposed again"
    long, ring = found[LONG], found["ringlib"]
    assert (long.entity_type, long.source_pattern, long.source_ids) == ("project", "github_repo", (D1,))
    assert (ring.entity_type, ring.source_pattern, ring.source_ids) == ("project", "github_repo", (D2,))
    assert long.source_file == ring.source_file == "decisions/DECISIONS.md"
    assert long.excerpt == ("ecision\n2026-01-02\n" + TEXT_LONG)[:120]  # 30 characters before the match, cut at 120
    assert "github.com/acme/ringlib" in ring.excerpt


def test_store_rows_give_proposals_with_every_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_every_field(_proposals(tmp_path, monkeypatch, STORE_ROWS))


def test_store_rows_are_read_for_an_empty_workspace_name_from_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem import dream_cycle

    _proposals(tmp_path, monkeypatch, STORE_ROWS)
    monkeypatch.chdir(tmp_path / "ws")
    _check_every_field({p.slug: p for p in dream_cycle.pass_entity_discovery("")})
