# Copyright 2026 STARGA, Inc.
"""Every chain row of a delete scope, the tombstone rows of its late pass too, names the caller's actor and target file."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

S, D1, LATE = "D-20260101-801", "D-20260101-802", "D-20260101-803"
TARGET = "decisions/DECISIONS.md"


def _blk(block_id: str, extra: str = "") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}{extra}\nStatus: active\n\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with open(os.path.join(root, TARGET), "a", encoding="utf-8") as handle:
        handle.write(_blk(S) + _blk(D1, f"\nDerivedFrom: {S}"))
    return root


def _chain(ws: str) -> list[dict[str, Any]]:
    path = os.path.join(ws, "memory", "evidence_chain.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _race(ws: str) -> None:
    """A producer lands a block derived from the source while the scope is open; then the source goes."""
    from mind_mem.storage import get_block_store

    with open(os.path.join(ws, TARGET), "a", encoding="utf-8") as handle:
        handle.write(_blk(LATE, f"\nDerivedFrom: {S}"))
    get_block_store(ws).delete_block(S)


def _tombstone_rows(rows: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [
        (r["target_block_id"], r["actor"], r["target_file"]) for r in rows if str(r.get("target_block_id", "")).startswith("tombstone:")
    ]


def test_the_plan_and_late_tombstone_rows_name_the_actor_and_target(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    start = len(_chain(ws))
    with get_gate(ws).admit_delete(S, rationale="erase the source block now", actor="agent-7", target_file=TARGET):
        _race(ws)
    rows = _chain(ws)[start:]
    assert {(r["actor"], r["target_file"]) for r in rows} == {("agent-7", TARGET)}
    assert {bid for bid, _, _ in _tombstone_rows(rows)} == {f"tombstone:{S}"}
    assert len(_tombstone_rows(rows)) >= 4, "the plan pass and the late pass each write a tombstone batch"
    assert rows[0]["target_block_id"] == S


def test_a_scope_that_fails_still_tombstones_late_blocks_under_the_same_names(ws: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    start = len(_chain(ws))
    with pytest.raises(RuntimeError, match="door failed"):
        with get_gate(ws).admit_delete(S, rationale="erase the source block now", actor="agent-8", target_file=TARGET):
            _race(ws)
            raise RuntimeError("door failed")
    rows = _chain(ws)[start:]
    assert {(r["actor"], r["target_file"]) for r in rows} == {("agent-8", TARGET)}
    assert (get_block_store(ws).get_by_id(LATE) or {}).get("Status") == "tombstoned"


def test_a_batch_scope_names_its_batch_and_the_caller_on_every_row(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    start = len(_chain(ws))
    with get_gate(ws).admit_delete_batch("batch-1", [S], rationale="erase the source block now", actor="agent-9", target_file=TARGET):
        _race(ws)
    rows = _chain(ws)[start:]
    assert rows[0]["target_block_id"] == "batch-1"
    assert {(r["actor"], r["target_file"]) for r in rows} == {("agent-9", TARGET)}
    assert len(_tombstone_rows(rows)) >= 4


def test_a_number_id_is_written_as_text(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    start = len(_chain(ws))
    with get_gate(ws).admit_delete(801, rationale="erase a block named by a number", actor="agent-7", target_file=TARGET):  # type: ignore[arg-type]
        pass
    with get_gate(ws).admit_delete_batch(7, [S], rationale="erase a batch named by a number", actor="agent-7", target_file=TARGET):  # type: ignore[arg-type]
        pass
    ids = [r["target_block_id"] for r in _chain(ws)[start:] if not str(r["target_block_id"]).startswith("tombstone:")]
    assert ids and all(isinstance(bid, str) for bid in ids), ids
    assert ids[0] == "801" and "7" in ids
