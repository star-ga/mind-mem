# Copyright 2026 STARGA, Inc.
"""A delete scope named by a number writes its removed row under the same text id as its admitted row.

A caller can hand a delete door a number id (a row store with number ids). The admitted row and the removed
row of one scope name the subject, and an auditor matches the two rows by that text. Each scope here removes
one block, so its removed row is written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

S = "D-20260101-811"
TARGET = "decisions/DECISIONS.md"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with open(os.path.join(root, TARGET), "a", encoding="utf-8") as handle:
        handle.write(f"[{S}]\nType: Decision\nDate: 2026-01-01\nStatement: s {S}\nStatus: active\n\n")
    return root


def _scope_rows(ws: str, start: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = os.path.join(ws, "memory", "evidence_chain.jsonl")
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()][start:]
    phases = [(row, (row.get("metadata") or {}).get("delete_phase")) for row in rows]
    return [r for r, p in phases if p == "admitted"], [r for r, p in phases if p == "removed"]


def _chain_length(ws: str) -> int:
    path = os.path.join(ws, "memory", "evidence_chain.jsonl")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _assert_one_subject(ws: str, start: int, subject: str) -> None:
    admitted, removed = _scope_rows(ws, start)
    assert len(removed) == 1, removed  # control: the scope removed a block, so its removed row is written
    assert [row["target_block_id"] for row in admitted] == [subject]
    assert isinstance(removed[0]["target_block_id"], str)
    assert removed[0]["target_block_id"] == subject


def test_a_batch_scope_named_by_a_number_names_its_removed_row_with_the_admitted_text(ws: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    start = _chain_length(ws)
    with get_gate(ws).admit_delete_batch(7, [S], rationale="erase a batch named by a number", target_file=TARGET):  # type: ignore[arg-type]
        get_block_store(ws).delete_block(S)
    assert get_block_store(ws).get_by_id(S) is None
    _assert_one_subject(ws, start, "7")


def test_a_block_scope_named_by_a_number_names_its_removed_row_with_the_admitted_text(ws: str) -> None:
    from mind_mem.governance_gate import get_gate

    start = _chain_length(ws)
    with get_gate(ws).admit_delete(801, rationale="erase a block named by a number", target_file=TARGET) as receipt:  # type: ignore[arg-type]
        receipt.record_removal("801", "the stored text of block 801")
    _assert_one_subject(ws, start, "801")
