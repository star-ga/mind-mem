# Copyright 2026 STARGA, Inc.
"""A door says "not found" only when a new read shows that the store does not hold the block.

A missing file of the gate, or a missing key, was told as a missing block while the block was active.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _erase_doors import DOORS, SRC, blk, make, planted, statuses, write
from _erase_truth import KEY, check_reply, files

from mind_mem import governance_gate
from mind_mem.block_store import MarkdownBlockStore

BOTH = pytest.mark.parametrize("door", sorted(DOORS))
CAUSES = pytest.mark.parametrize("cause", [FileNotFoundError(2, "no chain", "/srv/chain"), KeyError("a key")], ids=["file", "key"])


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = make(tmp_path, monkeypatch)
    write(root, "decisions/DECISIONS.md", blk(SRC))
    write(root, "tasks/TASKS.md", "")
    return root


def _no_gate(monkeypatch: pytest.MonkeyPatch, cause: Exception) -> None:
    monkeypatch.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(cause))


@BOTH
@CAUSES
def test_a_missing_file_of_the_gate_is_no_missing_block(ws: str, monkeypatch: pytest.MonkeyPatch, door: str, cause: Exception) -> None:
    _no_gate(monkeypatch, cause)
    before = files(ws)
    code, body = DOORS[door](ws)
    assert code in (0, 500) and body["error"] == "internal block store error" and body["verified"] is False, body
    check_reply(ws, before, body, SRC)
    assert statuses(ws, SRC) == ["active"]


@BOTH
@CAUSES
def test_the_same_cause_with_no_block_is_a_missing_block(ws: str, monkeypatch: pytest.MonkeyPatch, door: str, cause: Exception) -> None:
    write(ws, "decisions/DECISIONS.md", "")
    _no_gate(monkeypatch, cause)
    code, body = DOORS[door](ws)
    assert code in (0, 404) and "not found" in body["error"] and body["verified"] is False, body


@BOTH
def test_a_store_that_cannot_answer_does_not_say_that_the_block_is_absent(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    write(ws, "decisions/DECISIONS.md", "")
    _no_gate(monkeypatch, FileNotFoundError("no chain"))
    real, reads = MarkdownBlockStore.get_by_id, []

    def get_by_id(self: MarkdownBlockStore, block_id: str) -> Any:
        reads.append(block_id)
        if len(reads) > 1:
            raise planted(ws)
        return real(self, block_id)

    monkeypatch.setattr(MarkdownBlockStore, "get_by_id", get_by_id)
    code, body = DOORS[door](ws)
    assert reads == [SRC, SRC] and code in (0, 500) and body["error"] == "internal block store error" and KEY not in body, body


def test_a_removal_that_lost_its_file_is_no_missing_block(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MarkdownBlockStore, "delete_block", lambda *_a: (_ for _ in ()).throw(FileNotFoundError(2, "no journal")))
    assert DOORS["rest"](ws) == (500, {"error": "internal block store error", "id": SRC})
    assert statuses(ws, SRC) == ["active"]
