# Copyright 2026 STARGA, Inc.
"""On the encrypted store too: the verifier names a delete with no removal row, and the same delete again writes it."""

from __future__ import annotations

import json
from pathlib import Path

from _ended import run_until
from _sealed_ws import GOOD, make
from test_removal_rows import DELETE, ROW

from mind_mem import mm_cli
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.erase_door import EraseRequest, erase_block
from mind_mem.storage import get_block_store
from mind_mem.verify_cli import verify_workspace

BID = "D-20260101-001"


def _rows(ws: str) -> int:
    text = Path(ws, "memory", "evidence_chain.jsonl").read_text(encoding="utf-8")
    return sum(json.loads(line)["metadata"].get("delete_phase") == "removed" for line in text.splitlines())


def test_a_delete_on_the_encrypted_store_is_named_and_recorded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    folder = make(tmp_path / "ws", "first")
    (folder / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "encrypted"}}), encoding="utf-8")
    ws = str(folder)
    for other in (("tasks", "TASKS.md"), ("memory", "2026-01-01.md")):  # they hold the same id
        folder.joinpath(*other).unlink()
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    assert mm_cli.main(["seal", "accept"]) == 0
    assert get_block_store(ws).get_by_id(BID) is not None
    run_until(ROW, DELETE, ws, BID)
    assert get_block_store(ws).get_by_id(BID) is None and _rows(ws) == 0
    assert verify_workspace(ws).checks["removal_rows"] is False
    for _ in range(2):
        assert not erase_block(ws, EraseRequest(get_block_store(ws), {BID: None}), rationale="test", actor="second").removed
        assert _rows(ws) == 1 and verify_workspace(ws).checks["removal_rows"] is True


def test_a_second_sealed_file_does_not_stop_the_delete_of_an_id_that_is_gone(tmp_path: Path, monkeypatch, capsys) -> None:
    """Three sealed files, each with an id of its own: the delete again, the verifier and the switch all work."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    folder = make(tmp_path / "ws", "first", sealed=False)
    for name, bid in (("tasks/TASKS.md", "T-20260101-001"), ("entities/people.md", "PER-20260101-001")):
        path = folder.joinpath(*name.split("/"))
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"[{bid}]\nDate: 2026-01-01\nStatus: open\nStatement: the other plank\n", encoding="utf-8")
    (folder / "memory" / "2026-01-01.md").unlink()
    ws = str(folder)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    (folder / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "encrypted"}}), encoding="utf-8")
    encrypt_workspace(ws)
    assert get_block_store(ws).get_by_id("T-20260101-001") is not None
    run_until(ROW, DELETE, ws, BID)
    for _ in range(2):
        assert not erase_block(ws, EraseRequest(get_block_store(ws), {BID: None}), rationale="test", actor="second").removed
        assert _rows(ws) == 1 and verify_workspace(ws).checks["removal_rows"] is True
    run_until(ROW, DELETE, ws, "T-20260101-001")
    assert mm_cli.main(["anchor", ws, "--removals"]) == 0
    assert "wrote the removal row of 1 delete(s)" in capsys.readouterr().out and _rows(ws) == 2
