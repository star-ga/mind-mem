# Copyright 2026 STARGA, Inc.
"""A delete whose process ended before its removal row: the verifier names it, and the row is written later."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest
from _ended import run_until

from mind_mem import mm_cli
from mind_mem.erase_door import EraseRequest, erase_block
from mind_mem.governance_gate import GovernanceGate, evict_gate, get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store
from mind_mem.verify_cli import verify_workspace

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
ONE, TWO, THREE = (f"D-20261201-00{n}" for n in (1, 2, 3))
ROW = "mind_mem.governance_gate:GovernanceGate._record_removals"
DELETE = """
from mind_mem.erase_door import EraseRequest, erase_block
from mind_mem.storage import get_block_store
erase_block(sys.argv[1], EraseRequest(get_block_store(sys.argv[1]), {sys.argv[2]: None}), rationale="test", actor="first")
"""
CLEAR = """
from mind_mem.governance_gate import get_gate
from mind_mem.storage import get_block_store
ws, *ids = sys.argv[1:]
with get_gate(ws).admit_delete_batch("clear-1", ids, rationale="test", actor="first"):
    for bid in ids:
        get_block_store(ws).delete_block(bid)
"""


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    if request.param == "markdown":
        init(path)
        yield _with_blocks(path)
        evict_gate(path)
        return
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    schema = f"rr_{uuid.uuid4().hex[:10]}"
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    yield _with_blocks(path)
    evict_gate(path)
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _write(ws: str, *ids: str) -> None:
    store = get_block_store(ws)
    with get_gate(ws).admit_proposal(proposal_id="P", content="[]", actor="test"):
        for bid in ids:
            store.write_block({"_id": bid, "Statement": f"The text of {bid}.", "Date": "2026-12-01", "Status": "active"})


def _with_blocks(ws: str) -> str:
    _write(ws, ONE, TWO, THREE)
    return ws


def _delete(ws: str, bid: str, actor: str = "second") -> bool:
    return erase_block(ws, EraseRequest(get_block_store(ws), {bid: None}), rationale="test", actor=actor).removed


def _rows(ws: str) -> list[dict]:
    """The removal rows of *ws*."""
    text = Path(ws, "memory", "evidence_chain.jsonl").read_text(encoding="utf-8")
    return [row for row in map(json.loads, text.splitlines()) if row["metadata"].get("delete_phase") == "removed"]


def _named(ws: str) -> tuple[bool, int]:
    verdict = verify_workspace(ws)
    return verdict.checks["removal_rows"], verdict.details["removal_rows"]["unrecorded"]


def test_the_verifier_names_the_delete_and_the_same_delete_again_writes_its_row(ws: str) -> None:
    run_until(ROW, DELETE, ws, ONE)
    assert get_block_store(ws).get_by_id(ONE) is None and _rows(ws) == [], "control: the block is gone, its row is not there"
    verdict = verify_workspace(ws)
    assert not verdict.ok and verdict.checks["removal_rows"] is False
    assert ONE not in json.dumps(verdict.as_dict()["details"]["removal_rows"]), "the verdict is served to agents: no block id"

    assert _delete(ws, ONE) is False
    (row,) = _rows(ws)
    meta = row["metadata"]
    assert row["target_block_id"] == ONE and row["actor"] == "second" and meta["removed_count"] == 1
    assert meta["recorded_late"] is True and meta["removed_at"] < row["timestamp"]
    assert meta["admission_evidence_id"] in verdict.details["removal_rows"]["admission_ids"]
    after = verify_workspace(ws)
    assert after.checks["removal_rows"] and after.checks["landed_text"] and after.checks["cross_ledger"] and after.checks["hash_chain"]

    assert _delete(ws, ONE) is False
    assert len(_rows(ws)) == 1, "a third delete writes nothing"


def test_the_late_row_holds_the_digest_of_the_removed_text(ws: str) -> None:
    from mind_mem.deletion_journal import EVER, read_journal

    run_until(ROW, DELETE, ws, ONE)
    _delete(ws, ONE)
    (entry,) = read_journal(ws, get_block_store(ws), since=EVER)
    assert _rows(ws)[0]["payload_hash"] == hashlib.sha256(entry.content.encode()).hexdigest() and ONE in entry.content + entry.block_id


def test_a_step_that_raised_there_gets_its_row_in_the_same_process(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(GovernanceGate, "_record_removals", full)
        with pytest.raises(Exception, match="No space left|stopped after its first write"):
            _delete(ws, ONE)
    assert _rows(ws) == []
    _delete(ws, ONE)
    _delete(ws, ONE)
    assert len(_rows(ws)) == 1


def test_a_batch_that_ended_gets_one_row_for_all_that_it_removed(ws: str) -> None:
    run_until(ROW, CLEAR, ws, ONE, TWO)
    assert _named(ws) == (False, 1)
    with get_gate(ws).admit_delete_batch("clear-2", [ONE, TWO, THREE], rationale="test", actor="second"):
        assert [get_block_store(ws).delete_block(bid) for bid in (ONE, TWO, THREE)] == [False, False, True]
    late = [row for row in _rows(ws) if row["metadata"].get("recorded_late")]
    assert [row["metadata"]["removed_count"] for row in _rows(ws)] == [1, 2] and len(late) == 1
    assert late[0]["target_block_id"] == "clear-1"
    assert _named(ws) == (True, 0)


def test_the_operator_lists_the_delete_and_writes_its_row(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    run_until(ROW, DELETE, ws, ONE)
    assert mm_cli.main(["anchor", ws]) == 0
    assert "1 delete(s) with no removal row" in (said := capsys.readouterr().out) and ONE in said
    assert _rows(ws) == [], "a report writes nothing"
    for written in (1, 0):
        assert mm_cli.main(["anchor", ws, "--removals", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["removal_rows_written"] == written
    assert len(_rows(ws)) == 1 and _named(ws) == (True, 0)


def test_deletes_that_ended_as_they_should_are_not_named(ws: str) -> None:
    assert _delete(ws, ONE) is True
    assert _delete(ws, "D-20261201-999") is False
    _write(ws, ONE)
    assert _delete(ws, ONE) is True
    assert len(_rows(ws)) == 2 and _named(ws) == (True, 0)


def test_the_row_of_an_older_release_counts_although_it_names_no_admission(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    admit = GovernanceGate.admit

    def older(self, *args, metadata=None, **kwargs):
        kept = {k: v for k, v in (metadata or {}).items() if k not in ("admission_evidence_id", "covers", "scope_owner")}
        return admit(self, *args, metadata=kept, **kwargs)

    monkeypatch.setattr(GovernanceGate, "admit", older)
    _delete(ws, ONE)
    with get_gate(ws).admit_delete_batch("clear-1", [TWO, THREE], rationale="test"):
        assert all(get_block_store(ws).delete_block(bid) for bid in (TWO, THREE))
    _delete(ws, "D-20261201-999")
    monkeypatch.setattr("mind_mem.removal_rows.has_ended", lambda *_args: True)
    assert _named(ws) == (True, 0)


def test_a_delete_that_ended_before_the_block_left_its_file_is_not_named(tmp_path) -> None:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    _with_blocks(ws)
    run_until("mind_mem.block_store:_atomic_write", DELETE, ws, ONE)
    assert get_block_store(ws).get_by_id(ONE) is not None and _named(ws) == (True, 0)
    assert _delete(ws, ONE) is True
    assert len(_rows(ws)) == 1 and _named(ws) == (True, 0)


def test_a_journal_that_does_not_answer_is_said(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    _with_blocks(ws)
    run_until(ROW, DELETE, ws, ONE)

    def closed(*_args: object) -> None:
        raise OSError("connection to db.internal refused")

    monkeypatch.setattr("mind_mem.removal_rows.read_journal", closed)
    verdict = verify_workspace(ws)
    said = next(line for line in verdict.messages if "removal_rows" in line)
    assert "can not be read (OSError)" in said and "db.internal" not in said and "deletion journal" in verdict.missing
    assert verify_workspace(ws, strict=True).checks["removal_rows"] is False
