# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""A failed apply never puts a record back over a write another door made after the apply wrote it.

Up to the 5.0.4 review a failed apply put back the before-image of each
record it wrote. A record another door rewrote (or deleted) after the apply
wrote it, during the post-check, went back to its state before the apply;
the other door had been told its write succeeded, and nothing said so.

The apply now keeps the digest of each record it wrote. The restore leaves a
record whose live digest differs, and names it in the reply and in the
RESTORE record. The other door runs in a second process. The Postgres legs
read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import json
import multiprocessing

import pytest
from _write_workers import other_delete_worker, other_writer_worker, warm_worker
from test_apply_rollback_rows import _apply, _rows, _stage, folders  # noqa: F401  (a fixture)
from test_restore_does_not_rewind import restore_rows

from mind_mem import apply_engine, record_undo
from mind_mem.apply_engine import RESTORE_VERB
from mind_mem.governance_gate import GovernanceGate
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
EDIT = "rewritten by another door after the apply wrote this record"


@pytest.fixture(scope="module")
def second_process():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1) as pool:
        pool.apply(warm_worker)  # imports done, so a door's write starts at once
        yield pool


@pytest.fixture
def restore_contents(monkeypatch) -> list:
    """The content (the hashed JSON) of each RESTORE record, as the restore hands it to the gate."""
    seen: list = []
    real = GovernanceGate.admit_batch

    def spy(self, *args, **kwargs):
        if kwargs.get("action") == RESTORE_VERB:
            seen.append(json.loads(kwargs["content"]))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(GovernanceGate, "admit_batch", spy)
    return seen


def _post_check_fails_after(monkeypatch, other) -> None:
    """The apply's post-check runs *other* (another door) and then fails, so the apply rolls back."""
    real, calls = apply_engine.check_preconditions, []

    def post_check(ws):
        calls.append(ws)
        if len(calls) == 1:
            return real(ws)
        other()
        return False, ["FAIL: planted post-check failure"]

    monkeypatch.setattr(apply_engine, "check_preconditions", post_check)


def _content(path: str, block_id: str) -> dict:
    """A record's fields, without where it sits in its file (another record before it may change length)."""
    return {k: v for k, v in get_block_store(path).get_by_id(block_id).items() if k not in ("_line", "_updated_at")}


def _kept_in_restore_record(path: str) -> list:
    return restore_rows(path, RESTORE_VERB)[-1]["metadata"].get("kept_later_writes")


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_record_another_door_rewrote_after_the_apply_wrote_it_is_kept_and_named(folders, second_process, monkeypatch, restore_contents):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    other_before = _content(path, OTHER)

    def rewrite():
        block = get_block_store(path).get_by_id(TARGET)
        assert block["Status"] == "superseded"  # the apply wrote it
        second_process.apply(other_writer_worker, ((path, {**block, "Rationale": EDIT}),))

    _post_check_fails_after(monkeypatch, rewrite)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Post-checks failed" in message, message
    after = get_block_store(path).get_by_id(TARGET)
    assert after is not None and after.get("Rationale") == EDIT, "the rollback put back the before-image over the other door's write"
    assert TARGET in message.split("another door wrote them after this apply:", 1)[-1], message
    assert _kept_in_restore_record(path) == [TARGET]
    assert restore_contents[-1]["kept_later_writes"] == [TARGET], "the hashed content of the RESTORE record names no kept write"
    rows = _rows(path)
    assert new_id not in rows, "the record the apply created is still stored"
    assert _content(path, OTHER) == other_before


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_record_another_door_deleted_after_the_apply_wrote_it_stays_deleted(folders, second_process, monkeypatch):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    _post_check_fails_after(monkeypatch, lambda: second_process.apply(other_delete_worker, ((path, TARGET),)))
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert get_block_store(path).get_by_id(TARGET) is None, "the rollback brought back a record another door deleted"
    assert TARGET in message and _kept_in_restore_record(path) == [TARGET]
    assert new_id not in _rows(path)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_with_no_later_write_the_failed_apply_puts_back_every_record_and_names_none(folders, monkeypatch):
    path = folders[0]
    before = _rows(path, rewritten=TARGET)
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    _post_check_fails_after(monkeypatch, lambda: None)
    ok, message = _apply(path, proposal_id)
    assert not ok and "another door" not in message, message
    assert _rows(path, rewritten=TARGET) == before
    assert _kept_in_restore_record(path) == []


def _named(message: str) -> set:
    """The ids the reply of a failed apply names as kept for another door."""
    if "another door wrote them after this apply:" not in message:
        return set()
    return {part.strip() for part in message.split("another door wrote them after this apply:", 1)[1].split(",")}


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_no_door_write_lands_between_the_restore_record_and_the_restore(folders, second_process, monkeypatch, restore_contents):
    """A door that writes right after the RESTORE record's read waits for the restore, so the record and the reply agree."""
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    real, door = record_undo.plan, {}

    def read_then_door(ws, journal, target):
        got = real(ws, journal, target)
        if journal.records and "result" not in door:  # the failed apply's undo planned: another door writes now
            block = get_block_store(path).get_by_id(TARGET)
            door["result"] = second_process.apply_async(other_writer_worker, ((path, {**block, "Rationale": EDIT}),))
            door["result"].wait(3)
            door["landed_in_window"] = door["result"].ready()
        return got

    monkeypatch.setattr(record_undo, "plan", read_then_door)
    _post_check_fails_after(monkeypatch, lambda: None)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    door["result"].get(timeout=60)  # the door waited and then landed; it was not refused
    assert not door["landed_in_window"], "a door wrote between the RESTORE record's read and the restore"
    assert set(restore_contents[-1]["kept_later_writes"]) == _named(message)
    assert _kept_in_restore_record(path) == sorted(_named(message))
    assert get_block_store(path).get_by_id(TARGET)["Rationale"] == EDIT, "the door's write after the restore was lost"
    assert new_id not in _rows(path)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_record_the_apply_created_and_another_door_rewrote_is_kept_and_named(folders, second_process, monkeypatch):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")

    def rewrite_new():
        block = get_block_store(path).get_by_id(new_id)
        assert block is not None  # the apply created it
        second_process.apply(other_writer_worker, ((path, {**block, "Rationale": EDIT}),))

    _post_check_fails_after(monkeypatch, rewrite_new)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    after = get_block_store(path).get_by_id(new_id)
    assert after is not None and after.get("Rationale") == EDIT, "the rollback removed a record another door rewrote"
    assert _named(message) == {new_id} and _kept_in_restore_record(path) == [new_id]


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_later_write_of_the_same_content_is_kept_and_named(folders, second_process, monkeypatch):
    """Another door writes the record again with the content the apply left: the digest alone cannot tell."""
    path = folders[0]
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    seen = {}

    def rewrite_same():
        block = get_block_store(path).get_by_id(TARGET)
        seen["before"] = _content(path, TARGET)
        second_process.apply(other_writer_worker, ((path, block),))
        seen["after"] = _content(path, TARGET)

    _post_check_fails_after(monkeypatch, rewrite_same)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert seen["after"] == seen["before"], "the door's write changed the record (this test needs a same-content write)"
    assert get_block_store(path).get_by_id(TARGET)["Status"] == "superseded", "the rollback undid the door's same-content write"
    assert _named(message) == {TARGET} and _kept_in_restore_record(path) == [TARGET]


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_the_restore_record_names_the_rows_the_failed_apply_withdrew_and_put_back(folders, monkeypatch, restore_contents):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    _post_check_fails_after(monkeypatch, lambda: None)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    meta = restore_rows(path, RESTORE_VERB)[-1]["metadata"]
    assert meta["withdrawn_block_ids"] == [new_id] and meta["withdrawn_count"] == 1, meta
    assert TARGET in restore_contents[-1]["reinstated_block_ids"] and meta["reinstated_count"] >= 1, meta
    assert restore_contents[-1]["withdrawn_block_ids"] == [new_id]
    assert new_id not in _rows(path) and get_block_store(path).get_by_id(TARGET)["Status"] != "superseded"
