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

import multiprocessing

import pytest
from _write_workers import other_delete_worker, other_writer_worker
from test_apply_rollback_rows import _apply, _rows, _stage, folders  # noqa: F401  (a fixture)
from test_restore_does_not_rewind import restore_rows

from mind_mem import apply_engine
from mind_mem.apply_engine import RESTORE_VERB
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
EDIT = "rewritten by another door after the apply wrote this record"


@pytest.fixture(scope="module")
def second_process():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1) as pool:
        yield pool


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
def test_a_record_another_door_rewrote_after_the_apply_wrote_it_is_kept_and_named(folders, second_process, monkeypatch):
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


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_write_between_the_restore_record_and_the_restore_is_still_kept_and_named(folders, second_process, monkeypatch):
    """The restore checks each record again under its own lock, after the RESTORE record was written."""
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    real = apply_engine.later_writes

    def record_then_door(ws, ids):
        got = real(ws, ids)
        if ids:  # the failed apply's restore: another door writes after the record named nothing
            block = get_block_store(path).get_by_id(TARGET)
            second_process.apply(other_writer_worker, ((path, {**block, "Rationale": EDIT}),))
        return got

    monkeypatch.setattr(apply_engine, "later_writes", record_then_door)
    _post_check_fails_after(monkeypatch, lambda: None)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    after = get_block_store(path).get_by_id(TARGET)
    assert after is not None and after.get("Rationale") == EDIT, "the restore put back the before-image over the other door's write"
    assert TARGET in message.split("another door wrote them after this apply:", 1)[-1], message
    assert new_id not in _rows(path)
