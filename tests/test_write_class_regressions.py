# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""Named regressions of the 5.0.4 write class (B28, B30, B31, B32, B33), on both stores.

Each scenario lost a write, or would have, before the undo journal: the
undo took before-images from copies made before the apply's writes (B28,
B33), compared content only (B31), missed a write between two writes of the
apply to one record (B32), or restored a busy window's snapshot whole (B30).
The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import os
import threading

import pytest
from _older_proposal import without_source_digest
from test_apply_rollback_rows import _apply, _stage, folders  # noqa: F401  (a fixture)

from mind_mem import apply_engine
from mind_mem.apply_undo import _target, _with_rows
from mind_mem.governance_gate import get_gate
from mind_mem.record_undo import ALL_OR_NONE, BEST_EFFORT, undo_records
from mind_mem.rollback_rows import _APPLY
from mind_mem.storage import get_block_store
from mind_mem.undo_journal import begin_op, end_op, load, open_journal

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
DOOR = "written by a door after the snapshot"


def _door(path: str, block_id: str, **fields: str) -> None:
    with get_gate(path).admit_proposal(proposal_id="DOOR", content="[]", actor="other-door"):
        store = get_block_store(path)
        store.write_block({**store.get_by_id(block_id), **fields})


def _get(path: str, block_id: str) -> dict | None:
    return get_block_store(path).get_by_id(block_id)


def _checks(monkeypatch, pre=None, post_fails: bool = False) -> None:
    """The pre-check (after the snapshot, before any op) runs *pre*; the post-check fails when asked."""
    real, calls = apply_engine.check_preconditions, []

    def check(ws):
        calls.append(ws)
        if len(calls) == 1 and pre is not None:
            pre()
        if len(calls) == 2 and post_fails:
            return False, ["FAIL: planted post-check failure"]
        return real(ws)

    monkeypatch.setattr(apply_engine, "check_preconditions", check)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b28_a_failed_apply_keeps_a_door_write_between_the_snapshot_and_its_op(folders, monkeypatch) -> None:
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    _checks(monkeypatch, pre=lambda: _door(path, TARGET, Rationale=DOOR), post_fails=True)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert _get(path, TARGET)["Rationale"] == DOOR, "the undo put back the snapshot copy over the door's write"
    assert _get(path, TARGET)["Status"] == "active" and _get(path, new_id) is None


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b28_b_an_operator_rollback_keeps_a_door_write_between_the_snapshot_and_its_op(folders, monkeypatch) -> None:
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    without_source_digest(path, proposal_id)  # older form: what is tested here comes after the check of the source
    _checks(monkeypatch, pre=lambda: _door(path, TARGET, Rationale=DOOR))
    ok, message = _apply(path, proposal_id)
    assert ok, message
    ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert apply_engine.rollback(path, ts, reason="test"), out.getvalue()
    assert _get(path, TARGET)["Rationale"] == DOOR and _get(path, TARGET)["Status"] == "active"
    assert _get(path, new_id) is None


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_b33_a_postgres_row_of_a_touched_file_takes_its_before_image_at_the_first_write(folders, monkeypatch) -> None:
    """The snapshot copies every row whose file is in FilesTouched; the undo must not use that copy."""
    path = folders[0]
    _door(path, TARGET, _source_file="decisions/DECISIONS.md")  # a migrated row: it carries its file path
    proposal_id, _new_id = _stage(path, TARGET, "alpha")
    without_source_digest(path, proposal_id)  # older form: what is tested here comes after the check of the source
    _checks(monkeypatch, pre=lambda: _door(path, TARGET, Rationale=DOOR), post_fails=True)
    ok, message = _apply(path, proposal_id)
    assert not ok, message
    assert _get(path, TARGET)["Rationale"] == DOOR
    with _target(path)._get_pool().connection() as conn:  # the journal row's before-image is the door's write
        (meta,) = conn.execute(f"SELECT metadata FROM {_target(path)._schema}.apply_undo WHERE block_id = %s", (TARGET,)).fetchone()
    assert (meta or {}).get("Rationale") == DOOR, f"the before-image came from the snapshot copy: {meta}"


def _stand_in_apply(path: str, snap: str, writes) -> object:
    """Journal *writes* (callables) as the ops of an apply that then fails; returns the loaded journal (with rows)."""
    token = _APPLY.set({"ws": path, "snap_id": snap})
    try:
        if _target(path) is not None:
            from mind_mem.rollback_rows import _claim_snapshot_row

            _claim_snapshot_row(get_block_store(path), snap)
        open_journal(path, snap)
        for i, write in enumerate(writes):
            begin_op(i)
            try:
                with get_gate(path).admit_proposal(proposal_id=f"P-{snap}", content="[]", actor="apply_engine"):
                    write()
            finally:
                end_op()
        return _with_rows(path, load(_APPLY.get()["journal"]))
    finally:
        _APPLY.reset(token)


def _apply_write(path: str, block_id: str, **fields: str):
    def write() -> None:
        store = get_block_store(path)
        store.write_block({**store.get_by_id(block_id), **fields})

    return write


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b32_a_door_write_between_two_writes_of_the_apply_to_one_record_is_kept_and_named(folders) -> None:
    path = folders[0]

    def door_between() -> None:  # another writer: its own thread, so no part of the apply's op span
        thread = threading.Thread(target=_door, args=(path, TARGET), kwargs={"Rationale": DOOR})
        thread.start()
        thread.join()

    writes = [_apply_write(path, TARGET, Status="deprecated"), door_between, _apply_write(path, TARGET, Tags="x")]
    journal = _stand_in_apply(path, "20261204-000032", writes)
    result = undo_records(path, journal, BEST_EFFORT, target=_target(path))
    assert result.kept.get(TARGET) == "foreign_between", result
    assert _get(path, TARGET)["Rationale"] == DOOR, "the undo put back the pre-apply image over the door's write"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b31_a_same_content_door_write_after_the_apply_blocks_the_rollback(folders) -> None:
    path = folders[0]
    journal = _stand_in_apply(path, "20261204-000031", [_apply_write(path, TARGET, Rationale="the apply's text")])
    _door(path, TARGET)  # the same content again: a new write all the same
    result = undo_records(path, journal, ALL_OR_NONE, target=_target(path))
    assert result.refused and result.kept == {TARGET: "rewritten_same_content"}, result
    assert _get(path, TARGET)["Rationale"] == "the apply's text"
    control = _stand_in_apply(path, "20261204-000131", [_apply_write(path, OTHER, Rationale="the apply's text")])
    assert undo_records(path, control, ALL_OR_NONE, target=_target(path)).restored == (OTHER,)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_b30_a_retried_undo_keeps_writes_made_after_the_failure(folders) -> None:
    """Busy window, then a door writes T (in the apply) and O (not in it); the retry keeps both and names T."""
    path = folders[0]
    journal = _stand_in_apply(path, "20261204-000030", [_apply_write(path, TARGET, Rationale="the apply's text")])
    _door(path, TARGET, Rationale=DOOR)
    _door(path, OTHER, Rationale="O, written after the failure")
    result = undo_records(path, journal, BEST_EFFORT, target=_target(path))
    assert result.kept == {TARGET: "changed"} and result.restored == ()
    assert _get(path, TARGET)["Rationale"] == DOOR and _get(path, OTHER)["Rationale"] == "O, written after the failure"
