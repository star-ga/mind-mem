# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""An apply that stops at a failed op writes no proposal status, so it records no rollback belief.

The belief update belongs to the ``rolled_back`` status: it is written once, with that status, and never for an undo
that names no status. It names the target block of the proposal that was rolled back.
"""

from __future__ import annotations

import contextlib
import io

import pytest
from test_undo_door_results import _beliefs
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _status, ws  # noqa: F401  (a fixture)
from test_undo_report_truth import _post_check_fails

from mind_mem import apply_engine, undo_journal


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_op_undoes_the_apply_and_records_no_rollback_belief(ws, monkeypatch) -> None:
    seen, pid, calls, real = _beliefs(monkeypatch), _stage(ws), [], apply_engine.execute_op

    def second_op_fails(ws_, op, store=None):
        calls.append(op)
        return real(ws_, op, store=store) if len(calls) == 1 else (False, "planted: the op failed")

    monkeypatch.setattr(apply_engine, "execute_op", second_op_fails)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and len(calls) == 2, (message, calls)
    assert undo_journal.pending(ws) == [], "positive control: the undo ran and closed its journal"
    assert _status(ws, pid) != "rolled_back", "an op failure wrote the rolled_back status"
    assert seen == [], f"a rollback belief for an apply whose proposal status was never rolled_back: {seen}"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_rollback_records_its_belief_for_the_target_block_of_the_proposal(ws, monkeypatch) -> None:
    pid, seen = _stage(ws), []
    target = str(apply_engine.find_proposal(ws, pid)[0].get("TargetBlock", ""))
    assert target, "positive control: the proposal names a target block"
    monkeypatch.setattr(apply_engine, "_record_belief_update", lambda _ws, bid, obs, source: seen.append((bid, obs, source)))
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert not ok and _status(ws, pid) == "rolled_back", message
    assert seen == [(target, 0.0, "rollback")], seen
