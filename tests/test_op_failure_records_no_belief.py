# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""An apply that stops at a failed op writes no proposal status, so it records no rollback belief.

The belief update belongs to the ``rolled_back`` status: it is written once, with that status, and never for an undo
that names no status.
"""

from __future__ import annotations

import contextlib
import io

import pytest
from test_undo_door_results import _beliefs
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _status, ws  # noqa: F401  (a fixture)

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
