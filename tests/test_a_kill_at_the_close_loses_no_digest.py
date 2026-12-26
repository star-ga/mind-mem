# Copyright 2026 STARGA, Inc.
"""A process that ends after its writes and before its admission scope closes: the settling step records what it left.

A child process runs an apply, a failed apply with its undo, or an operator
rollback, and ends in the step that closes the scope. No row names the text of
its records then. The next settling step writes that row, so the verifier is
green, and it still finds a change that is made by hand after that.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys

import pytest
from test_apply_rollback_rows import _stage
from test_landed_text_is_verified import OLD, OTHER, _edit, _row, ws  # noqa: F401  (ws: a fixture)
from test_undo_journal_crash_points import _env

from mind_mem import undo_journal
from mind_mem.apply_engine import apply_proposal
from mind_mem.apply_settle import reject_settled, settle_at_start
from mind_mem.storage import get_block_store
from mind_mem.wal_resolve import wal_replay

CHILD = """
import contextlib, io, os, sys
ws, pid, mode = sys.argv[1:4]
from mind_mem import apply_engine
from mind_mem.governance_gate import GovernanceGate
real, calls = apply_engine.check_preconditions, []
def checks(path):
    calls.append(path)
    return real(path) if mode != "undo" or len(calls) == 1 else (False, ["FAIL: planted"])
apply_engine.check_preconditions = checks
def end(self, *args, **kwargs):
    os._exit(17)
if mode != "rollback":
    GovernanceGate._record_scope_close = end
with contextlib.redirect_stdout(io.StringIO()):
    done = apply_engine.apply_proposal(ws, pid)
    GovernanceGate._record_scope_close = end
    snap = os.path.basename(os.path.dirname(done[1].split("Receipt: ", 1)[1].split(";")[0].strip()))
    apply_engine.rollback(ws, snap, reason="test of a killed rollback")
"""


def _killed(path: str, mode: str) -> tuple[str, str]:
    pid, new_id = _stage(path, OLD, "alpha")
    child = subprocess.run([sys.executable, "-c", CHILD, path, pid, mode], env=_env(), capture_output=True, encoding="utf-8", timeout=120)
    assert child.returncode == 17, f"rc={child.returncode} {child.stderr[-2000:]}"
    return pid, new_id


def _agrees(path: str) -> None:
    """Every text is the recorded one. The scope of the dead process stays open in the chain: ``open_scopes`` says that."""
    row = _row(path)
    assert (row["changed"], row["missing"], row["altered_states"], row["not_compared"]) == (0, 0, 0, 0), row
    assert row["compared"] >= 2, "nothing was compared"


def _by_next_apply(path: str, _pid: str) -> None:
    other, _new_id = _stage(path, OTHER, "bravo")
    with contextlib.redirect_stdout(io.StringIO()):
        apply_proposal(path, other)  # refused by the pause after an apply, or done: both settle first


SETTLE = {
    "replay": lambda path, _pid: wal_replay(path),
    "start": lambda path, _pid: settle_at_start(path),
    "reject": lambda path, pid: reject_settled(path, pid, "the text of it is wrong"),
    "next apply": _by_next_apply,
}


@pytest.mark.parametrize("step", SETTLE)
def test_the_settling_step_records_an_apply_whose_scope_never_closed(ws: str, step: str) -> None:  # noqa: F811
    pid, new_id = _killed(ws, "apply")
    assert get_block_store(ws).get_by_id(new_id) is not None, "positive control: the apply passed its commit point"
    SETTLE[step](ws, pid)
    _agrees(ws)
    assert undo_journal.pending(ws) == []
    _edit(ws, "alpha service now uses plan nine", "alpha service now uses plan ten")
    assert _row(ws)["changed"] == 1


@pytest.mark.parametrize("mode", ["rollback", "undo"])
def test_the_settling_step_records_an_undo_whose_scope_never_closed(ws: str, mode: str) -> None:  # noqa: F811
    _pid, new_id = _killed(ws, mode)
    assert get_block_store(ws).get_by_id(new_id) is None, "positive control: the undo ran"
    assert wal_replay(ws)[0]
    _agrees(ws)
    _edit(ws, "The alpha service uses plan 1.", "The alpha service uses plan 7.")
    assert _row(ws)["changed"] == 1


def test_a_kill_after_the_close_leaves_a_journal_that_changes_nothing(ws: str) -> None:  # noqa: F811
    from test_undo_journal_crash_points import CHILD as POINTS

    pid, _new_id = _stage(ws, OLD, "alpha")
    child = subprocess.run([sys.executable, POINTS, ws, "scope_closed", pid, "apply"], env=_env(), capture_output=True, timeout=120)
    assert child.returncode == 17 and len(undo_journal.pending(ws)) == 1
    _agrees(ws)
    assert wal_replay(ws)[0] and undo_journal.pending(ws) == []
    _agrees(ws)


def test_an_apply_that_ends_well_leaves_no_journal(ws: str) -> None:  # noqa: F811
    pid, _new_id = _stage(ws, OLD, "alpha")
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(ws, pid)
    assert ok and "still pending" not in message and undo_journal.pending(ws) == []


def test_a_write_after_the_kill_is_not_taken_back_by_the_record(ws: str) -> None:  # noqa: F811
    from write_class.harness import door

    _pid, _new_id = _killed(ws, "apply")
    assert door((ws, "cas", OLD, "later-write"))["ack"]
    assert wal_replay(ws)[0]
    _agrees(ws)
