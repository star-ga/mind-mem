# Copyright 2026 STARGA, Inc.
"""An apply or its undo that ends just before the receipt says so: the next settling step writes the receipt.

Without that line an apply that stands could not be rolled back, and an undone one looked like one in progress.
"""

from __future__ import annotations

import contextlib
import glob
import io
import os
import subprocess
import sys

import pytest
from test_apply_rollback_rows import _stage
from test_landed_text_is_verified import OLD, ws  # noqa: F401  (ws: a fixture)
from test_undo_journal_crash_points import CHILD, _env, _proposal_status

from mind_mem import apply_engine, undo_journal
from mind_mem.storage import get_block_store
from mind_mem.wal_resolve import wal_replay


def _results(path: str) -> tuple[str, list[str]]:
    """The snapshot folder of the one apply, and the ``Result:`` lines of its receipt."""
    (receipt,) = glob.glob(os.path.join(path, "intelligence", "applied", "*", "APPLY_RECEIPT.md"))
    with open(receipt, encoding="utf-8") as handle:
        return os.path.dirname(receipt), [line.strip() for line in handle if line.startswith("Result: ")]


def _killed(path: str, point: str, mode: str) -> tuple[str, str]:
    pid, new_id = _stage(path, OLD, "alpha")
    child = subprocess.run([sys.executable, CHILD, path, point, pid, mode], env=_env(), capture_output=True, encoding="utf-8", timeout=120)
    assert child.returncode == 17, f"the child never reached {point}: rc={child.returncode} {child.stderr[-2000:]}"
    assert _results(path)[1][-1] == "Result: in_progress", "positive control: the receipt was written before the end"
    return pid, new_id


def _last_apply(path: str) -> object:
    return apply_engine._load_intel_state(path).get("last_apply_ts")


def test_an_apply_that_stands_can_be_rolled_back_after_a_kill_before_its_receipt(ws: str) -> None:  # noqa: F811
    before = _last_apply(ws)
    pid, new_id = _killed(ws, "apply_receipt", "apply")
    assert wal_replay(ws)[0] and undo_journal.pending(ws) == []
    snap, results = _results(ws)
    assert results[-1] == "Result: applied" and _proposal_status(ws, pid) == "applied"
    assert _last_apply(ws) not in (None, before), "the pause between two applies does not know this apply"
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, os.path.basename(snap), reason="test of a rollback after a kill")
    assert get_block_store(ws).get_by_id(new_id) is None and _proposal_status(ws, pid) == "rolled_back"


def test_an_undone_apply_says_so_after_a_kill_before_its_receipt(ws: str) -> None:  # noqa: F811
    _pid, new_id = _killed(ws, "undo_receipt", "undo")
    assert get_block_store(ws).get_by_id(new_id) is None, "positive control: the undo ran"
    assert wal_replay(ws)[0] and undo_journal.pending(ws) == []
    assert _results(ws)[1][-1] == "Result: rolled_back"


def test_a_receipt_that_cannot_be_written_is_written_by_the_next_step(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid, _new_id = _stage(ws, OLD, "alpha")
    real = apply_engine.update_receipt

    def full(path: str, report: list[str], delta: dict, result: str, *more: object) -> None:
        if result == "applied":
            raise OSError(28, "No space left on device")
        real(path, report, delta, result, *more)

    with monkeypatch.context() as patch, contextlib.redirect_stdout(io.StringIO()):
        patch.setattr(apply_engine, "update_receipt", full)
        with pytest.raises(OSError, match="No space left"):
            apply_engine.apply_proposal(ws, pid)
    assert _proposal_status(ws, pid) == "applied" and _results(ws)[1][-1] == "Result: in_progress"
    assert wal_replay(ws)[0] and undo_journal.pending(ws) == []
    assert _results(ws)[1][-1] == "Result: applied"
