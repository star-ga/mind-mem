# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Program text is not screened: crash recovery writes its line under a ``reject`` policy, and its journal closes.

The deferred line of a failed apply (P2) names the snapshot folder, the retry
(P1) writes fixed words, and the completion of a crashed rollback (P3) writes
fixed words and record ids. A snapshot id has 14 digits, and some ids pass the
``credit_card`` check: an operator who quotes one is refused under ``reject``
(the control), while the program line that names it is written.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
from datetime import datetime, timezone

import pytest
from _reason_screen_fixtures import CLEAN, applied, set_policy
from test_undo_journal_crash_points import _env
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem import _fault_points, apply_engine, undo_journal
from mind_mem.compliance.detectors import scan_text
from mind_mem.compliance.reason_screen import REFUSED, screen_reason

MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def _luhn_stamp() -> datetime:
    """The first second of 2026-12-05 12:34 whose ``YYYYMMDD-HHMMSS`` digits pass the Luhn check."""
    for second in range(60):
        stamp = datetime(2026, 12, 5, 12, 34, second, tzinfo=timezone.utc)
        if _luhn(stamp.strftime("%Y%m%d%H%M%S")):
            return stamp
    raise AssertionError("no Luhn-passing second in the minute")


def _mm(*argv: str) -> subprocess.CompletedProcess:
    code = "import sys; from mind_mem import mm_cli; sys.exit(mm_cli.main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", code, *argv], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120)


@MARKDOWN
def test_the_deferred_and_retry_lines_are_written_under_reject_and_the_journal_closes(ws, monkeypatch) -> None:
    stamp = _luhn_stamp()
    monkeypatch.setattr(apply_engine, "_utc_now", lambda: stamp)
    set_policy(ws, "reject", every_detector=True)
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    assert snap == stamp.strftime("%Y%m%d-%H%M%S")
    assert _status(ws, pid) == "deferred", "P2: the deferred line of a failed apply was not written"
    found = apply_engine.find_proposal(ws, pid)[0] or {}
    assert snap in str(found.get("Reason", "")), found.get("Reason")
    why = f"its failed apply's undo is pending; run mm apply-undo <workspace> {snap}"
    assert [f.detector for f in scan_text(why)] == ["credit_card"], "the snapshot id is not of card form"
    control = screen_reason(ws, why, target="rollback.reason")  # the seam R1 and J1 call
    assert control.refusal is not None and control.refusal.key == REFUSED, "control: the same words as an operator reason"
    retry = _mm("apply-undo", ws, snap)
    assert retry.returncode == 0 and f"undo of {snap} done" in retry.stdout, retry.stdout + retry.stderr[-1500:]
    assert _status(ws, pid) == "rolled_back", "P1: the retry line was not written"
    assert undo_journal.pending(ws) == []


@MARKDOWN
def test_a_crashed_rollback_completes_under_reject_and_its_journal_closes(ws, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)

    class Crash(Exception):
        pass

    def crash(point: str) -> None:
        if point == "rollback_undone":
            raise Crash(point)

    _fault_points.arm(crash)
    try:
        with pytest.raises(Crash), contextlib.redirect_stdout(io.StringIO()):
            apply_engine.rollback(ws, snap, reason=CLEAN)
    finally:
        _fault_points.arm(None)
    assert undo_journal.pending(ws), "the crashed rollback left no pending journal"
    set_policy(ws, "reject", every_detector=True)
    replay = _mm("wal-replay", ws)
    assert replay.returncode == 0, replay.stdout + replay.stderr[-1500:]
    assert _status(ws, pid) == "rolled_back", "P3: the completion line was not written"
    assert "operator rollback completed after a crash" in _receipt(ws, snap)
    assert undo_journal.pending(ws) == []
