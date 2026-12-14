# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""One rule for a rollback or an undo whose proposal is not on file, at every door.

The records are put back and the receipt is written, but no proposal
status ``rolled_back`` can ever be written. Every door (the operator
rollback, ``mm apply-undo`` of a crashed rollback or of a failed apply, and
``mm wal-replay``) then:

* closes the journal (a retry can not write the status, so it never stays
  pending for ever),
* reports a failure that names the proposal (``False``, exit 1, no
  ``ROLLED BACK`` banner), once; the next replay finds nothing pending.

A journal and a receipt that name no proposal at all are the same case.
A proposal file that cannot be read is not: the status may be written
later, so the journal stays pending until a retry writes it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest
from test_undo_operator_steps import _busy_failed_apply, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _stopped_rollback
from test_undo_rollback_close import _committed, _rollback

from mind_mem import _fault_points, undo_journal, wal_resolve

PROPOSED = os.path.join("intelligence", "proposed", "DECISIONS_PROPOSED.md")


def _erase(ws: str, pid: str) -> None:
    """Take the proposal *pid* off file (every occurrence of its id is replaced)."""
    path = os.path.join(ws, PROPOSED)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert pid in text, "positive control: the proposal is not on file"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(pid, "P-20990101-000"))


def _sealed(ws: str, snap: str) -> str:
    return undo_journal.load_sealed(os.path.join(ws, "intelligence", "applied", snap))[0].status


def _quiet(call):
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
        result = call()
    return result, out.getvalue() + err.getvalue()


def _assert_settled_once(ws: str) -> None:
    assert undo_journal.pending(ws) == [], "the journal stays pending although no retry can write the status"
    (ok, reply), _text = _quiet(lambda: wal_resolve.wal_replay(ws))
    assert ok and "nothing is pending" in reply, reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_operator_rollback_of_a_proposal_that_is_not_on_file_fails_and_closes(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _fault_points.arm(lambda name: _erase(ws, pid) if name == "rollback_undone" else None)
    try:
        (ok, out), text = _quiet(lambda: _rollback(ws, snap))
    finally:
        _fault_points.arm(None)
    assert ok is False and "ROLLED BACK from" not in out, out[-1500:]
    assert f"proposal {pid} was not found" in text and "ROLLBACK INCOMPLETE" in out, text[-1500:]
    assert _receipt(ws, snap).count("RolledBack:") == 1 and _sealed(ws, snap) == "rolled_back"
    _assert_settled_once(ws)


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_retry_of_a_failed_apply_whose_proposal_is_not_on_file_fails_and_closes(ws, how, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    _erase(ws, pid)
    settle = (lambda: wal_resolve.apply_undo(ws, snap)) if how == "apply-undo" else (lambda: wal_resolve.wal_replay(ws))
    (ok, reply), _text = _quiet(settle)
    assert ok is False and f"proposal {pid} was not found" in reply, reply
    assert "PROPOSAL STATUS NOT WRITTEN" in _receipt(ws, snap) and "UNDO COMPLETED" in _receipt(ws, snap)
    _assert_settled_once(ws)


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_retry_of_a_crashed_rollback_whose_proposal_is_not_on_file_fails_and_closes(ws, how, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    _erase(ws, pid)
    settle = (lambda: wal_resolve.apply_undo(ws, snap)) if how == "apply-undo" else (lambda: wal_resolve.wal_replay(ws))
    (ok, reply), _text = _quiet(settle)
    assert ok is False and f"proposal {pid} was not found" in reply and "receipt is missing" not in reply, reply
    assert "stays pending" not in reply and "completed" in reply, "a closed journal is reported as pending: " + reply
    assert _receipt(ws, snap).count("RolledBack:") == 1 and _sealed(ws, snap) == "rolled_back"
    _assert_settled_once(ws)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_vanished_receipt_and_a_proposal_that_is_not_on_file_fail_and_close(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)

    def vanish(name: str) -> None:
        if name == "rollback_undone":
            os.remove(os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md"))
            _erase(ws, pid)

    _fault_points.arm(vanish)
    try:
        (ok, out), text = _quiet(lambda: _rollback(ws, snap))
    finally:
        _fault_points.arm(None)
    assert ok is False and "disappeared during the rollback" in out and f"proposal {pid} was not found" in text, text[-1500:]
    assert _sealed(ws, snap) == "rolled_back"
    _assert_settled_once(ws)


def _strip_proposal(ws: str, snap: str, *, receipt: bool, journal: bool) -> None:
    if journal:
        (path,) = undo_journal.pending(ws)
        with open(path, encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        lines[0] = {k: v for k, v in lines[0].items() if k not in ("proposal_id", "source_file")}
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(line) + "\n" for line in lines))
    if receipt:
        path = os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")
        with open(path, encoding="utf-8") as handle:
            text = "".join(line for line in handle if not line.startswith("Proposal:"))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_journal_and_receipt_name_no_proposal_fails_and_closes(ws, monkeypatch) -> None:
    """The 'names no proposal' branch of the rollback close: named, the journal closed, a failure."""
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    _strip_proposal(ws, snap, receipt=True, journal=True)
    (ok, reply), text = _quiet(lambda: wal_resolve.apply_undo(ws, snap))
    assert ok is False and "names no proposal" in reply and "names no proposal" in text, (reply, text[-1500:])
    assert _sealed(ws, snap) == "rolled_back" and _status(ws, pid) == "applied"
    _assert_settled_once(ws)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crashed_rollback_whose_receipt_names_no_proposal_takes_it_from_its_journal(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    _strip_proposal(ws, snap, receipt=True, journal=False)
    (ok, reply), _text = _quiet(lambda: wal_resolve.apply_undo(ws, snap))
    assert ok and _status(ws, pid) == "rolled_back", reply
    _assert_settled_once(ws)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_failed_apply_retry_whose_journal_names_no_proposal_fails_and_closes(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    _strip_proposal(ws, snap, receipt=False, journal=True)
    (ok, reply), text = _quiet(lambda: wal_resolve.apply_undo(ws, snap))
    assert ok is False and "names no proposal" in reply and "names no proposal" in text, (reply, text[-1500:])
    assert _status(ws, pid) == "deferred" and "PROPOSAL STATUS NOT WRITTEN" in _receipt(ws, snap)
    _assert_settled_once(ws)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a file with no read permission")
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_unreadable_proposal_file_keeps_the_journal_pending_until_a_retry_writes_the_status(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _stopped_rollback(ws, snap)
    path = os.path.join(ws, PROPOSED)
    os.chmod(path, 0)
    try:
        (ok, reply), _text = _quiet(lambda: wal_resolve.apply_undo(ws, snap))
    finally:
        os.chmod(path, 0o644)
    assert ok is False and "cannot be read" in reply and len(undo_journal.pending(ws)) == 1, reply
    (ok, reply), _text = _quiet(lambda: wal_resolve.apply_undo(ws, snap))
    assert ok and _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == [], reply
