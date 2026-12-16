# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A reply that names ``mm apply-undo`` names a command that settles the journal, at every door that writes such a reply.

A close that raises before its status line leaves the journal ``running``. The operator runs the command the reply
names: it must settle that journal (or say why it cannot), never answer "no pending undo" while a journal of the
snapshot is pending. One test per door, one for each journal status, one for each refusal the command can give.
Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import os
import re

import pytest
from test_apply_rollback_rows import _propose_mode, _seed
from test_undo_door_results import _beliefs
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _status, _undo_window_held, ws  # noqa: F401  (ws is a fixture)
from test_undo_report_truth import _post_check_fails
from test_wal_replay_per_record import OP, OTHER, SNAP, _door, _get
from test_wal_replay_per_record import _crashed_apply as _crash

from mind_mem import apply_engine, apply_undo, proposal_status, record_undo, undo_journal, wal_resolve, write_ahead_log
from mind_mem.apply_undo import RestoreRefused
from mind_mem.init_workspace import init


@pytest.fixture
def replay_ws(tmp_path, monkeypatch) -> str:
    """A Markdown workspace with two decisions and an empty snapshot folder for a crashed apply (as ``test_wal_replay_per_record``)."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    _seed(path, [(OP, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
    os.makedirs(os.path.join(path, "intelligence", "applied", SNAP))
    return path


def _crashed_apply(ws: str, rationale: str) -> str:
    """The crashed apply of the replay tests, with the receipt its op wrote first; returns its proposal source."""
    source = _crash(ws, rationale)
    receipt = os.path.join(ws, "intelligence", "applied", SNAP, "APPLY_RECEIPT.md")
    with open(receipt, "w", encoding="utf-8") as handle:
        handle.write(f"[AR-{SNAP}]\nProposal: P\nResult: in_progress\nSnapshot: {SNAP}\n")
    return source


_NAMED = re.compile(r"mm apply-undo (\S+) ([^\s`;]+)")


def _once(real, when):
    """*real*, raising ``OSError`` on its first call for which ``when(*args)`` holds."""
    raised: list[int] = []

    def flaky(*args, **kwargs):
        if not raised and when(*args):
            raised.append(1)
            raise OSError("planted: the write failed")
        return real(*args, **kwargs)

    flaky.raised = raised  # type: ignore[attr-defined]
    return flaky


def _statuses(ws: str) -> list[str]:
    return [undo_journal.load(path).status for path in undo_journal.pending(ws)]  # type: ignore[union-attr]


def _run_named(reply: str) -> tuple[bool, str, str, str]:
    """Run the ``mm apply-undo`` the reply names: ``(ok, message, workspace, snapshot)``."""
    found = _NAMED.search(reply)
    assert found, reply
    where, snap = found.groups()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ok, message = wal_resolve.apply_undo(where, snap)
    return ok, message, where, snap


def _settled(ok: bool, message: str, ws: str, snap: str) -> None:
    assert ok and "no pending undo" not in message, message
    assert undo_journal.pending(ws) == [], "the command left a journal pending"
    assert os.path.isfile(os.path.join(ws, "intelligence", "applied", snap, undo_journal.SEALED)), "the journal was not sealed"


def _failed_apply(ws: str, monkeypatch, close_fails, checks=None) -> tuple[str, str]:
    """A failed apply (post-check) whose ``set_status`` raises once for the status *close_fails*; returns ``(id, reply)``."""
    pid = _stage(ws)
    flaky = _once(undo_journal.set_status, lambda _path, status, **_extra: status == close_fails)
    monkeypatch.setattr(undo_journal, "set_status", flaky)
    monkeypatch.setattr(apply_engine, "check_preconditions", checks or _post_check_fails(lambda: None))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    assert not ok and flaky.raised, "positive control: the close did not raise: " + reply
    assert _statuses(ws) == ["running"], "positive control: the journal is not running"
    return pid, reply


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_failure_whose_close_raised_is_settled_by_the_command_its_reply_names(ws, monkeypatch) -> None:
    seen = _beliefs(monkeypatch)
    pid, reply = _failed_apply(ws, monkeypatch, "undone")
    assert "mm apply-undo" in reply and _status(ws, pid) == "rolled_back" and seen == ["rollback"], (reply, seen)
    ok, message, where, snap = _run_named(reply)
    _settled(ok, message, where, snap)
    assert _status(ws, pid) == "rolled_back" and seen == ["rollback"], "the belief is written once"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_op_failure_whose_close_raised_is_settled_by_the_command_its_reply_names(ws, monkeypatch) -> None:
    pid, calls, real = _stage(ws), [], apply_engine.execute_op

    def second_op_fails(ws_, op, store=None):
        calls.append(op)
        return real(ws_, op, store=store) if len(calls) == 1 else (False, "planted: the op failed")

    monkeypatch.setattr(apply_engine, "execute_op", second_op_fails)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    flaky = _once(undo_journal.set_status, lambda _path, status, **_extra: status == "undone")
    monkeypatch.setattr(undo_journal, "set_status", flaky)
    with contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    assert not ok and flaky.raised and _statuses(ws) == ["running"], reply
    ok, message, where, snap = _run_named(reply)
    _settled(ok, message, where, snap)
    assert _status(ws, pid) == "staged", "an op failure never wrote a status; the settle does not invent one"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_busy_undo_that_could_not_mark_its_journal_pending_is_settled_and_the_proposal_is_rolled_back(ws, monkeypatch) -> None:
    seen = _beliefs(monkeypatch)
    pid, stack = _stage(ws), contextlib.ExitStack()
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    flaky = _once(undo_journal.set_status, lambda _path, status, **_extra: status == "undo_pending")
    monkeypatch.setattr(undo_journal, "set_status", flaky)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: stack.enter_context(_undo_window_held(ws))))
    with stack, contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)  # before: the raise left the apply, with no reply at all
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 30.0)
    assert not ok and flaky.raised and "undo did NOT run" in reply, reply
    assert "marking its undo journal pending failed" in reply and _statuses(ws) == ["running"], reply
    assert _status(ws, pid) == "deferred" and seen == []
    ok, message, where, snap = _run_named(reply)
    _settled(ok, message, where, snap)
    assert _status(ws, pid) == "rolled_back" and seen == ["rollback"], "a deferred proposal is rolled back once, as by the retry"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_lost_status_that_could_not_mark_its_journal_pending_names_what_the_command_closes(ws, monkeypatch) -> None:
    pid = _stage(ws)
    flaky = _once(undo_journal.set_status, lambda _path, status, **_extra: status == "undo_pending")
    monkeypatch.setattr(undo_journal, "set_status", flaky)
    monkeypatch.setattr(proposal_status, "_mark_proposal_status", lambda *_a, **_k: False)
    monkeypatch.setattr(apply_engine, "check_preconditions", _post_check_fails(lambda: None))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    assert not ok and flaky.raised and "not written" in reply and "marking its undo journal pending failed" in reply, reply
    assert "stays open until" in reply and "completes it" not in reply, reply  # the status stays as it reads: the reply says so
    ok, message, where, snap = _run_named(reply)
    _settled(ok, message, where, snap)


def test_a_replay_whose_close_raised_is_settled_by_the_command_its_stderr_names(replay_ws, monkeypatch, capsys) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    flaky = _once(apply_undo._close, lambda *_args, **_extra: True)
    monkeypatch.setattr(apply_undo, "_close", flaky)
    write_ahead_log.replay_reported(replay_ws)
    err = capsys.readouterr().err
    assert flaky.raised and "mm apply-undo" in err and _statuses(replay_ws) == ["running"], err
    ok, message, where, snap = _run_named(err)
    _settled(ok, message, where, snap)
    assert _get(replay_ws, OP)["Rationale"] != "the crashed op's text", "the settle undid the apply"


def test_restore_snapshot_settles_a_journal_the_replay_left_running(replay_ws, monkeypatch) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    monkeypatch.setattr(apply_undo, "_close", _once(apply_undo._close, lambda *_args, **_extra: True))
    with contextlib.redirect_stderr(io.StringIO()):
        write_ahead_log.replay_reported(replay_ws)
    assert _statuses(replay_ws) == ["running"]
    snap_dir = os.path.join(replay_ws, "intelligence", "applied", SNAP)
    with contextlib.redirect_stdout(io.StringIO()):
        apply_engine.restore_snapshot(replay_ws, snap_dir)  # before: RestoreRefused "no pending undo"
    assert undo_journal.pending(replay_ws) == []


@pytest.mark.parametrize("status", ["running", "undo_pending", "undone", "committed"])
def test_no_pending_undo_is_never_said_while_a_journal_of_the_snapshot_is_pending(replay_ws, status) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    if status != "running":
        undo_journal.set_status(path, status)
    with contextlib.redirect_stderr(io.StringIO()):
        ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert "no pending undo" not in message, message
    assert undo_journal.pending(replay_ws) == [] or not ok, "an ok result left the journal pending"


def test_a_committed_journal_is_closed_and_nothing_is_undone(replay_ws) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    undo_journal.set_status(path, "committed")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "committed" in message and "nothing was undone" in message, message
    assert undo_journal.pending(replay_ws) == []
    assert _get(replay_ws, OP)["Rationale"] == "the crashed op's text", "a committed apply is never undone by apply-undo"


def test_a_running_journal_whose_proposal_says_applied_is_closed_as_committed(replay_ws) -> None:
    source = _crashed_apply(replay_ws, "the crashed op's text")
    pid = undo_journal.load(undo_journal.pending(replay_ws)[0]).header["proposal_id"]  # type: ignore[union-attr]
    assert proposal_status._mark_proposal_status(source, pid, "applied")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "committed" in message and "nothing was undone" in message, message
    assert undo_journal.pending(replay_ws) == []
    assert _get(replay_ws, OP)["Rationale"] == "the crashed op's text"


def test_a_running_journal_whose_commit_point_cannot_be_read_is_kept_and_named(replay_ws) -> None:
    source = _crashed_apply(replay_ws, "the crashed op's text")
    os.replace(source, source + ".away")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "no pending undo" not in message and "commit point" in message, message
    assert _statuses(replay_ws) == ["running"], "the journal stays pending, named"
    assert _get(replay_ws, OP)["Rationale"] == "the crashed op's text", "nothing was undone on a guess"


def test_an_unreadable_journal_of_the_snapshot_is_named_not_denied(replay_ws) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    renamed = os.path.join(os.path.dirname(path), f"apply-1-{SNAP}{undo_journal.SUFFIX}")
    with open(renamed, "w", encoding="utf-8") as handle:
        handle.write("not a journal\n")
    os.remove(path)
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "unreadable" in message and "no pending undo" not in message, message
    with pytest.raises(RestoreRefused, match="unreadable"):
        apply_undo.restore_snapshot_journal(replay_ws, os.path.join(replay_ws, "intelligence", "applied", SNAP))


def test_no_pending_undo_is_said_when_no_journal_of_the_snapshot_exists(replay_ws) -> None:
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)  # positive control for the wording above
    assert not ok and message == f"no pending undo for snapshot {SNAP}"


def test_a_running_journal_whose_receipt_is_gone_closes_and_reports_the_failure(replay_ws) -> None:
    _crash(replay_ws, "the crashed op's text")  # no receipt: an op ran after its receipt was written, so it is gone
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "receipt" in message and "missing" in message, message
    assert undo_journal.pending(replay_ws) == [], "no retry can write a receipt that is gone: the journal closes"
    assert _get(replay_ws, OP)["Rationale"] != "the crashed op's text", "the undo ran"


def test_a_journal_a_crashed_keep_live_resolve_left_is_named_with_its_status(replay_ws) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    undo_journal.set_status(path, "resolved_keep_live")  # wal-resolve --keep-live died between this line and its move
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok and "resolved_keep_live" in message and "no pending undo" not in message, message
    assert undo_journal.pending(replay_ws) == [path], "nothing was settled on a status the retry does not know"
    assert _get(replay_ws, OP)["Rationale"] == "the crashed op's text"


def test_a_settled_running_journal_names_the_record_a_door_wrote_after_the_crash(replay_ws) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    _door(replay_ws, {**_get(replay_ws, OP), "Rationale": "a door's rewrite after the crash"})
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert ok and f"undo of {SNAP} done" in message and f"kept, because another writer wrote them: {OP}" in message, message
    assert _get(replay_ws, OP)["Rationale"] == "a door's rewrite after the crash", "the door's write is not undone"


def _receipt_text(ws: str) -> str:
    with open(os.path.join(ws, "intelligence", "applied", SNAP, "APPLY_RECEIPT.md"), encoding="utf-8") as handle:
        return handle.read()


def test_a_settled_running_journal_adds_one_undo_line_and_no_status_failure_to_its_receipt(replay_ws) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    receipt = _receipt_text(replay_ws)
    assert ok and receipt.count("UNDO COMPLETED (crashed apply undone by replay): ") == 1, receipt
    assert "PROPOSAL STATUS NOT WRITTEN" not in receipt, receipt


def test_the_reply_for_a_gone_receipt_names_it_alone_when_the_proposal_is_on_file(replay_ws) -> None:
    _crash(replay_ws, "the crashed op's text")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    receipt = os.path.join(replay_ws, "intelligence", "applied", SNAP, "APPLY_RECEIPT.md")
    gone = f"its receipt {receipt} is missing, so no undo record was appended"
    assert (ok, message) == (False, f"the undo of {SNAP} ran and its journal is closed, but {gone}")


def test_the_reply_for_a_gone_receipt_names_a_proposal_that_is_not_on_file_first(replay_ws) -> None:
    source = _crash(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    undo_journal.set_status(path, "undo_pending")  # a failed apply: the retry writes its proposal status
    os.replace(source, source + ".away")
    ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    assert not ok, message
    receipt = os.path.join(replay_ws, "intelligence", "applied", SNAP, "APPLY_RECEIPT.md")
    gone = f"its receipt {receipt} is missing, so no undo record was appended"
    pid = message.split("proposal ", 1)[1].split(" ", 1)[0]
    lost = f"proposal {pid} was not found, so its status rolled_back was not written"
    assert message.endswith(f"and its journal is closed, but {lost}; {gone}"), message


def test_an_unreadable_proposal_file_never_keeps_a_proposal_on_file_from_its_status(replay_ws) -> None:
    source = _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    pid = str(undo_journal.load(path).header["proposal_id"])  # type: ignore[union-attr]
    undo_journal.set_status(path, "undo_pending")  # a failed apply: the retry writes its proposal status
    other = next(os.path.join(replay_ws, n) for n in apply_engine.PROPOSED_FILES if os.path.join(replay_ws, n) != source)
    os.makedirs(os.path.dirname(other), exist_ok=True)
    with open(other, "w", encoding="utf-8") as handle:
        handle.write("[T-1]\nProposalId: T-1\n")
    os.chmod(other, 0)  # another proposal file that cannot be opened
    try:
        ok, message = wal_resolve.apply_undo(replay_ws, SNAP)
    finally:
        os.chmod(other, 0o600)
    assert ok, message
    assert _status(replay_ws, pid) == "rolled_back" and undo_journal.pending(replay_ws) == []


def test_the_proposal_of_a_rollback_is_taken_from_the_first_journal_that_names_one(replay_ws, tmp_path) -> None:
    from mind_mem import rollback_finish

    _crashed_apply(replay_ws, "the crashed op's text")
    (good,) = undo_journal.pending(replay_ws)
    broken = str(tmp_path / "broken.undo.jsonl")
    with open(broken, "w", encoding="utf-8") as handle:
        handle.write("not a journal\n")
    nameless = str(tmp_path / "nameless.undo.jsonl")
    with open(nameless, "w", encoding="utf-8") as handle:
        handle.write('{"k": "head", "snap_id": "S"}\n')
    named = str(undo_journal.load(good).header["proposal_id"])  # type: ignore[union-attr]
    assert rollback_finish._journal_proposal([str(tmp_path / "gone.undo.jsonl"), broken, nameless, good]) == named
    assert rollback_finish._journal_proposal([broken, nameless]) == ""
