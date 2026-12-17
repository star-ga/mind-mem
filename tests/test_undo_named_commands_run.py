# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Every ``mm`` command an operator reply names is RUN, in the state the reply describes, and does what the reply says.

A reply names a command with its arguments in backticks. These tests parse that command out of the reply, run it as
the ``mm`` verb parses it, and check the journal is settled (or, for a refusal, that the journal is still pending and
the reply named the commands that settle it). A reply that names the wrong workspace, snapshot or journal fails here.
Also pinned: the receipt label of an undo that completes a failed apply whose close raised, at the three doors
(post-check, op, proposal status). Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shlex

import pytest
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_names_working_command import (
    SNAP,
    _crashed_apply,
    _failed_apply,
    _once,
    _statuses,
    replay_ws,  # noqa: F401  (a fixture)
)

from mind_mem import apply_engine, undo_journal, wal_resolve

_COMMAND = re.compile(r"`mm (wal-replay|wal-status|wal-resolve|apply-undo) ([^`]*)`")


def _commands(reply: str) -> list[tuple[str, list[str]]]:
    return [(verb, shlex.split(args)) for verb, args in _COMMAND.findall(reply)]


def _mm(verb: str, args: list[str]) -> tuple[int, str]:
    """Run ``mm <verb> <args>`` as its parser reads it: ``(exit status, stdout)``."""
    parser = argparse.ArgumentParser()
    wal_resolve.add_commands(parser.add_subparsers(dest="command"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            wal_resolve.run_command(parser.parse_args([verb, *args]))
        except SystemExit as exc:
            return int(exc.code or 0), out.getvalue()
    return 0, out.getvalue()


def _named(reply: str, verb: str) -> list[str]:
    found = [args for name, args in _commands(reply) if name == verb]
    assert found, f"the reply names no `mm {verb}`: {reply}"
    return found[0]


def _settled(ws: str, code: int, out: str) -> None:
    assert code == 0 and "no pending undo" not in out, out
    assert undo_journal.pending(ws) == [], f"the named command left a journal pending: {out}"


@pytest.mark.parametrize("verb", ["apply-undo", "wal-replay", "wal-resolve"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_each_command_a_failed_apply_reply_names_settles_its_pending_journal(ws, monkeypatch, verb) -> None:
    _pid, reply = _failed_apply(ws, monkeypatch, "undone")  # the close raised: the journal stays running
    args = _named(reply, verb)
    assert os.path.realpath(args[0]) == os.path.realpath(ws), f"`mm {verb}` names another workspace: {args}"
    code, out = _mm(verb, args)
    _settled(ws, code, out)


@pytest.mark.parametrize("verb", ["apply-undo", "wal-resolve"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_each_command_mm_record_integrity_names_for_a_pending_journal_settles_it(ws, monkeypatch, verb) -> None:
    from operator_cli import mm

    _failed_apply(ws, monkeypatch, "undone")
    (path,) = undo_journal.pending(ws)
    run = mm("record-integrity", ws)
    pending = [line for line in run.out.splitlines() if "pending" in line]
    assert run.code == 1 and len(pending) == 1 and pending[0].startswith(f"  pending: {os.path.basename(path)}: "), run
    code, out = _mm(verb, _named(pending[0], verb))
    _settled(ws, code, out)


def test_the_wal_status_an_unreadable_journal_reply_names_lists_that_journal(replay_ws, monkeypatch) -> None:
    _crashed_apply(replay_ws, "the crashed op's text")
    (path,) = undo_journal.pending(replay_ws)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    code, reply = _mm("apply-undo", [replay_ws, SNAP])
    assert code == 1 and "unreadable" in reply, reply
    code, out = _mm("wal-status", _named(reply, "wal-status"))
    rows = json.loads(out)
    assert code == 0 and [(row["entry"], row["status"]) for row in rows] == [(os.path.basename(path), "unreadable")], out


@pytest.mark.parametrize("verb", ["wal-resolve", "apply-undo"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_keep_live_with_restore_on_a_journal_is_refused_and_names_the_commands_that_settle_it(ws, monkeypatch, verb) -> None:
    _failed_apply(ws, monkeypatch, "undone")
    (path,) = undo_journal.pending(ws)
    code, reply = _mm("wal-resolve", [ws, os.path.basename(path), "--keep-live", "--restore", "D-1=abc"])
    assert code == 1 and undo_journal.pending(ws) == [path], "a --restore on a journal closed it, or was accepted"
    code, out = _mm(verb, _named(reply, verb))
    _settled(ws, code, out)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_wal_resolve_of_a_journal_without_keep_live_names_the_commands_that_settle_it(ws, monkeypatch) -> None:
    _failed_apply(ws, monkeypatch, "undone")
    (path,) = undo_journal.pending(ws)
    code, reply = _mm("wal-resolve", [ws, os.path.basename(path)])
    assert code == 1 and "--keep-live" in reply and undo_journal.pending(ws) == [path], reply
    code, out = _mm("wal-resolve", _named(reply, "wal-resolve"))
    _settled(ws, code, out)


def _label(ws: str) -> str:
    """The ``UNDO COMPLETED (...)`` label the settle wrote into the receipt of the one snapshot."""
    snap = sorted(os.listdir(os.path.join(ws, "intelligence", "applied")))[-1]
    (line,) = [ln for ln in _receipt(ws, snap).splitlines() if ln.startswith("- UNDO COMPLETED (")]
    return line


def _settle_by_command(ws: str, reply: str) -> None:
    code, out = _mm("apply-undo", _named(reply, "apply-undo"))
    _settled(ws, code, out)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_post_check_failure_whose_close_raised_is_labelled_a_failed_apply_undone_by_retry(ws, monkeypatch) -> None:
    _pid, reply = _failed_apply(ws, monkeypatch, "undone")
    _settle_by_command(ws, reply)
    assert _label(ws) == "- UNDO COMPLETED (failed apply undone by retry): 0 record(s)", _label(ws)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_op_failure_whose_close_raised_is_labelled_a_failed_apply_not_a_crash(ws, monkeypatch) -> None:
    pid, calls, real = _stage(ws), [], apply_engine.execute_op

    def second_op_fails(ws_, op, store=None):
        calls.append(op)
        return real(ws_, op, store=store) if len(calls) == 1 else (False, "planted: the op failed")

    monkeypatch.setattr(apply_engine, "execute_op", second_op_fails)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    monkeypatch.setattr(undo_journal, "set_status", _once(undo_journal.set_status, lambda _p, status, **_e: status == "undone"))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    assert not ok and _statuses(ws) == ["running"], reply
    _settle_by_command(ws, reply)
    assert _label(ws) == "- UNDO COMPLETED (failed apply undone before its close raised): 0 record(s)", _label(ws)
    assert _status(ws, pid) == "staged"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_status_failure_whose_close_raised_is_labelled_a_failed_apply_not_a_crash(ws, monkeypatch) -> None:
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    monkeypatch.setattr(apply_engine, "_mark_proposal_status", lambda *_a, **_k: False)  # the applied status line is not written
    monkeypatch.setattr(undo_journal, "set_status", _once(undo_journal.set_status, lambda _p, status, **_e: status == "undone"))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    assert not ok and _statuses(ws) == ["running"], reply
    _settle_by_command(ws, reply)
    assert _label(ws) == "- UNDO COMPLETED (failed apply undone before its close raised): 0 record(s)", _label(ws)


def test_a_crashed_apply_settled_by_the_command_is_labelled_a_crash(replay_ws) -> None:
    """Control: no receipt word ``rolled_back`` was written, so the apply did die."""
    _crashed_apply(replay_ws, "the crashed op's text")
    code, out = _mm("apply-undo", [replay_ws, SNAP])
    _settled(replay_ws, code, out)
    assert _label(replay_ws).startswith("- UNDO COMPLETED (crashed apply undone by replay): "), _label(replay_ws)
