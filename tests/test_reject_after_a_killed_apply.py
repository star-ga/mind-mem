# Copyright 2026 STARGA, Inc.
"""A proposal whose apply was killed can be rejected or approved again, and its half-landed records do not stay.

A child process approves a supersede and ends at a named fault point. The next
step of the operator settles the journal of the dead apply first: a rejection
leaves the old decision active and no trace of the new one, a second approval
lands the proposal once. A journal that cannot be settled refuses the
rejection, so "rejected" is never said of a text that is still served. The
Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
from typing import Any

import pytest
from test_apply_rollback_rows import _stage
from test_undo_journal_crash_points import CHILD, _env
from write_class.harness import RECORDS, make_workspace

from mind_mem import undo_journal
from mind_mem.apply_engine import apply_proposal, find_proposal
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
OLD = RECORDS[0]
REASON = "the text of this proposal is wrong"
POINTS = [("markdown", p) for p in ("after_replace", "between_ops", "post_checks")]
POINTS += [("postgres", p) for p in ("after_row_write", "between_ops", "post_checks")]


@pytest.fixture
def ws(request: pytest.FixtureRequest, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    backend = request.param
    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = make_workspace(str(tmp_path), backend, 91, _DSN)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _killed_apply(ws: str, point: str) -> tuple[str, str]:
    """Stage a supersede of :data:`OLD` and end its apply at *point*; returns the proposal id and the new decision id."""
    pid, new_id = _stage(ws, OLD, "alpha")
    child = subprocess.run(
        [sys.executable, CHILD, ws, point, pid, "apply"], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120
    )
    assert child.returncode == 17, f"the child never reached {point}: rc={child.returncode} {child.stderr[-2000:]}"
    assert undo_journal.pending(ws), "positive control: the dead apply left no journal"
    return pid, new_id


def _reject(pid: str) -> dict[str, Any]:
    from mind_mem.mcp.tools.governance import reject_proposal

    return dict(json.loads(reject_proposal(pid, REASON)))


def _status(ws: str, bid: str) -> str | None:
    block = get_block_store(ws).get_by_id(bid)
    return None if block is None else str(block.get("Status"))


def _proposal_status(ws: str, pid: str) -> str:
    return str((find_proposal(ws, pid)[0] or {}).get("Status"))


@pytest.mark.parametrize("ws,point", POINTS, indirect=["ws"])
def test_a_rejection_after_a_killed_apply_leaves_no_text_of_the_proposal(ws: str, point: str) -> None:
    pid, new_id = _killed_apply(ws, point)
    if point == "between_ops":
        assert _status(ws, new_id) == "active", "positive control: the killed apply landed nothing"
    reply = _reject(pid)
    assert (_status(ws, new_id), _status(ws, OLD)) == (None, "active")
    assert reply.get("status") == "rejected" and _proposal_status(ws, pid) == "rejected"
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws,point", POINTS, indirect=["ws"])
def test_a_second_approval_after_a_killed_apply_lands_the_proposal_once(ws: str, point: str) -> None:
    pid, new_id = _killed_apply(ws, point)
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(ws, pid)
    assert ok, message
    assert (_status(ws, new_id), _status(ws, OLD), _proposal_status(ws, pid)) == ("active", "superseded", "applied")
    assert undo_journal.pending(ws) == []


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_proposal_whose_apply_passed_its_commit_point_is_not_rejected(ws: str) -> None:
    pid, new_id = _killed_apply(ws, "after_status")
    reply = _reject(pid)
    assert "error" in reply and reply["current_status"] == "applied"
    assert _status(ws, new_id) == "active"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_journal_that_cannot_be_settled_refuses_the_rejection(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_undo
    from mind_mem.record_undo import UndoWindowBusy

    pid, _new_id = _killed_apply(ws, "between_ops")

    def busy(*_args: Any, **_kwargs: Any) -> Any:
        raise UndoWindowBusy("planted: the corpus lock is not free")

    monkeypatch.setattr(apply_undo, "undo_records", busy)
    reply = _reject(pid)
    assert reply.get("status") == "unchanged" and "wal-status" in reply["error"], reply
    assert _proposal_status(ws, pid) == "staged"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_rejection_waits_for_a_running_apply(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """While an apply holds its lock the rejection changes nothing, and it is refused when the lock does not come free."""
    from mind_mem import apply_state
    from mind_mem.apply_engine import _get_workspace_lock_path
    from mind_mem.mind_filelock import FileLock

    pid, _new_id = _stage(ws, OLD, "alpha")
    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 0.5)
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with FileLock(_get_workspace_lock_path(os.path.realpath(ws))):
            held.set()
            done.wait(60)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(30)
    try:
        reply = _reject(pid)
        assert reply.get("status") == "unchanged" and _proposal_status(ws, pid) == "staged", reply
    finally:
        done.set()
        holder.join(30)
    assert _reject(pid).get("status") == "rejected"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_reply_names_a_record_that_the_undo_kept(ws: str) -> None:
    from write_class.harness import door

    pid, new_id = _killed_apply(ws, "between_ops")
    assert door((ws, "cas", new_id, "later-write"))["ack"]
    reply = _reject(pid)
    assert new_id in str(reply.get("settled")), reply
    assert reply.get("status") == "unchanged" and new_id in reply["error"], reply  # its text is still served


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_server_start_settles_a_killed_apply(ws: str) -> None:
    from mind_mem.apply_settle import settle_at_start

    _pid, new_id = _killed_apply(ws, "between_ops")
    settle_at_start(ws)
    assert (_status(ws, new_id), _status(ws, OLD)) == (None, "active")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_text_that_stays_active_is_never_called_rejected(ws: str) -> None:
    """The write ids and the journal of the dead apply are gone: nothing can undo it, and its text is served."""
    import shutil

    pid, new_id = _killed_apply(ws, "between_ops")
    shutil.rmtree(os.path.join(ws, ".mind-mem-wal"))
    reply = _reject(pid)
    assert reply.get("status") == "unchanged" and new_id in reply["error"], reply
    assert _proposal_status(ws, pid) == "staged" and _status(ws, new_id) == "active"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_unreadable_journal_refuses_the_rejection(ws: str) -> None:
    pid, _new_id = _stage(ws, OLD, "alpha")
    folder = os.path.join(ws, ".mind-mem-wal")
    os.makedirs(folder, exist_ok=True)
    damaged = os.path.join(folder, "20260101-000000" + undo_journal.SUFFIX)
    with open(damaged, "w", encoding="utf-8") as handle:
        handle.write("no journal\n")
    reply = _reject(pid)
    assert reply.get("status") == "unchanged" and "unreadable" in reply["error"] and "wal-status" in reply["error"], reply
    os.remove(damaged)
    assert _reject(pid).get("status") == "rejected"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_command_line_names_what_the_undo_kept(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    from write_class.harness import door

    from mind_mem.mm_cli import main

    pid, new_id = _killed_apply(ws, "between_ops")
    assert door((ws, "cas", new_id, "later-write"))["ack"]
    capsys.readouterr()
    main(["review", "--reject", pid, "--reason", REASON])
    said = capsys.readouterr()
    assert new_id in said.out + said.err, said


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_id_that_another_record_holds_does_not_lock_the_proposal(ws: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{new_id}]\nDate: 2026-12-26\nStatus: active\nStatement: a record of another session\n")
    reply = _reject(pid)
    assert reply.get("status") == "rejected" and new_id in str(reply.get("settled")), reply
