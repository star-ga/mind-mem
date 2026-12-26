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
def test_the_command_line_names_what_stays(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem.mm_cli import main

    pid, new_id = _stage(ws, OLD, "alpha")
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{new_id}]\nDate: 2026-12-26\nStatus: active\nStatement: a record of another session\n")
    capsys.readouterr()
    main(["review", "--reject", pid, "--reason", REASON])
    said = capsys.readouterr().out
    assert _proposal_status(ws, pid) == "rejected" and f"{new_id} stays active" in said, said


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_killed_apply_is_undone_when_the_intelligence_folder_is_a_link(ws: str, tmp_path: Any) -> None:
    volume = tmp_path / "volume"
    os.rename(os.path.join(ws, "intelligence"), volume)
    os.symlink(volume, os.path.join(ws, "intelligence"))
    pid, new_id = _killed_apply(ws, "between_ops")
    assert _status(ws, new_id) == "active", "positive control: the dead apply left its text"
    assert _reject(pid).get("status") == "rejected"
    assert (_status(ws, OLD), _status(ws, new_id), undo_journal.pending(ws)) == ("active", None, [])


@pytest.mark.parametrize("ws", ["markdown", "postgres"], indirect=True)
def test_an_apply_that_was_killed_after_its_commit_can_be_rolled_back(ws: str) -> None:
    from mind_mem import apply_engine
    from mind_mem.apply_settle import settle_at_start
    from mind_mem.approval_identity import approving_as, local_operator

    pid, new_id = _killed_apply(ws, "after_status")
    settle_at_start(ws)
    assert (_status(ws, new_id), _proposal_status(ws, pid), undo_journal.pending(ws)) == ("active", "applied", [])
    (stamp,) = os.listdir(os.path.join(ws, "intelligence", "applied"))
    with approving_as(local_operator()):
        assert apply_engine.rollback(ws, stamp, reason=REASON)
    assert (_status(ws, OLD), _status(ws, new_id), _proposal_status(ws, pid)) == ("active", None, "rolled_back")


VALUE = "the text of a changed field"


def _staged_change(ws: str, beside: str = "") -> str:
    """Stage a change of the Statement of :data:`OLD` in place, with the ops *beside* it; returns the proposal id."""
    import re

    from mind_mem import proposal_fingerprint

    pid, _new_id = _stage(ws, OLD, "alpha")
    path = find_proposal(ws, pid)[1]
    assert path
    with open(path, encoding="utf-8") as handle:
        head, _ops, tail = handle.read().partition("Ops:\n")
    op = f"- op: update_field\n  file: decisions/DECISIONS.md\n  target: {OLD}\n  field: Statement\n  value: {VALUE}\n{beside}"
    text = head + "Ops:\n" + op + tail[tail.index("\nFingerprint:") + 1 :]
    for again in (False, True):  # the second time with the fingerprint of the new op
        if again:
            print_of = proposal_fingerprint.compute(find_proposal(ws, pid)[0] or {})
            text = re.sub(r"(?m)^Fingerprint: .*$", f"Fingerprint: {print_of}", text)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return pid


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_changed_field_that_stays_is_never_called_rejected(ws: str) -> None:
    from mind_mem.live_changes import applied_and_not_undone, landed_changes

    pid = _staged_change(ws)
    proposal = find_proposal(ws, pid)[0] or {}
    store = get_block_store(ws)
    assert proposal["Ops"][0]["op"] == "update_field" and landed_changes(ws, store, proposal) == []
    child = subprocess.run(
        [sys.executable, CHILD, ws, "between_ops", pid, "apply"], env=_env(), capture_output=True, encoding="utf-8", timeout=120
    )
    assert child.returncode == 17, child.stderr[-2000:]
    import shutil

    shutil.rmtree(os.path.join(ws, ".mind-mem-wal"))
    assert landed_changes(ws, store, proposal) == [f"{OLD} (Statement)"] and applied_and_not_undone(ws, pid)
    reply = _reject(pid)
    assert reply.get("status") == "unchanged" and OLD in reply["error"] and "new proposal" in reply["error"], reply
    assert _proposal_status(ws, pid) == "staged"


@pytest.mark.parametrize("older", [False, True], ids=["this version", "a receipt that an older version left open"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_undone_apply_does_not_lock_its_proposal_by_a_value_that_was_there(ws: str, older: bool) -> None:
    """The second op sets the status that the record had already: after the undo that value is still there."""
    import glob

    from mind_mem.apply_settle import settle_at_start

    pid = _staged_change(ws, f"- op: set_status\n  file: decisions/DECISIONS.md\n  target: {OLD}\n  status: active\n")
    child = subprocess.run(
        [sys.executable, CHILD, ws, "between_ops", pid, "apply"], env=_env(), capture_output=True, encoding="utf-8", timeout=120
    )
    assert child.returncode == 17, child.stderr[-2000:]
    settle_at_start(ws)
    (receipt,) = glob.glob(os.path.join(ws, "intelligence", "applied", "*", "APPLY_RECEIPT.md"))
    with open(receipt, encoding="utf-8") as handle:
        text = handle.read()
    assert text.rstrip().endswith("Result: rolled_back")
    if older:
        with open(receipt, "w", encoding="utf-8") as handle:
            handle.write(text[: text.rindex("PostChecks:")])
    reply = _reject(pid)
    assert reply.get("status") == "rejected" and f"{OLD} (Status)" in str(reply.get("settled")), reply
    assert VALUE not in str(get_block_store(ws).get_by_id(OLD))


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_value_that_was_there_before_does_not_lock_the_proposal(ws: str) -> None:
    pid = _staged_change(ws)  # staged only: no apply of it ran
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    at = lines.index(f"[{OLD}]")
    statement = next(i for i in range(at, len(lines)) if lines[i].startswith("Statement:"))
    lines[statement] = f"Statement: {VALUE}"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    reply = _reject(pid)
    assert reply.get("status") == "rejected" and "no apply of it stands" in str(reply.get("settled")), reply


@pytest.mark.parametrize(
    ("op", "there"),
    [
        ({"op": "set_status", "status": "Superseded"}, True),
        ({"op": "set_status", "status": "active"}, False),
        ({"op": "append_list_item", "list": "Tags", "item": '"two"'}, True),
        ({"op": "append_list_item", "list": "Tags", "item": "three"}, False),
        ({"op": "update_field", "field": "Missing", "value": "None"}, False),
        ({"op": "replace_range", "file": "decisions/D.md", "patch": "Rationale: new\n  words"}, True),
        ({"op": "replace_range", "file": "decisions/D.md", "patch": "Rationale: other"}, False),
        ({"op": "replace_range", "file": "../outside.md", "patch": "Rationale: other"}, True),
    ],
)
def test_each_change_in_place_is_compared_with_the_record(tmp_path: Any, op: dict[str, Any], there: bool) -> None:
    from mind_mem.live_changes import landed_changes

    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "D.md").write_text("[D-1]\nStatus: superseded\nRationale: new words\n", encoding="utf-8")

    class Store:
        def get_by_id(self, _bid: str) -> dict[str, Any]:
            return {"_id": "D-1", "Status": "superseded", "Tags": ["one", "two"]}

    assert bool(landed_changes(str(tmp_path), Store(), {"Ops": [{**op, "target": "D-1"}]})) is there


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_an_id_that_another_record_holds_does_not_lock_the_proposal(ws: str) -> None:
    pid, new_id = _stage(ws, OLD, "alpha")
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{new_id}]\nDate: 2026-12-26\nStatus: active\nStatement: a record of another session\n")
    reply = _reject(pid)
    assert reply.get("status") == "rejected" and new_id in str(reply.get("settled")), reply
