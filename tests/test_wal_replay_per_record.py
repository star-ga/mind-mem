# Copyright 2026 STARGA, Inc.
"""A crash replay undoes a dead apply record by record from its journal; a 5.0.3 entry is never written back automatically.

Up to 5.0.3 a crash replay copied a pending entry's backup over its
whole target file, so a record another door wrote after the crash was gone.
Since 5.0.4 an apply journals each record's before-image at its first write
of it (``undo_journal``), and the replay (``WAL.replay``, under the apply
locks) undoes the dead apply only where a record still holds exactly what the
apply wrote, digest and write id. A pending per-op entry (5.0.3) closes only
when its file equals its copy; otherwise it stays pending, named, for
``wal-resolve`` (B25 residual).
"""

from __future__ import annotations

import json
import os
import threading

import pytest
from test_apply_rollback_rows import _propose_mode, _seed

from mind_mem import wal_resolve
from mind_mem.backup_restore import WAL
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.rollback_rows import _APPLY
from mind_mem.storage import get_block_store
from mind_mem.undo_journal import begin_op, end_op, open_journal

OP, OTHER = "D-20261201-001", "D-20261201-002"
SNAP = "20261204-010101"


@pytest.fixture
def ws(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    _seed(path, [(OP, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
    os.makedirs(os.path.join(path, "intelligence", "applied", SNAP))
    return path


def _door(path: str, block: dict) -> None:
    """Another door writes *block* (own thread, own admission: no part of any apply)."""

    def run() -> None:
        with get_gate(path).admit_proposal(proposal_id="OTHER", content="[]", actor="other-door"):
            get_block_store(path).write_block(block)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()


def _get(path: str, bid: str) -> dict:
    return get_block_store(path).get_by_id(bid)


def _crashed_apply(path: str, rationale: str) -> str:
    """An apply of a staged proposal rewrites OP (journaled), and the process dies before the commit point; returns its source."""
    from test_apply_rollback_rows import _stage

    from mind_mem.apply_engine import find_proposal

    pid, _new = _stage(path, OTHER, "crashed")
    source = find_proposal(path, pid)[1]
    token = _APPLY.set({"ws": path, "snap_id": SNAP, "proposal_id": pid, "source_file": source})
    try:
        open_journal(path, SNAP)
        begin_op(0)
        with get_gate(path).admit_proposal(proposal_id="CRASHED", content="[]", actor="apply_engine"):
            get_block_store(path).write_block({**_get(path, OP), "Rationale": rationale})
    finally:
        end_op()
        _APPLY.reset(token)
    return source


def test_a_journal_whose_commit_point_cannot_be_read_is_not_guessed(ws) -> None:
    """A missing proposal source keeps the journal pending and named; the replay undoes nothing until it can read it."""
    from mind_mem.record_integrity import _pending_writes

    source = _crashed_apply(ws, "the crashed op's text")
    os.replace(source, source + ".away")
    assert WAL(ws).replay() == 0
    assert _get(ws, OP)["Rationale"] == "the crashed op's text", "the replay guessed 'not applied' and undid the apply"
    assert [row["kind"] for row in _pending_writes(ws)] == ["undo_journal"]
    os.replace(source + ".away", source)
    assert WAL(ws).replay() == 1 and _pending_writes(ws) == []
    assert _get(ws, OP)["Rationale"] != "the crashed op's text"


def test_the_replay_puts_back_the_crashed_ops_record_and_keeps_every_other_door_write(ws) -> None:
    before = _get(ws, OP)
    _crashed_apply(ws, "the crashed op's text")
    _door(ws, {**_get(ws, OTHER), "Rationale": "written by another door after the crash"})
    assert WAL(ws).replay() == 1
    assert _get(ws, OP).get("Rationale") == before.get("Rationale")
    assert _get(ws, OTHER)["Rationale"] == "written by another door after the crash"
    assert os.path.isfile(os.path.join(ws, "intelligence", "applied", SNAP, "APPLIED_STATE.json")), "the journal was not sealed"


def test_a_record_of_the_crashed_op_rewritten_after_the_crash_is_kept(ws) -> None:
    _crashed_apply(ws, "the crashed op's text")
    _door(ws, {**_get(ws, OP), "Rationale": "a door's rewrite after the crash"})
    WAL(ws).replay()
    assert _get(ws, OP)["Rationale"] == "a door's rewrite after the crash"


def test_a_door_write_of_the_same_content_after_the_crash_is_kept(ws) -> None:
    """The write id tells a same-content write apart (the Markdown sidecar); the replay keeps it."""
    _crashed_apply(ws, "the crashed op's text")
    _door(ws, dict(_get(ws, OP)))  # same content, new write
    WAL(ws).replay()
    assert _get(ws, OP)["Rationale"] == "the crashed op's text"


def test_a_journal_past_its_commit_point_is_sealed_not_undone(ws) -> None:
    from test_apply_rollback_rows import _stage

    from mind_mem.apply_engine import _mark_proposal_status, find_proposal

    pid, _new = _stage(ws, OTHER, "charlie")
    _proposal, source = find_proposal(ws, pid)
    token = _APPLY.set({"ws": ws, "snap_id": SNAP, "proposal_id": pid, "source_file": source})
    try:
        open_journal(ws, SNAP)
        begin_op(0)
        with get_gate(ws).admit_proposal(proposal_id=pid, content="[]", actor="apply_engine"):
            get_block_store(ws).write_block({**_get(ws, OP), "Rationale": "applied text"})
        end_op()
    finally:
        _APPLY.reset(token)
    assert _mark_proposal_status(source, pid, "applied")  # the crash came after the status line
    WAL(ws).replay()
    assert _get(ws, OP)["Rationale"] == "applied text", "a committed apply was undone by the replay"


def _legacy_entry(path: str, change: bool) -> tuple[WAL, str, str]:
    target = os.path.join(path, "decisions", "DECISIONS.md")
    wal = WAL(path)
    entry_id = wal.begin("update_field", target, json.dumps({"target": OP}))  # a 5.0.3 per-op entry with its copy
    if change:  # a raw writer (5.0.3 code still running) rewrote the op's own record
        with open(target, encoding="utf-8") as handle:
            text = handle.read()
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(text.replace("The alpha service uses plan 1.", "The alpha service uses plan 7."))
    return wal, entry_id, target


def test_a_503_entry_whose_file_equals_its_copy_closes_with_no_write(ws) -> None:
    wal, _entry_id, target = _legacy_entry(ws, change=False)
    before = open(target, encoding="utf-8").read()
    assert wal.replay() == 1 and wal.pending_count() == 0
    assert open(target, encoding="utf-8").read() == before


def test_a_503_entry_is_refused_names_the_record_and_keeps_its_copy(ws) -> None:
    """B25 residual: no heuristic; the live rewrite stays, the entry and its copy stay pending, named."""
    wal, entry_id, _target = _legacy_entry(ws, change=True)
    assert wal.replay() == 0 and wal.pending_count() == 1
    assert _get(ws, OP)["Statement"] == "The alpha service uses plan 7."
    status = [row for row in wal_resolve.wal_status(ws) if row["entry"] == entry_id][0]
    assert [r["id"] for r in status["records"]] == [OP] and "never written back" in status["refused"]
    assert os.path.isfile(os.path.join(wal.wal_dir, entry_id + ".backup"))


def test_wal_resolve_keep_live_closes_the_entry_and_keeps_its_copy(ws) -> None:
    wal, entry_id, _target = _legacy_entry(ws, change=True)
    wal.replay()
    ok, message = wal_resolve.wal_resolve(ws, entry_id, keep_live=True)
    assert ok, message
    assert wal.pending_count() == 0 and _get(ws, OP)["Statement"] == "The alpha service uses plan 7."
    assert os.path.isfile(os.path.join(wal.wal_dir, "resolved", entry_id, entry_id + ".backup"))


def test_wal_resolve_restore_is_compare_and_set(ws) -> None:
    wal, entry_id, _target = _legacy_entry(ws, change=True)
    wal.replay()
    live = [r for r in wal_resolve.wal_status(ws) if r["entry"] == entry_id][0]["records"][0]["live"]
    ok, message = wal_resolve.wal_resolve(ws, entry_id, restore={OP: "0" * 32})
    assert not ok and "changed since you read it" in message
    assert _get(ws, OP)["Statement"] == "The alpha service uses plan 7."
    ok, message = wal_resolve.wal_resolve(ws, entry_id, restore={OP: live})
    assert ok, message
    assert _get(ws, OP)["Statement"] == "The alpha service uses plan 1." and wal.pending_count() == 0


def test_wal_replay_refuses_while_an_apply_holds_the_lock(ws) -> None:
    """B34: the command takes the apply locks or refuses; it never replays under a running apply."""
    from mind_mem.apply_engine import _get_workspace_lock_path
    from mind_mem.apply_state import ROLLBACK_LOCK_WAIT  # noqa: F401  (the wait the refusal uses)
    from mind_mem.mind_filelock import FileLock

    _crashed_apply(ws, "a running apply's op")
    holder = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with FileLock(_get_workspace_lock_path(os.path.realpath(ws))):
            holder.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    holder.wait(10)
    try:
        import mind_mem.apply_state as apply_state

        old, apply_state.ROLLBACK_LOCK_WAIT = apply_state.ROLLBACK_LOCK_WAIT, 0.5
        try:
            ok, message = wal_resolve.wal_replay(ws)
        finally:
            apply_state.ROLLBACK_LOCK_WAIT = old
    finally:
        release.set()
        thread.join()
    assert not ok and "apply lock" in message
    assert _get(ws, OP)["Rationale"] == "a running apply's op", "the replay undid the running apply's op"


def test_a_refused_503_entry_is_named_by_the_integrity_survey_and_by_every_apply_reply(ws, capsys) -> None:
    """E3: loud until settled. ``mm record-integrity`` exits 1 and names it; the next apply's reply names it."""
    import contextlib
    import io

    from test_apply_rollback_rows import _stage

    from mind_mem import mm_cli
    from mind_mem.apply_engine import apply_proposal

    wal, entry_id, _target = _legacy_entry(ws, change=True)
    wal.replay()
    capsys.readouterr()
    assert mm_cli.main(["record-integrity", ws, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [row["entry"] for row in report["pending_writes"]] == [entry_id], report["pending_writes"]
    pid, _new = _stage(ws, OTHER, "delta")
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(ws, pid)
    assert ok and entry_id in message and "mm wal-status" in message, message
    assert mm_cli.main(["record-integrity", ws]) == 1
    keep = f"mm wal-resolve {os.path.realpath(ws)} {entry_id} --keep-live"
    pending = [line for line in capsys.readouterr().out.splitlines() if "pending" in line]
    assert pending == [f"  pending: {entry_id}: `{keep}` or --restore id=<digest> (from mm wal-status)"], pending
    assert mm_cli.main(keep.split()[1:]) == 0  # the step as the survey prints it
    assert mm_cli.main(["record-integrity", ws, "--json"]) == 0  # control: settled, the survey is quiet again


def test_the_wal_folder_ignores_itself_in_git(ws, tmp_path) -> None:
    """Write ids, undo journals and WAL entries are local state; a workspace in git never commits them."""
    import shutil
    import subprocess

    WAL(ws)
    with open(os.path.join(ws, ".mind-mem-wal", ".gitignore"), encoding="utf-8") as handle:
        assert handle.read().splitlines()[-1] == "*"
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q", ws], check=True)
    out = subprocess.run(
        ["git", "-C", ws, "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True, encoding="utf-8", check=True
    )
    assert ".mind-mem-wal" not in out.stdout and "decisions/DECISIONS.md" in out.stdout, out.stdout
