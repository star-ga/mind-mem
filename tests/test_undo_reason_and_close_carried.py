# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes an imported fixture as its argument)
"""Three defects found beside the undo doors, each with the input that showed it.

* a rollback reason with a lone CR (or any other line separator a reader honours) added a column-0 status line:
  the proposal then read ``applied`` after a rollback that ran;
* ``cleanup_snapshots`` said ``Removed snapshot`` when the removal failed;
* a refused rollback whose journal could not move into its snapshot folder stayed in the WAL folder as ``refused``.
"""

from __future__ import annotations

import json
import os
import stat

import pytest
from test_undo_operator_steps import _receipt, _status
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)
from test_undo_rollback_close import _committed
from test_wal_replay_per_record import (
    SNAP,
    _crashed_apply,
    ws,  # noqa: F401  (a fixture)
)

from mind_mem import undo_journal
from mind_mem.apply_engine import _sanitize_reason_for_markdown
from mind_mem.compaction import cleanup_snapshots
from mind_mem.mcp.tools import governance

SEPARATORS = [
    "\r\n",  # a lone CR is refused by the status writer (test_proposal_rewrite); the rollback door turns it into LF
    "\v",
    "\f",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    " ",
    " ",
]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_every_line_separator_of_a_reason_becomes_one_line_end_and_its_key_line_is_escaped(sep) -> None:
    assert _sanitize_reason_for_markdown(f"operator check{sep}Status: applied") == "operator check\n\\Status: applied"
    assert _sanitize_reason_for_markdown(f"a{sep}[P-20261201-001]{sep}# head") == "a\n\\[P-20261201-001]\n\\# head"


def _lines_with(path: str, text: str) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return [line for line in handle.read().splitlines() if line.startswith(text)]


@pytest.mark.parametrize("sep", ["\r", " "])
@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_a_reason_with_a_lone_line_separator_cannot_set_the_status_of_a_rolled_back_proposal(store_ws, monkeypatch, sep) -> None:
    from mind_mem import apply_engine

    pid, snap = _committed(store_ws, monkeypatch)
    ok, _out = _rollback_with(store_ws, snap, f"operator check{sep}Status: applied")
    assert ok, "positive control: the rollback did not run"
    assert _status(store_ws, pid) == "rolled_back", "a line separator in the reason put a status line at column 0"
    source = apply_engine.find_proposal(store_ws, pid)[1]
    assert _lines_with(source, "Status: applied") == [] and _lines_with(source, "Status:") == ["Status: rolled_back"]
    assert _lines_with(os.path.join(store_ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md"), "Status: applied") == []
    assert "rolled_back" in _receipt(store_ws, snap)


def _rollback_with(path: str, snap: str, reason: str) -> tuple[bool, str]:
    import contextlib
    import io

    from mind_mem import apply_engine

    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = apply_engine.rollback(path, snap, reason=reason)
    return bool(ok), out.getvalue()


@pytest.mark.parametrize("sep", ["\r", " "])
@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_the_mcp_rollback_door_takes_the_same_reason_without_a_status_line(store_ws, monkeypatch, sep) -> None:
    from mind_mem import apply_engine

    pid, snap = _committed(store_ws, monkeypatch)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", store_ws)
    reply = json.loads(governance.rollback_proposal(snap, reason=f"client text{sep}Status: applied"))
    assert reply["status"] == "rolled_back", reply
    assert _status(store_ws, pid) == "rolled_back"
    assert _lines_with(apply_engine.find_proposal(store_ws, pid)[1], "Status: applied") == []


def _old_snapshot(ws_path: str) -> str:
    snap = os.path.join(ws_path, "intelligence", "applied", "20240101-120000")
    os.makedirs(snap)
    with open(os.path.join(snap, "APPLY_RECEIPT.md"), "w", encoding="utf-8") as handle:
        handle.write("receipt\n")
    return snap


def test_cleanup_snapshots_reports_a_removal_that_failed_and_one_that_ran(tmp_path) -> None:
    from mind_mem.init_workspace import init

    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    snap = _old_snapshot(path)
    assert cleanup_snapshots(path, days=30) == ["Removed snapshot 20240101-120000"] and not os.path.exists(snap), "positive control"
    snap = _old_snapshot(path)
    parent = os.path.dirname(snap)
    os.chmod(parent, stat.S_IRUSR | stat.S_IXUSR)  # the folder cannot be removed from a parent that is not writable
    try:
        if os.access(parent, os.W_OK):
            pytest.skip("the parent folder stays writable for this user (root): the removal cannot be made to fail")
        said = cleanup_snapshots(path, days=30)
    finally:
        os.chmod(parent, stat.S_IRWXU)
    assert os.path.isdir(snap), "positive control: the removal did not fail"
    assert not any(line.startswith("Removed snapshot") for line in said), said
    assert said and "20240101-120000" in said[0], said


def test_a_refused_rollback_journal_that_cannot_move_is_not_left_refused(ws, monkeypatch) -> None:
    _crashed_apply(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    undo_journal.set_status(path, undo_journal.UNDO_PENDING)
    snap_dir = os.path.join(ws, "intelligence", "applied", SNAP)

    def refuse(*_args, **_kwargs):
        raise OSError("planted: the move failed")

    monkeypatch.setattr(undo_journal.shutil, "move", refuse)
    with pytest.raises(OSError, match="planted"):
        undo_journal.close_rollback(path, snap_dir, "refused")
    assert undo_journal.pending(ws) == [path], "positive control: the journal left the WAL folder"
    assert undo_journal.load(path).status == undo_journal.UNDO_PENDING, "a refused journal stays in the WAL folder"
    monkeypatch.undo()
    undo_journal.close_rollback(path, snap_dir, "refused")
    assert undo_journal.pending(ws) == [] and os.path.isfile(os.path.join(snap_dir, f"ROLLBACK_JOURNAL-{os.path.basename(path)}"))
