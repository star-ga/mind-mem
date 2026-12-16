# Copyright 2026 STARGA, Inc.
"""The defaults, refusals and lookups of the undo doors that no reply test of them reached.

Each test pins one line that a planted fault could drop with every other test green: the commit point read from a
journal header that lacks a field, the failed-apply door run with no proposal in its state, the exact reply of a status
that did not persist, the belief of a proposal that is not on file, a proposal file that does not exist, the
operator rollback of a snapshot with no sealed journal, with no record, and with a record a door wrote later.
Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_apply_rollback_rows import _propose_mode, _seed
from test_wal_replay_per_record import OP, OTHER, SNAP, _door, _get
from test_wal_replay_per_record import _crashed_apply as _crash

from mind_mem import apply_engine, apply_writes, rollback_finish, undo_journal
from mind_mem import proposal_status as status_module
from mind_mem.commit_point import APPLIED, NOT_APPLIED, UNKNOWN, commit_point
from mind_mem.commit_point import proposal_status as read_status
from mind_mem.failed_apply_undo import _rollback_belief, undo_failed_apply
from mind_mem.init_workspace import init
from mind_mem.record_undo import UndoResult
from mind_mem.rollback_rows import _APPLY
from mind_mem.rollback_undo import _landed, rollback_applied

_NONE = "the journal names no proposal, so its commit point cannot be read"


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


def _snap_dir(ws: str) -> str:
    return os.path.join(ws, "intelligence", "applied", SNAP)


@pytest.mark.parametrize(
    "header",
    [
        {},
        {"proposal_id": "P"},
        {"source_file": "/x/y.md"},
        {"source_file": "", "proposal_id": "P"},
        {"source_file": "/x/y.md", "proposal_id": ""},
    ],
)
def test_a_header_that_lacks_the_proposal_or_the_source_has_an_unknown_commit_point(header) -> None:
    assert commit_point(header) == (UNKNOWN, _NONE)
    assert read_status(header) == (None, _NONE)


def test_the_commit_point_names_each_reason_it_cannot_be_read(tmp_path, monkeypatch) -> None:
    source = str(tmp_path / "P.md")
    assert commit_point({"source_file": source, "proposal_id": "P"}) == (
        UNKNOWN,
        f"the proposal source {source} is missing, so the commit point cannot be read",
    )
    with open(source, "w", encoding="utf-8") as handle:
        handle.write("[P-1]\nProposalId: P-1\nStatus: staged\n\n---\n")
    from mind_mem import block_parser

    with monkeypatch.context() as patch:
        patch.setattr(block_parser, "parse_file", lambda _path: (_ for _ in ()).throw(ValueError("planted")))
        assert commit_point({"source_file": source, "proposal_id": "P-1"}) == (
            UNKNOWN,
            f"the proposal source {source} cannot be read (planted)",
        )
    with open(source, "w", encoding="utf-8") as handle:
        handle.write("[P-1]\nProposalId: P-1\nStatus: staged\n\n---\n")
    assert commit_point({"source_file": source, "proposal_id": "P"}) == (
        UNKNOWN,
        f"proposal P is not in {source}, so the commit point cannot be read",
    )
    assert commit_point({"source_file": source, "proposal_id": "P-1"}) == (NOT_APPLIED, "")
    with open(source, "w", encoding="utf-8") as handle:
        handle.write("[P-1]\nProposalId: P-1\nStatus:  applied \n\n---\n")
    assert commit_point({"source_file": source, "proposal_id": "P-1"}) == (APPLIED, "")


def _direct(ws: str, state: dict, final: str, receipt: str | None = None) -> tuple[bool, str]:
    token = _APPLY.set(state)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return undo_failed_apply(ws, _snap_dir(ws), receipt, [], {}, "msg", final)
    finally:
        _APPLY.reset(token)


def _lost_status(monkeypatch) -> list[tuple]:
    seen: list[tuple] = []

    def refuse(source, pid, status, **_kw) -> bool:
        seen.append((source, pid, status))
        return False

    monkeypatch.setattr(status_module, "_mark_proposal_status", refuse)
    return seen


def test_a_status_that_did_not_persist_is_named_with_the_exact_reply_and_needs_no_receipt(ws, monkeypatch) -> None:
    source = _crash(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    pid = str(undo_journal.load(path).header["proposal_id"])  # type: ignore[union-attr]
    seen = _lost_status(monkeypatch)
    ok, reply = _direct(ws, {"journal": path, "proposal_id": pid, "source_file": source}, "rolled_back")
    assert not ok and seen == [(source, pid, "rolled_back")], (reply, seen)
    stays = f"the undo journal stays pending until `mm apply-undo {ws} {SNAP}` completes it"
    assert reply == f"msg; the proposal status rolled_back of {pid} was not written; {stays}"
    assert [undo_journal.load(p).status for p in undo_journal.pending(ws)] == ["undo_pending"]  # type: ignore[union-attr]


def test_a_failed_apply_with_no_proposal_in_its_state_asks_for_no_proposal_by_name(ws, monkeypatch) -> None:
    _crash(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    seen = _lost_status(monkeypatch)
    ok, reply = _direct(ws, {"journal": path}, "rolled_back")
    assert not ok and seen == [("", "", "rolled_back")], (reply, seen)
    assert "of  was not written" in reply, reply


def test_the_belief_of_a_proposal_that_is_not_on_file_names_no_block(ws, monkeypatch) -> None:
    beliefs: list[tuple] = []
    monkeypatch.setattr(apply_engine, "_record_belief_update", lambda _ws, bid, obs, source: beliefs.append((bid, obs, source)))
    _rollback_belief(ws, "P-NONE-0")
    _rollback_belief(ws, "")
    assert beliefs == [("", 0.0, "rollback"), ("", 0.0, "rollback")]


def test_a_reply_outside_an_apply_adds_no_replay_note(ws) -> None:
    assert apply_writes.with_pending_note(ws, "a reply") == "a reply"


def test_a_workspace_with_no_proposal_file_has_no_unreadable_one(tmp_path) -> None:
    assert rollback_finish._unreadable_proposals(str(tmp_path)) == ""


def _sealed(ws: str, rationale: str = "the apply's text") -> str:
    """A committed apply that rewrote OP, its journal sealed into the snapshot: the snapshot folder."""
    _crash(ws, rationale)
    (path,) = undo_journal.pending(ws)
    undo_journal.set_status(path, "committed")
    undo_journal.seal(path, _snap_dir(ws))
    return _snap_dir(ws)


def test_the_rollback_of_a_snapshot_with_no_sealed_journal_says_to_restore_by_hand(ws) -> None:
    refusal = rollback_applied(ws, _snap_dir(ws), {})
    assert refusal is not None and refusal.endswith("; restore by hand with store.restore under a RESTORE admission"), refusal


def test_the_rollback_of_an_apply_that_changed_no_record_changes_nothing(ws) -> None:
    from mind_mem.undo_journal import open_journal

    token = _APPLY.set({"ws": ws, "snap_id": SNAP})
    try:
        open_journal(ws, SNAP)
    finally:
        _APPLY.reset(token)
    (path,) = undo_journal.pending(ws)
    undo_journal.set_status(path, "committed")
    undo_journal.seal(path, _snap_dir(ws))
    assert rollback_applied(ws, _snap_dir(ws), {}) == "the apply changed no record, so a rollback would change nothing"


def test_the_rollback_names_a_record_a_door_wrote_after_the_apply_and_changes_nothing(ws) -> None:
    snap = _sealed(ws)
    _door(ws, {**_get(ws, OP), "Rationale": "a door's rewrite after the apply"})
    refusal = rollback_applied(ws, snap, {})
    assert refusal is not None and refusal.startswith("records changed after this apply (later writes); a rollback would undo them: "), (
        refusal
    )
    assert OP in refusal and _get(ws, OP)["Rationale"] == "a door's rewrite after the apply"


def test_the_rollback_of_an_untouched_apply_puts_its_record_back(ws) -> None:
    snap = _sealed(ws)
    assert rollback_applied(ws, snap, {}) is None
    assert _get(ws, OP)["Rationale"] != "the apply's text"


def test_a_planned_done_id_the_rollback_journal_never_named_counts_as_landed(tmp_path) -> None:
    path = str(tmp_path / "rb.undo.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"k": "head", "snap_id": "S"}\n{"k": "first_write"}\n')  # no "done" ids in its header
    journal = undo_journal.load(path)
    assert journal is not None and journal.first_write
    assert _landed(journal, UndoResult(done=("D-1",)))
    assert not _landed(journal, UndoResult(done=()))


@pytest.mark.parametrize(("line", "named"), [("", ""), ("Proposal: P-20261205-123\n", "P-20261205-123")])
def test_the_rollback_names_the_proposal_its_receipt_names_and_none_otherwise(ws, monkeypatch, line, named) -> None:
    from mind_mem import rollback_door

    seen: list[dict] = []
    receipt = os.path.join(_snap_dir(ws), "APPLY_RECEIPT.md")
    with open(receipt, "w", encoding="utf-8") as handle:
        handle.write(f"[AR-{SNAP}]\n{line}Result: applied\n")
    monkeypatch.setattr(apply_engine, "_rollback_refusal", lambda _ws, _snap, _ts: (None, receipt))
    monkeypatch.setattr(rollback_door, "rollback_applied", lambda _ws, _snap, metadata: seen.append(metadata) or "planted refusal")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert rollback_door.rollback_outcome(ws, SNAP) == (False, False)
    assert [m["proposal_id"] for m in seen] == [named], seen


def test_a_proposal_file_that_cannot_be_opened_is_named_and_keeps_a_missing_proposal_pending(ws) -> None:
    path = os.path.join(ws, apply_engine.PROPOSED_FILES[1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("[T-1]\nProposalId: T-1\n")
    os.chmod(path, 0)
    try:
        assert rollback_finish._unreadable_proposals(ws) == path
        assert rollback_finish.mark_rolled_back(ws, "P-NONE-0", "r")[0] == rollback_finish.LOST
    finally:
        os.chmod(path, 0o600)


def test_a_settled_journal_records_no_failure_note_when_nothing_failed(ws) -> None:
    _crash(ws, "the crashed op's text")
    with open(os.path.join(_snap_dir(ws), "APPLY_RECEIPT.md"), "w", encoding="utf-8") as handle:
        handle.write(f"[AR-{SNAP}]\nProposal: P\nResult: in_progress\nSnapshot: {SNAP}\n")
    from mind_mem import wal_resolve

    ok, message = wal_resolve.apply_undo(ws, SNAP)
    assert ok, message
    with open(os.path.join(_snap_dir(ws), "UNDO_JOURNAL.jsonl"), encoding="utf-8") as handle:
        sealed = handle.read()
    assert '"status": "undone"' in sealed and '"failed"' not in sealed, sealed


@pytest.mark.parametrize(("status", "left"), [("rolled_back", "undone"), ("refused", "undo_pending")])
def test_a_rollback_journal_that_cannot_move_keeps_the_status_of_its_close(ws, monkeypatch, status, left) -> None:
    import shutil

    _crash(ws, "the crashed op's text")
    (path,) = undo_journal.pending(ws)
    monkeypatch.setattr(undo_journal, "mark_sealed", lambda *_a, **_k: None)
    monkeypatch.setattr(shutil, "move", lambda *_a, **_k: (_ for _ in ()).throw(OSError("planted: the move failed")))
    with pytest.raises(OSError, match="planted"):
        undo_journal.close_rollback(path, _snap_dir(ws), status)
    assert undo_journal.load(path).status == left  # type: ignore[union-attr]
