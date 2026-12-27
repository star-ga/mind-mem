# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A reason that passed the redaction screen and was then not stored leaves two ledger entries, not one.

The pass is recorded before the state change it guards. When the door refuses
after that (the store changed under a recovery, a rollback found later writes,
the proposal file took no status, the promotion ledger could not be written),
the first entry alone reads as a done act. The second entry names the first
one and says that its text was not stored.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
from _reason_screen_fixtures import CLEAN, GITHUB_CANARY, REASON, applied, files_holding, ledger_entries, rollback, set_policy, stage
from _reply_sweep import FILE_MODES_COUNT
from test_undo_operator_steps import ws  # noqa: F401  (a fixture)

from mind_mem import apply_engine, evidence_recovery, model_gate, rollback_finish
from mind_mem.compliance import audit, reason_screen
from mind_mem.wal_resolve import wal_replay

MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
MODES = pytest.mark.parametrize("mode", ["flag", "redact"])


def _told_apart(ws_path: str, target: str) -> None:
    first, second = ledger_entries(ws_path, target)
    assert "not stored" not in first["reason"]
    assert second["reason"] == f"not stored: the operation did not keep the text of entry {first['seq']}"
    assert files_holding(ws_path, GITHUB_CANARY) == []


def _kept_by_the_journal(ws_path: str) -> None:
    """The one entry stands, no second one says "not stored": the journal of the rollback holds the screened reason."""
    assert len(ledger_entries(ws_path, "rollback.reason")) == 1
    assert files_holding(ws_path, "the change quoted") and files_holding(ws_path, GITHUB_CANARY) == []


def tree_digest(folder: str) -> dict[str, bytes]:
    """The bytes of each file below *folder*, lock files left out. A database that an earlier step left open closes first."""
    gc.collect()  # else its log file goes between two digests, at a time that the collector picks
    return {str(path): path.read_bytes() for path in sorted(Path(folder).rglob("*")) if path.is_file() and path.suffix != ".lock"}


def _damaged_store(tmp_path: Path) -> str:
    from test_mm_cli_chain_recover import _restart_at_genesis, _seed

    store = str(tmp_path / "led" / "memory" / "evidence_chain.jsonl")
    _seed(store, 3)
    _restart_at_genesis(store)
    set_policy_file(tmp_path / "led", "redact")
    return store


def set_policy_file(folder: Path, mode: str) -> None:
    policy = {"v4": {"redaction": {"enabled": True, "mode": mode, "detectors": ["github_token"]}}}
    Path(folder, "mind-mem.json").write_text(json.dumps(policy), encoding="utf-8")


def test_a_recovery_that_finds_a_changed_store_records_its_refusal(tmp_path, monkeypatch) -> None:
    store, folder = _damaged_store(tmp_path), str(tmp_path / "led")
    copy = evidence_recovery._copy_file

    def copied_then_appended(src: str, dst: str) -> os.stat_result:
        created = copy(src, dst)
        baseline = evidence_recovery._companion_baseline
        monkeypatch.setattr(evidence_recovery, "_companion_baseline", lambda path: (baseline(path), "moved"))
        return created

    monkeypatch.setattr(evidence_recovery, "_copy_file", copied_then_appended)
    with pytest.raises(evidence_recovery.ChainRecoveryRefused, match="changed while the recovery ran"):
        evidence_recovery.recover_chain(store, actor="operator", reason=REASON, confirm=True)
    _told_apart(folder, "chain_recover.reason")


def test_a_recovery_that_ends_has_one_entry_also_when_its_last_sync_fails(tmp_path, monkeypatch) -> None:
    store, folder = _damaged_store(tmp_path), str(tmp_path / "led")
    sync = evidence_recovery._fsync_directory

    def fail_on_the_store(path: str) -> None:
        if path == store:
            raise OSError("no sync")
        sync(path)

    monkeypatch.setattr(evidence_recovery, "_fsync_directory", fail_on_the_store)
    with pytest.raises(OSError, match="no sync"):
        evidence_recovery.recover_chain(store, actor="operator", reason=REASON, confirm=True)
    assert "[REDACTED:github_token]" in Path(store).read_text(encoding="utf-8")
    assert len(ledger_entries(folder, "chain_recover.reason")) == 1


@MARKDOWN
@MODES
@pytest.mark.parametrize("raises", [False, True])
def test_a_rollback_that_refuses_after_the_screen_records_its_refusal(ws, monkeypatch, mode, raises) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, mode)

    def late(*_args: object) -> str:
        if raises:
            raise OSError("the journal is gone")
        return "records changed after this apply"

    monkeypatch.setattr(apply_engine, "rollback_applied", late)
    if raises:
        with pytest.raises(OSError, match="journal is gone"):
            rollback(ws, snap, REASON)
    else:
        assert not rollback(ws, snap, REASON)[0]
    _told_apart(ws, "rollback.reason")
    monkeypatch.undo()
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    assert rollback(ws, snap, CLEAN)[0], "the control rollback failed"
    assert len(ledger_entries(ws, "rollback.reason")) == 3


@MARKDOWN
@pytest.mark.parametrize("receipt", ["gone", "kept"])
def test_a_rollback_that_cannot_finish_says_whether_its_reason_was_kept(ws, monkeypatch, receipt) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")
    undo = apply_engine.rollback_applied

    def then_gone(ws_path: str, snap_dir: str, *more: object) -> object:
        refusal = undo(ws_path, snap_dir, *more)
        Path(snap_dir, "APPLY_RECEIPT.md").unlink()
        return refusal

    if receipt == "gone":
        monkeypatch.setattr(apply_engine, "rollback_applied", then_gone)
    else:
        monkeypatch.setattr(rollback_finish, "_proposal_marked", lambda *_args: False)
    assert not rollback(ws, snap, REASON)[0]
    if receipt == "gone":
        _kept_by_the_journal(ws)
    else:
        assert len(ledger_entries(ws, "rollback.reason")) == 1, "the receipt holds the text"


@MARKDOWN
@pytest.mark.skipif(not FILE_MODES_COUNT, reason="this account writes a file of any mode")
def test_a_rollback_whose_receipt_cannot_be_written_records_that(ws, monkeypatch) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")
    Path(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md").chmod(0o444)
    with pytest.raises(PermissionError):
        rollback(ws, snap, REASON)
    _kept_by_the_journal(ws)


@MARKDOWN
@pytest.mark.parametrize("step", ["check_preconditions", "finish_rollback", "after the receipt"])
def test_a_rollback_that_raises_after_the_undo_says_whether_its_reason_was_kept(ws, monkeypatch, step) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise KeyError("a later step")

    if step == "after the receipt":
        monkeypatch.setattr(rollback_finish, "_proposal_marked", fail)
    else:
        monkeypatch.setattr(apply_engine, step, fail)
    with pytest.raises(KeyError, match="a later step"):
        rollback(ws, snap, REASON)
    if step == "after the receipt":
        assert len(ledger_entries(ws, "rollback.reason")) == 1, "the receipt holds the text"
    else:
        _kept_by_the_journal(ws)
        monkeypatch.undo()
        assert wal_replay(ws)[0]
        assert "the change quoted" in Path(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md").read_text(encoding="utf-8")


@MARKDOWN
@pytest.mark.parametrize("mode", ["flag", "redact", "reject"])
def test_a_ledger_that_takes_no_entry_refuses_the_reason_with_nothing_changed(ws, monkeypatch, mode) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, mode)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise LookupError("no ledger")

    before = tree_digest(ws)
    monkeypatch.setattr(audit, "record_redaction", refuse)
    assert apply_engine.rollback_outcome(ws, snap, reason=REASON) == (False, reason_screen.REFUSED)
    assert tree_digest(ws) == before


@MARKDOWN
@MODES
def test_a_rejection_whose_status_write_fails_records_its_refusal(ws, monkeypatch, mode) -> None:
    from mind_mem.mcp.tools import governance

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    pid = stage(ws)
    set_policy(ws, mode)
    monkeypatch.setattr(apply_engine, "_mark_proposal_status", lambda *_args, **_kwargs: False)
    reply = json.loads(governance.reject_proposal(pid, REASON))
    assert reply["status"] == "unchanged"
    assert reply["source_file"].replace("\\", "/") == "intelligence/proposed/DECISIONS_PROPOSED.md"
    _told_apart(ws, "reject.reason")


@pytest.mark.parametrize("saved", [False, True])
def test_a_model_revert_whose_ledger_write_fails_records_its_refusal(tmp_path, monkeypatch, saved) -> None:
    set_policy_file(tmp_path, "redact")
    path = tmp_path / "promotions.json"
    if not saved:

        def refuse(*_args: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(model_gate, "_save_promotion_ledger", refuse)
        with pytest.raises(OSError, match="disk full"):
            model_gate.revert_weights("m", reason=REASON, ledger_path=path)
        _told_apart(str(tmp_path), "model_revert.reason")
        return
    assert model_gate.revert_weights("m", reason=REASON, ledger_path=path).ok is False
    assert len(ledger_entries(str(tmp_path), "model_revert.reason")) == 1, "the ledger holds the text of this refusal"


def test_a_question_that_fails_counts_as_not_kept(tmp_path, monkeypatch) -> None:
    told: list[int] = []
    monkeypatch.setattr(audit, "record_not_stored", lambda _ws, _target, seq: told.append(seq))

    def fail() -> bool:
        raise UnicodeDecodeError("utf-8", b"x", 0, 1, "bad")

    late = reason_screen.LateRefusal()
    late.screened(str(tmp_path), "t", 7)
    late.ask(fail)
    late.refused()
    assert told == [7]


@pytest.mark.parametrize("error", [OSError, KeyError, AttributeError])
def test_a_ledger_that_takes_no_second_entry_does_not_hide_the_refusal(tmp_path, monkeypatch, error) -> None:
    def refuse(*_args: object) -> None:
        raise error("no second entry")

    monkeypatch.setattr(audit, "record_not_stored", refuse)
    late = reason_screen.LateRefusal()
    late.screened(str(tmp_path), "t", 1)
    with pytest.raises(ValueError, match="the refusal of the door"), late:
        raise ValueError("the refusal of the door")


def test_off_and_reject_leave_nothing_to_take_back(tmp_path) -> None:
    for mode in ("off", "reject"):
        folder = tmp_path / mode
        folder.mkdir()
        if mode == "reject":
            set_policy_file(folder, mode)
        late = reason_screen.LateRefusal()
        reason_screen.screen_reason(str(folder), REASON, target="t", late=late)
        late.refused()
        assert len(ledger_entries(str(folder), "t")) == (mode == "reject")
