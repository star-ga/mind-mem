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

import json
from pathlib import Path

import pytest
from _reason_screen_fixtures import CLEAN, GITHUB_CANARY, REASON, applied, files_holding, ledger_entries, rollback, set_policy, stage
from test_undo_operator_steps import ws  # noqa: F401  (a fixture)

from mind_mem import apply_engine, evidence_recovery, model_gate, rollback_finish
from mind_mem.compliance import audit, reason_screen

MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
MODES = pytest.mark.parametrize("mode", ["flag", "redact"])


def _told_apart(ws_path: str, target: str) -> None:
    first, second = ledger_entries(ws_path, target)
    assert "not stored" not in first["reason"]
    assert second["reason"] == f"not stored: the operation did not keep the text of entry {first['seq']}"
    assert files_holding(ws_path, GITHUB_CANARY) == []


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

    def copied_then_appended(src: str, dst: str) -> None:
        copy(src, dst)
        baseline = evidence_recovery._companion_baseline
        monkeypatch.setattr(evidence_recovery, "_companion_baseline", lambda path: (baseline(path), "moved"))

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

    def then_gone(ws_path: str, snap_dir: str, metadata: dict) -> object:
        refusal = undo(ws_path, snap_dir, metadata)
        Path(snap_dir, "APPLY_RECEIPT.md").unlink()
        return refusal

    if receipt == "gone":
        monkeypatch.setattr(apply_engine, "rollback_applied", then_gone)
    else:
        monkeypatch.setattr(rollback_finish, "_proposal_marked", lambda *_args: False)
    assert not rollback(ws, snap, REASON)[0]
    if receipt == "gone":
        _told_apart(ws, "rollback.reason")
    else:
        assert len(ledger_entries(ws, "rollback.reason")) == 1, "the receipt holds the text"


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


def test_a_ledger_that_takes_no_second_entry_does_not_hide_the_refusal(tmp_path, monkeypatch) -> None:
    def refuse(*_args: object) -> None:
        raise OSError("read-only")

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
