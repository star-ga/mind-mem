# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The rollback reason passes the workspace's ``v4.redaction`` policy before any state change.

``apply_engine.rollback`` (the Python door) and the MCP ``rollback_proposal``
write the operator's reason into the snapshot's ``APPLY_RECEIPT.md`` and into
the proposal file. The policy switch is the contract:

* ``off`` (the default): stored as written, and the chain does not run;
* ``flag``: stored as written, one ledger entry with the counts;
* ``redact``: ``[REDACTED:<detector>]`` in each file, no file holds the value;
* ``reject``, a malformed policy, a failing plugin: refused before the restore,
  nothing changes, and the reply names detectors and a count only.

The workspace chain decides (its detector subset and its plugins), and the
screen runs after the read-only refusal checks, so a rollback refused for
another cause leaves the ledger as it was.
"""

from __future__ import annotations

import json
import os

import pytest
from _broken_config import BROKEN, break_config, mend_config
from _reason_screen_fixtures import (
    AWS_CANARY,
    CLEAN,
    GITHUB_CANARY,
    PLUGIN,
    PLUGIN_CANARY,
    PROPOSED,
    REASON,
    applied,
    files_holding,
    ledger_bytes,
    ledger_entries,
    plant_plugin,
    rollback,
    set_policy,
    text,
)
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem.compliance import audit, detectors, redaction

CORPUS = os.path.join("decisions", "DECISIONS.md")
TARGET = "rollback.reason"


def _door(door: str, ws_path: str, snap: str, reason: str, monkeypatch) -> tuple[bool, str, dict]:
    """Roll back through *door*: ``python`` (``apply_engine.rollback``) or ``mcp`` (``rollback_proposal``)."""
    if door == "python":
        ok, out = rollback(ws_path, snap, reason)
        return ok, out, {}
    from mind_mem.mcp.tools import governance

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws_path)
    reply = json.loads(governance.rollback_proposal(snap, reason=reason))
    return bool(reply.get("success")), json.dumps(reply), reply


def _unchanged(ws_path: str, pid: str, snap: str, corpus_before: str) -> None:
    assert _status(ws_path, pid) == "applied", "a refused rollback changed the proposal status"
    receipt = _receipt(ws_path, snap)
    assert "RolledBack:" not in receipt and "Reason:" not in receipt
    assert text(ws_path, CORPUS) == corpus_before, "the refused rollback restored"


DOORS = pytest.mark.parametrize("door", ["python", "mcp"])
MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


@MARKDOWN
@DOORS
def test_off_stores_the_reason_as_written_and_writes_no_ledger_entry(ws, door, monkeypatch) -> None:
    """Control: the receipt and the proposal file are the two files the reason reaches."""
    pid, snap = applied(ws, monkeypatch)
    ok, _out, _reply = _door(door, ws, snap, REASON, monkeypatch)
    assert ok
    assert _status(ws, pid) == "rolled_back"
    assert GITHUB_CANARY in _receipt(ws, snap)
    assert GITHUB_CANARY in text(ws, PROPOSED)
    assert ledger_entries(ws, TARGET) == []


@MARKDOWN
@DOORS
def test_flag_stores_the_reason_as_written_with_one_ledger_entry(ws, door, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "flag")
    ok, _out, _reply = _door(door, ws, snap, REASON, monkeypatch)
    assert ok and _status(ws, pid) == "rolled_back"
    assert GITHUB_CANARY in _receipt(ws, snap) and GITHUB_CANARY in text(ws, PROPOSED)
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and "github_token x1" in entries[0]["reason"], entries
    assert GITHUB_CANARY not in json.dumps(entries)


@MARKDOWN
@DOORS
def test_redact_stores_the_redacted_reason_in_both_files_and_no_file_holds_the_value(ws, door, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")
    ok, out, _reply = _door(door, ws, snap, REASON, monkeypatch)
    assert ok and _status(ws, pid) == "rolled_back"
    receipt = _receipt(ws, snap)
    assert "Result: rolled_back" in receipt
    assert "[REDACTED:github_token]" in receipt, receipt
    assert "[REDACTED:github_token]" in text(ws, PROPOSED)
    assert files_holding(ws, GITHUB_CANARY) == [], "the rollback stored the canary in clear"
    assert GITHUB_CANARY not in out
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and "github_token x1" in entries[0]["reason"], entries


@MARKDOWN
@DOORS
def test_reject_refuses_before_the_restore_with_one_entry_and_admits_a_clean_reason(ws, door, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    corpus_before = text(ws, CORPUS)
    ok, out, reply = _door(door, ws, snap, REASON, monkeypatch)
    assert not ok
    _unchanged(ws, pid, snap, corpus_before)
    assert files_holding(ws, GITHUB_CANARY) == []
    assert GITHUB_CANARY not in out and "github_token" in out and "1 finding" in out
    if door == "mcp":
        assert reply["error"] == "redaction_refused", reply
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and "github_token x1" in entries[0]["reason"], entries
    ok, _out, _reply = _door(door, ws, snap, CLEAN, monkeypatch)
    assert ok, "a clean reason under the same policy is admitted"
    assert _status(ws, pid) == "rolled_back"


@MARKDOWN
@DOORS
def test_a_malformed_policy_refuses_the_rollback_and_changes_nothing(ws, door, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "bogus")
    corpus_before, ledger_before = text(ws, CORPUS), ledger_bytes(ws)
    ok, out, reply = _door(door, ws, snap, CLEAN, monkeypatch)
    assert not ok
    _unchanged(ws, pid, snap, corpus_before)
    assert "compliance_config_invalid" in out
    if door == "mcp":
        assert reply["error"] == "compliance_config_invalid", reply
    assert ledger_bytes(ws) == ledger_before


@MARKDOWN
@DOORS
@pytest.mark.parametrize("how", BROKEN)
def test_a_config_that_cannot_be_used_refuses_the_rollback(ws, door, how, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    corpus_before, ledger_before = text(ws, CORPUS), ledger_bytes(ws)
    path = break_config(ws, how)
    try:
        ok, out, _reply = _door(door, ws, snap, REASON, monkeypatch)
    finally:
        mend_config(path)
    assert not ok and "compliance_config_invalid" in out, out
    _unchanged(ws, pid, snap, corpus_before)
    assert ledger_bytes(ws) == ledger_before


@MARKDOWN
@DOORS
def test_a_failing_plugin_refuses_with_the_stable_key_and_no_plugin_or_input_text(ws, door, tmp_path, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    corpus_before = text(ws, CORPUS)
    reason = f"reverting: detector-crash {GITHUB_CANARY}"
    ok, out, reply = _door(door, ws, snap, reason, monkeypatch)
    assert not ok
    _unchanged(ws, pid, snap, corpus_before)
    assert "compliance_detector_failed" in out
    assert "provider detail" not in out and GITHUB_CANARY not in out and "detector-crash" not in out
    if door == "mcp":
        assert reply["error"] == "compliance_detector_failed", reply
    assert files_holding(ws, GITHUB_CANARY) == []


@MARKDOWN
@DOORS
def test_the_workspace_chain_decides_its_plugin_and_its_detector_subset(ws, door, tmp_path, monkeypatch) -> None:
    """A value only the planted plugin finds never reaches disk; a value outside the subset is stored as written."""
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    ok, _out, _reply = _door(door, ws, snap, f"reverting: {PLUGIN_CANARY} and {AWS_CANARY}", monkeypatch)
    assert ok and _status(ws, pid) == "rolled_back"
    assert files_holding(ws, PLUGIN_CANARY) == [], "a value the workspace's plugin finds reached disk"
    assert f"[REDACTED:{PLUGIN}]" in _receipt(ws, snap)
    assert AWS_CANARY in _receipt(ws, snap), "the subset names github_token only, so the AWS detector did not run"


@MARKDOWN
def test_an_active_policy_with_a_clean_reason_writes_one_no_findings_entry(ws, monkeypatch) -> None:
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")
    assert rollback(ws, snap, CLEAN)[0]
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and entries[0]["reason"] == "redaction[redact]: no findings", entries


@MARKDOWN
def test_the_off_path_runs_no_detector_and_writes_no_ledger_byte(ws, monkeypatch) -> None:
    calls: list[str] = []

    def spy(name: str, real):
        def wrapped(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(redaction, "redaction_chain_for_workspace", spy("chain", redaction.redaction_chain_for_workspace))
    monkeypatch.setattr(detectors, "scan_text", spy("scan", detectors.scan_text))
    monkeypatch.setattr(redaction, "scan_text", spy("scan", redaction.scan_text))
    monkeypatch.setattr(audit, "record_redaction", spy("record", audit.record_redaction))
    _pid, snap = applied(ws, monkeypatch)
    before = ledger_bytes(ws)
    calls.clear()
    assert rollback(ws, snap, REASON)[0]
    assert calls == []
    assert ledger_bytes(ws) == before
    from mind_mem.compliance.reason_screen import screen_reason

    set_policy(ws, "flag")  # positive control: the same spies see an active pass of the seam
    assert screen_reason(ws, CLEAN, target=TARGET).refusal is None
    assert {"chain", "scan", "record"} <= set(calls), calls


@MARKDOWN
def test_a_rollback_refused_by_its_read_only_checks_leaves_the_ledger_as_it_was(ws, monkeypatch) -> None:
    """The screen runs after ``_rollback_refusal``: a refused snapshot is never screened."""
    _pid, snap = applied(ws, monkeypatch)
    assert rollback(ws, snap, CLEAN)[0]
    set_policy(ws, "redact")
    before = ledger_bytes(ws)
    ok, out = rollback(ws, snap, REASON)
    assert not ok and "not 'applied'" in out
    assert ledger_bytes(ws) == before, "a refused rollback left a redaction entry"


@MARKDOWN
def test_an_empty_reason_has_nothing_to_screen_and_writes_no_entry(ws, monkeypatch) -> None:
    """The module CLI passes no reason: an active policy has nothing to screen and records nothing."""
    _pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "redact")
    before = ledger_bytes(ws)
    assert rollback(ws, snap, "")[0]
    assert ledger_bytes(ws) == before
