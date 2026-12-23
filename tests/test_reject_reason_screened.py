# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The rejection reason passes the workspace's ``v4.redaction`` policy before the status write.

``reject_proposal`` (MCP) and ``review_batch.governed_reject`` (the Python door
of ``mm review --reject``) write the operator's reason into the proposal file.
Order: arguments, the proposal lookup, the status check, the screen, the
status write. ``off`` stores the reason as written; ``flag`` too, with one
ledger entry; ``redact`` stores ``[REDACTED:<detector>]``; ``reject``, a
malformed policy and a failing plugin refuse with nothing changed. The reply
says ``reason_preserved`` only when the stored text is the supplied text.
"""

from __future__ import annotations

import json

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
    files_holding,
    ledger_bytes,
    ledger_entries,
    plant_plugin,
    set_policy,
    stage,
    text,
)
from test_undo_operator_steps import _status, ws  # noqa: F401  (ws is a fixture)

TARGET = "reject.reason"
DOORS = pytest.mark.parametrize("door", ["mcp", "python"])
MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _reject(door: str, ws_path: str, pid: str, reason: str, monkeypatch) -> tuple[bool, str, dict]:
    """Reject through *door*: ``mcp`` (``reject_proposal``) or ``python`` (``governed_reject``)."""
    if door == "python":
        from mind_mem.review_batch import governed_reject

        ok, message = governed_reject(ws_path, pid, reason)
        return ok, message, {}
    from mind_mem.mcp.tools import governance

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws_path)
    reply = json.loads(governance.reject_proposal(pid, reason))
    return reply.get("status") == "rejected", json.dumps(reply), reply


def _refused_unchanged(ws_path: str, pid: str, before: str, out: str, key: str) -> None:
    if out.startswith("{"):
        assert "_schema_version" in json.loads(out), "a refusal reply carries the schema version, as each other reply does"
    assert _status(ws_path, pid) == "staged", "a refused rejection changed the status"
    assert text(ws_path, PROPOSED) == before, "a refused rejection wrote the proposal file"
    assert key in out, out


@MARKDOWN
@DOORS
def test_off_stores_the_reason_as_written_and_writes_no_ledger_entry(ws, door, monkeypatch) -> None:
    pid = stage(ws)
    ok, _out, reply = _reject(door, ws, pid, REASON, monkeypatch)
    assert ok and _status(ws, pid) == "rejected"
    assert GITHUB_CANARY in text(ws, PROPOSED)
    assert ledger_entries(ws, TARGET) == []
    if door == "mcp":
        assert reply["reason_preserved"] is True


@MARKDOWN
@pytest.mark.parametrize(
    "reason,preserved",
    [
        ("two lines\nof plain text", True),
        ("  spaces around the text \n", True),
        ("first line\n- a list item", False),
        ("Status: applied, it says", False),
        ("first line\r\nsecond line", False),
    ],
)
def test_the_reply_says_preserved_only_for_a_reason_stored_with_no_escape(ws, reason, preserved, monkeypatch) -> None:
    """The proposal file escapes a line that would read as structure: that reason is kept, not kept as supplied."""
    pid = stage(ws)
    ok, _out, reply = _reject("mcp", ws, pid, reason, monkeypatch)
    assert ok and reply["reason_preserved"] is preserved, reply


@MARKDOWN
@DOORS
def test_flag_stores_the_reason_as_written_with_one_ledger_entry(ws, door, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "flag")
    ok, _out, reply = _reject(door, ws, pid, REASON, monkeypatch)
    assert ok and GITHUB_CANARY in text(ws, PROPOSED)
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and "github_token x1" in entries[0]["reason"], entries
    if door == "mcp":
        assert reply["reason_preserved"] is True and reply["reason_findings"] == {"github_token": 1}


@MARKDOWN
@DOORS
def test_redact_stores_the_redacted_reason_and_no_file_holds_the_value(ws, door, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "redact")
    ok, out, reply = _reject(door, ws, pid, REASON, monkeypatch)
    assert ok and _status(ws, pid) == "rejected"
    assert "[REDACTED:github_token]" in text(ws, PROPOSED)
    assert files_holding(ws, GITHUB_CANARY) == [], "the rejection stored the canary in clear"
    assert GITHUB_CANARY not in out
    entries = ledger_entries(ws, TARGET)
    assert len(entries) == 1 and "github_token x1" in entries[0]["reason"], entries
    if door == "mcp":
        assert reply["reason_preserved"] is False and reply["reason_findings"] == {"github_token": 1}, reply


@MARKDOWN
@DOORS
def test_reject_refuses_with_nothing_changed_and_admits_a_clean_reason(ws, door, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "reject")
    before = text(ws, PROPOSED)
    ok, out, reply = _reject(door, ws, pid, REASON, monkeypatch)
    assert not ok
    _refused_unchanged(ws, pid, before, out, "redaction_refused")
    assert files_holding(ws, GITHUB_CANARY) == []
    assert GITHUB_CANARY not in out
    if door == "mcp":
        assert "github_token" in reply["reason"] and "1 finding" in reply["reason"], reply
    assert len(ledger_entries(ws, TARGET)) == 1
    ok, _out, _reply = _reject(door, ws, pid, CLEAN, monkeypatch)
    assert ok and _status(ws, pid) == "rejected"


@MARKDOWN
@DOORS
def test_a_malformed_policy_refuses_the_rejection(ws, door, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "bogus")
    before, ledger_before = text(ws, PROPOSED), ledger_bytes(ws)
    ok, out, _reply = _reject(door, ws, pid, CLEAN, monkeypatch)
    assert not ok
    _refused_unchanged(ws, pid, before, out, "compliance_config_invalid")
    assert ledger_bytes(ws) == ledger_before


@MARKDOWN
@DOORS
@pytest.mark.parametrize("how", BROKEN)
def test_a_config_that_cannot_be_used_refuses_the_rejection(ws, door, how, monkeypatch) -> None:
    """A strict policy in a file that no longer reads: off would store the key, so the door refuses."""
    pid = stage(ws)
    set_policy(ws, "reject")
    before, ledger_before = text(ws, PROPOSED), ledger_bytes(ws)
    path = break_config(ws, how)
    try:
        ok, out, _reply = _reject(door, ws, pid, REASON, monkeypatch)
    finally:
        mend_config(path)
    assert not ok
    _refused_unchanged(ws, pid, before, out, "compliance_config_invalid")
    assert ledger_bytes(ws) == ledger_before


@MARKDOWN
@DOORS
def test_a_failing_plugin_refuses_with_the_stable_key(ws, door, tmp_path, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    before = text(ws, PROPOSED)
    ok, out, _reply = _reject(door, ws, pid, f"rejecting: detector-crash {GITHUB_CANARY}", monkeypatch)
    assert not ok
    _refused_unchanged(ws, pid, before, out, "compliance_detector_failed")
    assert "provider detail" not in out and "detector-crash" not in out and GITHUB_CANARY not in out
    assert files_holding(ws, GITHUB_CANARY) == []


@MARKDOWN
@DOORS
def test_the_workspace_chain_decides_its_plugin_and_its_detector_subset(ws, door, tmp_path, monkeypatch) -> None:
    pid = stage(ws)
    set_policy(ws, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    ok, _out, _reply = _reject(door, ws, pid, f"rejecting: {PLUGIN_CANARY} and {AWS_CANARY}", monkeypatch)
    assert ok
    assert files_holding(ws, PLUGIN_CANARY) == [], "a value the workspace's plugin finds reached disk"
    assert f"[REDACTED:{PLUGIN}]" in text(ws, PROPOSED)
    assert AWS_CANARY in text(ws, PROPOSED), "the subset names github_token only"


@MARKDOWN
def test_the_screen_runs_after_the_status_check(ws, monkeypatch) -> None:
    """A proposal the status check refuses is never screened: the ledger stays as it was."""
    pid = stage(ws)
    assert _reject("mcp", ws, pid, CLEAN, monkeypatch)[0]
    set_policy(ws, "redact")
    from mind_mem import apply_engine

    apply_engine._mark_proposal_status(apply_engine.find_proposal(ws, pid)[1], pid, "applied")
    before = ledger_bytes(ws)
    ok, out, _reply = _reject("mcp", ws, pid, REASON, monkeypatch)
    assert not ok and "cannot reject proposal in status 'applied'" in out
    assert ledger_bytes(ws) == before
