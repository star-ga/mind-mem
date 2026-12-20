# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The rollback reason passes the workspace's pre-write redaction policy before it reaches disk.

``apply_engine.rollback`` writes the operator's reason into the snapshot's
``APPLY_RECEIPT.md`` and into the proposal file. Up to this change those two
writes took the reason as given: a credential pasted into a reason was stored
in clear even in a workspace whose ``v4.redaction`` policy screens every other
governed write. Now the reason is screened once, before anything is restored:

* ``redact``: both files hold the redacted form, never the value;
* ``reject``: the rollback is refused before the restore, and nothing changes;
* ``off`` (the default): the reason is stored as written (the control that
  proves the tests read the files the rollback writes).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

import pytest
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem import apply_engine
from mind_mem.spec_binding import SpecBindingManager

# A GitHub-token shape, built at run time so the source holds no such literal.
LEAK_CANARY = "ghp_" + "rollbackreason" + "0" * 24
REASON = f"reverting: the change quoted {LEAK_CANARY} by mistake"
PROPOSED = os.path.join("intelligence", "proposed", "DECISIONS_PROPOSED.md")


def _policy(ws_path: str, mode: str) -> None:
    """Set the redaction policy and re-attest the config, as an operator does after an intended edit."""
    cfg = Path(ws_path, "mind-mem.json")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data.setdefault("v4", {})["redaction"] = {"enabled": True, "mode": mode, "detectors": ["github_token"]}
    cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
    SpecBindingManager(str(cfg)).rebind(str(cfg))


def _applied(ws_path: str, monkeypatch) -> tuple[str, str]:
    pid = _stage(ws_path)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws_path, pid)
    assert ok, message
    return pid, os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))


def _rollback(ws_path: str, snap: str, reason: str) -> bool:
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(apply_engine.rollback(ws_path, snap, reason=reason))


def _files_holding(ws_path: str, needle: str) -> list[str]:
    hits = []
    for root, _dirs, files in os.walk(ws_path):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                if needle.encode("utf-8") in handle.read():
                    hits.append(os.path.relpath(path, ws_path))
    return sorted(hits)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_default_policy_stores_the_reason_as_written(ws, monkeypatch) -> None:
    """Control: the receipt and the proposal file are the two files the reason reaches."""
    pid, snap = _applied(ws, monkeypatch)
    assert _rollback(ws, snap, REASON)
    assert _status(ws, pid) == "rolled_back"
    assert LEAK_CANARY in _receipt(ws, snap)
    assert LEAK_CANARY in Path(ws, PROPOSED).read_text(encoding="utf-8")


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_redact_policy_stores_the_redacted_reason_in_the_receipt_and_the_proposal(ws, monkeypatch) -> None:
    pid, snap = _applied(ws, monkeypatch)
    _policy(ws, "redact")
    assert _rollback(ws, snap, REASON)
    assert _status(ws, pid) == "rolled_back"
    receipt = _receipt(ws, snap)
    assert "Result: rolled_back" in receipt
    assert "[REDACTED:github_token]" in receipt, receipt
    assert "[REDACTED:github_token]" in Path(ws, PROPOSED).read_text(encoding="utf-8")
    assert _files_holding(ws, LEAK_CANARY) == [], "the rollback stored the canary in clear"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_reject_policy_refuses_the_rollback_before_the_restore(ws, monkeypatch) -> None:
    pid, snap = _applied(ws, monkeypatch)
    _policy(ws, "reject")
    corpus_before = Path(ws, "decisions", "DECISIONS.md").read_text(encoding="utf-8")
    assert not _rollback(ws, snap, REASON)
    assert _status(ws, pid) == "applied", "a refused rollback changed the proposal status"
    assert "RolledBack:" not in _receipt(ws, snap)
    assert Path(ws, "decisions", "DECISIONS.md").read_text(encoding="utf-8") == corpus_before, "the refused rollback restored"
    assert _files_holding(ws, LEAK_CANARY) == []
    assert _rollback(ws, snap, "reverting: the change was wrong"), "a clean reason under the same policy is admitted"
    assert _status(ws, pid) == "rolled_back"
