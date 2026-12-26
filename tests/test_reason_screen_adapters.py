# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Each adapter door of a rollback reaches the reason screen: REST, gRPC and the ``staged_change`` dispatcher.

One ``reject``-mode cell per door through its real entry point: the rollback
is refused with the stable key, nothing changes, no file holds the value,
and the reply holds no value.
"""

from __future__ import annotations

import json
import os

import pytest
from _reason_screen_fixtures import CLEAN, GITHUB_CANARY, REASON, applied, files_holding, set_policy, text
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem.approval_identity import approving_as, local_operator

CORPUS = os.path.join("decisions", "DECISIONS.md")
MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _refused(ws_path: str, pid: str, snap: str, corpus_before: str, reply: object) -> None:
    assert _status(ws_path, pid) == "applied"
    assert "RolledBack:" not in _receipt(ws_path, snap)
    assert text(ws_path, CORPUS) == corpus_before
    assert files_holding(ws_path, GITHUB_CANARY) == []
    assert GITHUB_CANARY not in json.dumps(reply)


@MARKDOWN
def test_rest_rollback_is_refused_under_reject(ws, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    corpus_before = text(ws, CORPUS)
    token = "fixture-reason-screen-admin"
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", token)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with TestClient(create_app(ws), raise_server_exceptions=False) as client:
        headers = {"Authorization": f"Bearer {token}"}
        response = client.post("/v1/rollback_proposal", headers=headers, json={"receipt_ts": snap, "reason": REASON})
        reply = response.json()
        assert reply.get("error") == "redaction_refused", reply
        _refused(ws, pid, snap, corpus_before, reply)
        admitted = client.post("/v1/rollback_proposal", headers=headers, json={"receipt_ts": snap, "reason": CLEAN}).json()
    assert admitted.get("success") is True, admitted
    assert _status(ws, pid) == "rolled_back"


@MARKDOWN
def test_grpc_rollback_is_refused_under_reject(ws, monkeypatch) -> None:
    from mind_mem.api.grpc_server import GovernanceRequest, handle_governance

    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    corpus_before = text(ws, CORPUS)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with approving_as(local_operator()):  # the caller is the one that approved
        response = handle_governance(GovernanceRequest(operation="rollback", args={"receipt_ts": snap, "reason": REASON}))
    assert response.ok is False, "a refused rollback must not read as ok"
    reply = json.loads(response.payload)
    assert reply["error"] == "redaction_refused", reply
    _refused(ws, pid, snap, corpus_before, reply)


@MARKDOWN
def test_dispatcher_rollback_is_refused_under_reject(ws, monkeypatch) -> None:
    from mind_mem.mcp.tools.public import staged_change

    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    corpus_before = text(ws, CORPUS)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with approving_as(local_operator()):  # the caller is the one that approved
        reply = json.loads(staged_change("rollback", receipt_ts=snap, rationale=REASON))
    assert reply["error"] == "redaction_refused", reply
    _refused(ws, pid, snap, corpus_before, reply)
