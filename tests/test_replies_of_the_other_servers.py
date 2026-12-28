# Copyright 2026 STARGA, Inc.
"""REST and gRPC hand a tool reply on by the rule of the MCP server: no path of this server in a diagnostic text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem.init_workspace import init
from mind_mem.mcp.tools import governance

ADMIN = "an-admin-token-of-this-test-0123456789"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "ws"
    init(str(root))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    receipt = root / "intelligence" / "applied" / "20261227-101500" / "APPLY_RECEIPT.md"
    kept = f"a memory names {root}/notes.md itself"
    reply = {"status": "applied", "message": f"Applied successfully. Receipt: {receipt}", "statement": kept}
    monkeypatch.setattr(governance, "approve_apply", lambda **_: json.dumps(reply))
    return str(root)


def _says(reply: dict[str, str], ws: str) -> None:
    where = "<workspace>/intelligence/applied/20261227-101500/APPLY_RECEIPT.md"
    assert reply["message"].replace("\\", "/") == f"Applied successfully. Receipt: {where}"
    assert reply["statement"] == f"a memory names {ws}/notes.md itself"  # a stored text passes as it is


def test_rest_names_the_receipt_without_the_folder_of_the_server(ws: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    body = {"proposal_id": "P-20261227-001", "dry_run": False}
    answer = TestClient(create_app(ws)).post("/v1/approve_apply", json=body, headers={"Authorization": f"Bearer {ADMIN}"})
    assert answer.status_code == 200, answer.text
    _says(answer.json(), ws)


def test_grpc_does_too(ws: str) -> None:
    from mind_mem.api.grpc_server import GovernanceRequest, handle_governance

    answer = handle_governance(GovernanceRequest(operation="approve", args={"proposal_id": "P-20261227-001"}))
    assert answer.ok
    _says(json.loads(answer.payload), ws)


def test_a_recall_over_grpc_does_too(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.api.grpc_server import RecallRequest, handle_recall
    from mind_mem.mcp.tools import recall

    monkeypatch.setattr(recall, "_recall_impl", lambda **_: json.dumps({"error": f"cannot read {ws}/decisions"}))
    assert ws not in handle_recall(RecallRequest(query="quartz")).payload
