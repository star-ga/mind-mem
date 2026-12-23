# Copyright 2026 STARGA, Inc.
"""What a gRPC client gets when the store of the workspace refuses: the code, the cause and a status, never a raw error."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="the api package needs the api extra")

from _sealed_twin import without_key  # noqa: E402
from test_sealed_proposal_append import _seal, sealed_workspace  # noqa: E402

from mind_mem.api import grpc_server  # noqa: E402
from mind_mem.api.grpc_server import GovernanceRequest, RecallRequest, handle_governance, handle_recall  # noqa: E402
from mind_mem.storage.refusal import StoreRefused  # noqa: E402

RECALL = "mind_mem.mcp.tools.recall._recall_impl"
TOOLS = {"propose": "propose_update", "approve": "approve_apply", "rollback": "rollback_proposal", "scan": "scan"}


def _refuse(**_kwargs: Any) -> str:
    raise StoreRefused("DECISIONS.md is a sealed corpus file", cause="passphrase_missing", workspace="/srv/private/ws")


def _body(payload: str) -> dict[str, Any]:
    assert "DECISIONS.md" not in payload and "StoreRefused" not in payload and "/srv" not in payload
    body: dict[str, Any] = json.loads(payload)
    assert (body["code"], body["cause"], body["workspace"]) == ("encrypted_store_refused", "passphrase_missing", "ws")
    return body


@pytest.fixture
def servicer(monkeypatch: pytest.MonkeyPatch) -> Any:
    codes = SimpleNamespace(FAILED_PRECONDITION="FAILED_PRECONDITION")
    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(StatusCode=codes))
    return grpc_server._build_servicer()


class _Context:
    """The part of a servicer context that the transport uses."""

    def __init__(self) -> None:
        self.told: dict[str, str] = {}

    def invocation_metadata(self) -> tuple[()]:
        return ()

    def set_code(self, code: str) -> None:
        self.told["code"] = code

    def set_details(self, details: str) -> None:
        self.told["details"] = details


def test_a_recall_on_a_sealed_workspace_with_no_key_gives_the_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _path = sealed_workspace(tmp_path, monkeypatch)
    decisions = Path(ws, "decisions", "DECISIONS.md")
    decisions.write_text("[D-20261201-001]\nDate: 2026-12-01\nStatus: active\nStatement: The alpha plan.\n", encoding="utf-8")
    _seal(ws, str(decisions))
    without_key(Path(ws), monkeypatch)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _body(handle_recall(RecallRequest(query="alpha plan")).payload)


@pytest.mark.parametrize("operation", sorted(TOOLS))
def test_each_governance_operation_gives_the_refusal(monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    monkeypatch.setattr(f"mind_mem.mcp.tools.governance.{TOOLS[operation]}", _refuse)
    answer = handle_governance(GovernanceRequest(operation=operation))
    assert answer.ok is False and answer.error is None
    _body(answer.payload)


@pytest.mark.parametrize("method", ["Recall", "Governance"])
def test_the_client_reads_the_refusal_from_the_status(monkeypatch: pytest.MonkeyPatch, servicer: Any, method: str) -> None:
    monkeypatch.setattr(RECALL, _refuse)
    monkeypatch.setattr("mind_mem.mcp.tools.governance.scan", _refuse)
    context = _Context()
    answer = getattr(servicer, method)({"query": "alpha"} if method == "Recall" else {"operation": "scan"}, context)
    _body(answer["payload"])
    assert context.told == {"code": "FAILED_PRECONDITION", "details": answer["payload"]}


def test_an_answer_that_only_quotes_the_code_gets_no_status(monkeypatch: pytest.MonkeyPatch, servicer: Any) -> None:
    said = json.dumps({"count": 1, "results": [{"excerpt": "encrypted_store_refused"}]})
    monkeypatch.setattr(RECALL, lambda **_kwargs: said)
    context = _Context()
    assert servicer.Recall({"query": "alpha"}, context)["payload"] == said and context.told == {}


def test_an_error_that_is_no_refusal_is_raised_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(**_kwargs: Any) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(RECALL, broken)
    with pytest.raises(RuntimeError, match="boom"):
        handle_recall(RecallRequest(query="alpha"))
