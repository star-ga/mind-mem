"""One credential is one approval identity on every transport.

The static tokens name the same principal on MCP HTTP, REST and the stdlib
HTTP transport: ``MIND_MEM_ADMIN_TOKEN`` is ``mind-mem-admin`` and
``MIND_MEM_TOKEN`` is ``mind-mem-user``. Regression: REST named the admin
token ``admin``, so its holder staged a proposal over MCP HTTP and approved
it over REST as a second identity. The older names ``admin`` and ``user``
are the same identity as the canonical ones, so a stamp written before the
rename refuses the same holder.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Iterator

import pytest

from mind_mem import apply_engine
from mind_mem.apply_engine import find_proposal
from mind_mem.approval_identity import ADMIN_PRINCIPAL, USER_PRINCIPAL, approval_refusal, graph_approval_refusal
from mind_mem.governance_gate import evict_gate
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mm_cli import config_set

TARGET = "D-20261212-201"
ADMIN_TOKEN = "fixture-admin-credential-0123456789abcdef"
USER_TOKEN = "fixture-user-credential-0123456789abcdef"
TOKENS = {"admin": (ADMIN_TOKEN, ADMIN_PRINCIPAL), "user": (USER_TOKEN, USER_PRINCIPAL)}


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from mind_mem.mcp.infra import rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda ws: (True, ["validate: PASS (patched)"]))
    path = str(tmp_path / "ws")
    init(path)
    config_set(os.path.join(path, "mind-mem.json"), "governance_mode", "propose")
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{TARGET}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: the build uses tool A\n")
        handle.write("Rationale: chosen in review\nTags: build\n")
    for name in ("MIND_MEM_API_KEY_DB", "MIND_MEM_TOKENS", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_ACL_DISABLED", "MIND_MEM_SCOPE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", raising=False)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("MIND_MEM_TOKEN", USER_TOKEN)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    yield path
    evict_gate(path)


def _mcp_token(token: str) -> Any:
    """The access token the MCP HTTP verifier gives for *token*."""
    from fastmcp.server.auth import StaticTokenVerifier

    from mind_mem.mcp.infra.http_auth import _build_http_auth_tokens

    found = asyncio.run(StaticTokenVerifier(tokens=_build_http_auth_tokens()).verify_token(token))
    assert found is not None
    return found


def _rest_client(ws: str) -> Any:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    return TestClient(rest.create_app(ws), raise_server_exceptions=False)


def _target_bytes(ws: str) -> bytes:
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "rb") as handle:
        return handle.read()


# --- (i) each static credential has one principal on every transport ---


@pytest.mark.parametrize("which", sorted(TOKENS))
def test_each_static_credential_is_one_principal_on_every_transport(ws: str, which: str) -> None:
    from mind_mem.api.rest import _verify_bearer
    from mind_mem.mcp.infra.http_auth import static_principal

    token, principal = TOKENS[which]
    mcp = _mcp_token(token)
    assert mcp.claims["sub"] == principal and mcp.client_id == principal  # MCP HTTP
    assert _verify_bearer(token)[:2] == (True, principal)  # REST
    assert static_principal(token) == principal  # the stdlib HTTP transport
    assert static_principal("fixture-other-credential") == "" and static_principal("") == ""


def _consolidate_stamp(ws: str, monkeypatch: pytest.MonkeyPatch, token: str) -> list[str]:
    """Serve the stdlib HTTP transport, call ``POST /consolidate`` with *token*, return the stamp its stamp writer reads."""
    import http.client
    import socket

    from mind_mem import dream_cycle
    from mind_mem.approval_identity import proposer_stamp
    from mind_mem.http_transport import serve_http
    from mind_mem.protection import AUTH_HEADER

    seen: list[str] = []
    monkeypatch.setattr(dream_cycle, "run_dream_cycle", lambda *_a, **_k: seen.append(proposer_stamp()["ProposedBy"]))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    _thread, stop = serve_http(workspace=ws, port=port, host="127.0.0.1")
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("POST", "/consolidate", body=json.dumps({"dry_run": True}), headers={AUTH_HEADER: token})
        status = conn.getresponse().status
        conn.close()
    finally:
        stop()
    assert status == 200, status
    return seen


def test_the_stdlib_http_transport_binds_the_canonical_principal_at_the_stamp_writer(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``POST /consolidate`` reaches a stamp writer: its proposer is the canonical principal, not a token digest."""
    assert _consolidate_stamp(ws, monkeypatch, ADMIN_TOKEN) == [ADMIN_PRINCIPAL]
    monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN")
    monkeypatch.setenv("MIND_MEM_HTTP_SINGLE_TIER", "1")  # the operator's choice: the user token reaches the admin route
    assert _consolidate_stamp(ws, monkeypatch, USER_TOKEN) == [USER_PRINCIPAL]


# --- (ii) stage on one transport, approve on the other, one credential ---


def _stage_mcp_http(ws: str, monkeypatch: pytest.MonkeyPatch, token: str) -> str:
    from mind_mem.mcp.infra import acl
    from mind_mem.mcp.tools.governance import propose_update

    access = _mcp_token(token)
    monkeypatch.setattr(acl, "get_access_token", lambda: access)
    with use_workspace(ws):
        reply = json.loads(
            propose_update(block_type="decision", statement="the build uses tool B", rationale="tool B replaced tool A", supersedes=TARGET)
        )
    monkeypatch.setattr(acl, "get_access_token", lambda: None)
    assert "proposal_id" in reply, reply
    return str(reply["proposal_id"])


def _stage_rest(ws: str, monkeypatch: pytest.MonkeyPatch, token: str) -> str:
    """REST authenticates and binds the caller; the tool body stages a supersede proposal through the real sink."""
    from mind_mem.mcp.tools import governance

    real, staged = governance.propose_update, []

    def _with_supersede(**kwargs: Any) -> str:
        raw = str(real(**{**kwargs, "supersedes": TARGET}))
        staged.append(json.loads(raw).get("proposal_id"))
        return raw

    monkeypatch.setattr(governance, "propose_update", _with_supersede)
    body = {"block_type": "decision", "statement": "the build uses tool B", "rationale": "tool B replaced tool A"}
    with _rest_client(ws) as client:
        reply = client.post("/v1/propose_update", json=body, headers={"Authorization": f"Bearer {token}"})
    monkeypatch.setattr(governance, "propose_update", real)
    assert reply.status_code == 200 and staged and staged[0], reply.text
    return str(staged[0])


def _approve_mcp_http(ws: str, monkeypatch: pytest.MonkeyPatch, token: str, pid: str) -> dict[str, Any]:
    from mind_mem.mcp.infra import acl
    from mind_mem.mcp.tools.governance import approve_apply

    access = _mcp_token(token)
    monkeypatch.setattr(acl, "get_access_token", lambda: access)
    with use_workspace(ws):
        out = json.loads(approve_apply(pid, dry_run=False))
    monkeypatch.setattr(acl, "get_access_token", lambda: None)
    return dict(out)


def _approve_rest(ws: str, monkeypatch: pytest.MonkeyPatch, token: str, pid: str) -> dict[str, Any]:
    with _rest_client(ws) as client:
        reply = client.post("/v1/approve_apply", json={"proposal_id": pid, "dry_run": False}, headers={"Authorization": f"Bearer {token}"})
    return {
        "http_status": reply.status_code,
        **(reply.json() if reply.headers.get("content-type", "").startswith("application/json") else {}),
    }


def _plant_stamp(ws: str, pid: str, stamp: str) -> None:
    path = find_proposal(ws, pid)[1] or ""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(f"ProposedBy: {ADMIN_PRINCIPAL}\n", f"ProposedBy: {stamp}\n", 1))


STAGE = {"mcp_http": _stage_mcp_http, "rest": _stage_rest}
APPROVE = {"mcp_http": _approve_mcp_http, "rest": _approve_rest}


@pytest.mark.parametrize("approve_on", sorted(APPROVE))
@pytest.mark.parametrize("stage_on", sorted(STAGE))
def test_the_admin_token_cannot_approve_its_own_proposal_on_any_transport_pair(
    ws: str, monkeypatch: pytest.MonkeyPatch, stage_on: str, approve_on: str
) -> None:
    pid = _stage_mcp_http(ws, monkeypatch, ADMIN_TOKEN) if stage_on == "mcp_http" else _stage_rest(ws, monkeypatch, ADMIN_TOKEN)
    assert find_proposal(ws, pid)[0]["ProposedBy"] == ADMIN_PRINCIPAL
    before = _target_bytes(ws)
    out = APPROVE[approve_on](ws, monkeypatch, ADMIN_TOKEN, pid)
    assert out.get("status") != "applied" and f"Self-approval refused: {ADMIN_PRINCIPAL}" in json.dumps(out), out
    assert _target_bytes(ws) == before and find_proposal(ws, pid)[0]["Status"] == "staged"


@pytest.mark.parametrize("approve_on", sorted(APPROVE))
def test_the_user_token_approves_nothing_it_staged(ws: str, monkeypatch: pytest.MonkeyPatch, approve_on: str) -> None:
    """The user token stages nothing over MCP HTTP or REST (admin scope); a proposal stamped with its principal stays staged."""
    from mind_mem.mcp.infra import acl
    from mind_mem.mcp.tools.governance import propose_update

    access = _mcp_token(USER_TOKEN)
    monkeypatch.setattr(acl, "get_access_token", lambda: access)
    with use_workspace(ws):
        assert "requires admin scope" in propose_update(block_type="decision", statement="the build uses tool C", rationale="r" * 9)
    pid = _stage_mcp_http(ws, monkeypatch, ADMIN_TOKEN)
    _plant_stamp(ws, pid, USER_PRINCIPAL)  # as staged by the user principal (the stdlib HTTP transport stamps it)
    before = _target_bytes(ws)
    out = APPROVE[approve_on](ws, monkeypatch, USER_TOKEN, pid)
    assert out.get("status") != "applied", out
    assert _target_bytes(ws) == before and find_proposal(ws, pid)[0]["Status"] == "staged"
    assert approval_refusal({"ProposedBy": USER_PRINCIPAL}, "user", pid)  # REST named this token "user" before


def test_control_a_second_named_admin_approves_the_proposal(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastmcp.server.auth import AccessToken

    from mind_mem.mcp.infra import acl
    from mind_mem.mcp.tools.governance import approve_apply

    pid = _stage_mcp_http(ws, monkeypatch, ADMIN_TOKEN)
    second = AccessToken(
        token="fixture-second", client_id="fixture-second-admin", scopes=["user", "admin"], claims={"sub": "fixture-second-admin"}
    )
    monkeypatch.setattr(acl, "get_access_token", lambda: second)
    with use_workspace(ws):
        out = json.loads(approve_apply(pid, dry_run=False))
    assert out.get("status") == "applied", out
    assert "the build uses tool B" in _target_bytes(ws).decode("utf-8")


# --- (iii) a stamp written under the older name refuses the same credential ---


@pytest.mark.parametrize("approve_on", sorted(APPROVE))
@pytest.mark.parametrize("stamp", ["admin", "mind-mem-admin", " Admin ", "MIND-MEM-ADMIN"])
def test_a_planted_admin_stamp_refuses_the_admin_token(ws: str, monkeypatch: pytest.MonkeyPatch, stamp: str, approve_on: str) -> None:
    pid = _stage_mcp_http(ws, monkeypatch, ADMIN_TOKEN)
    _plant_stamp(ws, pid, stamp.strip())
    assert find_proposal(ws, pid)[0]["ProposedBy"] == stamp.strip()
    before = _target_bytes(ws)
    out = APPROVE[approve_on](ws, monkeypatch, ADMIN_TOKEN, pid)
    assert out.get("status") != "applied" and "Self-approval refused" in json.dumps(out), out
    assert _target_bytes(ws) == before


@pytest.mark.parametrize("stamp", ["admin", ADMIN_PRINCIPAL])
def test_a_planted_admin_graph_stamp_refuses_the_admin_token(ws: str, monkeypatch: pytest.MonkeyPatch, stamp: str) -> None:
    from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
    from mind_mem.mcp.infra import acl
    from mind_mem.mcp.tools.graph import approve_edge, propose_edge

    with use_workspace(ws):
        pid = json.loads(propose_edge("STARGA", "supports", "MIND", "D-20261212-401", 0.8))["proposal_id"]
        with KnowledgeGraph(default_db_path(ws)) as kg:
            kg._conn.execute("UPDATE edge_proposals SET metadata = ? WHERE proposal_id = ?", (json.dumps({"proposer": stamp}), pid))
            kg._conn.commit()
        access = _mcp_token(ADMIN_TOKEN)
        monkeypatch.setattr(acl, "get_access_token", lambda: access)
        out = json.loads(approve_edge(pid))
    assert "Self-approval refused" in str(out.get("error")), out
    from mind_mem.api.rest import _verify_bearer

    assert graph_approval_refusal({"proposer": stamp}, _verify_bearer(ADMIN_TOKEN)[1], pid)  # REST names the same identity


@pytest.mark.parametrize("stamp", ["user", USER_PRINCIPAL])
@pytest.mark.parametrize("approver", ["user", USER_PRINCIPAL])
def test_a_planted_user_stamp_refuses_the_user_principal(stamp: str, approver: str) -> None:
    assert "Self-approval refused" in str(approval_refusal({"ProposedBy": stamp}, approver, "P-1"))
    assert "Self-approval refused" in str(graph_approval_refusal({"proposer": stamp}, approver, "P-1"))
    assert approval_refusal({"ProposedBy": stamp}, ADMIN_PRINCIPAL, "P-1") is None  # another principal still approves


# --- the namespace ACL entry of the older name still applies ---


@pytest.mark.parametrize(("principal", "legacy"), [(ADMIN_PRINCIPAL, "admin"), (USER_PRINCIPAL, "user")])
def test_a_static_principal_uses_the_acl_entry_of_its_older_name(tmp_path: Any, principal: str, legacy: str) -> None:
    from mind_mem.namespaces import NamespaceManager

    wide = {"namespaces": ["shared", "agents/*"], "read": ["shared", "agents/*"], "write": ["shared", "agents/*"]}
    narrow = {"namespaces": ["shared"], "read": ["shared"], "write": []}
    agents = {legacy: wide, "mind-mem-*": narrow, "*": narrow}
    with open(tmp_path / "mind-mem-acl.json", "w", encoding="utf-8") as handle:
        json.dump({"default_policy": "deny", "agents": agents}, handle)
    assert NamespaceManager(str(tmp_path), principal).can_write("shared/x.md")  # the legacy entry, before the pattern step
    assert not NamespaceManager(str(tmp_path), "mind-mem-other").can_write("shared/x.md")  # control: the pattern entry
    with open(tmp_path / "mind-mem-acl.json", "w", encoding="utf-8") as handle:
        json.dump({"default_policy": "deny", "agents": {**agents, principal: narrow}}, handle)
    assert not NamespaceManager(str(tmp_path), principal).can_write("shared/x.md")  # its own entry wins
