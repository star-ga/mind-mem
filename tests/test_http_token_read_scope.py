# Copyright 2026 STARGA, Inc.
"""One token reads one set of blocks: ``mm http-serve`` gives what REST gives, and the whole workspace when the operator says so."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from _slow_peer import free_port

from mind_mem.http_transport import AUTH_HEADER, serve_http
from mind_mem.init_workspace import init

USER = "fixture-user-credential-0123456789abcdef"
ADMIN = "fixture-admin-credential-0123456789abcde"
ROOT, SHARED, OWN, OTHER = "D-20261201-001", "D-20261201-002", "D-20261201-003", "D-20261201-004"
PLACES = {ROOT: "", SHARED: "shared", OWN: "agents/mind-mem-user", OTHER: "agents/alice"}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in ("MIND_MEM_TOKENS", "MIND_MEM_API_KEY_DB", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_HTTP_WHOLE_CORPUS"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    for block_id, place in PLACES.items():
        folder = root / place / "decisions"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "DECISIONS.md", "a", encoding="utf-8") as handle:
            handle.write(
                f"\n[{block_id}]\nType: decision\nDate: 2026-12-01\nStatus: active\nStatement: the harbour sensor {block_id} is green\n"
            )
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    return str(root)


@pytest.fixture
def port(ws: str) -> Iterator[int]:
    port = free_port()
    _thread, stop = serve_http(workspace=ws, port=port)
    try:
        yield port
    finally:
        stop()


def _ask(port: int, token: str | None, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        headers = {AUTH_HEADER: token} if token else {}
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        reply = conn.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        conn.close()


def _ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row.get("_id") or row.get("id") or row.get("block_id")) for row in rows} & set(PLACES)


def _served(port: int, token: str | None) -> dict[str, set[str]]:
    query = _ask(port, token, "POST", "/query", {"query": "harbour sensor", "limit": 50})[1]
    walk = _ask(port, token, "POST", "/walkthrough", {"topic": "harbour sensor", "limit": 50})[1]
    listing = _ask(port, token, "GET", "/memories")[1]
    return {"query": _ids(query["results"]), "walkthrough": _ids(walk["steps"]), "memories": _ids(listing["memories"])}


@pytest.mark.parametrize("token", [USER, ADMIN])
def test_a_token_reads_the_same_blocks_on_both_doors(ws: str, port: int, token: str) -> None:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    client, bearer = TestClient(rest.create_app(ws)), {"Authorization": f"Bearer {token}"}
    recalled = client.post("/v1/recall", json={"query": "harbour sensor", "limit": 50}, headers=bearer).json()
    readable = _ids(recalled["results"])
    assert SHARED in readable and not readable & {ROOT, OTHER}  # the set is a real one
    assert _served(port, token) == {"query": readable, "walkthrough": readable, "memories": readable}


def test_a_short_answer_names_its_bound_and_the_way_out(port: int) -> None:
    for method, path, body in (("POST", "/query", {"query": "harbour"}), ("GET", "/memories", None)):
        scope = _ask(port, USER, method, path, body)[1]["read_scope"]
        assert scope["principal"] == "mind-mem-user" and "MIND_MEM_HTTP_WHOLE_CORPUS=1" in scope["note"]


def test_a_token_does_not_read_as_another_agent(port: int) -> None:
    status, body = _ask(port, USER, "POST", "/query", {"query": "harbour", "agent_id": "alice"})
    assert status == 403 and "results" not in body and "MIND_MEM_HTTP_WHOLE_CORPUS=1" in body["error"]
    assert _ask(port, USER, "POST", "/query", {"query": "harbour", "agent_id": "mind-mem-user"})[0] == 200


def test_a_token_reads_the_whole_workspace_only_when_the_operator_says_so(ws: str, port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.http_read_scope import start_notice

    assert "MIND_MEM_HTTP_WHOLE_CORPUS=1" in start_notice(ws)
    for choice in ("0", "maybe"):
        monkeypatch.setenv("MIND_MEM_HTTP_WHOLE_CORPUS", choice)
        assert ROOT not in _served(port, USER)["memories"] and start_notice(ws) == ""
    monkeypatch.setenv("MIND_MEM_HTTP_WHOLE_CORPUS", "1")
    served = _served(port, USER)
    assert ROOT in served["query"] and ROOT in served["memories"]
    assert "read_scope" not in _ask(port, USER, "GET", "/memories")[1]


def test_a_door_without_a_token_reads_as_the_local_operator(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_MEM_TOKEN")
    monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN")
    port = free_port()
    _thread, stop = serve_http(workspace=ws, port=port, allow_unauthenticated_localhost=True)
    try:
        assert ROOT in _served(port, None)["memories"]
    finally:
        stop()


def test_a_token_of_the_command_line_reads_as_a_user_token(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_MEM_TOKEN")
    port = free_port()
    _thread, stop = serve_http(workspace=ws, port=port, token=USER)
    try:
        assert _served(port, USER)["memories"] == {SHARED}
    finally:
        stop()
