# Copyright 2026 STARGA, Inc.
"""What the HTTP doors do with a request: the query limit, the JSON of a body, the Origin of a page, the rate budgets."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from _slow_peer import free_port

from mind_mem.http_transport import AUTH_HEADER, serve_http
from mind_mem.init_workspace import init
from mind_mem.served_ledger import read_served_runs

USER = "fixture-user-credential-0123456789abcdef"
ADMIN = "fixture-admin-credential-0123456789abcde"
CREDENTIALS = ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN", "MIND_MEM_API_KEY_DB", "OIDC_ISSUER", "OIDC_AUDIENCE")
LIMIT = 8192
_BLOCK = "\n[D-20261201-001]\nType: decision\nDate: 2026-12-01\nStatus: active\nStatement: the harbour sensor uses green\n"

Ask = Callable[..., tuple[int, dict[str, Any]]]


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    with open(root / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(_BLOCK)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return str(root)


def _asker(port: int, token: str | None) -> Ask:
    def ask(
        method: str, path: str, body: Any = None, headers: dict[str, str] | None = None, sent: str | None = token
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            raw = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
            conn.request(method, path, body=raw, headers={**({AUTH_HEADER: sent} if sent else {}), **(headers or {})})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            conn.close()

    ask.port = port  # type: ignore[attr-defined]
    return ask


@pytest.fixture
def door(ws: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Ask]:
    """``mm http-serve`` with a user token and an admin token."""
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    port = free_port()
    _thread, stop = serve_http(workspace=ws, port=port)
    try:
        yield _asker(port, USER)
    finally:
        stop()


@pytest.fixture
def rest(ws: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest as module

    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    return TestClient(module.create_app(ws), raise_server_exceptions=False)


# -- the query -----------------------------------------------------------


@pytest.mark.parametrize(("path", "field"), [("/query", "query"), ("/walkthrough", "topic")])
def test_a_query_past_the_limit_is_refused_with_the_limit(door: Ask, path: str, field: str) -> None:
    assert door("POST", path, {field: "a" * LIMIT})[0] == 200
    status, body = door("POST", path, {field: "a" * (LIMIT + 1)})
    assert status == 400 and str(LIMIT) in body["error"]


def test_every_door_has_the_one_query_limit() -> None:
    from mind_mem import abstention_eval, chat_memory
    from mind_mem.api.rest import RecallRequest
    from mind_mem.mcp.tools import chat, guardrails, recall
    from mind_mem.request_text import MAX_QUERY_CHARS

    limits = {recall._MAX_QUERY_LEN, guardrails._MAX_QUERY_LEN, chat._MAX_QUESTION_LEN, chat_memory.MAX_QUESTION_CHARS}
    limits |= {abstention_eval._MAX_QUERY_LEN, MAX_QUERY_CHARS, RecallRequest.model_json_schema()["properties"]["query"]["maxLength"]}
    assert limits == {LIMIT}


def test_a_query_with_a_lone_surrogate_gives_no_content(door: Ask, ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_HTTP_WHOLE_CORPUS", "1")  # the block of this test is at the root
    before = len(read_served_runs(ws))
    status, body = door("POST", "/query", b'{"query": "harbour \\ud800"}')
    assert status == 400 and "UTF-8" in body["reason"] and "results" not in body
    assert len(read_served_runs(ws)) == before
    status, body = door("POST", "/query", b'{"query": "harbour \\ud83d\\ude00"}')  # control: a pair is one character
    assert status == 200 and body["count"] == 1
    assert len(read_served_runs(ws)) == before + 1


def test_a_recall_of_the_library_with_a_lone_surrogate_leaves_its_row(ws: str) -> None:
    from mind_mem.recall import recall

    before = len(read_served_runs(ws))
    served = recall(ws, "harbour \udcff")
    assert len(served) == 1
    assert len(read_served_runs(ws)) == before + 1


def test_the_hash_of_a_plain_query_is_the_one_of_stored_rows() -> None:
    from mind_mem.recall_digests import query_hash

    assert query_hash("harbour sensor") == "391ab4ec7b843a45eae0b828c7b9233446bb330020599269d2a7c10baa66938d"


# -- the JSON of a body --------------------------------------------------

_ODD_BODIES = {
    "deep": b'{"query": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",
    "long-integer": b'{"query": "harbour", "limit": ' + b"9" * 5000 + b"}",
    "infinite": b'{"query": "harbour", "limit": 1e999}',
    "nan": b'{"query": "harbour", "limit": NaN}',
}


@pytest.mark.parametrize("body", _ODD_BODIES.values(), ids=_ODD_BODIES.keys())
def test_an_odd_body_gets_a_400_and_the_server_goes_on(door: Ask, body: bytes) -> None:
    status, answer = door("POST", "/query", body)
    assert status == 400 and answer["error"] == "bad request body" and answer["reason"]
    assert door("POST", "/query", {"query": "harbour"})[0] == 200


@pytest.mark.parametrize("body", [*_ODD_BODIES.values(), b'{"query": "harbour \\ud800"}'], ids=[*_ODD_BODIES, "surrogate"])
def test_rest_refuses_an_odd_body(rest: Any, body: bytes) -> None:
    headers = {"Authorization": f"Bearer {USER}", "Content-Type": "application/json"}
    assert rest.post("/v1/recall", content=body, headers=headers).status_code in (400, 422)
    assert rest.post("/v1/recall", json={"query": "harbour"}, headers=headers).status_code == 200


def test_rest_still_names_the_wrong_value(rest: Any) -> None:
    answer = rest.post("/v1/recall", json={"query": "harbour", "limit": 9000}, headers={"Authorization": f"Bearer {USER}"})
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["input"] == 9000 and answer.json()["detail"][0]["loc"] == ["body", "limit"]


# -- the Origin of a page ------------------------------------------------


@pytest.mark.parametrize("origin", ["http://127.0.0.1", "http://localhost", "http://localhost:1", "https://other.example", "null"])
def test_a_page_of_another_port_is_refused(door: Ask, origin: str) -> None:
    assert door("GET", "/status", headers={"Origin": origin})[0] == 403


@pytest.mark.parametrize("name", ["127.0.0.1", "localhost"])
def test_the_page_of_the_door_itself_is_served(door: Ask, name: str) -> None:
    assert door("GET", "/status", headers={"Origin": f"http://{name}:{door.port}"})[0] == 200  # type: ignore[attr-defined]
    assert door("GET", "/status")[0] == 200


def test_a_door_without_a_token_has_the_same_origin_rule(ws: str) -> None:
    port = free_port()
    _thread, stop = serve_http(workspace=ws, port=port, allow_unauthenticated_localhost=True)
    try:
        ask = _asker(port, None)
        assert ask("POST", "/query", {"query": "harbour"}, {"Origin": "http://localhost"})[0] == 403
        assert ask("POST", "/query", {"query": "harbour"}, {"Origin": f"http://localhost:{port}"})[0] == 200
    finally:
        stop()


# -- the rate budgets ----------------------------------------------------


@pytest.fixture
def small_budget(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("MIND_MEM_HTTP_RATE_MAX_CALLS", "5")
    return 5


@pytest.mark.parametrize("wrong", [None, "no-such-token"])
def test_requests_without_a_credential_lock_out_no_token(small_budget: int, door: Ask, wrong: str | None) -> None:
    refused = [door("GET", "/status", sent=wrong)[0] for _ in range(small_budget + 2)]
    assert refused == [401] * small_budget + [429] * 2
    assert door("GET", "/status")[0] == 200
    assert door("GET", "/status", sent=ADMIN)[0] == 200


def test_each_token_has_its_own_budget_and_an_end(small_budget: int, door: Ask) -> None:
    assert [door("GET", "/status")[0] for _ in range(small_budget + 1)] == [200] * small_budget + [429]
    assert door("GET", "/status", sent=ADMIN)[0] == 200


def test_rest_limits_refused_credentials_and_not_the_holder_of_a_good_one(rest: Any) -> None:
    def ask(token: str) -> int:
        return int(rest.post("/v1/recall", json={"query": "harbour"}, headers={"Authorization": f"Bearer {token}"}).status_code)

    answers = [ask(f"wrong-{number}") for number in range(130)]
    assert answers[0] == 401 and answers[-1] == 429 and set(answers) == {401, 429}
    assert ask(USER) == 200


def test_the_forwarded_address_counts_only_for_a_named_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    from mind_mem.asgi_connections import uvicorn_options

    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    assert uvicorn.Config("x:y", **uvicorn_options("127.0.0.1")).proxy_headers is False
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "127.0.0.1")
    named = uvicorn.Config("x:y", **uvicorn_options("127.0.0.1"))
    assert named.proxy_headers is True and named.forwarded_allow_ips == "127.0.0.1"


@pytest.mark.parametrize("tls", [False, True])
def test_rest_hands_the_options_to_its_server(ws: str, monkeypatch: pytest.MonkeyPatch, tls: bool) -> None:
    import ssl

    import uvicorn

    from mind_mem.api import rest as module

    given: dict[str, Any] = {}
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)

    class Config:
        ssl = context

        def __init__(self, app: Any, **options: Any) -> None:
            given.update(options)

        def load(self) -> None:
            return None

    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    monkeypatch.setenv("MIND_MEM_TOKEN", USER)
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: given.update(options))
    monkeypatch.setattr(uvicorn, "Config", Config)
    if tls:
        module._floored_uvicorn_config(
            None, "127.0.0.1", 1, tls_certfile="c", tls_keyfile=None, tls_keyfile_password=None, tls_client_ca=None
        )
    else:
        module.run(host="127.0.0.1", port=1, workspace=ws)
    assert given["proxy_headers"] is False and given["http"] is not None
