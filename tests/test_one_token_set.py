"""One active token set: a token that one door retired opens none of them.

The doors are ``mm http-serve``, the REST API, MCP HTTP, gRPC and the ingest
webhook. Each is asked through its own request path.
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import shlex
import socket
import sys
import time
import types
import warnings
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from mind_mem.init_workspace import init

OLD = "fixture-retired-credential-0123456789abcd"
NEW = "fixture-current-credential-0123456789abcd"
ADMIN = "fixture-admin-credential-0123456789abcde"
ADMIN_OLD = "fixture-admin-retired-0123456789abcdefgh"

_ENV = (
    "MIND_MEM_TOKEN",
    "MIND_MEM_TOKENS",
    "MIND_MEM_ADMIN_TOKEN",
    "MIND_MEM_API_KEY_DB",
    "OIDC_ISSUER",
    "OIDC_AUDIENCE",
    "MIND_MEM_SCOPE",
    "MIND_MEM_ACL_DISABLED",
    "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST",
)


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    path = str(tmp_path / "ws")
    init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    return path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_status(port: int, method: str, path: str, headers: dict[str, str], body: bytes | None = None) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=body, headers=headers)
        return conn.getresponse().status
    finally:
        conn.close()


def _http_serve(ws: str, token: str) -> int:
    from mind_mem.http_transport import serve_http

    port = _free_port()
    _thread, stop = serve_http(workspace=ws, port=port, host="127.0.0.1")
    try:
        return _http_status(port, "GET", "/status", {"X-MindMem-Token": token})
    finally:
        stop()


def _rest(ws: str, token: str) -> int:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    client = TestClient(rest.create_app(ws), raise_server_exceptions=False)
    return client.post("/v1/recall", json={"query": "anything"}, headers={"Authorization": f"Bearer {token}"}).status_code


@pytest.fixture
def mcp_verifier(ws: str) -> Iterator[Any]:
    """Start MCP HTTP the way ``mind-mem-mcp --transport http`` does, up to the listener; give its verifier."""
    from mind_mem.mcp import server as srv

    previous = getattr(srv.mcp, "auth", None)

    def start() -> Any:
        with mock.patch.object(sys, "argv", ["mind-mem-mcp", "--transport", "http"]), mock.patch.object(srv.mcp, "run"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                srv.main()
        return srv.mcp.auth

    try:
        yield start
    finally:
        srv.mcp.auth = previous


def _mcp(verifier: Any, token: str) -> str | None:
    found = asyncio.run(verifier.verify_token(token))
    return None if found is None else found.claims["sub"]


class _Context:
    def __init__(self, token: str) -> None:
        self._metadata = [("authorization", f"Bearer {token}")] if token else []

    def invocation_metadata(self) -> list[tuple[str, str]]:
        return self._metadata


@pytest.fixture
def servicer(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The gRPC servicer as ``serve`` builds it; grpcio itself is not needed to call it."""
    from mind_mem.api import grpc_server

    monkeypatch.setitem(sys.modules, "grpc", types.ModuleType("grpc"))
    return grpc_server._build_servicer()


def _grpc_admitted(servicer: Any, token: str) -> bool:
    try:
        servicer.Recall({"query": "anything"}, _Context(token))
    except PermissionError:
        return False
    return True


def _ingest(token: str) -> bool:
    from mind_mem import ingest_webhook

    configured, active = ingest_webhook._credentials()
    assert configured
    return ingest_webhook._presents_credential({"X-MindMem-Token": token}, active)


def test_the_retired_token_opens_no_door_and_the_current_one_opens_each(
    ws: str, monkeypatch: pytest.MonkeyPatch, mcp_verifier: Any, servicer: Any
) -> None:
    from mind_mem.mcp.infra.http_auth import static_principal, verify_token

    monkeypatch.setenv("MIND_MEM_TOKEN", OLD)  # the server still has the variable of before the rotation
    monkeypatch.setenv("MIND_MEM_TOKENS", NEW)

    assert verify_token({"Authorization": f"Bearer {OLD}"}) is False
    assert verify_token({"Authorization": f"Bearer {NEW}"}) is True
    assert (_http_serve(ws, OLD), _http_serve(ws, NEW)) == (401, 200)
    assert (_rest(ws, OLD), _rest(ws, NEW)) == (401, 200)
    verifier = mcp_verifier()
    assert (_mcp(verifier, OLD), _mcp(verifier, NEW)) == (None, "mind-mem-user")
    assert (_grpc_admitted(servicer, ""), _grpc_admitted(servicer, OLD), _grpc_admitted(servicer, NEW)) == (False, False, True)
    assert (_ingest(OLD), _ingest(NEW)) == (False, True)
    assert (static_principal(OLD), static_principal(NEW)) == ("", "mind-mem-user")


def test_a_deployment_with_only_the_token_list_starts_every_door(
    ws: str, monkeypatch: pytest.MonkeyPatch, mcp_verifier: Any, servicer: Any
) -> None:
    from mind_mem.api import rest
    from mind_mem.mcp.server import _enforce_http_auth_or_localhost

    monkeypatch.setenv("MIND_MEM_TOKENS", NEW)
    assert rest._enforce_fail_closed("127.0.0.1", False) is None  # no SystemExit
    _enforce_http_auth_or_localhost("127.0.0.1", False)  # no SystemExit
    assert (_rest(ws, NEW), _rest(ws, OLD)) == (200, 401)
    assert _mcp(mcp_verifier(), NEW) == "mind-mem-user"


def test_an_expired_list_refuses_and_never_turns_anonymous(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.api import rest
    from mind_mem.mcp.infra.http_auth import ALLOW_UNAUTH_ENV, verify_token

    monkeypatch.setenv("MIND_MEM_TOKENS", f"{OLD}|exp=1")
    monkeypatch.setenv("MIND_MEM_TOKEN", OLD)
    monkeypatch.setenv(ALLOW_UNAUTH_ENV, "1")
    assert verify_token({}) is False
    assert verify_token({"Authorization": f"Bearer {OLD}"}) is False
    assert rest._auth_is_configured() is True
    assert _rest(ws, OLD) == 401
    assert _http_serve(ws, OLD) == 401


def test_a_running_mcp_server_follows_the_grace_window_and_the_new_set(ws: str, monkeypatch: pytest.MonkeyPatch, mcp_verifier: Any) -> None:
    deadline = int(time.time()) + 3600
    monkeypatch.setenv("MIND_MEM_TOKENS", f"{NEW},{OLD}|exp={deadline}")
    verifier = mcp_verifier()
    assert (_mcp(verifier, NEW), _mcp(verifier, OLD)) == ("mind-mem-user", "mind-mem-user")  # inside the window

    with mock.patch("time.time", return_value=float(deadline + 1)):
        assert (_mcp(verifier, NEW), _mcp(verifier, OLD)) == ("mind-mem-user", None)

    monkeypatch.setenv("MIND_MEM_TOKENS", "fixture-third-credential-0123456789abcdef")
    assert _mcp(verifier, NEW) is None


def test_the_admin_list_is_one_set_too(ws: str, monkeypatch: pytest.MonkeyPatch, mcp_verifier: Any) -> None:
    from mind_mem.api.rest import _has_admin_scope, _verify_bearer

    monkeypatch.setenv("MIND_MEM_TOKEN", NEW)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", f"{ADMIN},{ADMIN_OLD}|exp=1")
    assert _verify_bearer(ADMIN)[:2] == (True, "mind-mem-admin")
    assert _has_admin_scope(ADMIN) is True
    assert _verify_bearer(ADMIN_OLD)[0] is False
    assert _has_admin_scope(ADMIN_OLD) is False
    verifier = mcp_verifier()
    assert (_mcp(verifier, ADMIN), _mcp(verifier, ADMIN_OLD)) == ("mind-mem-admin", None)


def test_grpc_gives_a_credential_the_scope_it_has_elsewhere(ws: str, monkeypatch: pytest.MonkeyPatch, servicer: Any) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", NEW)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")  # an ambient scope gives a user token nothing
    request = {"operation": "approve", "args": {"proposal_id": "P-20261226-001", "dry_run": True}}

    as_user = servicer.Governance(dict(request), _Context(NEW))
    as_admin = servicer.Governance(dict(request), _Context(ADMIN))
    assert "requires admin scope" in as_user["payload"]
    assert "requires admin scope" not in as_admin["payload"] + str(as_admin["error"])
    with pytest.raises(PermissionError):
        servicer.Governance(dict(request), _Context(OLD))


def test_grpc_with_no_token_configured_answers_as_before(ws: str, servicer: Any) -> None:
    assert _grpc_admitted(servicer, "") is True
    assert servicer.Health({}, _Context(""))["status"] == "ok"


def _rotate(capsys: pytest.CaptureFixture[str], grace: int) -> dict[str, Any]:
    from mind_mem import mm_cli

    assert mm_cli._cmd_token_rotate(argparse.Namespace(length=24, grace_seconds=grace)) == 0
    return json.loads(capsys.readouterr().out)


def _apply(monkeypatch: pytest.MonkeyPatch, shell: str) -> None:
    """Do what a POSIX shell does with the printed line."""
    words = shlex.split(shell.replace(";", " ; "))
    while words:
        command, argument, words = words[0], words[1], words[2:]
        if command == "export":
            name, _, value = argument.partition("=")
            monkeypatch.setenv(name, value)
        else:
            assert command == "unset"
            monkeypatch.delenv(argument, raising=False)
        if words:
            assert words.pop(0) == ";"


def test_following_the_printed_rotation_retires_the_token_on_every_door(
    ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mcp_verifier: Any, servicer: Any
) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", OLD)
    report = _rotate(capsys, 0)
    fresh = report["new_token"]
    _apply(monkeypatch, report["shell_final"])

    assert (_http_serve(ws, OLD), _http_serve(ws, fresh)) == (401, 200)
    assert (_rest(ws, OLD), _rest(ws, fresh)) == (401, 200)
    verifier = mcp_verifier()
    assert (_mcp(verifier, OLD), _mcp(verifier, fresh)) == (None, "mind-mem-user")
    assert (_grpc_admitted(servicer, OLD), _grpc_admitted(servicer, fresh)) == (False, True)
    assert (_ingest(OLD), _ingest(fresh)) == (False, True)
    for word in ("REST", "MCP", "gRPC", "http-serve", "ingest", "MIND_MEM_ADMIN_TOKEN"):
        assert word in report["instructions"], word


@pytest.mark.parametrize(
    ("several", "single", "said"),
    [(NEW, OLD, 1), (f"{NEW},{OLD}", OLD, 0), (NEW, "", 0), ("", OLD, 0), (NEW, f"{OLD}|exp=1", 0)],
)
def test_a_start_says_that_the_single_token_opens_nothing(monkeypatch: pytest.MonkeyPatch, several: str, single: str, said: int) -> None:
    from mind_mem import credentials

    seen: list[str] = []
    monkeypatch.setattr(credentials._log, "warning", lambda event, **more: seen.append(f"{event} {more}"))
    monkeypatch.setenv("MIND_MEM_TOKENS", several)
    monkeypatch.setenv("MIND_MEM_TOKEN", single)
    credentials.say_ignored_token()
    assert len(seen) == said and not any(OLD in line or NEW in line for line in seen), "and never a token"
