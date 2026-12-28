# Copyright 2026 STARGA, Inc.
"""REST names a caller, and gives it a budget of its own, only after a credential was compared."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from mind_mem.api import auth, rest  # noqa: E402
from mind_mem.init_workspace import init  # noqa: E402

CREDENTIALS = ("MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "MIND_MEM_API_KEY_DB", "OIDC_ISSUER", "OIDC_AUDIENCE")
ISSUER = "https://login.example"
AUDIENCE = "the-audience"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "ws"
    init(str(root))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    return str(root)


@pytest.fixture
def anonymous(ws: str) -> TestClient:
    app = rest.create_app(ws, _local_anonymous_capability=rest._enforce_fail_closed("127.0.0.1", True))
    return TestClient(app, base_url="http://127.0.0.1:8080", raise_server_exceptions=False)


def _bearer(text: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {text}"}


def test_a_bearer_that_nothing_compared_names_nobody(ws: str) -> None:
    assert rest._verify_bearer("x", allow_unauthenticated=True) == (True, "anonymous", ())
    assert rest._verify_bearer(None, allow_unauthenticated=True) == (True, "anonymous", ())


def test_a_compared_token_names_its_principal(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 40)
    assert rest._verify_bearer("t" * 40, allow_unauthenticated=True) == (True, "mind-mem-user", ())
    assert rest._verify_bearer("x", allow_unauthenticated=True)[0] is False


@pytest.mark.parametrize("path", ["/v1/scan", "/v1/contradictions"])
def test_under_an_acl_the_open_door_refuses_a_read_with_any_bearer(anonymous: TestClient, ws: str, path: str) -> None:
    assert anonymous.get(path, headers=_bearer("x")).status_code == 200, "control: no ACL, the read is served"
    acl = {"default_policy": "deny", "agents": {"mind-mem-user": {"namespaces": ["shared"], "write": [], "read": ["shared"]}}}
    (Path(ws) / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    assert anonymous.get(path).status_code == 403
    assert anonymous.get(path, headers=_bearer("x")).status_code == 403


def _calls_until_refused(call: Callable[[int], int], most: int = 400) -> int:
    return next((index for index in range(most) if call(index) == 429), most)


def _fresh_budget() -> None:
    from mind_mem.mcp.infra import rate_limit

    rate_limit._rate_limiters.clear()


@pytest.mark.parametrize("path", ["/v1/health", "/v1/scan"])
def test_a_new_bearer_opens_no_new_budget_on_the_open_door(anonymous: TestClient, path: str) -> None:
    with patch.object(rest, "_get_client_rate_limiter", wraps=rest._get_client_rate_limiter) as limiter:
        for index in range(3):
            anonymous.get(path, headers=_bearer(f"text-{index}"))
    assert len({call.args[0] for call in limiter.call_args_list}) == 1


def test_a_public_route_counts_by_address_when_auth_is_configured(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 40)
    client = TestClient(rest.create_app(ws), raise_server_exceptions=False)
    plain = _calls_until_refused(lambda _i: client.get("/v1/health").status_code)
    _fresh_budget()
    named = _calls_until_refused(lambda i: client.get("/v1/health", headers=_bearer(f"text-{i}")).status_code)
    assert plain < 400
    assert named == plain


def _oidc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OIDC_ISSUER", ISSUER)
    monkeypatch.setenv("OIDC_CLIENT_ID", "cid")
    monkeypatch.setenv("OIDC_AUDIENCE", AUDIENCE)


@pytest.mark.parametrize("cause", [f"audience {AUDIENCE}", f"Failed to fetch JWKS from {ISSUER}/keys: refused"])
def test_the_callback_answers_one_text_and_logs_the_cause(ws: str, monkeypatch: pytest.MonkeyPatch, cause: str) -> None:
    _oidc(monkeypatch)
    client = TestClient(rest.create_app(ws), raise_server_exceptions=False)
    with patch("mind_mem.api.auth.OIDCProvider.verify", side_effect=auth.AuthError(cause, code="c")):
        reply = client.post("/v1/auth/oidc/callback", headers=_bearer("a.b.c"))
    assert reply.status_code == 401
    assert reply.json() == {"detail": "The bearer token was not accepted"}


def _provider() -> auth.OIDCProvider:
    return auth.OIDCProvider(auth.OIDCConfig(issuer=ISSUER, client_id="cid", client_secret="", audience=AUDIENCE))


def test_a_failed_key_fetch_is_remembered_for_a_short_time(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0], raising=False)
    provider = _provider()
    answers: list[Any] = [auth.AuthError("down", code="jwks_fetch_failed"), {"keys": []}]

    def _fetch() -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(provider, "_fetch_jwks", _fetch)
    for _ in range(3):
        with pytest.raises(auth.AuthError):
            provider._get_jwks()
    assert len(answers) == 1, "one failure, one fetch"
    now[0] += 61
    assert provider._get_jwks() == {"keys": []}
    assert provider._get_jwks() == {"keys": []}


@pytest.mark.parametrize("claims", [{}, {"email": "a@b.example"}, {"sub": ""}, {"sub": "mind-mem-admin"}, {"sub": " Anonymous "}])
def test_an_oidc_token_without_a_subject_of_its_own_names_nobody(monkeypatch: pytest.MonkeyPatch, ws: str, claims: dict[str, str]) -> None:
    _oidc(monkeypatch)
    with patch("mind_mem.api.auth.OIDCProvider.verify", return_value=claims):
        assert rest._verify_bearer("a.b.c") == (False, "anonymous", ())
        client = TestClient(rest.create_app(ws), raise_server_exceptions=False)
        assert client.post("/v1/auth/oidc/callback", headers=_bearer("a.b.c")).status_code == 401


def test_an_oidc_subject_names_its_principal(monkeypatch: pytest.MonkeyPatch, ws: str) -> None:
    _oidc(monkeypatch)
    with patch("mind_mem.api.auth.OIDCProvider.verify", return_value={"sub": "alice", "email": "a@b.example"}):
        assert rest._verify_bearer("a.b.c")[:2] == (True, "alice")
