# Copyright 2026 STARGA, Inc.
"""``/.well-known/mind-mem`` capability and public-key discovery (roadmap L2650)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from mind_mem import __version__  # noqa: E402
from mind_mem.api.rest import _enforce_fail_closed, create_app  # noqa: E402
from mind_mem.discovery import build_discovery_document  # noqa: E402


def _client(workspace: Path, monkeypatch: pytest.MonkeyPatch, token: str | None = None) -> TestClient:
    monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(workspace))
    if token:
        monkeypatch.setenv("MIND_MEM_TOKEN", token)
        return TestClient(create_app(str(workspace)), raise_server_exceptions=False)
    monkeypatch.delenv("MIND_MEM_TOKEN", raising=False)
    cap = _enforce_fail_closed("127.0.0.1", True)
    return TestClient(create_app(str(workspace), _local_anonymous_capability=cap), raise_server_exceptions=False)


def test_endpoint_serves_capabilities_without_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, monkeypatch, token="t" * 32)
    resp = client.get("/.well-known/mind-mem")
    assert resp.status_code == 200
    body: dict[str, Any] = resp.json()
    assert body["name"] == "mind-mem"
    assert body["version"] == __version__
    assert "/v1/recall" in body["endpoints"]
    assert "bearer" in body["auth"]
    assert body["public_keys"] == []


def test_withholds_host_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, monkeypatch, token="t" * 32)
    assert str(tmp_path) not in client.get("/.well-known/mind-mem").text


def test_public_keys_come_from_workspace_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "mind-mem.json").write_text(json.dumps({"discovery": {"public_keys": ["ed25519:AAAA"]}}), encoding="utf-8")
    client = _client(tmp_path, monkeypatch)
    assert client.get("/.well-known/mind-mem").json()["public_keys"] == ["ed25519:AAAA"]


def test_malformed_public_keys_are_dropped(tmp_path: Path) -> None:
    cfg = {"discovery": {"public_keys": ["ok", 5, "x\r\ny", "z" * 5000]}}
    (tmp_path / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert build_discovery_document(str(tmp_path))["public_keys"] == ["ok"]


@pytest.mark.parametrize("bad", ["", "a\rb", "a\nb", "a\0b", "z" * 4097])
def test_each_bad_public_key_is_dropped_on_its_own(tmp_path: Path, bad: str) -> None:
    """One input per rule: a guard removed for CR, LF, NUL, empty or length must fail here."""
    (tmp_path / "mind-mem.json").write_text(json.dumps({"discovery": {"public_keys": ["ok", bad]}}), encoding="utf-8")
    assert build_discovery_document(str(tmp_path))["public_keys"] == ["ok"]


def test_key_at_the_length_bound_is_kept(tmp_path: Path) -> None:
    edge = "k" * 4096
    (tmp_path / "mind-mem.json").write_text(json.dumps({"discovery": {"public_keys": [edge]}}), encoding="utf-8")
    assert build_discovery_document(str(tmp_path))["public_keys"] == [edge]


def test_oidc_not_advertised_without_issuer_and_audience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OIDC_ISSUER", raising=False)
    monkeypatch.delenv("OIDC_AUDIENCE", raising=False)
    assert "oidc" not in build_discovery_document(str(tmp_path))["auth"]
    monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example")
    assert "oidc" not in build_discovery_document(str(tmp_path))["auth"]


def test_oidc_advertised_when_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "mind-mem")
    assert build_discovery_document(str(tmp_path))["auth"] == ["bearer", "oidc"]


def test_public_key_list_is_capped_at_sixteen(tmp_path: Path) -> None:
    keys = [f"ed25519:{n:04d}" for n in range(20)]
    (tmp_path / "mind-mem.json").write_text(json.dumps({"discovery": {"public_keys": keys}}), encoding="utf-8")
    published = build_discovery_document(str(tmp_path))["public_keys"]
    assert published == keys[:16]


def test_route_is_public_rate_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.rate_limit import SlidingWindowRateLimiter, _rate_limiters, _rate_limiters_lock

    exhausted = SlidingWindowRateLimiter(max_calls=1, window_seconds=60)
    exhausted.allow()
    with _rate_limiters_lock:
        _rate_limiters["10.0.0.9"] = exhausted
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 32)
    monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN", raising=False)
    try:
        client = TestClient(create_app(str(tmp_path)), raise_server_exceptions=False, client=("10.0.0.9", 5000))
        resp = client.get("/.well-known/mind-mem")
    finally:
        with _rate_limiters_lock:
            _rate_limiters.pop("10.0.0.9", None)
    assert resp.status_code == 429
    assert "Retry-After" in resp.headers


def test_door_create_app_serves_well_known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Door test: the route is reachable through ``create_app()`` itself."""
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 32)
    monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN", raising=False)
    resp = TestClient(create_app(), raise_server_exceptions=False).get("/.well-known/mind-mem")
    assert resp.status_code == 200
    assert resp.json()["name"] == "mind-mem"


#: Served ``/v1`` routes that the discovery document does not advertise: operator, admin and login-callback routes.
UNADVERTISED = {
    "/v1/metrics",
    "/v1/auth/oidc/callback",
    "/v1/admin/api_keys",
    "/v1/admin/api_keys/{key_id}",
    "/v1/admin/api_keys/{key_id}/rotate",
}


def test_the_advertised_endpoints_are_exactly_the_served_public_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _client(tmp_path, monkeypatch, token="t" * 32).app
    served = {route.path for route in app.routes if getattr(route, "path", "").startswith("/v1/")}
    advertised = build_discovery_document(str(tmp_path))["endpoints"]
    assert len(advertised) == len(set(advertised))
    assert set(advertised) == served - UNADVERTISED
    assert UNADVERTISED <= served  # positive control: each excluded name is a real route


@pytest.mark.parametrize("raw", ['"abc"', '{"k": "v"}', "7", "null"])
def test_public_keys_that_are_not_a_list_publish_nothing(tmp_path: Path, raw: str) -> None:
    (tmp_path / "mind-mem.json").write_text('{"discovery": {"public_keys": ' + raw + "}}", encoding="utf-8")
    assert build_discovery_document(str(tmp_path))["public_keys"] == []


@pytest.mark.parametrize("text", ['{"discovery": "x"}', '{"discovery": []}', "[1, 2]", "{bad json", ""])
def test_a_discovery_section_that_is_not_an_object_publishes_nothing(tmp_path: Path, text: str) -> None:
    (tmp_path / "mind-mem.json").write_text(text, encoding="utf-8")
    assert build_discovery_document(str(tmp_path))["public_keys"] == []
