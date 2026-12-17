# Copyright 2026 STARGA, Inc.
"""REST under an invalid ``mind-mem-acl.json``.

* An authenticated principal (API key, and the admin token) is a bound agent:
  it is served nothing, and a block id answers like a missing id.
* The anonymous loopback opt-in answers 403 with the workspace-level text.
* The launcher logs ``namespace_acl_invalid`` once at start; no start refusal.
* An empty ``MIND_MEM_ADMIN_TOKEN`` grants nothing.

Each probe has a control under the valid ACL (or no ACL).
"""

# ruff: noqa: F811
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from acl_invalid_states import plant
from test_acl_invalid_fail_closed import CANARY, ROOT_CANARY, ws  # noqa: F401

fastapi = pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from mind_mem.api import rest  # noqa: E402
from mind_mem.api.api_keys import APIKeyStore  # noqa: E402
from mind_mem.approval_identity import ADMIN_PRINCIPAL  # noqa: E402
from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL  # noqa: E402

ADMIN_TOKEN = "adm-invalid-acl-probe-token-0001"
AUTH_ENV = (
    "MIND_MEM_TOKEN",
    "MIND_MEM_ADMIN_TOKEN",
    "MIND_MEM_API_KEY_DB",
    "OIDC_ISSUER",
    "OIDC_AUDIENCE",
    "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST",
)
STATES = ("truncated", "agents_list", "policy_string_beside_star", "dangling_link", "directory")


@pytest.fixture
def bearer(ws: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, dict[str, dict[str, str]]]]:
    for name in AUTH_ENV:
        monkeypatch.delenv(name, raising=False)
    db = str(ws.parent / "keys.db")
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", db)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN_TOKEN)
    heads = {"eve": {"Authorization": f"Bearer {APIKeyStore(db).create('eve', ['user'])}"}}
    heads["admin"] = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
    with TestClient(rest.create_app(str(ws)), raise_server_exceptions=False) as client:
        yield client, heads


def _reads(client: Any, head: dict[str, str]) -> tuple[Any, Any, Any]:
    recall = client.post("/v1/recall", json={"query": "frost telemetry rollout", "limit": 20}, headers=head)
    return recall, client.get("/v1/block/D-ROOT-ACT", headers=head), client.get("/v1/block/D-NOPE-NOPE", headers=head)


@pytest.mark.parametrize("who", ["eve", "admin"])
def test_control_the_valid_grant_serves_the_principal(bearer, who: str) -> None:  # type: ignore[no-untyped-def]
    client, heads = bearer
    recall, block, _missing = _reads(client, heads[who])
    assert recall.status_code == 200 and CANARY in recall.text
    assert block.status_code == 200 and ROOT_CANARY in block.text


@pytest.mark.parametrize("who", ["eve", "admin"])
@pytest.mark.parametrize("state", STATES)
def test_an_authenticated_principal_is_served_nothing(ws: Path, bearer, state: str, who: str) -> None:  # type: ignore[no-untyped-def]
    client, heads = bearer
    plant(ws, state)
    recall, block, missing = _reads(client, heads[who])
    assert recall.status_code in {200, 403} and CANARY not in recall.text and ROOT_CANARY not in recall.text
    assert block.status_code == missing.status_code == 404 and ROOT_CANARY not in block.text
    assert block.json()["detail"]["error"].replace("D-ROOT-ACT", "X") == missing.json()["detail"]["error"].replace("D-NOPE-NOPE", "X")


def _anonymous(ws: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    for name in AUTH_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    capability = rest._enforce_fail_closed("127.0.0.1", True)
    return TestClient(rest.create_app(str(ws), _local_anonymous_capability=capability), raise_server_exceptions=False)


@pytest.mark.parametrize("state", STATES)
def test_the_anonymous_loopback_opt_in_answers_403(ws: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    (ws / "mind-mem-acl.json").unlink()
    with _anonymous(ws, monkeypatch) as client:
        ok = client.post("/v1/recall", json={"query": "frost telemetry rollout", "limit": 20})
        assert ok.status_code == 200, ok.text[:200]  # control: no ACL file, the read is served
        (ws / "mind-mem-acl.json").write_text("{}", encoding="utf-8")
        plant(ws, state)
        refused = client.post("/v1/recall", json={"query": "frost telemetry rollout", "limit": 20})
        assert refused.status_code == 403 and refused.json()["detail"] == WORKSPACE_LEVEL_TRANSPORT_REFUSAL


class _Log:
    def __init__(self) -> None:
        self.events: list[str] = []

    def warning(self, event: str, **_kw: Any) -> None:
        self.events.append(event)


def _start(ws: Path, monkeypatch: pytest.MonkeyPatch, *, anonymous: bool) -> list[str]:
    import uvicorn  # type: ignore[import-untyped]

    from mind_mem import observability

    for name in AUTH_ENV:
        monkeypatch.delenv(name, raising=False)
    if anonymous:
        monkeypatch.setenv("MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST", "1")
    else:
        monkeypatch.setenv("MIND_MEM_TOKEN", "user-invalid-acl-probe-token-01")
    log = _Log()
    monkeypatch.setattr(observability, "get_logger", lambda component: log)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setenv(rest.BIND_HOST_ENV, "127.0.0.1")  # run() publishes the bind host; the teardown removes it again
    rest.run("127.0.0.1", 0, str(ws), allow_unauthenticated_localhost=anonymous)
    return log.events


@pytest.mark.parametrize("anonymous", [False, True])
def test_the_launcher_logs_an_invalid_acl_once_and_still_starts(ws: Path, monkeypatch: pytest.MonkeyPatch, anonymous: bool) -> None:
    refused = ["anonymous_local_reads_refused_under_namespace_acl"] if anonymous else []
    assert _start(ws, monkeypatch, anonymous=anonymous) == refused  # control: valid deny ACL
    plant(ws, "truncated")
    assert _start(ws, monkeypatch, anonymous=anonymous) == ["namespace_acl_invalid", *refused]
    (ws / "mind-mem-acl.json").unlink()
    assert _start(ws, monkeypatch, anonymous=anonymous) == []


def test_an_empty_admin_token_grants_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", "")
    assert rest._has_admin_scope("", ()) is False
    assert rest._verify_bearer("")[1] != ADMIN_PRINCIPAL
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN_TOKEN)  # control
    assert rest._has_admin_scope(ADMIN_TOKEN, ()) is True
    assert rest._verify_bearer(ADMIN_TOKEN)[1] == ADMIN_PRINCIPAL
