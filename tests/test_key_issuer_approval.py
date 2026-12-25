# Copyright 2026 STARGA, Inc.
"""Two names that one credential made are one party: neither approves what the other proposed."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem.api.api_keys import APIKeyStore
from mind_mem.approval_identity import PROPOSER_FIELD, approval_refusal, approving_as

ADMIN = "mind-mem-admin"


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    for name in ("MIND_MEM_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE"):
        monkeypatch.delenv(name, raising=False)
    path = str(tmp_path / "keys.db")
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", path)
    return path


def _refused(proposer: str, approver: str) -> bool:
    return approval_refusal({PROPOSER_FIELD: proposer}, approver, "P-1") is not None


def _key_id(store: APIKeyStore, agent_id: str) -> str:
    return str(store.list_keys(agent_id=agent_id)[0]["key_id"])


def test_a_key_does_not_approve_for_its_issuer_nor_the_issuer_for_it(db: str) -> None:
    APIKeyStore(db).create("bob", ["admin"], issued_by=ADMIN)
    assert _refused(ADMIN, "bob")
    assert _refused("bob", ADMIN)
    assert _refused("admin", " BOB "), "the older name and another case are the same identities"


def test_the_issuer_is_carried_through_each_later_key(db: str) -> None:
    store = APIKeyStore(db)
    store.create("bob", ["admin"], issued_by=ADMIN)
    store.create("carol", ["admin"], issued_by="bob")
    assert _refused(ADMIN, "carol") and _refused("bob", "carol")


def test_two_keys_of_one_issuer_are_one_party(db: str) -> None:
    store = APIKeyStore(db)
    store.create("bob", ["admin"], issued_by=ADMIN)
    store.create("carol", ["admin"], issued_by=ADMIN)
    assert _refused("bob", "carol")


def test_a_rotated_key_belongs_to_the_party_that_received_it(db: str) -> None:
    store = APIKeyStore(db)
    store.create("dora", ["admin"])
    assert not _refused(ADMIN, "dora"), "control: a key of the operator is a party of its own"
    store.rotate(_key_id(store, "dora"), issued_by=ADMIN)
    assert _refused(ADMIN, "dora")


def test_a_revoked_key_still_counts_for_the_proposer(db: str) -> None:
    store = APIKeyStore(db)
    store.create("bob", ["admin"], issued_by=ADMIN)
    store.revoke(_key_id(store, "bob"))
    assert _refused("bob", ADMIN)


def test_keys_of_the_operator_are_separate_parties(db: str) -> None:
    store = APIKeyStore(db)
    store.create("dora", ["admin"])
    store.create("erin", ["admin"])
    assert not _refused("dora", "erin") and not _refused(ADMIN, "dora") and not _refused("dora", "alice")
    assert _refused("dora", "dora"), "control"


def test_the_operator_door_is_outside_of_the_key_rule(db: str) -> None:
    APIKeyStore(db).create("bob", ["admin"], issued_by=ADMIN)
    with approving_as("bob"):
        assert not _refused(ADMIN, "bob")


def test_a_key_from_before_the_issuer_was_recorded_belongs_to_the_admin_token(db: str) -> None:
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE api_keys (key_id TEXT PRIMARY KEY, key_hash TEXT NOT NULL UNIQUE, agent_id TEXT NOT NULL, "
        "scopes TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, expires_at TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("INSERT INTO api_keys VALUES ('k', 'h', 'old', '[\"admin\"]', '2026-01-01', '2036-01-01', 0)")
    conn.commit()
    conn.close()
    assert _refused(ADMIN, "old")
    assert APIKeyStore(db).list_keys()[0]["agent_id"] == "old"


def test_an_unreadable_key_store_refuses(db: str) -> None:
    Path(db).write_bytes(b"this is not a database file, only some text" * 40)
    assert _refused("alice", "carol")


def test_without_a_key_store_nothing_changes(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _refused("alice", "carol") and not Path(db).exists()
    monkeypatch.delenv("MIND_MEM_API_KEY_DB")
    assert not _refused("alice", "carol")


@pytest.mark.parametrize("name", [ADMIN, "mind-mem-user", "anonymous", "admin", "User", "oidc-user"])
def test_a_reserved_name_gets_no_key(db: str, name: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        APIKeyStore(db).create(name, ["user"])


def test_a_revoked_key_is_not_rotated(db: str) -> None:
    store = APIKeyStore(db)
    store.create("bob", ["user"])
    key_id = _key_id(store, "bob")
    store.revoke(key_id)
    with pytest.raises(ValueError, match="revoked"):
        store.rotate(key_id)
    assert [row["revoked"] for row in store.list_keys()] == [True]


def test_the_operator_command_issues_a_key_with_no_issuer(db: str, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem.api.issue_key import main

    assert main(["--agent-id", "dora", "--scope", "admin"]) == 0
    record = APIKeyStore(db).verify(capsys.readouterr().out.strip())
    assert record is not None and (record["agent_id"], record["scopes"]) == ("dora", ["admin"])
    assert not _refused(ADMIN, "dora")
    assert main(["--agent-id", ADMIN]) == 2


# -- the REST door ----------------------------------------------------------

TOKEN = "a" * 40
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("fastapi", reason="fastapi not installed")
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app
    from mind_mem.init_workspace import init

    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", TOKEN)
    return TestClient(create_app(str(ws)), raise_server_exceptions=False)


def _create(client: Any, agent_id: str, headers: dict[str, str]) -> Any:
    return client.post("/v1/admin/api_keys", headers=headers, json={"agent_id": agent_id, "scopes": ["admin"]})


def test_rest_records_who_created_and_who_rotated(client: Any, db: str) -> None:
    bob = _create(client, "bob", HEADERS).json()["key"]
    assert _create(client, "carol", {"Authorization": f"Bearer {bob}"}).status_code == 201
    assert _refused(ADMIN, "bob") and _refused(ADMIN, "carol") and _refused("bob", "carol")
    store = APIKeyStore(db)
    store.create("dora", ["admin"])
    assert client.post(f"/v1/admin/api_keys/{_key_id(store, 'dora')}/rotate", headers=HEADERS).status_code == 200
    assert _refused(ADMIN, "dora")


@pytest.mark.parametrize("name", [ADMIN, "anonymous", "admin", "../x", "a b", "a\nb"])
def test_rest_refuses_a_name_that_is_reserved_or_no_name(client: Any, name: str) -> None:
    assert _create(client, name, HEADERS).status_code == 422


def test_rest_does_not_rotate_a_revoked_key(client: Any, db: str) -> None:
    _create(client, "bob", HEADERS)
    key_id = _key_id(APIKeyStore(db), "bob")
    assert client.delete(f"/v1/admin/api_keys/{key_id}", headers=HEADERS).status_code == 200
    assert client.post(f"/v1/admin/api_keys/{key_id}/rotate", headers=HEADERS).status_code == 409
