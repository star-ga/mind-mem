"""An API key stored under a reserved name signs in as nobody, is not rotated, and ``mm doctor`` names it."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

from mind_mem.api.api_keys import APIKeyStore
from mind_mem.init_workspace import init

#: Names that ``create`` refuses. A key made before that rule can hold one.
RESERVED = ("mind-mem-admin", "mind-mem-user", "admin", " MIND-MEM-ADMIN ")


def _old_key(store: APIKeyStore, db: str, name: str, scopes: list[str] | None = None) -> str:
    """A key whose row holds *name*, as a key of an earlier release can."""
    raw = store.create("to-be-renamed", scopes or ["user"])
    conn = sqlite3.connect(db)
    try:
        conn.execute("UPDATE api_keys SET agent_id = ? WHERE agent_id = 'to-be-renamed'", (name,))
        conn.commit()
    finally:
        conn.close()
    return raw


def _rows(db: str) -> list[tuple[str, str, int]]:
    conn = sqlite3.connect(db)
    try:
        return sorted(conn.execute("SELECT key_id, agent_id, revoked FROM api_keys").fetchall())
    finally:
        conn.close()


@pytest.mark.parametrize("name", RESERVED)
def test_verify_gives_no_record_and_rotate_refuses(tmp_path: Any, name: str) -> None:
    db = str(tmp_path / "keys.db")
    store = APIKeyStore(db)
    good = store.create("plain-agent", ["user"])
    raw = _old_key(store, db, name)

    assert store.verify(good)["agent_id"] == "plain-agent"  # positive control
    assert store.verify(raw) is None
    key_id = next(row[0] for row in _rows(db) if row[1] == name)
    before = _rows(db)
    with pytest.raises(ValueError, match="reserved name"):
        store.rotate(key_id)
    assert _rows(db) == before  # no new key, and the old row is as it was
    assert store.revoke(key_id) is True  # the way out stays open


def test_rest_refuses_the_key_and_its_rotation(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from mind_mem.api import rest

    ws = str(tmp_path / "ws")
    init(ws)
    db = str(tmp_path / "keys.db")
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_ACL_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", db)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", "fixture-admin-credential-0123456789abcde")
    store = APIKeyStore(db)
    raw = _old_key(store, db, "mind-mem-admin")
    client = TestClient(rest.create_app(ws), raise_server_exceptions=False)

    answer = client.post("/v1/recall", json={"query": "anything"}, headers={"Authorization": f"Bearer {raw}"})
    assert answer.status_code == 401
    admin = {"Authorization": "Bearer fixture-admin-credential-0123456789abcde"}
    key_id = _rows(db)[0][0]
    rotated = client.post(f"/v1/admin/api_keys/{key_id}/rotate", headers=admin)
    assert rotated.status_code == 409 and "reserved name" in rotated.json()["detail"]
    assert len(_rows(db)) == 1


def _doctor(capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    from mind_mem import mm_cli

    capsys.readouterr()
    args = mm_cli.build_parser().parse_args(["doctor"])
    code = args.func(args)
    out = capsys.readouterr().out
    return code, json.loads(out[out.index("{") :])


def test_doctor_names_each_key_with_a_reserved_name(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    db = str(tmp_path / "keys.db")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", db)
    store = APIKeyStore(db)
    store.create("plain-agent", ["user"])

    code, report = _doctor(capsys)
    assert code == 0 and "api_key_reserved_names" not in report  # control: a clean store

    _old_key(store, db, "mind-mem-admin")
    code, report = _doctor(capsys)
    assert code == 1
    assert "api_key_reserved_names" in report["failed_checks"]
    assert [key["agent_id"] for key in report["api_key_reserved_names"]["keys"]] == ["mind-mem-admin"]

    store.revoke(report["api_key_reserved_names"]["keys"][0]["key_id"])
    code, report = _doctor(capsys)
    assert code == 0 and "api_key_reserved_names" not in report


def test_doctor_does_not_create_a_key_store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    db = tmp_path / "absent" / "keys.db"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", str(db))
    code, _report = _doctor(capsys)
    assert code == 0 and not db.exists()
