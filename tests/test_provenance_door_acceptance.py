# Copyright 2026 STARGA, Inc.
"""Provenance transport and backend acceptance, entered through each served write door.

Under the ``required`` policy every door below refuses a write that omits a
required field before anything persists, and stores the supplied fields so
they read back unchanged through the workspace's own store. Each case runs on
the two in-tree backends that need no secret: ``markdown`` and ``encrypted``.

Doors, by name:

* MCP ``propose_update``
* MCP ``approve_apply``
* REST ``POST /v1/propose_update``
* REST ``POST /v1/approve_apply``
* CLI ``mm import`` (``--from mem0``)

The ``postgres`` backend legs need a database DSN and stay skipped; they are
named open below. The policy-off results are pinned byte-for-byte in
``test_provenance_door_off_golden.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _provenance_doors import (
    FIVE,
    IMPORT_FIELDS,
    VALUES,
    all_ids,
    env_passphrase,
    make_workspace,
    mcp_apply,
    mcp_propose,
    mm_import,
    read_block,
    required,
    rest_client,
    rest_headers,
    write_proposal,
)

BACKENDS = ("markdown", "encrypted")
IMPORT_EXIT_BAD_DUMP = 3  # mm_cli.IMPORT_EXIT_BAD_DUMP: an importer-level refusal


def _ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, fields: tuple[str, ...] = FIVE) -> Path:
    env_passphrase(monkeypatch, backend)
    return make_workspace(tmp_path, backend, required(fields))


def _assert_fields(block: dict | None, fields: tuple[str, ...]) -> None:
    assert block is not None
    for field in fields:
        assert block.get(field) == VALUES[field], field


# --- MCP propose_update -----------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_mcp_propose_update_refuses_missing_and_stores_supplied(tmp_path, monkeypatch, backend) -> None:
    workspace = _ws(tmp_path, monkeypatch, backend)
    before = all_ids(workspace)
    refused = mcp_propose(workspace, monkeypatch, FIVE[:-1])
    assert refused.get("error") == "provenance_required"
    assert all_ids(workspace) == before

    stored = mcp_propose(workspace, monkeypatch, FIVE)
    assert stored.get("status") == "proposed", stored
    _assert_fields(read_block(workspace, str(stored["block_id"])), FIVE)


# --- MCP approve_apply ------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_mcp_approve_apply_refuses_missing_and_stores_supplied(tmp_path, monkeypatch, backend) -> None:
    workspace = _ws(tmp_path, monkeypatch, backend)
    write_proposal(workspace, "P-20261217-901", "D-20261217-901", FIVE[:-1])
    refused = mcp_apply(workspace, monkeypatch, "P-20261217-901")
    assert refused.get("status") != "applied", refused
    assert read_block(workspace, "D-20261217-901") is None

    write_proposal(workspace, "P-20261217-902", "D-20261217-902", FIVE)
    applied = mcp_apply(workspace, monkeypatch, "P-20261217-902")
    assert applied.get("status") == "applied", applied
    _assert_fields(read_block(workspace, "D-20261217-902"), FIVE)


# --- REST POST /v1/propose_update --------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_rest_propose_update_refuses_missing_and_stores_supplied(tmp_path, monkeypatch, backend) -> None:
    # A policy that names only ActorId (the authenticated identity, never the
    # claimed header) and Purpose (a header) is met by headers alone.
    workspace = _ws(tmp_path, monkeypatch, backend, ("ActorId", "Purpose"))
    body = {"block_type": "decision", "statement": "Use SQLite for the store", "rationale": "chosen for durability reasons"}
    before = all_ids(workspace)
    with rest_client(workspace, monkeypatch) as client:
        refused = client.post("/v1/propose_update", json=body, headers=rest_headers(purpose=False)).json()
        assert all_ids(workspace) == before
        stored = client.post("/v1/propose_update", json=body, headers=rest_headers(purpose=True)).json()
    assert refused.get("error") == "provenance_required", refused
    assert stored.get("status") == "proposed", stored
    block = read_block(workspace, str(stored["block_id"]))
    assert block is not None
    assert block.get("Purpose") == VALUES["Purpose"]
    assert block.get("ActorId") and block.get("ActorId") != "claimed-actor"


@pytest.mark.parametrize("backend", BACKENDS)
def test_rest_propose_update_meets_the_five_field_default(tmp_path, monkeypatch, backend) -> None:
    """ActorRole, SessionId and ToolId ride in headers; the default policy refuses without them and stores them."""
    workspace = _ws(tmp_path, monkeypatch, backend)
    body = {"block_type": "decision", "statement": "Use SQLite for the store", "rationale": "chosen for durability reasons"}
    claims = {f"X-MindMem-{h}": VALUES[f] for h, f in (("Actor-Role", "ActorRole"), ("Session-Id", "SessionId"), ("Tool-Id", "ToolId"))}
    before = all_ids(workspace)
    with rest_client(workspace, monkeypatch) as client:
        refused = client.post("/v1/propose_update", json=body, headers=rest_headers(purpose=True)).json()
        assert all_ids(workspace) == before
        stored = client.post("/v1/propose_update", json=body, headers={**rest_headers(purpose=True), **claims}).json()
    assert refused.get("error") == "provenance_required", refused
    assert stored.get("status") == "proposed", stored
    block = read_block(workspace, str(stored["block_id"]))
    assert block is not None and block.get("ActorId") not in (None, "", "claimed-actor")
    _assert_fields(block, ("ActorRole", "SessionId", "ToolId", "Purpose"))


# --- REST POST /v1/approve_apply ---------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_rest_approve_apply_refuses_missing_and_stores_supplied(tmp_path, monkeypatch, backend) -> None:
    workspace = _ws(tmp_path, monkeypatch, backend)
    headers = rest_headers(purpose=False)
    with rest_client(workspace, monkeypatch) as client:
        write_proposal(workspace, "P-20261217-911", "D-20261217-911", FIVE[1:])
        refused = client.post("/v1/approve_apply", json={"proposal_id": "P-20261217-911", "dry_run": False}, headers=headers).json()
        assert read_block(workspace, "D-20261217-911") is None
        write_proposal(workspace, "P-20261217-912", "D-20261217-912", FIVE)
        applied = client.post("/v1/approve_apply", json={"proposal_id": "P-20261217-912", "dry_run": False}, headers=headers).json()
    assert refused.get("status") != "applied", refused
    assert applied.get("status") == "applied", applied
    _assert_fields(read_block(workspace, "D-20261217-912"), FIVE)


# --- CLI mm import -----------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_mm_import_stores_the_importer_fields_under_required(tmp_path, monkeypatch, backend) -> None:
    workspace = _ws(tmp_path, monkeypatch, backend, IMPORT_FIELDS)
    code, err = mm_import(workspace, monkeypatch)
    assert code == 0, err
    imported = sorted(i for i in all_ids(workspace) if i.startswith("IMP-"))
    assert imported
    for block_id in imported:
        block = read_block(workspace, block_id)
        assert block is not None
        assert block.get("ActorId") == "mem0"
        assert block.get("ActorRole") == "importer"
        assert block.get("ToolId") == "imported:mem0"
        assert block.get("Purpose") == "migration-import"


@pytest.mark.parametrize("backend", BACKENDS)
def test_mm_import_refuses_cleanly_when_a_required_field_is_missing(tmp_path, monkeypatch, backend) -> None:
    # The importer has no session, so the five-field default must refuse it:
    # a clean exit with a message, nothing written, no traceback.
    workspace = _ws(tmp_path, monkeypatch, backend)
    code, err = mm_import(workspace, monkeypatch)
    assert code == IMPORT_EXIT_BAD_DUMP, err
    assert "provenance" in err and "SessionId" in err, err
    assert "Traceback" not in err
    assert not [i for i in all_ids(workspace) if i.startswith("IMP-")]
    assert not (workspace / "memory" / "IMPORTED.md").exists() or not (workspace / "memory" / "IMPORTED.md").read_text(
        encoding="utf-8"
    ).count("[IMP-")


# --- Open legs ---------------------------------------------------------------


@pytest.mark.parametrize("door", ["mcp_propose_update", "mcp_approve_apply", "rest_propose_update", "rest_approve_apply", "mm_import"])
def test_postgres_backend_leg_is_open(door) -> None:
    pytest.skip(f"open: the postgres backend leg of {door} needs a database DSN, which this suite never uses")


@pytest.mark.parametrize("backend", BACKENDS)
def test_rest_overlong_provenance_header_is_refused_like_the_mcp_door(tmp_path, monkeypatch, backend) -> None:
    workspace = _ws(tmp_path, monkeypatch, backend, ("ActorId", "Purpose"))
    body = {"block_type": "decision", "statement": "Use SQLite for the store", "rationale": "chosen for durability reasons"}
    before = all_ids(workspace)
    with rest_client(workspace, monkeypatch) as client:
        headers = {**rest_headers(purpose=True), "X-MindMem-Session-Id": "s" * 300}
        answer = client.post("/v1/propose_update", json=body, headers=headers).json()
    assert "session_id exceeds" in str(answer.get("error")), answer
    assert all_ids(workspace) == before
