# Copyright 2026 STARGA, Inc.
"""Can a write door put an id that another root file holds into a corpus file?

The crossing of ``tests/test_index_text_source_probe.py`` needs one block id in
two root corpus files. There it is made by plain file writes. This file asks
the same of each door a caller reaches: MCP, REST and the CLI. Each cell writes
a payload whose text holds a whole block header under ``SHARED_ID`` (an id that
``decisions/DECISIONS.md`` already holds), builds the index with its own code,
and reads which files the index holds that id for.

* MCP at user scope and REST without an admin credential refuse the write and
  leave every corpus file as it was.
* MCP and REST at admin scope write the proposal, and the header inside its
  text lands escaped: no second block under the id, no crossing row.
* The vault doors take the block id from their caller and write the body as
  it is: the CLI ``vault write`` verb (no credential) and the MCP
  ``vault_sync`` tool (admin scope, with the workspace on the vault
  allowlist). Pointed at the workspace, each makes the crossing, so the two
  cells below that say it must not are red on this tree.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem import sqlite_index
from mind_mem.audit_context import bind_current_agent
from mind_mem.corpus_registry import discover_corpus_files
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace

OUTSIDE = "decisions/DECISIONS.md"
SHARED_ID = "D-20261201-001"
WORD = "harrierquay"
HEADER = f"\n\n[{SHARED_ID}]\nType: Decision\nStatement: {WORD} twin plan\nStatus: active\n\n"
USER_TOKEN = "user-token-for-the-probe"
ADMIN_TOKEN = "admin-token-for-the-probe"


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {})["backend"] = "sqlite"
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    acl = {
        "default_policy": "read",
        "agents": {"alice": {"namespaces": ["intelligence"], "read": ["intelligence"], "write": ["intelligence"]}},
    }
    (ws / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    path = ws / OUTSIDE
    path.write_text(
        path.read_text(encoding="utf-8") + f"[{SHARED_ID}]\nType: Decision\nStatement: kestrelvault merger plan\nStatus: active\n\n",
        encoding="utf-8",
    )
    return ws


def _corpus(ws: Path) -> dict[str, str]:
    out = {}
    for _label, rel in discover_corpus_files(str(ws)):
        path = ws / rel
        if path.is_file():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _holders(ws: Path) -> tuple[list[str], list[str]]:
    """The files that hold SHARED_ID as a block, and the full-text rows under it."""
    sqlite_index.build_index(str(ws), incremental=False)
    from mind_mem.block_parser import parse_file

    files = [
        rel
        for _label, rel in discover_corpus_files(str(ws))
        if (ws / rel).is_file() and any(str(b.get("_id")) == SHARED_ID for b in parse_file(str(ws / rel)))
    ]
    with sqlite3.connect(sqlite_index._db_path(str(ws))) as conn:
        texts = sorted(str(r[0]) for r in conn.execute("SELECT statement FROM blocks_fts WHERE block_id = ?", (SHARED_ID,)))
    return sorted(files), texts


def _landed(ws: Path) -> bool:
    return any(WORD in (ws / rel).read_text(encoding="utf-8") for rel in _corpus(ws))


def _no_crossing(ws: Path) -> None:
    files, texts = _holders(ws)
    assert files == [OUTSIDE]
    assert texts == ["kestrelvault merger plan"]


def _mcp(monkeypatch: pytest.MonkeyPatch, ws: Path, scope: str) -> str:
    import asyncio

    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.server import mcp

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_SCOPE", scope)
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    tools = {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}
    with use_workspace(str(ws)), bind_current_agent("alice"):
        return str(
            tools["propose_update"](
                block_type="decision", statement="probe" + HEADER, rationale="a reason for the probe" + HEADER, tags="probe"
            )
        )


def test_positive_control_a_plain_file_write_makes_a_second_holder(tmp_path: Path) -> None:
    """The plain write still puts the id in a second file; the builder now leaves that block out and counts it."""
    ws = _workspace(tmp_path)
    path = ws / "intelligence" / "SCAN_LOG.md"
    path.write_text(path.read_text(encoding="utf-8") + HEADER, encoding="utf-8")
    files, texts = _holders(ws)
    assert files == sorted([OUTSIDE, "intelligence/SCAN_LOG.md"])
    assert texts == ["kestrelvault merger plan"]
    assert sqlite_index.index_status(str(ws))["duplicate_root_ids"] == 1


def test_mcp_user_scope_refuses_and_writes_no_corpus_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    before = _corpus(ws)
    reply = _mcp(monkeypatch, ws, "user")
    assert "Permission denied" in reply or "admin" in reply
    assert _corpus(ws) == before
    _no_crossing(ws)


def test_mcp_admin_scope_writes_the_header_escaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    reply = _mcp(monkeypatch, ws, "admin")
    assert "error" not in json.loads(reply), reply
    assert _landed(ws)  # the payload reached a corpus file, so the next assert is not vacuous
    _no_crossing(ws)


def _rest(monkeypatch: pytest.MonkeyPatch, ws: Path, headers: dict[str, str]) -> Any:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_TOKEN", USER_TOKEN)
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN_TOKEN)
    body = {"block_type": "decision", "statement": "probe" + HEADER, "rationale": "a reason for the probe" + HEADER, "tags": "probe"}
    with TestClient(create_app(str(ws)), raise_server_exceptions=False) as client:
        return client.post("/v1/propose_update", json=body, headers=headers)


@pytest.mark.parametrize("headers", [{}, {"Authorization": f"Bearer {USER_TOKEN}"}], ids=["no-credential", "user-token"])
def test_rest_without_admin_refuses_and_writes_no_corpus_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    ws = _workspace(tmp_path)
    before = _corpus(ws)
    assert _rest(monkeypatch, ws, headers).status_code in (401, 403)
    assert _corpus(ws) == before
    _no_crossing(ws)


def test_rest_admin_writes_the_header_escaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    reply = _rest(monkeypatch, ws, {"Authorization": f"Bearer {ADMIN_TOKEN}"})
    assert reply.status_code == 200, reply.text
    assert _landed(ws)
    _no_crossing(ws)


def test_cli_vault_write_into_the_workspace_makes_no_crossing(tmp_path: Path) -> None:
    from mind_mem.mm_cli import main

    ws = _workspace(tmp_path)
    main(["vault", "write", str(ws), "intelligence/PROBE.md", "--id", SHARED_ID, "--body", HEADER])
    _no_crossing(ws)


def test_mcp_vault_sync_at_user_scope_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    before = _corpus(ws)
    reply = _vault_sync(monkeypatch, ws, "user")
    assert "Permission denied" in reply or "admin" in reply
    assert _corpus(ws) == before


def test_mcp_vault_sync_into_the_workspace_makes_no_crossing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    _vault_sync(monkeypatch, ws, "admin")
    _no_crossing(ws)


def _vault_sync(monkeypatch: pytest.MonkeyPatch, ws: Path, scope: str) -> str:
    import asyncio

    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.server import mcp

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("MIND_MEM_SCOPE", scope)
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(ws))
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    tools = {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}
    with use_workspace(str(ws)):
        return str(tools["vault_sync"](vault_root=str(ws), block_id=SHARED_ID, relative_path="intelligence/PROBE.md", body=HEADER))
