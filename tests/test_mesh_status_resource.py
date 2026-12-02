"""``mind-mem://mesh_status`` read through the live FastMCP server (roadmap L1494, reduced scope).

The resource reports configuration and federation conflict health. Peer sync is
not attached, so ``sync`` / ``connected_peers`` / ``sync_lag_seconds`` are fixed
``not_attached`` values; a test that drives a real peer and a lag number through
the resource belongs to the lane that attaches peer sync.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile

import pytest

from mind_mem.audit_context import bind_current_agent
from mind_mem.mcp.infra.acl import USER_RESOURCES

URI = "mind-mem://mesh_status"
SECRET = "s3cr3tpw"

#: The OFF bytes (``memory_mesh.enabled`` false, federation off). PKW-4 pins its read-only view to the same bytes.
GOLDEN_OFF = (
    "{\n"
    '  "connected_peers": [],\n'
    '  "enabled": false,\n'
    '  "peer_count": 0,\n'
    '  "peers": [],\n'
    '  "resource": "mind-mem://mesh_status",\n'
    '  "scope_health": "federation_off",\n'
    '  "sync": "not_attached",\n'
    '  "sync_lag_reason": "not_attached",\n'
    '  "sync_lag_seconds": null\n'
    "}"
)


def _write_config(ws: str, cfg: dict) -> None:
    with open(os.path.join(ws, "mind-mem.json"), "w", encoding="utf-8") as handle:
        json.dump(cfg, handle)


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch):
    from mind_mem.init_workspace import init

    ws = tempfile.mkdtemp(prefix="mm_mesh_status_")
    init(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_CONFIG", os.path.join(ws, "mind-mem.json"))
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    try:
        yield ws
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def _read(uri: str = URI) -> str:
    from fastmcp import Client

    from mind_mem.mcp.server import mcp

    async def go() -> str:
        async with Client(mcp) as client:
            contents = await client.read_resource(uri)
        return "".join(getattr(c, "text", "") for c in contents)

    return asyncio.run(go())


def test_listed_and_readable_through_the_mcp_door(workspace: str) -> None:
    from mind_mem.mcp.server import mcp

    assert URI in {str(r.uri) for r in asyncio.run(mcp.list_resources())}
    assert json.loads(_read())["resource"] == URI


def test_off_bytes_equal_the_pinned_golden(workspace: str) -> None:
    _write_config(workspace, {"memory_mesh": {"enabled": False, "peers": []}})
    assert _read() == GOLDEN_OFF
    _write_config(workspace, {})
    assert _read() == GOLDEN_OFF, "an absent memory_mesh block must read the same as a disabled one"
    _write_config(workspace, {"memory_mesh": {"enabled": "false", "peers": "http://p.example"}})
    assert _read() == GOLDEN_OFF, "only a JSON true enables; a string or a non-list peers value is ignored"


def test_unclassified_name_is_refused(workspace: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import resources

    assert "get_mesh_status" in USER_RESOURCES
    monkeypatch.setattr(resources, "USER_RESOURCES", frozenset(USER_RESOURCES - {"get_mesh_status"}))
    assert json.loads(_read())["error"] == "Resource 'get_mesh_status' is not in ACL policy"


def test_peer_shows_scheme_and_host_only(workspace: str) -> None:
    _write_config(
        workspace,
        {
            "memory_mesh": {
                "enabled": True,
                "peers": [
                    f"https://alice:{SECRET}@peer.example:8443/sync/v1?token=abc#frag",
                    {"peer_id": "b", "endpoint": f"grpc://bob:{SECRET}@10.0.0.7:50051/x", "scopes": ["governance"]},
                    f"alice:{SECRET}@no-scheme.example",
                    {"peer_id": f"id-{SECRET}"},
                    42,
                ],
            }
        },
    )
    text = _read()
    for leaked in (SECRET, "alice", "bob", "token", "frag", "8443", "50051", "/sync", "no-scheme"):
        assert leaked not in text, leaked
    doc = json.loads(text)
    assert doc["enabled"] is True and doc["peer_count"] == 5
    assert doc["peers"][:2] == [{"scheme": "https", "host": "peer.example"}, {"scheme": "grpc", "host": "10.0.0.7"}]
    assert doc["peers"][2:] == [{"endpoint": "invalid"}] * 3


def test_credential_text_never_poses_as_the_host(workspace: str) -> None:
    token = "Zm9vYmFyU2VjcmV0"
    _write_config(
        workspace,
        {
            "memory_mesh": {
                "enabled": True,
                "peers": [
                    f"https://{token}/YmF6@peer.example",
                    "https://alice:pa/ss@peer.example",
                    "https://alice:p?w@peer.example",
                    "https://alice:p#w@peer.example",
                    "//alice:pw@peer.example",
                    "abcdefghijklmnopqrstuvwxyz://peer.example",
                    "peer.example",
                ],
            }
        },
    )
    text = _read()
    for leaked in (token, token.lower(), "alice", "peer.example"):
        assert leaked not in text, leaked
    assert json.loads(text)["peers"] == [{"endpoint": "invalid"}] * 7


def test_enabled_mesh_still_reports_sync_not_attached(workspace: str) -> None:
    _write_config(workspace, {"memory_mesh": {"enabled": True, "peers": ["http://p.example"]}})
    doc = json.loads(_read())
    assert (doc["sync"], doc["connected_peers"], doc["sync_lag_seconds"]) == ("not_attached", [], None)
    assert doc["sync_lag_reason"] == "not_attached"


def test_peer_list_is_bounded(workspace: str) -> None:
    _write_config(workspace, {"memory_mesh": {"enabled": True, "peers": [f"http://h{i}.example" for i in range(150)]}})
    doc = json.loads(_read())
    assert len(doc["peers"]) == 100 and doc["peer_count"] == 150


def _conflicts(ws: str, block_id: str = "B-1") -> None:
    from mind_mem.v4.federation import detect_conflict, record_agent_write

    record_agent_write(ws, block_id, "agent-a")
    record_agent_write(ws, block_id, "agent-a")
    record_agent_write(ws, block_id, "agent-b")
    assert detect_conflict(ws, block_id) is not None


def test_scope_health_counts_open_federation_conflicts_when_the_flag_is_on(workspace: str) -> None:
    _write_config(workspace, {"v4": {"federation": {"enabled": True}}})
    assert json.loads(_read())["scope_health"] == {"open_conflicts": 0, "open_conflicts_capped": False}
    _conflicts(workspace)
    assert json.loads(_read())["scope_health"] == {"open_conflicts": 1, "open_conflicts_capped": False}


def test_scope_health_is_federation_off_when_the_flag_is_off_even_with_a_log(workspace: str) -> None:
    _write_config(workspace, {"v4": {"federation": {"enabled": True}}})
    _conflicts(workspace)
    _write_config(workspace, {})
    assert json.loads(_read())["scope_health"] == "federation_off"


def test_namespace_bound_caller_gets_neither_peers_nor_conflict_count(workspace: str) -> None:
    _write_config(
        workspace,
        {"memory_mesh": {"enabled": True, "peers": ["http://p.example"]}, "v4": {"federation": {"enabled": True}}},
    )
    _conflicts(workspace)
    operator = json.loads(_read())
    assert operator["peers"] == [{"scheme": "http", "host": "p.example"}]
    assert operator["scope_health"] == {"open_conflicts": 1, "open_conflicts_capped": False}
    with bind_current_agent("eve"):
        text = _read()
    scoped = json.loads(text)
    assert scoped["peers"] == scoped["scope_health"] == "withheld_for_scoped_caller"
    assert "p.example" not in text and "open_conflicts" not in text
    assert scoped["sync"] == "not_attached"


def test_scope_health_follows_the_workspace_flag_not_the_ambient_config(workspace: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(workspace, {"v4": {"federation": {"enabled": True}}})
    _conflicts(workspace)
    ambient = os.path.join(workspace, "ambient.json")
    with open(ambient, "w", encoding="utf-8") as handle:
        json.dump({"v4": {"federation": {"enabled": True}}}, handle)
    monkeypatch.setenv("MIND_MEM_CONFIG", ambient)
    assert json.loads(_read())["scope_health"] == {"open_conflicts": 1, "open_conflicts_capped": False}
    _write_config(workspace, {"v4": {"federation": {"enabled": False}}})
    assert json.loads(_read())["scope_health"] == "federation_off"


def test_peer_text_over_the_length_bounds_reads_invalid(workspace: str) -> None:
    long_path = "https://p.example/" + "a" * 2031  # 2049 characters, short host
    long_host = "https://" + ".".join(["a" * 63] * 3) + "." + "b" * 62  # host of exactly 254
    ok_host = "https://" + ".".join(["a" * 63] * 3) + "." + "b" * 61  # host of exactly 253
    assert len(long_path) == 2049 and len(long_host.removeprefix("https://")) == 254
    assert len(ok_host.removeprefix("https://")) == 253
    _write_config(workspace, {"memory_mesh": {"enabled": True, "peers": [long_path, long_host, ok_host]}})
    peers = json.loads(_read())["peers"]
    assert peers[:2] == [{"endpoint": "invalid"}] * 2
    assert peers[2]["scheme"] == "https" and len(peers[2]["host"]) == 253


def test_conflict_count_is_capped_and_says_so(workspace: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import mesh_status

    _write_config(workspace, {"v4": {"federation": {"enabled": True}}})
    for n in range(3):
        _conflicts(workspace, f"B-{n}")
    monkeypatch.setattr(mesh_status, "_MAX_CONFLICTS", 2)
    assert json.loads(_read())["scope_health"] == {"open_conflicts": 2, "open_conflicts_capped": True}
    monkeypatch.setattr(mesh_status, "_MAX_CONFLICTS", 4)
    assert json.loads(_read())["scope_health"] == {"open_conflicts": 3, "open_conflicts_capped": False}


def test_unreadable_conflict_log_is_an_error_never_a_healthy_zero(workspace: str) -> None:
    _write_config(workspace, {"v4": {"federation": {"enabled": True}}})
    with open(os.path.join(workspace, "index.db"), "wb") as handle:
        handle.write(b"this is not a sqlite database" * 64)
    assert json.loads(_read())["scope_health"] == {"error": "conflict_log_unreadable"}
