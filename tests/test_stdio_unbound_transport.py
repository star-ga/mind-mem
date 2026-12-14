# Copyright 2026 STARGA, Inc.
"""The unbound stdio reach through a real stdio server process and MCP calls.

An in-process call proves the tool function; this file proves the transport.
It also pins the one startup event that a stdio server logs when a namespace
ACL is configured and the session is unbound.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from stdio_reach_fixture import add_custom_namespace, classes_in, is_auth_env, server_env
from test_read_surface_acl_enumeration import QUERY
from test_read_surface_acl_tools import ws  # noqa: F401
from test_stdio_unbound_reach import SELECTOR_PROBES, SELECTOR_ROW, UNBOUND_ID_REACH, UNBOUND_REACH

EVENT = "stdio_session_unbound_under_namespace_acl"
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def uws(ws: Path) -> Path:  # noqa: F811
    add_custom_namespace(ws)
    return ws


def _text(result: Any) -> str:
    return json.dumps([getattr(c, "text", str(c)) for c in result.content])


async def _session(ws: Path, errlog: Any) -> tuple[str, str, str, dict[str, str]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "mind_mem.mcp.server"], env=server_env(SRC), cwd=str(ws))
    async with stdio_client(params, errlog=errlog) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            first = await session.call_tool("recall", {"query": QUERY, "limit": 50})
            second = await session.call_tool("recall", {"query": QUERY, "limit": 50, "backend": "bm25"})
            decisions = await session.read_resource("mind-mem://decisions")
            selected = {
                cls: _text(await session.call_tool("get_block", {"block_id": block_id, "namespace": selector})).replace(block_id, "")
                for cls, (selector, block_id) in SELECTOR_PROBES.items()
            }
    resource = json.dumps([getattr(c, "text", str(c)) for c in decisions.contents])
    return _text(first), _text(second), resource, selected


def _run(ws: Path, tmp_path: Path) -> tuple[tuple[str, str, str, dict[str, str]], str]:
    log = tmp_path / "stdio-server.err"
    with log.open("w", encoding="utf-8") as errlog:
        got = asyncio.run(asyncio.wait_for(_session(ws, errlog), timeout=240))
    return got, log.read_text(encoding="utf-8")


#: Variables that carry identity, scope, an ACL switch, a key store, an issuer or a store DSN.
_AUTH_NAMES = (
    "MIND_MEM_TOKEN",
    "MIND_MEM_ADMIN_TOKEN",
    "MIND_MEM_SCOPE",
    "MIND_MEM_ACL_DISABLED",
    "MIND_MEM_API_KEY_DB",
    "MIND_MEM_PG_DSN",
    "OIDC_ISSUER",
    "OIDC_AUDIENCE",
    "DATABASE_URL",
)


def test_the_server_under_test_inherits_no_identity_scope_or_store_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AUTH_NAMES:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", "/w")
    env = server_env(SRC)
    assert not [k for k in _AUTH_NAMES if k in env], sorted(env)
    assert all(is_auth_env(k) for k in _AUTH_NAMES)
    assert env["MIND_MEM_WORKSPACE"] == "/w" and str(SRC) in env["PYTHONPATH"].split(os.pathsep)


def test_real_stdio_session_reaches_exactly_the_pinned_classes(uws: Path, tmp_path: Path) -> None:
    (first, second, decisions, selected), stderr = _run(uws, tmp_path)
    assert classes_in(first) == UNBOUND_REACH["recall"], first[:300]
    assert classes_in(second) == UNBOUND_REACH["recall"], second[:300]
    assert classes_in(decisions) == UNBOUND_REACH["mind-mem://decisions"], decisions[:300]
    # The namespace selector over the transport: agents/bob answers with nothing.
    got = {cls: classes_in(body) for cls, body in selected.items() if classes_in(body)}
    assert got == UNBOUND_ID_REACH[SELECTOR_ROW], {cls: body[:200] for cls, body in selected.items()}
    # One startup event, not one per call: three calls were made above.
    assert stderr.count(EVENT) == 1, stderr[-2000:]


def test_real_stdio_session_without_an_acl_logs_no_event(uws: Path, tmp_path: Path) -> None:
    (uws / "mind-mem-acl.json").unlink()
    (first, _second, _decisions, _selected), stderr = _run(uws, tmp_path)
    assert "zqROOT" in first, "positive control: the server answered the call"
    assert EVENT not in stderr, stderr[-2000:]


# --- the startup notice, branch by branch ---------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.events: list[str] = []

    def warning(self, event: str, **_fields: Any) -> None:
        self.events.append(event)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    from mind_mem.mcp import server

    rec = _Recorder()
    monkeypatch.setattr(server, "_log", rec)
    return rec


def test_notice_fires_once_for_an_unbound_session_under_an_acl(uws: Path, recorder: _Recorder) -> None:
    from mind_mem.mcp.server import _notice_unbound_stdio_under_acl

    assert _notice_unbound_stdio_under_acl(str(uws), "stdio") is True
    assert recorder.events == [EVENT]


def test_notice_is_silent_without_an_acl(uws: Path, recorder: _Recorder) -> None:
    from mind_mem.mcp.server import _notice_unbound_stdio_under_acl

    (uws / "mind-mem-acl.json").unlink()
    assert _notice_unbound_stdio_under_acl(str(uws), "stdio") is False
    assert recorder.events == []


def test_notice_is_silent_for_a_bound_session(uws: Path, recorder: _Recorder) -> None:
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.server import _notice_unbound_stdio_under_acl

    with bind_current_agent("eve"):
        assert _notice_unbound_stdio_under_acl(str(uws), "stdio") is False
    assert recorder.events == []


def test_notice_is_silent_when_the_identity_cannot_be_resolved(uws: Path, recorder: _Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.server import _notice_unbound_stdio_under_acl

    def broken() -> None:
        raise RuntimeError("token provider unavailable")

    monkeypatch.setattr("mind_mem.mcp.infra.acl.get_access_token", broken)
    assert _notice_unbound_stdio_under_acl(str(uws), "stdio") is False
    assert recorder.events == []
