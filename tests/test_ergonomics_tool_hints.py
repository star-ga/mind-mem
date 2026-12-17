# Copyright 2026 STARGA, Inc.
"""Tool hints on ``tools/list`` (``v4.agent_ergonomics``), entered through the served server."""

from __future__ import annotations

import asyncio
import os

import pytest
from _ergonomics_ws import make_workspace, workspace_env

os.environ.setdefault("HF_HUB_OFFLINE", "1")

HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


def _listing(workspace: str):
    from mind_mem.mcp.server import mcp

    with workspace_env(workspace):
        return asyncio.run(mcp.list_tools())


def _client_listing(workspace: str):
    import fastmcp

    from mind_mem.mcp.server import mcp

    async def go():
        async with fastmcp.Client(mcp) as client:
            return await client.list_tools()

    with workspace_env(workspace):
        return asyncio.run(go())


def test_every_tool_carries_all_four_hints_when_on(tmp_path):
    tools = _client_listing(make_workspace(tmp_path, enabled=True))
    assert tools
    for tool in tools:
        assert tool.annotations is not None, tool.name
        for hint in HINTS:
            assert getattr(tool.annotations, hint) is not None, (tool.name, hint)


def test_no_hint_contradicts_the_acl_class(tmp_path):
    from mind_mem.mcp.infra.acl import ADMIN_TOOLS, USER_TOOLS, WRITE_GATED_TOOLS

    for tool in _listing(make_workspace(tmp_path, enabled=True)):
        a = tool.annotations
        assert a.openWorldHint is False
        if tool.name in ADMIN_TOOLS or tool.name in WRITE_GATED_TOOLS:
            assert a.readOnlyHint is False and a.idempotentHint is False, tool.name
            assert a.destructiveHint is (tool.name in ADMIN_TOOLS), tool.name
        else:
            assert tool.name in USER_TOOLS
            assert a.readOnlyHint is True and a.destructiveHint is False, tool.name


def test_known_tools_get_the_expected_hints(tmp_path):
    by_name = {t.name: t.annotations for t in _listing(make_workspace(tmp_path, enabled=True))}
    assert by_name["recall"].readOnlyHint is True
    assert by_name["approve_apply"].destructiveHint is True
    assert by_name["observe_signal"].readOnlyHint is False
    assert by_name["observe_signal"].destructiveHint is False


def test_off_listing_has_no_hints_and_matches_the_server_without_the_hook(tmp_path):
    from mind_mem.mcp.server import mcp

    workspace = make_workspace(tmp_path, enabled=False)
    off = [t.model_dump() for t in _listing(workspace)]
    assert all(t["annotations"] is None for t in off)
    saved = list(mcp.middleware)
    mcp.middleware[:] = [m for m in saved if type(m).__name__ != "AgentErgonomics"]
    try:
        plain = [t.model_dump() for t in _listing(workspace)]
    finally:
        mcp.middleware[:] = saved
    assert off == plain


def test_an_unclassified_tool_is_left_alone():
    from mind_mem.ergonomics.tool_hints import annotate, hints_for

    with pytest.raises(KeyError):
        hints_for("not_a_tool")

    class Tool:
        name = "not_a_tool"
        annotations = None

    tool = Tool()
    assert annotate([tool]) == [tool]
