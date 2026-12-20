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


#: SHA-256 of the sorted tool names the served ``tools/list`` of base ``c194bdad`` lists, one per line.
#: Names do not depend on how a fastmcp version serialises a tool, so this pin holds on every allowed version.
BASE_TOOL_NAMES = "5b6b8bf812c07b17fe32558417197f6bab1c5e147851734d663feeb77808f021"


@pytest.mark.parametrize("flag", ["false", "absent"])
def test_off_tools_list_is_the_base_tools_list(tmp_path, flag):
    import hashlib

    from mind_mem.mcp.server import mcp

    workspace = make_workspace(tmp_path, enabled=False)
    if flag == "absent":
        os.remove(os.path.join(workspace, "mind-mem.json"))
    served = _client_listing(workspace)
    names = sorted(t.name for t in served)
    assert len(names) == 107 and hashlib.sha256("\n".join(names).encode()).hexdigest() == BASE_TOOL_NAMES
    saved = list(mcp.middleware)  # and every listed tool is exactly what the server lists without the layer
    mcp.middleware[:] = [m for m in saved if type(m).__name__ != "AgentErgonomics"]
    try:
        plain = {t.name: t.model_dump(mode="json") for t in _client_listing(workspace)}
    finally:
        mcp.middleware[:] = saved
    assert {t.name: t.model_dump(mode="json") for t in served} == {n: d for n, d in plain.items() if n != "build_context"}


def test_off_build_context_answers_as_an_unknown_tool_did_on_base(tmp_path):
    import fastmcp
    from fastmcp.exceptions import ToolError

    from mind_mem.mcp.server import mcp

    async def go():
        async with fastmcp.Client(mcp) as client:
            await client.call_tool("build_context", {"uri": "memory://block/D-20261201-001"})

    with workspace_env(make_workspace(tmp_path, enabled=False)), pytest.raises(ToolError, match="^Unknown tool: 'build_context'$"):
        asyncio.run(go())


def test_an_unclassified_tool_is_left_alone():
    from mind_mem.ergonomics.tool_hints import annotate, hints_for

    with pytest.raises(KeyError):
        hints_for("not_a_tool")

    class Tool:
        name = "not_a_tool"
        annotations = None

    tool = Tool()
    assert annotate([tool]) == [tool]
