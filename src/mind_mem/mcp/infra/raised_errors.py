# Copyright 2026 STARGA, Inc.
"""The edge of the MCP server: no reply of a tool or a resource shows a server path in a diagnostic text.

Two kinds of reply pass here. An exception that leaves a tool:
``mcp_tool_observe`` re-raises every error that is not a database error, and
the MCP library answers ``Error calling tool '<name>': <exception text>``. An
OS error, a refusal of the governance gate and any text with a host path or a
secret-shaped value get a fixed text; an error written for the caller (a refused argument) passes.
And a returned reply: :mod:`reply_edge` rewrites its diagnostic values
(``error``, ``log``, ``stderr`` and the like) and nothing else. The library
logs the exception itself, so the local log keeps the cause.
"""

from __future__ import annotations

from typing import Any

from fastmcp.exceptions import FastMCPError
from fastmcp.server.middleware import Middleware

from mind_mem.path_redact import withholds

from .replies import GOVERNANCE_REFUSED, governance_advice, logged
from .reply_edge import hide_in_data, hide_in_text
from .server_roots import ServerRoots
from .workspace import _workspace


def _public_text(what: str, error: FastMCPError) -> str | None:
    """The fixed text for *error*, or ``None`` when its own text may reach the caller."""
    from mind_mem.admission import GovernanceBypassError
    from mind_mem.spec_binding import SpecBindingCorruptedError

    cause = error.__cause__ or error
    if isinstance(cause, (GovernanceBypassError, SpecBindingCorruptedError)):
        logged("mcp_call_refused", what, cause)
        return f"{GOVERNANCE_REFUSED}: {governance_advice(what)}"
    if isinstance(cause, OSError) or withholds(str(error)):
        return logged("mcp_call_failed", f"{what} failed", cause)
    return None


def _tool_reply(result: Any, roots: ServerRoots) -> Any:
    """*result* with its diagnostic values rewritten; the same object when nothing changed.

    A tool that returns text also carries it as ``{"result": text}``; a tool that returns a dict carries the dict.
    """
    is_error = bool(getattr(result, "is_error", False))  # the oldest supported library has no such field
    before = [getattr(block, "text", None) for block in result.content]
    after = [hide_in_text(text, roots, failed=is_error) if isinstance(text, str) else None for text in before]
    data = result.structured_content
    if isinstance(data, dict):
        whole = data.get("result")
        if len(data) == 1 and isinstance(whole, str):
            hidden = after[0] if before == [whole] else hide_in_text(whole, roots, failed=is_error)
            shown: Any = {"result": hidden}
        else:
            shown = hide_in_data(data, roots)
    else:
        shown = data
    if after == before and shown == data:
        return result
    content = [block if new is None else block.model_copy(update={"text": new}) for block, new in zip(result.content, after, strict=True)]
    return result.model_copy(update={"content": content, "structured_content": shown})


def _resource_reply(result: Any, roots: ServerRoots) -> Any:
    contents = [
        item.model_copy(update={"content": hide_in_text(item.content, roots)}) if isinstance(item.content, str) else item
        for item in result.contents
    ]
    return result.model_copy(update={"contents": contents})


class RaisedErrorText(Middleware):
    """Keep server paths out of the error text of a call that raised and out of the diagnostic values of a reply."""

    async def _guarded(self, what: str, context: Any, call_next: Any, roots: ServerRoots) -> Any:
        try:
            return await call_next(context)
        except FastMCPError as error:
            text = _public_text(what, error) or roots.hide(str(error))
            if text == str(error):
                raise
            raise type(error)(text) from error

    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        roots = ServerRoots(_workspace(), context.message.arguments)
        return _tool_reply(await self._guarded(f"call of tool {context.message.name!r}", context, call_next, roots), roots)

    async def on_read_resource(self, context: Any, call_next: Any) -> Any:
        uri = str(context.message.uri)
        roots = ServerRoots(_workspace(), uri)
        return _resource_reply(await self._guarded(f"read of resource {uri!r}", context, call_next, roots), roots)
