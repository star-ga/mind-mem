# Copyright 2026 STARGA, Inc.
"""The reply for an exception that leaves a tool or a resource.

``mcp_tool_observe`` re-raises every error that is not a database error, and
the MCP library answers ``Error calling tool '<name>': <exception text>``. That
text named the workspace for a refusal of the governance gate and for every OS
error on a corpus file. This middleware sits at the edge of the server, so it
covers each tool and each resource: an OS error, a refusal of the gate and any
text that holds a host path get a fixed text. An error written for the caller
(a refused argument) passes as it is. The library logs the exception itself.
"""

from __future__ import annotations

from typing import Any

from fastmcp.exceptions import FastMCPError
from fastmcp.server.middleware import Middleware

from mind_mem.path_redact import holds_host_path

from .replies import GOVERNANCE_REFUSED, failed, governance_advice


def _public_text(what: str, error: FastMCPError) -> str | None:
    """The fixed text for *error*, or ``None`` when its own text may reach the caller."""
    from mind_mem.admission import GovernanceBypassError
    from mind_mem.spec_binding import SpecBindingCorruptedError

    cause = error.__cause__ or error
    if isinstance(cause, (GovernanceBypassError, SpecBindingCorruptedError)):
        failed("mcp_call_refused", what, cause)
        return f"{GOVERNANCE_REFUSED}: {governance_advice(what)}"
    if isinstance(cause, OSError) or holds_host_path(str(error)):
        return failed("mcp_call_failed", f"{what} failed", cause)
    return None


class RaisedErrorText(Middleware):
    """Keep server paths out of the error text of a call that raised."""

    async def _guarded(self, what: str, context: Any, call_next: Any) -> Any:
        try:
            return await call_next(context)
        except FastMCPError as error:
            text = _public_text(what, error)
            if text is None:
                raise
            raise type(error)(text) from error

    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        return await self._guarded(f"call of tool {context.message.name!r}", context, call_next)

    async def on_read_resource(self, context: Any, call_next: Any) -> Any:
        return await self._guarded(f"read of resource {str(context.message.uri)!r}", context, call_next)
