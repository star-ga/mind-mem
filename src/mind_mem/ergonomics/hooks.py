# Copyright 2026 STARGA, Inc.
"""The served-door hook of the agent-ergonomics layer.

One FastMCP middleware. While ``v4.agent_ergonomics`` is off it only hides the
layer's own tools (:data:`TOOLS`): ``tools/list`` leaves them out and a call to
one answers as an unknown tool, so the served surface is the surface without
the layer. While it is on:

* ``tools/list`` — every tool carries the four behaviour hints of
  :mod:`mind_mem.ergonomics.tool_hints`;
* ``tools/call`` of a recall tool — every result row with an ``_id`` carries
  its ``memory://block/<id>`` URI, so an agent can cite it or hand it to
  ``build_context``. Only the ``uri`` key is added; nothing is removed or
  reordered, and the rows are the ones recall's own admission served;
* the proposal doors of :mod:`mind_mem.ergonomics.retry_safe` list an optional
  ``operation_id``, and a call carrying one runs through its ledger;
* ``tools/call`` of ``propose_update`` whose statement is already an active
  block records a sighting (:mod:`mind_mem.ergonomics.sightings`) and stages
  nothing.
"""

from __future__ import annotations

import json
from typing import Any

from . import retry_safe
from .flag import enabled
from .tool_hints import annotate
from .uris import block_uri

#: The layer's own MCP tools; listed and callable only while the switch is on.
TOOLS = frozenset({"build_context"})

#: Tools whose JSON answer carries result rows keyed by ``_id``.
RECALL_TOOLS = frozenset({"recall", "recall_with_axis", "recall_with_guardrails", "recall_with_persona", "hybrid_search"})


def add_uris(text: str) -> str:
    """*text* with a ``uri`` on every ``results`` row that has an ``_id``; anything else unchanged."""
    try:
        body = json.loads(text)
    except ValueError:
        return text
    rows = body.get("results") if isinstance(body, dict) else None
    if not isinstance(rows, list):
        return text
    changed = False
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("_id"), str) and "uri" not in row:
            row["uri"] = block_uri(row["_id"])
            changed = True
    return json.dumps(body, indent=2, default=str) if changed else text


def _with_uris(result: Any) -> Any:
    content = getattr(result, "content", None)
    if not content:
        return result
    for block in content:
        if getattr(block, "type", None) == "text":
            block.text = add_uris(block.text)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and isinstance(structured.get("result"), str):
        structured["result"] = add_uris(structured["result"])
    return result


def _with_operation_id(tools: list[Any]) -> list[Any]:
    out = []
    for tool in tools:
        if tool.name in retry_safe.TOOLS:
            schema = json.loads(json.dumps(tool.parameters))
            schema.setdefault("properties", {})[retry_safe.FIELD] = dict(retry_safe.SCHEMA)
            tool = tool.model_copy(update={"parameters": schema})
        out.append(tool)
    return out


def _text_result(text: str) -> Any:
    from fastmcp.tools.base import ToolResult

    return ToolResult(content=text, structured_content={"result": text}, meta={"fastmcp": {"wrap_result": True}})


def _first_text(result: Any) -> str:
    for block in getattr(result, "content", None) or ():
        if getattr(block, "type", None) == "text":
            return str(block.text)
    return ""


async def _retry_safe(context: Any, call_next: Any, name: str, workspace: str) -> Any:
    arguments = dict(context.message.arguments or {})
    operation_id = arguments.pop(retry_safe.FIELD)
    inner = context.copy(message=context.message.model_copy(update={"arguments": arguments}))
    try:
        return await retry_safe.call(workspace, name, operation_id, arguments, lambda: call_next(inner), _first_text, _text_result)
    except retry_safe.OperationIdError as exc:
        return _text_result(json.dumps({"_schema_version": "1.0", "error": str(exc), "operation_id": str(operation_id)}, indent=2))


def _observed_sight() -> Any:
    """:func:`sightings.sight` behind ``propose_update``'s own decorator: same ACL scope, same rate limit."""
    from ..mcp.infra.observability import mcp_tool_observe
    from .sightings import sight

    def propose_update(**arguments: Any) -> str:
        return sight(**arguments)

    return mcp_tool_observe(propose_update)


def _workspace() -> str:
    from ..mcp.infra.workspace import _workspace as resolve

    return resolve()


def middleware() -> Any:
    """The FastMCP middleware carrying both hooks."""
    from fastmcp.server.middleware import Middleware

    class AgentErgonomics(Middleware):
        async def on_list_tools(self, context: Any, call_next: Any) -> Any:
            tools = await call_next(context)
            return _with_operation_id(annotate(list(tools))) if enabled(_workspace()) else [t for t in tools if t.name not in TOOLS]

        async def on_call_tool(self, context: Any, call_next: Any) -> Any:
            name = getattr(context.message, "name", "")
            workspace = _workspace()
            on = enabled(workspace)
            if not on and name in TOOLS:
                from fastmcp.exceptions import NotFoundError

                raise NotFoundError(f"Unknown tool: {name!r}")
            if on and name == "propose_update":
                sighted = _observed_sight()(**dict(context.message.arguments or {}))
                if sighted:
                    return _text_result(sighted)
            if on and name in retry_safe.TOOLS and retry_safe.FIELD in (context.message.arguments or {}):
                return await _retry_safe(context, call_next, name, workspace)
            result = await call_next(context)
            return _with_uris(result) if on and name in RECALL_TOOLS else result

    return AgentErgonomics()
