# Copyright 2026 STARGA, Inc.
"""MCP tools of the agent-ergonomics layer (``v4.agent_ergonomics``, off by default).

``build_context`` resolves a ``memory://`` URI and walks from it along the
governed edges, returning a bounded, cited bundle. It reads the admitted
corpus the caller's read scope allows, so a withheld or unreadable block is
unresolvable by URI.
"""

from __future__ import annotations

import json
from typing import Any

from ..infra.constants import MCP_SCHEMA_VERSION
from ..infra.observability import mcp_tool_observe
from ..infra.workspace import _workspace
from ._helpers import _read_scope_or_denied


def _body(payload: dict[str, Any]) -> str:
    return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, **payload}, indent=2, ensure_ascii=False)


@mcp_tool_observe
def build_context(uri: str, depth: int = 1, limit: int = 20) -> str:
    """Resolve a memory URI and return a bounded, cited context bundle.

    URIs: ``memory://block/<id>``, ``memory://entity/<name>`` (blocks naming
    the phrase), ``memory://topic/<slot>`` (blocks tagged with it). From those
    blocks the walk follows governed causal-graph edges and ``memory://block/``
    links in block bodies, up to *depth* hops (0..3) and *limit* blocks (1..50).
    Each block in the bundle carries its URI, hop, the edge it was reached by
    and its evidence hash. Off unless ``v4.agent_ergonomics.enabled`` is true.
    """
    from mind_mem.ergonomics.flag import DISABLED, enabled
    from mind_mem.ergonomics.uris import UriError
    from mind_mem.ergonomics.uris import build_context as _build

    ws = _workspace()
    if not enabled(ws):
        return _body({"error": DISABLED})
    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    try:
        bundle = _build(ws, uri, depth=depth, limit=limit, allows=scope.allows)
    except UriError as exc:
        return _body({"error": str(exc)})
    return _body(bundle)


def register(mcp: Any) -> None:
    """Wire the agent-ergonomics tools onto *mcp*, and the hint hook onto its ``tools/list``."""
    from mind_mem.ergonomics.hooks import middleware

    mcp.tool(build_context)
    add_middleware = getattr(mcp, "add_middleware", None)  # registration probes carry ``tool`` only
    if add_middleware is not None:
        add_middleware(middleware())
