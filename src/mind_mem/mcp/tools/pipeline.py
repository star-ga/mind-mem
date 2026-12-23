"""MCP wrapping for pipeline-hash inspection + dirty-block re-extraction.

v3.9.0 follow-up to the v3.9 ``pipeline_hash.py`` module. v3.9
shipped the inspection primitive (which blocks were extracted by an
older pipeline) and the ``mm pipeline-status`` CLI; this surfaces
both inspection and the new write-side helper through MCP so AI
clients can trigger targeted re-stamping without dropping to the
shell.

Two new tools:

* :func:`pipeline_status` — read-only summary: current hash, dirty-
  block count, inputs that produced the hash. Equivalent of the CLI
  but JSON-shaped for tool-call use.

* :func:`reindex_dirty` — write-side trigger that re-stamps blocks
  whose ``TransformHash`` is stale. Supports ``dry_run`` and
  ``limit`` for safe operator workflows.
"""

from __future__ import annotations

import json
from typing import Any

from mind_mem.path_redact import config_value

from ..infra.observability import mcp_tool_observe
from ..infra.replies import caller_text
from ..infra.workspace import _check_workspace, _workspace
from ._helpers import _read_scope_or_denied, get_logger

_log = get_logger("mcp_server")


__all__ = [
    "pipeline_status",
    "reindex_dirty",
    "register",
]


@mcp_tool_observe
def pipeline_status() -> str:
    """Return current pipeline hash + dirty-block summary.

    The pipeline hash is a deterministic SHA-256 over the package
    version, extractor backend, model id, on-disk extractor source,
    and prompt template. Blocks whose stored ``TransformHash`` is
    different from the current hash are flagged as ``dirty`` and
    can be refreshed via :func:`reindex_dirty`.

    Read-only; no writes occur.
    """
    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    from mind_mem.pipeline_hash import current_pipeline_hash, pipeline_dirty_blocks

    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    digest, inputs = current_pipeline_hash(ws, return_inputs=True)
    # The dirty list names block ids and its length counts them: only the
    # caller's own servable blocks, filtered before the head is cut.
    dirty = scope.keep(pipeline_dirty_blocks(ws))
    return json.dumps(
        {
            "current_hash": digest,
            "inputs": {**inputs.as_dict(), "backend": config_value(inputs.backend), "model": config_value(inputs.model)},
            "dirty_count": len(dirty),
            "dirty_ids": dirty[:25],  # head only — full list via reindex_dirty(dry_run=true)
            "truncated": len(dirty) > 25,
        },
        indent=2,
        default=str,
    )


@mcp_tool_observe
def reindex_dirty(
    limit: int = 0,
    dry_run: bool = False,
) -> str:
    """Re-stamp blocks whose pipeline hash is stale.

    v3.9.0 replaces v3.9's read-only inspection with a targeted
    write: only blocks flagged as dirty by :func:`pipeline_status`
    are touched, and only their ``TransformHash`` field is
    refreshed (block content is *not* re-extracted — that requires
    invoking the LLM extractor and is left to a future revision).

    Args:
        limit: Maximum number of blocks to touch. ``0`` (default)
            means "all dirty blocks". Caps allow safe staged
            rollouts.
        dry_run: When True, report which blocks *would* be touched
            without writing.

    Returns:
        ``{processed, skipped, dry_run, ids}`` summary.
    """
    if limit < 0:
        return json.dumps({"error": "limit must be >= 0"})

    ws = _workspace()
    ws_err = _check_workspace(ws)
    if ws_err:
        return ws_err

    from mind_mem.pipeline_hash import reextract_dirty_blocks

    scope, denied = _read_scope_or_denied(ws)
    if denied is not None:
        return denied
    # A dry run is a READ of the dirty list (user scope may call it): cut the
    # list to the caller's readable blocks first, then apply ``limit``, so the
    # limit cannot be used to probe how many unreadable ids precede a readable one.
    scoped_dry_run = bool(dry_run) and scope.restricted
    try:
        result = reextract_dirty_blocks(
            ws,
            limit=None if scoped_dry_run else (limit if limit > 0 else None),
            dry_run=bool(dry_run),
        )
    except ValueError as exc:
        return json.dumps({"error": caller_text("reindex_dirty_refused", exc)})
    if scoped_dry_run:
        visible = scope.keep(result.get("ids", []))
        result = {**result, "ids": visible[:limit] if limit > 0 else visible}

    return json.dumps(result, indent=2, default=str)


def register(mcp: Any) -> None:
    """Wire pipeline-hash tools onto *mcp*."""
    mcp.tool(pipeline_status)
    mcp.tool(reindex_dirty)
