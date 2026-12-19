# Copyright 2026 STARGA, Inc.
"""MCP tools of the agent-ergonomics layer (``v4.agent_ergonomics``, off by default).

``build_context`` resolves a ``memory://`` URI and walks from it along the
governed edges, returning a bounded, cited bundle. It reads the admitted
corpus the caller's read scope allows, so a withheld or unreadable block is
unresolvable by URI. Every bundle it serves is recorded in the served-set
ledger, as a recall is: one row with the served ids in order, and the bundle
names that row under ``served``.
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
    return _body({**bundle, "served": _record_served(ws, {"tool": "build_context", "uri": uri, "depth": depth, "limit": limit}, bundle)})


def _record_served(ws: str, request: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Append the bundle's served-set row and return the keys that name it.

    The row is a plain served-run row: the request's digest, the served ids in
    order, the pipeline hash and the governed head this read ran under, and
    the day it ran. It claims no retrieval leg. A row that cannot be written
    is reported in ``ledger_error``, and the bundle is still served.
    """
    from mind_mem.ergonomics.corpus import canonical_bytes, sha256_hex
    from mind_mem.recall_digests import served_set_digest
    from mind_mem.served_ledger import NOT_BOUND, attach_served_run

    ids = [str(entry["id"]) for entry in bundle.get("blocks", [])]
    record: dict[str, Any] = {"query_hash": sha256_hex(canonical_bytes(request)), "results_digest": served_set_digest(ids)}
    try:
        from mind_mem.pipeline_hash import current_pipeline_hash
        from mind_mem.recall_attestation import resolve_index_anchor
        from mind_mem.scoring_instant import format_scoring_instant, resolve_scoring_instant

        anchor = resolve_index_anchor(ws)
        if not anchor.resolved:
            raise RuntimeError(anchor.reason or "governed head unresolved")
        record.update(config_hash=current_pipeline_hash(ws), index_anchor=anchor.anchor)
        record["scoring_instant"] = format_scoring_instant(resolve_scoring_instant(None))
    except Exception as exc:  # noqa: BLE001 - the bundle is served; the missing row is reported
        return {"served_digest": record["results_digest"], "served_seq": None, "served_row_hash": None, "ledger_error": str(exc)}
    attached = attach_served_run(record, ws, ids=ids, serve_kind="attested", generation=NOT_BOUND)
    keys = ("served_seq", "served_row_hash", "served_proof", "ledger_error")
    return {"served_digest": record["results_digest"], **{key: attached.get(key) for key in keys}}


def register(mcp: Any) -> None:
    """Wire the agent-ergonomics tools onto *mcp*, and the hint hook onto its ``tools/list``."""
    from mind_mem.ergonomics.hooks import middleware

    mcp.tool(build_context)
    add_middleware = getattr(mcp, "add_middleware", None)  # registration probes carry ``tool`` only
    if add_middleware is not None:
        add_middleware(middleware())
