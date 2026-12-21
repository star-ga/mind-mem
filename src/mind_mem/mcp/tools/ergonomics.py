# Copyright 2026 STARGA, Inc.
"""MCP tools of the agent-ergonomics layer (``v4.agent_ergonomics``, off by default).

``build_context`` resolves a ``memory://`` URI and walks from it along the
governed edges, returning a bounded, cited bundle. It reads the admitted
corpus the caller's read scope allows, so a withheld or unreadable block is
unresolvable by URI. Every bundle it serves is recorded as one served-set
row holding the ids served, in order, the governed head and the day, and the
bundle names that row under ``served``.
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


#: The request digest's own domain tag. A recall digests its query under
#: ``MM_QUERY_v1``; this door never does, so no row it writes can carry a
#: recall's run id, even for the same text and the same served ids.
REQUEST_TAG = "MM_BUILD_CONTEXT_REQUEST_v1"

#: Names this door's composition: URI resolution, the governed edge walk, body
#: links and the read-scope filter. It is the row's pipeline hash, and it is
#: not a recall configuration hash.
COMPOSITION_TAG = "MM_BUILD_CONTEXT_COMPOSITION_v1"
COMPOSITION = ("memory-uri", "governed-edges", "body-links", "read-scope", "depth<=3", "limit<=50")


def request_digest(request: dict[str, Any]) -> str:
    """The digest of one ``build_context`` request, under this door's own tag."""
    import hashlib

    from mind_mem.ergonomics.corpus import canonical_bytes
    from mind_mem.preimage import preimage

    return hashlib.sha256(preimage(REQUEST_TAG, canonical_bytes(request).decode("utf-8"))).hexdigest()


def composition_hash() -> str:
    """The pipeline hash of every row this door writes."""
    import hashlib

    from mind_mem.preimage import preimage

    return hashlib.sha256(preimage(COMPOSITION_TAG, *COMPOSITION)).hexdigest()


def _record_served(ws: str, request: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Append the bundle's served-set row and return the keys that name it.

    The row is a plain served-run row: the ids served, in order, the governed
    head and the day. Its request digest and pipeline hash are this door's
    own, so the row can never stand in for a recall run. With no resolved
    governed head there is no row: the bundle says ``unproven`` and why. The
    bundle carries the row's day, read from the clock once.
    """
    from mind_mem.recall_attestation import resolve_index_anchor
    from mind_mem.recall_digests import served_set_digest
    from mind_mem.scoring_instant import format_scoring_instant, resolve_scoring_instant
    from mind_mem.served_ledger import NOT_BOUND, PROOF_UNPROVEN, attach_served_run

    ids = [str(entry["id"]) for entry in bundle.get("blocks", [])]
    day = format_scoring_instant(resolve_scoring_instant(None))
    named: dict[str, Any] = {"served_digest": served_set_digest(ids), "scoring_instant": day}
    anchor = resolve_index_anchor(ws)
    if not anchor.resolved:
        reason = anchor.reason or "governed head unresolved"
        return {**named, "served_seq": None, "served_row_hash": None, "served_proof": PROOF_UNPROVEN, "ledger_error": reason}
    record = {
        "query_hash": request_digest(request),
        "results_digest": named["served_digest"],
        "config_hash": composition_hash(),
        "index_anchor": anchor.anchor,
        "scoring_instant": day,
    }
    attached = attach_served_run(record, ws, ids=ids, serve_kind="", generation=NOT_BOUND)
    return {**named, **{key: attached.get(key) for key in ("served_seq", "served_row_hash", "served_proof", "ledger_error")}}


def register(mcp: Any) -> None:
    """Wire the agent-ergonomics tools onto *mcp*, and the hint hook onto its ``tools/list``."""
    from mind_mem.ergonomics.hooks import middleware

    mcp.tool(build_context)
    add_middleware = getattr(mcp, "add_middleware", None)  # registration probes carry ``tool`` only
    if add_middleware is not None:
        add_middleware(middleware())
