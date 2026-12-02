# Copyright 2026 STARGA, Inc.
"""Envelope re-shaping helpers of the MCP recall tool (moved out of ``recall``)."""

from __future__ import annotations

import json

from mind_mem.observability import get_logger

_log = get_logger("mcp_server")


def _note_warning(raw_json: str, message: str) -> str:
    """Append *message* to the envelope's ``warnings`` list, re-serialize.

    A diagnostic that fails must leave a trace on a surface the caller can
    actually read. ``warnings`` is that surface; the server log is not, because
    the client holding the envelope never sees it.

    Builds a new list rather than mutating the parsed one, and degrades to the
    unchanged input on any failure — it runs inside an exception handler, so it
    must not be able to raise a second one.
    """
    try:
        envelope = json.loads(raw_json)
        if not isinstance(envelope, dict):
            return raw_json
        existing = envelope.get("warnings")
        envelope["warnings"] = [*existing, message] if isinstance(existing, list) else [message]
        return json.dumps(envelope, indent=2, default=str)
    except Exception:  # pragma: no cover — a trace must not cost the answer
        return raw_json


def _apply_bundle_format(query: str, raw_json: str) -> str:
    """Re-shape a blocks envelope into the ``format="bundle"`` envelope.

    Runs post-cache so the cached payload is always the blocks shape and the
    two formats cannot be served for one another: ``format`` is not part of
    the recall-cache key, so a bundle built inside the cached region is stored
    under a key a ``format="blocks"`` request hashes to identically.

    Applied *before* the attestation / explain / served-ledger blocks so their
    existing behaviour on a bundle is unchanged — each of them already inspects
    the envelope for a ``results`` list and no-ops on the bundle shape.

    Failure degrades to the blocks envelope rather than raising: the caller
    asked a question and an answer in the wrong shape beats no answer.
    """
    try:
        from mind_mem.evidence_bundle import build_bundle

        parsed = json.loads(raw_json)
        results = parsed.get("results", []) if isinstance(parsed, dict) else []
        bundle = build_bundle(query, results)
        return json.dumps(bundle.to_dict(), default=str)
    except Exception as exc:  # pragma: no cover — fallback to blocks
        _log.warning("recall_bundle_format_failed", error=str(exc))
        return raw_json
