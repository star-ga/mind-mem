"""MIND kernel + compiled-truth MCP tools.

Extracted from ``mcp_server.py`` per docs/v3.2.0-mcp-decomposition-plan.md
(PR-3 slice, kernels domain). Five tools per the plan's mapping:

* ``list_mind_kernels`` / ``get_mind_kernel`` — read-only access
  to the ``.mind`` kernel files that tune recall, reranking,
  RM3 expansion, and related pipeline knobs.
* ``compiled_truth_load`` / ``compiled_truth_add_evidence`` /
  ``compiled_truth_contradictions`` — per-entity truth pages that
  aggregate evidence and recompile their canonical understanding.
"""

from __future__ import annotations

import json
import os
import re as _re_mod

from mind_mem.mind_ffi import get_mind_dir, load_all_kernel_configs, load_kernel_config

from ..infra.constants import MCP_SCHEMA_VERSION
from ..infra.observability import mcp_tool_observe
from ..infra.replies import failed
from ..infra.workspace import _workspace
from ._helpers import get_logger, metrics

_log = get_logger("mcp_server")


@mcp_tool_observe
def list_mind_kernels() -> str:
    """List available .mind kernel configuration files."""
    ws = _workspace()
    mind_dir = get_mind_dir(ws)
    all_cfgs = load_all_kernel_configs(mind_dir)

    result = []
    for name, cfg in sorted(all_cfgs.items()):
        result.append(
            {
                "name": name,
                "sections": list(cfg.keys()),
            }
        )

    metrics.inc("mcp_kernel_list")
    _log.info("mcp_list_kernels", count=len(result))
    return json.dumps(
        {
            "_schema_version": MCP_SCHEMA_VERSION,
            "kernels": result,
        },
        indent=2,
    )


@mcp_tool_observe
def get_mind_kernel(name: str) -> str:
    """Read a specific .mind kernel configuration as structured JSON."""
    if not _re_mod.match(r"^[a-zA-Z0-9_-]{1,64}$", name):
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": f"Invalid kernel name: {name}",
            }
        )

    ws = _workspace()
    mind_dir = get_mind_dir(ws)
    path = os.path.join(mind_dir, f"{name}.mind")

    cfg = load_kernel_config(path)
    if not cfg:
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": f"Kernel '{name}' not found",
            }
        )

    metrics.inc("mcp_kernel_reads")
    _log.info("mcp_get_kernel", name=name, sections=list(cfg.keys()))
    return json.dumps(
        {
            "_schema_version": MCP_SCHEMA_VERSION,
            "name": name,
            "config": cfg,
        },
        indent=2,
    )


def _page_unreadable(ws: str, entity_id: str) -> bool:
    """True when the caller's namespace ACL denies the page file for *entity_id*.

    Pages live in ``entities/compiled/`` at the workspace root. A denied page is
    reported as "not found" by the callers, so a denial is not an existence
    oracle. An id that does not name a page is left to the loader's own error.
    """
    from mind_mem.compiled_truth import TruthPagePathError, _compiled_page_path
    from mind_mem.read_authz import CallerUnresolved, caller_principal, is_bound, source_readable

    try:
        principal = caller_principal()
    except CallerUnresolved:
        return True
    if not is_bound(principal):
        return False
    try:
        path = _compiled_page_path(ws, entity_id)
    except TruthPagePathError:
        return False
    return not source_readable(ws, os.path.relpath(path, os.path.realpath(ws)), principal)


def _page_failure(event: str, what: str, exc: Exception) -> str:
    """The reply of a truth-page tool that raised: a refused argument is named, any other error goes to the log only."""
    from mind_mem.compiled_truth import TruthPagePathError

    error = f"{what}: {exc}" if isinstance(exc, TruthPagePathError) else failed(event, what, exc)
    return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": error})


@mcp_tool_observe
def compiled_truth_load(entity_id: str) -> str:
    """Load a compiled truth page for an entity."""
    ws = _workspace()

    try:
        from mind_mem.compiled_truth import load_truth_page

        page = None if _page_unreadable(ws, entity_id) else load_truth_page(ws, entity_id)
    except Exception as exc:
        return _page_failure("compiled_truth_load_failed", "Failed to load truth page", exc)

    if page is None:
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": f"No compiled truth page found for '{entity_id}'.",
                "hint": "Create one with compiled_truth_add_evidence.",
            }
        )

    result = {
        "_schema_version": MCP_SCHEMA_VERSION,
        "entity_id": page.entity_id,
        "entity_type": page.entity_type,
        "version": page.version,
        "last_compiled": page.last_compiled,
        "compiled_section": page.compiled_section,
        "evidence_count": len(page.evidence_entries),
        "evidence": [
            {
                "timestamp": e.timestamp,
                "source": e.source,
                "observation": e.observation,
                "confidence": e.confidence,
                "superseded": e.superseded,
            }
            for e in page.evidence_entries
        ],
    }

    metrics.inc("mcp_compiled_truth_load")
    return json.dumps(result, indent=2)


@mcp_tool_observe
def compiled_truth_add_evidence(
    entity_id: str,
    observation: str,
    source: str = "mcp_tool",
    confidence: str = "medium",
    entity_type: str = "topic",
) -> str:
    """Add evidence to a compiled truth page and auto-recompile."""
    from mind_mem.compliance.text_screen import TextRefused, TextScreen

    ws = _workspace()
    try:
        from datetime import datetime, timezone

        from mind_mem.compiled_truth import (
            VALID_CONFIDENCE_LEVELS,
            CompiledTruthPage,
            EvidenceEntry,
            add_evidence,
            load_truth_page,
            recompile_truth,
            save_truth_page,
        )

        if confidence not in VALID_CONFIDENCE_LEVELS:
            error = f"Failed to add evidence: Invalid confidence '{confidence}'; must be one of {sorted(VALID_CONFIDENCE_LEVELS)}"
            return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": error})

        for name, value in (("source", source), ("entity_type", entity_type)):
            if not value.strip() or len(value.splitlines()) > 1 or any(ord(char) < 32 or ord(char) == 127 for char in value):
                error = f"Failed to add evidence: {name} must be one line of text with no control character"
                return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": error})

        texts = TextScreen(ws).texts({"observation": observation, "source": source}, target="truth_page.evidence", fixed=("source",))
        page = load_truth_page(ws, entity_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        if page is None:
            page = CompiledTruthPage(
                entity_id=entity_id,
                entity_type=entity_type,
                compiled_section="",
                evidence_entries=[],
                last_compiled=now_iso,
                version=0,
            )

        entry = EvidenceEntry(
            timestamp=now_iso,
            source=source,
            observation=texts["observation"],
            confidence=confidence,
            superseded=False,
        )

        page = add_evidence(page, entry)
        page = recompile_truth(page)
        path = save_truth_page(ws, page)

    except TextRefused as exc:
        return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, "error": str(exc)})
    except Exception as exc:
        return _page_failure("compiled_truth_add_evidence_failed", "Failed to add evidence", exc)

    result = {
        "_schema_version": MCP_SCHEMA_VERSION,
        "entity_id": page.entity_id,
        "version": page.version,
        "evidence_count": len(page.evidence_entries),
        "path": path,
        "message": f"Evidence added and page recompiled (v{page.version}).",
    }

    metrics.inc("mcp_compiled_truth_add_evidence")
    return json.dumps(result, indent=2)


@mcp_tool_observe
def compiled_truth_contradictions(entity_id: str) -> str:
    """Detect contradictions in a compiled truth page."""
    ws = _workspace()

    try:
        from mind_mem.compiled_truth import detect_contradictions, load_truth_page

        page = None if _page_unreadable(ws, entity_id) else load_truth_page(ws, entity_id)
        if page is None:
            return json.dumps(
                {
                    "_schema_version": MCP_SCHEMA_VERSION,
                    "error": f"No compiled truth page found for '{entity_id}'.",
                }
            )

        conflicts = detect_contradictions(page)
    except Exception as exc:
        return _page_failure("compiled_truth_contradictions_failed", "Failed to detect contradictions", exc)

    result = {
        "_schema_version": MCP_SCHEMA_VERSION,
        "entity_id": entity_id,
        "contradiction_count": len(conflicts),
        "contradictions": [
            {
                "entry_a": {"timestamp": a.timestamp, "observation": a.observation[:100]},
                "entry_b": {"timestamp": b.timestamp, "observation": b.observation[:100]},
                "reason": reason,
            }
            for a, b, reason in conflicts
        ],
    }

    metrics.inc("mcp_compiled_truth_contradictions")
    return json.dumps(result, indent=2)


def register(mcp) -> None:
    """Wire the kernel + compiled-truth tools onto *mcp*."""
    mcp.tool(list_mind_kernels)
    mcp.tool(get_mind_kernel)
    mcp.tool(compiled_truth_load)
    mcp.tool(compiled_truth_add_evidence)
    mcp.tool(compiled_truth_contradictions)
