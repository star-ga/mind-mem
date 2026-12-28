"""Shared tool-internal helpers — workspace paths + lazy-init singletons.

Extracted from ``mcp_server.py`` in the v3.2.0 §1.2 decomposition
(PR-3 staging). These helpers are consumed by multiple tool
modules (signal, graph, ontology, core, consolidation, agent)
and are tool-private: no test references them directly. Keeping
them in one file avoids duplicating the lazy-init pattern across
every consumer.

Path helpers
------------
* :func:`_signal_store_path` — JSONL append-only signal log.
* :func:`_kg_path` — SQLite knowledge-graph DB.
* :func:`_core_dir` — on-disk context-core registry directory
  (created eagerly on first access).

Lazy singletons
---------------
* :func:`_ontology_registry` — preloads the bundled
  ``software_engineering_ontology`` on first access so
  ``ontology_validate`` works without a separate load step.
* :func:`_change_stream` — module-wide :class:`ChangeStream`.
* :func:`_core_registry` — module-wide :class:`CoreRegistry`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mind_mem.error_codes import ErrorCode

import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# Re-exports of cross-tier helpers used by every MCP tool. Importing them
# here lets each tool module say `from ._helpers import get_logger, metrics,
# traced` (within-package edge) instead of `from mind_mem.observability
# import get_logger, metrics` (cross-package edge). This keeps the
# arch-mind modularity_q16 metric high — every tool that reaches across
# package boundaries reduces it.
# ---------------------------------------------------------------------------
from mind_mem.observability import get_logger, metrics  # noqa: E402, F401
from mind_mem.telemetry import traced  # noqa: E402, F401

from ...private_files import make_dirs

__all__ = [
    "error_envelope",
    "_context_budget_enabled",
    "_retrieval_metrics_enabled",
    "_signal_store_path",
    "_kg_path",
    "_core_dir",
    "_ontology_registry",
    "_change_stream",
    "_core_registry",
    "_denied_body",
    "_read_scope_or_denied",
    "_readable_sources",
    "_workspace_view_denied",
    "get_logger",
    "metrics",
    "traced",
]


def _context_budget_enabled(ws: str) -> bool:
    """``v4.context_budget`` state for *ws*. Silent probe — see below."""
    return _flag_enabled(ws, "context_budget")


def _retrieval_metrics_enabled(ws: str) -> bool:
    """``v4.retrieval_metrics`` state for *ws*. Silent probe — see below."""
    return _flag_enabled(ws, "retrieval_metrics")


def _flag_enabled(ws: str, flag: str) -> bool:
    """Workspace-first, non-observable flag probe.

    Delegates to :func:`mind_mem.v4.feature_flags.is_enabled_for_workspace`,
    which logs nothing and raises nothing. Asking "is this surface on?" must
    leave no trace when the answer is no, or the flag-off build stops being
    indistinguishable from the build that never had the feature.
    """
    from mind_mem.v4.feature_flags import is_enabled_for_workspace

    return is_enabled_for_workspace(ws, flag)


def _store_contradiction_count(blocks: list[dict[str, Any]]) -> int:
    """The contradictions among *blocks* of a store: those of the root file, as the count of a Markdown workspace."""
    return sum(
        source == "intelligence/CONTRADICTIONS.md" or (not source and str(block.get("_id", "")).startswith("C-"))
        for block in blocks
        for source in (str(block.get("_source_file") or "").replace("\\", "/"),)
    )


def _store_finding_counts(blocks: list[dict[str, Any]]) -> tuple[int, int]:
    """Count root findings, including signals that admission withholds from search."""
    drift = pending = 0
    for block in blocks:
        source = str(block.get("_source_file") or "").replace("\\", "/")
        bid = str(block.get("_id", ""))
        if source == "intelligence/DRIFT.md" or (not source and bid.startswith("DREF-")):
            drift += 1
        elif source == "intelligence/SIGNALS.md" or (not source and bid.startswith("SIG-")):
            if str(block.get("Status", "pending")).strip().lower() == "pending":
                pending += 1
    return drift, pending


def _signal_store_path(ws: str) -> str:
    return os.path.join(ws, "memory", "interaction_signals.jsonl")


def _kg_path(ws: str) -> str:
    return os.path.join(ws, "memory", "knowledge_graph.db")


def _core_dir(ws: str) -> str:
    path = os.path.join(ws, "memory", "cores")
    make_dirs(path)
    return path


_ONTOLOGY_REGISTRY: Any = None
_CHANGE_STREAM: Any = None
_CORE_REGISTRY: Any = None


def _ontology_registry() -> Any:
    global _ONTOLOGY_REGISTRY
    if _ONTOLOGY_REGISTRY is None:
        from mind_mem.ontology import OntologyRegistry, software_engineering_ontology

        _ONTOLOGY_REGISTRY = OntologyRegistry()
        # Preload the in-box SE ontology so ontology_validate works on
        # a fresh workspace without a separate ontology_load step.
        _ONTOLOGY_REGISTRY.load(software_engineering_ontology(), make_active=True)
    return _ONTOLOGY_REGISTRY


def _change_stream() -> Any:
    global _CHANGE_STREAM
    if _CHANGE_STREAM is None:
        from mind_mem.change_stream import ChangeStream

        _CHANGE_STREAM = ChangeStream()
    return _CHANGE_STREAM


def _core_registry() -> Any:
    global _CORE_REGISTRY
    if _CORE_REGISTRY is None:
        from mind_mem.context_core import CoreRegistry

        _CORE_REGISTRY = CoreRegistry()
    return _CORE_REGISTRY


def error_envelope(message: str, code: "ErrorCode | None" = None, **extra: Any) -> str:
    """A tool error as JSON, carrying a stable machine-readable code.

    **Purely additive.** ``error`` keeps the exact string it always had, so
    every existing reader is untouched; new readers get ``code`` — a stable
    ``MM-NNNN`` identifier — plus its category and severity. Clients that
    want to branch on a failure currently have to pattern-match English
    prose, which changes whenever someone improves the wording.

    ``code`` is optional so a call site that has not been classified yet
    degrades to exactly today's envelope rather than to a wrong code. A
    missing code is honest; a guessed one is not.

    This is deliberately NOT a replacement for the typed exceptions in
    ``mind_mem.errors`` — those stay as the in-process contract. This is the
    wire representation for the MCP boundary, where an exception cannot
    cross.
    """
    out: dict[str, Any] = {"error": message}
    if code is not None:
        from mind_mem.error_codes import error_category, error_severity

        out["code"] = f"MM-{code.value}"
        out["error_category"] = error_category(code).value
        out["error_severity"] = error_severity(code).value
    out.update(extra)
    return json.dumps(out)


def _denied_body() -> str:
    """The content-free refusal every ACL-gated read tool returns."""
    return json.dumps({"_schema_version": "1.0", "error": "namespace access denied"})


def _read_scope_or_denied(ws: str) -> "tuple[Any, str | None]":
    """``(scope, None)`` for the current caller, or ``(None, refusal_body)``.

    An unresolvable caller is refused, never promoted to the unbound
    workspace-level caller.
    """
    from mind_mem.read_authz import CallerUnresolved, read_scope

    try:
        return read_scope(ws), None
    except CallerUnresolved:
        return None, _denied_body()


def _readable_sources(ws: str, sources: "tuple[str, ...]") -> "tuple[str, ...]":
    """The workspace-relative *sources* the current caller may read.

    An unbound caller keeps every source; a bound caller keeps those its
    namespace ACL grants (lexically and by real path); an unresolvable caller
    keeps none.
    """
    from mind_mem.read_authz import CallerUnresolved, caller_principal, is_bound, readable_sources

    try:
        principal = caller_principal()
    except CallerUnresolved:
        return ()
    if not is_bound(principal):
        return tuple(sources)
    return readable_sources(ws, sources, principal)


def _workspace_view_denied(ws: str, scope: Any = None) -> str | None:
    """A refusal body unless the caller's view of the corpus IS the workspace.

    For tools whose answer is an aggregate over every namespace (a block
    count, a health figure, a graph of every entity, a query log). Such a
    figure cannot be scoped after the fact, so a bound caller that cannot read
    the whole workspace is refused; an unbound operator and a caller granted
    every namespace are served.
    """
    if scope is None:
        scope, denied = _read_scope_or_denied(ws)
        if denied is not None:
            return denied
    return None if scope.whole else _denied_body()
