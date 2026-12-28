"""Recall engine core — RecallBackend, main BM25 pipeline, backend loading, prefetch, CLI."""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import sys
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING, Any, Callable, Mapping, cast

from ._recall_constants import (
    _REPLACED_STATUSES,
    _STOPWORDS,
    _VALID_RECALL_KEYS,
    ADVERSARIAL_NEGATION_BOOST,
    BIGRAM_BOOST_PER_MATCH,
    BM25_B,
    BM25_K1,
    BRIDGE_SCORE_WEIGHT,
    CHUNK_BLEND_BEST,
    CHUNK_BLEND_FULL,
    CORPUS_FILES,
    ENTITY_BOOST_PER_HIT,
    FIELD_WEIGHTS,
    GRAPH_BOOST_FACTOR,
    HARD_NEGATIVE_PENALTY,
    MAX_BLOCKS_PER_QUERY,
    MAX_ENTITY_HITS,
    MAX_GRAPH_NEIGHBORS_PER_HOP,
    MAX_RERANK_CANDIDATES,
    PRF_WEIGHT_DEFAULT,
    PRF_WEIGHT_MULTIHOP,
    PRIORITY_BOOST,
    RM3_BLEND_WEIGHT,
    STATUS_BOOST_ACTIVE,
    STATUS_BOOST_WIP,
)
from ._recall_context import context_pack
from ._recall_detection import (
    _INTENT_TO_QUERY_TYPE,
    _QUERY_TYPE_PARAMS,
    _parse_speaker_from_tags,
    decompose_query,
    detect_query_type,
    extract_field_tokens,
    get_bigrams,
    get_block_type,
    get_excerpt,
    is_skeptical_query,
    mark_textless,
    normalise_tags,
    resolve_expand_mode,
)
from ._recall_expansion import expand_months, expand_query, rm3_expand
from ._recall_reranking import llm_rerank, rerank_hits
from ._recall_scoring import bm25f_score_terms, build_xref_graph, compute_weighted_tf, date_score
from ._recall_temporal import apply_temporal_filter, resolve_time_reference
from ._recall_tokenization import tokenize
from .admissibility import admit_corpus, admit_leg, is_admissible_status, live_statuses, with_live_statuses, workspace_release_ids
from .block_maturity import apply_min_maturity_filter as _apply_min_maturity_filter
from .block_parser import canonical_day, chunk_block, deduplicate_chunks, get_active
from .block_provenance import PROVENANCE_FIELD_NAMES
from .config_types import typed
from .corpus_registry import discover_corpus_files
from .enums import TaskStatus
from .error_codes import DailyTokenCapExceeded
from .file_share import read_watched
from .guardrail_surface import apply_guardrail_surfacing
from .guardrails import GuardrailContext, GuardrailPolicy
from .lone_digits import digit_neighbours, terms_for
from .namespace_retrieval import declared_custom_namespaces, filter_search_hits, namespace_search_allowed
from .observability import get_logger, metrics
from .path_redact import config_number
from .recall_conditions import RecallConditions, check_filters, read_on
from .recall_smart_chunk import chunk_statement, resolve_smart_chunking_config
from .recall_supersede import edges_from_blocks, order_by_supersession, reapply_supersession, resolve_heads
from .retrieval_graph import (
    feedback_quality_credit,
    get_hard_negative_ids,
    log_retrieval,
    propagate_scores,
    recall_sufficiency,
    record_hard_negatives,
)
from .scoring_instant import as_utc_datetime, resolve_scoring_instant
from .settings_text import in_a_call, once_in_a_call, settings_text
from .storage import _backend_name
from .storage.corpus_files import encryption_selected, holds_sealed, one_search, pass_refusal, refuse_a_gap, search_reader
from .telemetry import traced as _traced
from .validity_gate import apply_validity_gate

if TYPE_CHECKING:
    from .namespaces import NamespaceManager

# A-MEM block metadata (optional — graceful degradation if unavailable)
try:
    from .block_metadata import BlockMetadataManager

    _HAS_BLOCK_META = True
except ImportError:
    _HAS_BLOCK_META = False

# Intent Router (optional — falls back to detect_query_type)
try:
    from .intent_router import get_router as _get_intent_router

    _HAS_INTENT_ROUTER = True
except ImportError:
    _HAS_INTENT_ROUTER = False

# LLM Extractor (optional — config-gated, zero deps by default)
try:
    from .llm_extractor import enrich_results as _llm_enrich_results

    _HAS_LLM_EXTRACTOR = True
except ImportError:
    _HAS_LLM_EXTRACTOR = False

# Calibration feedback loop (optional — graceful degradation if unavailable)
try:
    from .calibration import CalibrationManager

    _HAS_CALIBRATION = True
except ImportError:
    _HAS_CALIBRATION = False

_log = get_logger("recall")


def _validate_recall_agent_id(agent_id: object | None) -> None:
    """Reject supplied identities before recall performs workspace work.

    Empty strings retain the legacy recall behavior of an omitted identity.
    Other values use the namespace module's single validation predicate so
    malformed identities cannot fall through to workspace-level discovery.
    """
    if agent_id is None or agent_id == "":
        return

    from .namespaces import InvalidAgentIdError, _validate_agent_id

    try:
        _validate_agent_id(cast(str, agent_id))
    except InvalidAgentIdError:
        agent_id_len = len(agent_id) if isinstance(agent_id, str) else None
        _log.warning("invalid_agent_id_rejected", agent_id_len=agent_id_len)
        raise


def _indexed_hit_is_readable(
    workspace: str,
    hit: Mapping[str, Any],
    namespace_manager: NamespaceManager,
    *,
    check_realpath: bool = True,
) -> bool:
    """Check the ACL against both indexed source claims and their real target.

    Indexed backends return already-shaped hits before the filesystem corpus
    walk runs. For an agent-bound request, a missing or conflicting source
    claim is therefore unresolved and must be withheld. Checking the resolved
    path as well as the lexical claim closes a shared-file symlink into another
    agent's ACL-guarded namespace.
    """
    source_values: list[str] = []
    for field in ("_source_file", "file"):
        if field not in hit:
            continue
        value = hit[field]
        if not isinstance(value, str) or not value.strip():
            return False
        # Backends use both slash spellings. Compare the canonical separator
        # form, while refusing explicit empty/dot/traversal components rather than normalising a potentially ambiguous source claim.
        source = value.replace("\\", "/")
        if "\x00" in source or any(part in {"", ".", ".."} for part in source.split("/")):
            return False
        source_values.append(source)
    if not source_values or len(set(source_values)) != 1:
        return False
    source = source_values[0]
    if source.startswith("/") or (len(source) >= 2 and source[1] == ":"):
        return False
    if not namespace_manager.can_read(source):
        return False

    # PostgreSQL file_path values are logical store identities. A local
    # Markdown tree may be absent or contain an unrelated symlink at the same
    # name; consulting it would turn a valid DB row into a false denial (or make local bytes part of the DB ACL decision).
    if not check_realpath:
        return True

    workspace_real = os.path.realpath(workspace)
    try:
        resolved = os.path.realpath(os.path.join(workspace_real, source))
        if not resolved.startswith(workspace_real + os.sep):
            return False
        resolved_rel = os.path.relpath(resolved, workspace_real)
    except (OSError, ValueError):
        return False
    return namespace_manager.can_read(resolved_rel)


def _filter_indexed_hits_for_agent(
    workspace: str,
    hits: list[dict],
    *,
    agent_id: str | None,
    namespace_manager: NamespaceManager | None,
    check_realpath: bool = True,
) -> list[dict]:
    """Apply namespace ACL before indexed hits reach validity or ranking work."""
    if agent_id is None or agent_id == "":
        return hits
    if namespace_manager is None:
        # An authenticated namespace request must fail closed if its ACL
        # authority cannot be imported; it must never become workspace-wide.
        return []
    return [hit for hit in hits if _indexed_hit_is_readable(workspace, hit, namespace_manager, check_realpath=check_realpath)]


# ---------------------------------------------------------------------------
# Config cache — mtime-based invalidation avoids re-reading mind-mem.json
# on every recall() call (#473).
# ---------------------------------------------------------------------------
_config_cache: dict[str, dict[str, Any]] = {}
_config_mtime: dict[str, float] = {}


def _settings_of_the_call(cfg_path: str, workspace: str) -> dict[str, Any]:
    try:
        return typed(json.loads(settings_text(cfg_path)), workspace)
    except (OSError, ValueError):
        return {}


def _get_config(workspace: str) -> dict[str, Any]:
    """Return the request's config if one is bound, else parsed mind-mem.json (mtime-cached).

    THE BOUND BRANCH IS THE POINT. This function is the one place the ranking reads policy: eight
    call sites below plus ``sqlite_index.query_index`` all come through here. Before this branch
    existed, each of them read whatever was on disk at the moment it ran, so a row could report a
    config hash captured by the caller while the ranking had been produced under a different
    configuration. An independent review's phrasing: passing the context only to the recorder
    "cannot prove which policy produced the ranking".

    An unbound read still answers from disk for callers that never established a context.
    Serving callers bind the captured mapping here and pass its coordinates to the recorder.
    The request-context read counter is diagnostic; it does not govern ledger row admission.
    """
    from .request_context import context_config_for

    bound = context_config_for(workspace)
    if bound is not None:
        return bound  # type: ignore[return-value]

    global _config_cache, _config_mtime
    cfg_path = os.path.join(workspace, "mind-mem.json")
    if in_a_call():  # the engine runs under the settings that the rest of the call has
        return dict(once_in_a_call(f"engine settings of {os.path.abspath(cfg_path)}", lambda: _settings_of_the_call(cfg_path, workspace)))
    try:
        mtime = os.path.getmtime(cfg_path)
    except OSError:
        return {}
    if mtime != _config_mtime.get(workspace):
        try:
            _config_cache[workspace] = typed(json.loads(read_watched(cfg_path).removeprefix("\ufeff")), workspace)
        except OSError:  # a refused open is no answer: the next call reads again
            return _config_cache.get(workspace, {})
        except json.JSONDecodeError:
            _config_cache[workspace] = {}
        _config_mtime[workspace] = mtime
    return _config_cache[workspace]


# ---------------------------------------------------------------------------
# Batched per-candidate lookups
#
# Both the scan leg (below) and the FTS leg (``sqlite_index.query_index``) used
# to resolve the calibration weight ONE BLOCK AT A TIME, inside the scoring
# loop. Measured on a 5,000-block workspace: 58.3 ms, against 1.9 ms batched.
# ---------------------------------------------------------------------------

#: Ids per ``IN (...)`` batch. SQLite's compiled ``SQLITE_MAX_VARIABLE_NUMBER``
#: is 32766 on 3.32+ but only 999 on older builds, and the scan leg can carry
#: up to ``MAX_BLOCKS_PER_QUERY`` candidates — so the batch is chunked rather
#: than trusting the host's limit. 900 keeps the whole 50k cap to 56 statements
#: instead of 50,000 and stays under the oldest limit we can be built against.
_WEIGHT_BATCH_SIZE = 900


def batch_calibration_weights(cal_mgr: Any, block_ids: list[str], *, now: Any) -> dict[str, float]:
    """``{block_id: weight}`` for *block_ids* in chunked batch queries.

    A thin, chunking wrapper over
    :meth:`~mind_mem.calibration.CalibrationManager.get_block_weights`. The
    per-id and batch forms compute the same value from the same rows via the
    same ``_compute_weight`` and both default a block with no feedback to
    1.0, so this changes latency and nothing else — the ORDER of results is
    identical, which is the property this release is not allowed to move.

    Failure is absorbed the way the per-id call absorbed it: a missing id
    resolves to 1.0 at the call site, so a chunk that raises leaves those
    blocks unweighted rather than unranked.
    """
    if not block_ids:
        return {}
    out: dict[str, float] = {}
    for start in range(0, len(block_ids), _WEIGHT_BATCH_SIZE):
        out.update(cal_mgr.get_block_weights(block_ids[start : start + _WEIGHT_BATCH_SIZE], now=now))
    return out


# Log optional subsystem availability at import time (#5: hidden coupling)
if not _HAS_BLOCK_META:
    _log.info("optional_subsystem_unavailable", subsystem="block_metadata", impact="A-MEM importance boost disabled")
if not _HAS_INTENT_ROUTER:
    _log.info("optional_subsystem_unavailable", subsystem="intent_router", impact="falling back to detect_query_type()")
if not _HAS_LLM_EXTRACTOR:
    _log.info("optional_subsystem_unavailable", subsystem="llm_extractor", impact="LLM enrichment disabled")
if not _HAS_CALIBRATION:
    _log.info("optional_subsystem_unavailable", subsystem="calibration", impact="calibration feedback loop disabled")


__all__ = [
    "RecallBackend",
    "batch_calibration_weights",
    "recall",
    "_load_backend",
    "prefetch_context",
    "knee_cutoff",
    "main",
]


# ---------------------------------------------------------------------------
# Knee score cutoff — adaptive top-K truncation
# ---------------------------------------------------------------------------


def knee_cutoff(
    results: list[dict],
    *,
    min_results: int = 1,
    min_score: float = 0.0,
    max_drop_ratio: float = 0.5,
) -> list[dict]:
    """Dynamically truncate results at the steepest score drop.

    Instead of returning a fixed top-K, find the "knee" where the score
    drops sharply and cut there. This removes noise that hurts LLM judges.

    Args:
        results: Scored results sorted descending by score.
        min_results: Always return at least this many.
        min_score: Absolute floor — drop results below this score.
        max_drop_ratio: Minimum relative drop (vs top score) to trigger cut.

    Returns:
        Truncated results list.
    """
    if len(results) <= min_results:
        return results

    scores = [r.get("score", 0) for r in results]
    if not scores or scores[0] <= 0:
        return results

    best_cut = len(results)
    max_drop = 0.0
    for i in range(len(scores) - 1):
        drop = scores[i] - scores[i + 1]
        relative_drop = drop / scores[0] if scores[0] > 0 else 0
        if relative_drop > max_drop_ratio and drop > max_drop:
            max_drop = drop
            best_cut = i + 1

    best_cut = max(min_results, best_cut)

    # Also filter by absolute minimum score.  An explicit namespace floor
    # (numeric or ``none``) owns this threshold; applying the global minimum
    # after it would silently override the declaration.
    filtered = [r for r in results[:best_cut] if r.get("score", 0) >= min_score or r.get("_namespace_floor_override") is True]
    return filtered if filtered else results[:min_results]


# ---------------------------------------------------------------------------
# RecallBackend interface — plug in vector/semantic backends here
# ---------------------------------------------------------------------------


class RecallBackend(ABC):
    """Interface for recall backends. Default: BM25Backend (below).

    To add a vector backend:
    1. Implement this interface in recall_vector.py
    2. Set recall.backend = "vector" in mind-mem.json
    3. recall.py will load it dynamically, falling back to BM25 on error.
    """

    # A backend may opt into a known runtime execution label.  The serving
    # attestation must never infer this from the requested config after the
    # search has run; unknown/custom implementations remain unbound.
    execution_backend: str | None = None

    @abstractmethod
    def search(self, workspace, query, limit=10, active_only=False):
        """Return list of {_id, type, score, excerpt, file, line, status}."""
        ...

    @abstractmethod
    def index(self, workspace):
        """(Re)build index from workspace files."""
        ...


def _pg_block_to_hit(block: dict[str, Any], score: float) -> dict[str, Any]:
    """Convert a PostgresBlockStore block dict into a recall hit dict.

    The store returns blocks in the ``_row_to_block`` shape (``_id`` +
    ``_source_file`` + flattened ``metadata`` keys such as ``Statement``,
    ``Status``, ``Date``). Recall callers expect the hit contract
    ``{_id, type, score, excerpt, file, line, status}`` plus the
    pass-through fields the post-filter contract reads
    (``Date`` / ``Lifecycle`` / ``EventId`` / ``Maturity`` / ``DiaID``).
    This bridges the two so the Postgres path produces hits identical in
    shape to the BM25 / sqlite / vector paths and flows through
    :func:`_apply_post_filters` unchanged.
    """
    bid = str(block.get("_id", "?"))
    tags_str = normalise_tags(block.get("Tags", ""))
    hit: dict[str, Any] = {
        "_id": bid,
        "type": get_block_type(bid),
        "score": round(float(score), 4),
        "excerpt": get_excerpt(block),
        "speaker": _parse_speaker_from_tags(tags_str),
        "tags": tags_str,
        "file": block.get("_source_file", "?") or "?",
        "line": int(block.get("_line", 0) or 0),
        "status": block.get("Status", "") or "",
    }
    # Pass through the fields the recall post-filters operate on so the
    # date / lifecycle / event_id / min_maturity contract works on PG too.
    # The source fields too: a database block often has no file, and then they alone tell where it came from.
    for key in ("Date", "Lifecycle", "EventId", "Maturity", "DiaID", "Source", "Sources"):
        val = block.get(key)
        if val:
            hit[key] = val
    # Carry the store's honest retrieval-source label through so callers —
    # and the MCP `warnings` surface (the only thing a caller sees) — can
    # tell a genuine two-leg fusion (``hybrid_pgvector``) from a degraded
    # BM25-only fallback (``bm25_fallback``) instead of trusting a stamp
    # that lied whenever the embedding column was empty. Audit 1b + 7.
    src = block.get("_retrieval_source")
    if src:
        hit["_retrieval_source"] = src
    return hit


def _marked_more(hits: list[dict]) -> list[dict]:
    """*hits* with the note that the leg holds more rows than it gave."""
    from .hybrid_recall import RecallResults

    noted = RecallResults(hits)
    noted.more = True
    return noted


class PostgresRecallBackend(RecallBackend):
    """Recall backend that queries the configured Postgres block store.

    The default recall pipeline reads the local Markdown corpus + the
    local SQLite FTS index. On a Postgres-backed workspace those files
    are the empty init templates — every real block lives in the
    ``blocks`` table — so recall against Markdown/FTS returns nothing.
    This backend bridges the gap by delegating ``search()`` to
    :meth:`PostgresBlockStore.hybrid_search` (which already implements
    server-side BM25 + optional pgvector fusion), so a Postgres user gets
    results out of the box with no ``mm doctor --rebuild-cache`` step.

    ``_load_backend`` returns an instance of this class when
    ``block_store.backend == "postgres"`` and the user has not explicitly
    overridden ``recall.backend`` to ``sqlite`` / ``vector``. The default
    Markdown / SQLite path is untouched.
    """

    # PostgreSQL may serve BM25 or server-side hybrid depending on the actual
    # returned provenance.  Keep this intentionally unbound here; the result
    # carrier is stamped at the dispatch seam only when a concrete leg can be
    # established.
    execution_backend: str | None = None
    accepts_conditions = True

    def __init__(self, workspace: str, config: dict[str, Any] | None = None) -> None:
        self._workspace = workspace
        self._config = config

    def search(self, workspace, query, limit=10, active_only=False, *, conditions: RecallConditions | None = None):
        """Return recall hits sourced from the Postgres block store.

        ``conditions`` go into the SQL of each leg, so the store cuts to ``limit``
        among the rows that meet them. The result says in ``more`` whether the
        store holds further rows.

        Delegates to ``PostgresBlockStore.hybrid_search`` (BM25 + optional
        pgvector). ``active_only`` goes with the conditions, so each leg applies
        it in its SQL. Returns ``[]`` for an empty query (mirrors the BM25/vector paths).
        """
        if not query or not query.strip():
            return []
        from .storage import get_block_store

        store = get_block_store(workspace, config=self._config)
        if active_only:
            conditions = replace(conditions or RecallConditions(), active_only=True)
        # PostgresBlockStore (and its replicated variant) expose
        # hybrid_search; fall back to plain full-text search() if not.
        if hasattr(store, "hybrid_search"):
            blocks = self._hybrid_blocks(store, query, limit, conditions)
        else:  # pragma: no cover — defensive; PG stores always have it
            pushed = {} if conditions is None else {"conditions": conditions}
            blocks = store.search(query, limit=limit, **pushed)
        hits: list[dict[str, Any]] = []
        for block in blocks:
            # hybrid_search annotates each block with ``_score`` (RRF);
            # plain search() does not, so fall back to a descending rank.
            score = block.get("_score")
            if score is None:
                score = 1.0 / (len(hits) + 1)
            hits.append(_pg_block_to_hit(block, score))
        more = len(hits) >= limit
        marker = getattr(blocks, "degraded", None)
        if marker is None:
            return _marked_more(hits) if more else hits
        from .hybrid_recall import RecallResults

        carrier = RecallResults(hits)
        carrier.more = more
        carrier.degraded = marker
        return carrier

    #: The candidates that ``hybrid_search`` reads per leg by default.
    _POOL = 100

    def _hybrid_blocks(self, store: Any, query: str, limit: int, conditions: RecallConditions | None = None) -> list[dict[str, Any]]:
        """Run ``store.hybrid_search``, threading a query embedding when
        vector recall is enabled and serviceable.

        When ``recall.vector_enabled`` is set we embed the query (bounded,
        fail-fast) and pass it plus ``rrf_k`` so the store fuses pgvector
        cosine distance with BM25 via RRF (real hybrid recall). Any embedder
        failure — cold / slow / down ollama, dim mismatch, missing pgvector
        column — degrades cleanly to BM25-only ``hybrid_search``. Recall
        never blocks past the configured embed timeout and never raises on
        the vector path.
        """
        recall_cfg = (self._config or {}).get("recall", {})
        if not isinstance(recall_cfg, dict):
            recall_cfg = {}
        pushed: dict[str, Any] = {}
        if conditions is not None:
            pushed = {"conditions": conditions, "candidate_pool": max(self._POOL, limit)}
        if recall_cfg.get("vector_enabled"):
            from .vector_provenance import VectorIndexStale

            stale = ""
            try:
                emb = self._embed_query(query, recall_cfg, store)
            except VectorIndexStale as exc:
                emb, stale = None, exc.leg_reason
            if emb:
                try:
                    rrf_k = config_number(recall_cfg, "rrf_k", 60, int) or 60
                except (TypeError, ValueError):
                    rrf_k = 60
                try:
                    fused: list[dict[str, Any]] = store.hybrid_search(query, query_embedding=emb, limit=limit, rrf_k=rrf_k, **pushed)
                    return fused
                except Exception as exc:
                    _log.warning("pg_hybrid_vector_failed_fallback_bm25", error=str(exc))
            else:
                # vector_enabled but the embedder produced nothing (cold /
                # down / circuit-broken) → the pgvector leg cannot run. Fall
                # back to BM25 but LABEL the hits ``bm25_fallback`` so the
                # degradation is visible to the caller (it bubbles into the
                # MCP ``warnings`` array via _pg_block_to_hit) instead of
                # silently masquerading as a healthy ``bm25_only``. Audit
                # findings 1b / 7 / 13 — "vector leg down" must be LOUD.
                _log.warning("pg_query_embed_unavailable_bm25_fallback", query=query)
                degraded: list[dict[str, Any]] = store.hybrid_search(query, limit=limit, **pushed)
                for h in degraded:
                    h["_retrieval_source"] = "bm25_fallback"
                if stale:
                    from .hybrid_recall import RecallResults

                    named = RecallResults(degraded)
                    named.degraded = {"leg": "vector", "reason": stale}
                    degraded = named
                return degraded
        bm25_hits: list[dict[str, Any]] = store.hybrid_search(query, limit=limit, **pushed)
        return bm25_hits

    @staticmethod
    def _embed_query(query: str, recall_cfg: dict[str, Any], store: Any) -> list[float] | None:
        """Embed one query string for the pgvector leg (bounded, fail-fast).

        Returns ``None`` (→ BM25-only) on any error or if the embedder is
        unavailable. It raises only ``VectorIndexStale``: the stored vectors
        are of another model, and the answer must name that. Each underlying
        embedder HTTP call is bounded (``recall.embed_timeout_seconds`` for
        ollama) so this cannot hang recall.

        Routes through ``VectorBackend._embed_for_provider`` (not the old
        hardcoded ``embed_ollama``) so the configured embedder — ollama /
        llama_cpp / fastembed / sentence-transformers — plus its circuit
        breaker and fallback chain are honored. The hardcoded ollama call
        meant a llama_cpp- or fastembed-only workspace (or one whose ollama
        provider is circuit-broken) could never engage the pgvector leg at all,
        so it was permanently, silently BM25-only (audit finding 13).
        """
        from .vector_provenance import VectorIndexStale

        try:
            from .recall_vector import VectorBackend
            from .vector_postgres_generation import embed_store_query

            return embed_store_query(VectorBackend(recall_cfg), store, query)  # the model of the stored vectors
        except VectorIndexStale:
            raise
        except Exception as exc:
            _log.warning("pg_query_embed_failed_fallback_bm25", error=str(exc))
        return None

    def index(self, workspace):
        """No-op: the Postgres block store is the index of record.

        Blocks are written directly to the ``blocks`` table by the
        block-store write path; there is no separate recall index to
        (re)build for this backend.
        """
        return None


def _block_date(hit: dict) -> str | None:
    """Return the block's date as an ISO-8601 day, or None when absent.

    Each hit carries the original ``Date:`` block field as either ``Date``
    (verbatim case from markdown) or ``date`` (lowercased by some backends).

    The value is NORMALISED, not merely stripped, because ``_in_date_range``
    compares it lexicographically. Returning the raw field inverted bounds on
    any non-ISO stamp: for a block really dated 2026-05-20 and written
    ``2026/05/20 (Wed) 02:21``, ``until=2026-12-31`` dropped it and
    ``since=2026-08-01`` served it. A previous fix for this edited the
    same-named ``_block_date`` in ``memory_index``, which only feeds markdown
    index generation and is not on this path -- so the defect it described
    stayed live. Normalisation now lives in one shared function that both this
    leg and the SQL push-down use.
    """
    for key in ("Date", "date"):
        v = hit.get(key)
        if isinstance(v, str) and v.strip():
            return canonical_day(v) or None
    return None


def _in_date_range(
    date_str: str | None,
    since: str | None,
    until: str | None,
) -> bool:
    """True iff ``date_str`` falls within ``[since, until]`` (inclusive).

    Comparison is done at the ISO-8601 string level — works for
    YYYY-MM-DD, YYYY-MM-DD HH:MM:SS, and full timestamps because all
    three sort lexicographically the same as chronologically.

    A None bound means "open on that side"; a None ``date_str`` is
    rejected (block has no date → cannot satisfy a date-bound query).
    """
    if since is None and until is None:
        return True
    if not date_str:
        return False
    if since and date_str < since:
        return False
    if until and date_str > until:
        return False
    return True


# ---------------------------------------------------------------------------
# Import quarantine (external ingest)
# ---------------------------------------------------------------------------


def _indexed_source_ref(item: Mapping[str, Any]) -> str | None:
    """Return an indexed row's claimed source, or ``None`` when unbound."""
    for field in ("_source_file", "_source", "file"):
        value = item.get(field)
        if isinstance(value, str) and value.strip() and value != "?":
            return value
    return None


def _refresh_stale_index_sources(
    items: list[dict],
    workspace: str,
    *,
    status_key: str,
    leg: str | None,
    allow: frozenset[str],
) -> list[dict]:
    """Re-admit every source-bound indexed row against its live source.

    ``live_statuses`` is intentionally an ID map and cannot distinguish a
    current source from another namespace reusing the same ID.  A metadata
    staleness check is also insufficient: an edit can preserve both file size
    and ``mtime_ns``.  Therefore source-bound rows always take the exact
    source identity path below.  A source which cannot be resolved is
    withheld, while genuinely unbound legacy rows continue to the existing
    status allow-list below.  Remote-vector rows have their own digest-bound
    path in the caller.
    """
    from .admission import admit_read

    groups: dict[str, list[dict]] = {}
    for item in items:
        # Remote vector rows have their own source-digest admission below.
        if item.get("_remote_vector") is True:
            continue
        source = _indexed_source_ref(item)
        if source is not None:
            groups.setdefault(source, []).append(item)

    admitted_by_key: dict[tuple[str, str], list[dict]] = {}
    for source, candidates in groups.items():
        try:
            decision = admit_read(
                candidates,
                workspace=workspace,
                status_key=status_key,
                allow=allow,
                surface=leg or "indexed",
                source_file=source,
            )
        except Exception as exc:  # source resolution failure must not serve cache
            pass_refusal(exc)
            _log.warning("indexed_source_admission_failed", source=source, error=str(exc))
            continue
        for admitted in decision.admitted:
            block_id = admitted.get("_id") or admitted.get("id")
            if isinstance(block_id, str) and block_id:
                admitted_by_key.setdefault((source, block_id), []).append(admitted)

    # Reconstruct the original ranking order. A queue keeps duplicate IDs in
    # one source deterministic while source identity prevents cross-namespace
    # rows from borrowing one another's live status or release decision.
    refreshed: list[dict] = []
    for item in items:
        if item.get("_remote_vector") is True:
            refreshed.append(item)
            continue
        source = _indexed_source_ref(item)
        if source is None:
            refreshed.append(item)
            continue
        block_id = item.get("_id") or item.get("id")
        queue = admitted_by_key.get((source, block_id)) if isinstance(block_id, str) else None
        if queue:
            refreshed.append(queue.pop(0))
    return refreshed


def _readable_sources(
    workspace: str,
    config: Mapping[str, Any],
    agent_id: str | None,
    namespace_manager: NamespaceManager | None,
    *,
    check_realpath: bool = True,
) -> Callable[[str], bool] | None:
    """Whether this caller's search may enter a source file; None when nothing limits it.

    The two tests are those that the hits meet later (:func:`_indexed_hit_is_readable`, then the search
    declaration of the namespace), so a leg that asks first gives no row that they would let through less.
    """
    from .namespace_retrieval import _properties

    declared = bool(_properties(config))
    if not agent_id and not declared:
        return None

    @functools.cache
    def readable(source: str) -> bool:
        if agent_id:
            if namespace_manager is None:
                return False
            if not _indexed_hit_is_readable(workspace, {"file": source}, namespace_manager, check_realpath=check_realpath):
                return False
        return namespace_search_allowed(source, config)

    return readable


def _enter_search_hits(hits: list[dict], config: Mapping[str, Any]) -> tuple[list[dict], bool]:
    """``filter_search_hits``, and whether a score floor dropped a hit: rows behind a floored one rank lower still."""
    kept = filter_search_hits(hits, config)
    if len(kept) == len(hits):
        return kept, False
    ids = {id(hit) for hit in kept}
    return kept, any(id(h) not in ids and namespace_search_allowed(h.get("_source_file") or h.get("file"), config) for h in hits)


def _counted(answer: list[dict], guardrail_context: GuardrailContext | None) -> int:
    """How many hits of *answer* the ranking gave; a guardrail comes without it."""
    if guardrail_context is None:
        return len(answer)
    return sum(1 for hit in answer if not str(hit.get("_id", "")).startswith("GR-"))


def _withhold_inadmissible(
    items: list[dict],
    workspace: str | None,
    *,
    status_key: str,
    leg: str | None = None,
    allow: frozenset[str] = frozenset(),
) -> list[dict]:
    """Remove everything recall is not allowed to serve from a result set.

    ``admissible(item) := is_servable(item.status) or item.id in releases``

    An **allow-list**, replacing the deny-list that used to live here. The
    old rule dropped items whose status spelled *quarantined* and kept
    everything else, so any status it had not been told about — a new
    ingest door minting ``Status: staged``, say — was served by default.
    It also carried a second rule, an id-set recomputed off
    ``memory/IMPORTED.md``, which existed because some legs return hits
    with no status; that rule named exactly one corpus file, so the inbox
    drop folder and agent messages fell straight through it. Both are
    gone. See :mod:`mind_mem.admissibility`.

    Cost: an all-servable result set returns without resolving the
    release set at all, so a workspace with nothing withheld performs no
    filesystem probe — the previous rule paid a ``stat`` per recall
    whatever the corpus held.

    Fail-closed: with no workspace to resolve releases against, a
    non-servable item is dropped rather than surfaced.
    """
    # The indexed dispatch paths hand us hits whose ``status`` came from the
    # index, which caches it. Refresh source-bound rows from the canonical
    # source BEFORE the fast path — a cached ``active`` the corpus has since
    # flipped to ``quarantined`` would otherwise take that path and be served.
    # Genuinely unbound legacy rows retain the existing ID status map.
    if workspace is not None:
        items = _refresh_stale_index_sources(
            items,
            workspace,
            status_key=status_key,
            leg=leg,
            allow=allow,
        )
        from .content_lifecycle import filter_revoked_credentials

        items = filter_revoked_credentials(items, workspace)
        # Qdrant/Pinecone rows are caches of a different process and cannot
        # authorize themselves with their copied ``status`` field. Require a
        # source path and source-content digest, then run the same live read
        # admission used by other serving surfaces. An absent local index is
        # therefore fine for a valid remote row, while an unknown or stale
        # remote row is withheld before it can consume a result slot.
        remote = [item for item in items if item.get("_remote_vector") is True]
        if remote:
            from .admission import admit_read
            from .content_lifecycle import content_identity, live_content_blocks
            from .recall_vector import source_content_digest

            admitted_remote: list[dict] = []
            by_source: dict[str, list[dict]] = {}
            for item in remote:
                source = item.get("_source_file") or item.get("file")
                block_id = item.get("_id")
                digest = item.get("_source_digest")
                if not isinstance(source, str) or not source or source == "?":
                    continue
                if not isinstance(block_id, str) or not block_id:
                    continue
                if not isinstance(digest, str) or len(digest) != 64:
                    continue
                by_source.setdefault(source, []).append(item)
            for source, candidates in by_source.items():
                try:
                    live = live_content_blocks(workspace, blocks=candidates)
                    valid: list[dict] = []
                    for candidate in candidates:
                        identity = content_identity(candidate)
                        current = live.get(identity) if identity is not None else None
                        if current is None or source_content_digest(current) != candidate.get("_source_digest"):
                            continue
                        # Keep the remote score for ranking, but reconstruct
                        # every served content/status field from the current
                        # canonical row.  A copied digest does not authorize
                        # a forged excerpt or lifecycle label in the payload.
                        bound = dict(candidate)
                        bound.update(
                            {
                                "_id": current.get("_id"),
                                "type": get_block_type(str(current.get("_id", ""))),
                                "excerpt": get_excerpt(current),
                                "file": source,
                                "line": current.get("_line", 0),
                                "date": current.get("Date", current.get("date", "")),
                                "_source_file": source,
                            }
                        )
                        bound[status_key] = current.get("Status", current.get("status", ""))
                        valid.append(bound)
                    if valid:
                        admitted_remote.extend(
                            admit_read(
                                valid,
                                workspace=workspace,
                                status_key=status_key,
                                allow=allow,
                                surface=leg or "vector_remote",
                                source_file=source,
                            ).admitted
                        )
                except Exception as exc:  # fail closed for unverified cache rows
                    _log.warning("remote_vector_admission_failed", source=source, error=str(exc))
            # ``admit_read`` copies rows. Replace each original remote row
            # with its canonicalized admitted copy, preserving score/order;
            # queue values keep duplicate cache records source-safe.
            admitted_by_key: dict[tuple[object, object, object], list[dict]] = {}
            for item in admitted_remote:
                key = (item.get("_source_file") or item.get("file"), item.get("_id"), item.get("_source_digest"))
                admitted_by_key.setdefault(key, []).append(item)
            remote_ids = {id(item) for item in remote}
            replaced: list[dict] = []
            for item in items:
                if id(item) not in remote_ids:
                    replaced.append(item)
                    continue
                key = (item.get("_source_file") or item.get("file"), item.get("_id"), item.get("_source_digest"))
                queue = admitted_by_key.get(key)
                if queue:
                    replaced.append(queue.pop(0))
            items = replaced
        # A workspace-wide id -> status map is unsafe for a source-bound
        # remote row: another namespace may reuse the same id.  Refresh only
        # ordinary indexed hits here; the remote rows already went through
        # source-bound ``admit_read`` above.
        remote_item_ids = {id(item) for item in items if item.get("_remote_vector") is True}
        # Rows that carry a source identity have already been refreshed and
        # admitted against that exact source above.  Applying the historical
        # workspace-wide id -> status map to them would let a duplicate ID in
        # another source overwrite that source-bound decision.  Keep the
        # legacy map for genuinely unbound rows only.
        source_bound_ids = {id(item) for item in items if id(item) not in remote_item_ids and _indexed_source_ref(item) is not None}
        ordinary = [item for item in items if id(item) not in remote_item_ids and id(item) not in source_bound_ids]
        try:
            ordinary = with_live_statuses(ordinary, live_statuses(workspace), status_key=status_key)
        except Exception as exc:  # pragma: no cover — defensive
            _log.warning("live_status_refresh_failed", error=str(exc))
        ordinary_iter = iter(ordinary)
        items = [item if id(item) in remote_item_ids or id(item) in source_bound_ids else next(ordinary_iter) for item in items]
    if all(is_admissible_status(item.get(status_key)) for item in items):
        return items
    releases: frozenset[str] = frozenset()
    if workspace is not None:
        try:
            releases = workspace_release_ids(workspace)
        except Exception as exc:  # pragma: no cover — defensive
            _log.warning("release_lookup_failed", error=str(exc))
    return admit_leg(items, status_key=status_key, releases=releases, allow=allow, leg=leg)


def _apply_date_filter(
    hits: list[dict],
    since: str | None,
    until: str | None,
) -> list[dict]:
    """Filter recall hits by ``Date`` field against [since, until]."""
    if since is None and until is None:
        return hits
    return [h for h in hits if _in_date_range(_block_date(h), since, until)]


def _apply_lifecycle_filter(hits: list[dict], lifecycle: str) -> list[dict]:
    """Filter recall hits by the ``Lifecycle`` block field.

    Blocks that do not declare a ``Lifecycle`` field default to ``"durable"``.
    Comparison is case-insensitive.

    Args:
        hits: Scored recall results.
        lifecycle: Target lifecycle value (``"durable"``, ``"ephemeral"``,
            or ``"generated"``).

    Returns:
        Subset of hits whose effective lifecycle matches.
    """
    target = lifecycle.strip().lower()
    _DEFAULT_LIFECYCLE = "durable"
    result = []
    for h in hits:
        raw = h.get("Lifecycle") or h.get("lifecycle") or _DEFAULT_LIFECYCLE
        effective = str(raw).strip().lower()
        if effective == target:
            result.append(h)
    return result


def _apply_event_id_filter(hits: list[dict], event_id: str) -> list[dict]:
    """Filter recall hits by the ``EventId`` block field (exact match).

    Only blocks whose ``EventId`` field equals ``event_id`` (case-insensitive)
    are returned.  Blocks that have no ``EventId`` field are excluded.

    Args:
        hits: Scored recall results.
        event_id: Target event identifier to match.

    Returns:
        Subset of hits whose ``EventId`` matches ``event_id``.
    """
    target = event_id.strip().lower()
    if not target:
        return []
    result = []
    for h in hits:
        raw = h.get("EventId") or h.get("event_id") or ""
        if str(raw).strip().lower() == target:
            result.append(h)
    return result


def _apply_as_of_projection(hits: list[dict], workspace: str, as_of: str) -> list[dict]:
    """Rewind each hit's ``content`` to the block's revision as of ``as_of``.

    Time-travel recall (roadmap Group B). This is a *projection*, not a
    filter: the result set, ordering and scores are unchanged — only the
    ``content`` field of blocks that were edited on or before ``as_of`` is
    rewound to its historical value, and a ``valid_as_of`` marker is added.
    Blocks with no recorded edits keep their current content
    (``content_as_of`` returns ``None``).

    Requires the ``self_editing`` v4 surface, which owns the edit history.
    When it is disabled, or the versioning module is unavailable, the
    projection is skipped and current content is returned — recall never
    fails just because ``as_of`` was passed. New dicts are returned; the
    input hits are not mutated.
    """
    try:
        from .v4.block_versioning import FLAG, content_as_of
        from .v4.feature_flags import is_enabled
    except Exception as exc:  # pragma: no cover - defensive import guard
        _log.warning("recall_as_of_unavailable", error=str(exc))
        return hits
    if not is_enabled(FLAG):
        _log.warning("recall_as_of_requires_self_editing", as_of=as_of)
        return hits
    projected: list[dict] = []
    for hit in hits:
        block_id = str(hit.get("_id", ""))
        historical: str | None = None
        if block_id:
            try:
                historical = content_as_of(workspace, block_id, as_of)
            except Exception as exc:  # one bad block must not sink recall
                _log.warning("recall_as_of_block_failed", block_id=block_id, error=str(exc))
        if historical is None:
            projected.append(hit)
        else:
            projected.append({**hit, "content": historical, "valid_as_of": as_of})
    return projected


def _apply_recall_filters(
    hits: list[dict],
    *,
    since: str | None,
    until: str | None,
    lifecycle: str | None,
    event_id: str | None,
    min_maturity: float | None,
) -> list[dict]:
    """The hits that meet all five recall filters, in their order. The one chain of every leg and of the funnel."""
    if since is not None or until is not None:
        hits = _apply_date_filter(hits, since, until)
    if lifecycle is not None:
        hits = _apply_lifecycle_filter(hits, lifecycle)
    if event_id is not None:
        hits = _apply_event_id_filter(hits, event_id)
    if min_maturity is not None:
        hits = _apply_min_maturity_filter(hits, min_maturity)
    return hits


def _any_filter_set(
    since: str | None,
    until: str | None,
    lifecycle: str | None,
    event_id: str | None,
    min_maturity: float | None,
) -> bool:
    """True iff the caller set at least one of the five recall filters.

    The one predicate every push-down site tests, so that "is this query
    filtered?" cannot be answered two different ways in two different legs.
    When it is False the push-down is not merely a no-op — it is never
    entered: an unfiltered query must reach the ranker over exactly the
    corpus (and, on the sqlite leg, exactly the SQL) it reached before, so
    that its served ``(id, score)`` list stays byte-identical.
    """
    return since is not None or until is not None or lifecycle is not None or event_id is not None or min_maturity is not None


def _filter_view(block: dict) -> dict:
    """Project a corpus block onto the fields the recall filters read.

    The post-filters run on the *hit* dict, not on the block: a hit carries
    ``status`` plus ``Date`` / ``Lifecycle`` / ``EventId`` / ``Maturity``,
    and the last four only when the block's value is truthy (see the result
    payload built in :func:`recall`). Pre-filtering the raw block would
    therefore be a *different* predicate — a block with ``Maturity: 0``
    reaches :func:`~mind_mem.block_maturity.maturity_score` as an explicit
    ``0.0`` here and as an absent field there — and the push-down could
    reject a block the post-filter would have kept. This projection makes
    the two predicates the same one, so pushing a filter down moves only
    WHERE it runs, never WHICH blocks it accepts.
    """
    view: dict[str, Any] = {"status": block.get("Status", "") or ""}
    for key in ("Date", "Lifecycle", "EventId", "Maturity"):
        val = block.get(key)
        if val:
            view[key] = val
    return view


def _prefilter_corpus(
    blocks: list[dict],
    *,
    since: str | None,
    until: str | None,
    lifecycle: str | None,
    event_id: str | None,
    min_maturity: float | None,
) -> list[dict]:
    """Drop blocks the recall filters would reject, before anything ranks them.

    The scan leg's half of the filter push-down. ``_apply_post_filters``
    used to receive a list that had already been cut to ``limit``, so a
    filter could only ever subtract from the top-k: a query whose 30
    in-range matches all ranked below the top 10 returned *nothing*.
    Filtering the candidate pool instead means the ranker's top-k is drawn
    from blocks that already satisfy the filter, and the funnel downstream
    becomes a confirmation rather than a guillotine.

    Every accept/reject decision is delegated to the same helpers the
    funnel calls, over :func:`_filter_view` — this function re-implements
    no predicate of its own.
    """
    kept: list[dict] = []
    for block in blocks:
        view = _filter_view(block)
        if (since is not None or until is not None) and not _in_date_range(_block_date(view), since, until):
            continue
        if lifecycle is not None and not _apply_lifecycle_filter([view], lifecycle):
            continue
        if event_id is not None and not _apply_event_id_filter([view], event_id):
            continue
        if min_maturity is not None and not _apply_min_maturity_filter([view], min_maturity):
            continue
        kept.append(block)
    return kept


# ``None`` is a meaningful value here: the dispatch seam uses it to clear a
# carrier's untrusted/self-declared marker for custom backends.  A sentinel
# distinguishes that explicit clear from callers that merely want inherited
# metadata while projecting a result list.
_EXECUTION_BACKEND_UNSET = object()


def _project_recall_carrier(
    source: list[dict],
    projected: list[dict],
    *,
    degraded: dict[str, object] | None = None,
    execution_backend: str | None | object = _EXECUTION_BACKEND_UNSET,
) -> list[dict]:
    """Preserve run metadata when a post-filter creates a new result list.

    ``list`` slicing, live-status refresh and every material filtering helper
    return a plain list. Capture the carrier from the pre-filter object and
    restore degradation/trace on the new list. A pre-existing attestation is
    deliberately not copied after projection: it binds the old served rows and
    the public surface derives the valid attestation after filtering.

    When nothing changed, return the exact source object. This keeps the
    established no-filter identity and any valid attestation already on it.
    """
    source_degraded = getattr(source, "degraded", None)
    marker = degraded if degraded is not None else source_degraded
    trace = getattr(source, "trace", None)
    source_backend = getattr(source, "execution_backend", None)
    if execution_backend is _EXECUTION_BACKEND_UNSET:
        backend = source_backend
    elif execution_backend is None or isinstance(execution_backend, str):
        backend = execution_backend
    else:  # pragma: no cover - private seam defensive typing
        backend = None
    if projected is source and marker == source_degraded and backend == source_backend:
        return source
    # An explicit clear must not return the original carrier: that would
    # preserve a forged attribute on ``projected is source`` and reintroduce
    # the very inheritance this dispatch seam is meant to prevent.
    if marker is None and trace is None and backend is None and source_backend is None:
        return projected

    from .hybrid_recall import RecallResults

    carried = RecallResults(projected)
    carried.degraded = marker
    carried.execution_backend = backend
    carried.trace = trace
    return carried


def _apply_validity_and_resort(
    hits: list[dict],
    workspace: str,
    recall_cfg: dict,
    scoring_instant: date | None,
    *,
    skip_validity: bool = False,
) -> list[dict]:
    """Apply validity scoring before an indexed leg returns its final top-k.

    These legs return before the scan path's validity stage. Sort only when
    this call demoted a hit; the disabled gate preserves backend ordering,
    even when incoming hits carry stale demotion markers.
    """
    if not skip_validity and apply_validity_gate(hits, workspace, recall_cfg, scoring_instant=scoring_instant):
        hits.sort(key=lambda h: h.get("score", 0.0), reverse=True)
    return hits


def _is_replaced(hit: Mapping[str, Any]) -> bool:
    """True when *hit* carries a superseded/revoked/dead status (either key case)."""
    return str(hit.get("status") or hit.get("Status") or "").strip().lower() in _REPLACED_STATUSES


#: Marker recording a dead hit's score before :func:`_rank_replaced_below_live`
#: re-scored it (mirrors the validity gate's ``_validity_demoted``).
REPLACED_DEMOTED_MARKER = "_replaced_demoted_from"


def _hit_score(hit: Mapping[str, Any]) -> float:
    try:
        return float(hit.get("score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _demoted_score(score: float, lowest_live: float) -> float:
    """A dead hit's score in ``[0, lowest_live)``, increasing in its own score.

    Strictly below every live score whenever that score is positive (the
    case on every leg; a live score of exactly ``0`` can only be tied), never
    negative, deterministic, and order-preserving among demoted hits.
    """
    own = max(score, 0.0)
    return max(lowest_live, 0.0) * own / (1.0 + own)


def _rank_replaced_below_live(hits: list[dict]) -> list[dict]:
    """Demote superseded/revoked hits, BY SCORE, below every live hit.

    A corrected memory stays recallable as history, but it must never outrank
    the memory that replaced it. Every recall leg calls this on its WIDE pool,
    before its own limit cut, so the live replacement keeps its slot at any
    limit; the funnel in :func:`_apply_post_filters` calls it again as a
    backstop.

    The demotion is a score change, not a bare reorder, so the
    score-descending contract every leg promises still holds: each dead hit
    scoring at or above the lowest live score is re-scored strictly below
    every live score (see :func:`_demoted_score`), on a copy carrying
    :data:`REPLACED_DEMOTED_MARKER` with its original score; the input hits
    are never mutated. Live hits keep their order, followed by the dead hits
    in descending score (stable). When no hit needs re-scoring the input list
    itself is returned, untouched, so carrier identity and every attached
    attribute survive.
    """
    live = [h for h in hits if not _is_replaced(h)]
    if not live or len(live) == len(hits):
        return hits
    anchor = min(live, key=_hit_score)
    lowest_live = _hit_score(anchor)
    # A demoted score is derived from the anchor's score, so when that score
    # came from co-retrieval propagation the demoted one did too: carry the
    # provenance flag rather than present a boost-dependent score as stable.
    inherited = {"_co_retrieval_boost": True} if anchor.get("_co_retrieval_boost") else {}
    dead: list[dict] = []
    changed = False
    for hit in hits:
        if not _is_replaced(hit):
            continue
        score = _hit_score(hit)
        if score < lowest_live:
            dead.append(hit)
            continue
        original = hit.get(REPLACED_DEMOTED_MARKER, score)
        dead.append({**hit, **inherited, "score": _demoted_score(score, lowest_live), REPLACED_DEMOTED_MARKER: original})
        changed = True
    if not changed and all(a is b for a, b in zip(hits, live)):
        return hits
    dead.sort(key=_hit_score, reverse=True)
    return live + dead


def _live_aware_window(hits: list[dict], k: int) -> list[dict]:
    """``hits[:k]`` that dead-status hits cannot crowd live hits out of.

    A leg's wide pool is cut at a fixed size before demotion runs, so once
    ``k`` superseded/revoked hits out-score a live replacement, the cut drops
    the replacement and no later demotion can bring it back. Every dead hit in
    the window therefore buys one extra slot for the next live hit beyond it:
    the window keeps everything ``hits[:k]`` kept, in the original order and
    with the original scores, plus as many live hits as a live-only window of
    size ``k`` would have held. With no dead hit in the window, or nothing
    beyond it, this is exactly ``hits[:k]``.
    """
    head = hits[:k]
    if len(hits) <= k:
        return head
    n_dead = sum(1 for h in head if _is_replaced(h))
    if not n_dead:
        return head
    extra = [h for h in hits[k:] if not _is_replaced(h)][:n_dead]
    if not extra:
        return head
    keep = {id(h) for h in extra}
    return head + [h for h in hits[k:] if id(h) in keep]


def _knee_cutoff_live_aware(results: list[dict], *, min_results: int, min_score: float) -> list[dict]:
    """``knee_cutoff`` whose decision about LIVE hits is not anchored on a dead hit's score.

    The knee measures every drop against the top score, so a superseded block
    that out-scores its replacement can push the replacement past the knee
    (and the ``min_results`` floor is then filled by the dead block alone).
    The historical knee still decides everything it decided before; on top of
    it, every live hit the knee keeps when judged among live hits only is kept
    too. With no dead hit in *results* this is exactly ``knee_cutoff``.
    """
    base = knee_cutoff(results, min_results=min_results, min_score=min_score)
    live = [r for r in results if not _is_replaced(r)]
    if len(live) == len(results):
        return base
    keep = {id(r) for r in base}
    keep.update(id(r) for r in knee_cutoff(live, min_results=1, min_score=min_score))
    return [r for r in results if id(r) in keep]


def _scan_supersession(hits: list[dict], corpus: list[dict]) -> list[dict]:
    """Supersession order for the scan leg, from the corpus it already holds.

    *corpus* is the call's admitted, ACL-readable, search-allowed block list,
    so every edge here comes from a superseder the caller may read and
    recall may serve. Returns *hits* unchanged when nothing is retired.
    """
    if not hits:
        return hits
    edges = edges_from_blocks(corpus)
    if not edges:
        return hits
    heads = resolve_heads([h["_id"] for h in hits if isinstance(h.get("_id"), str)], lambda ids: {i: edges[i] for i in ids if i in edges})
    if not heads:
        return hits
    wanted = {path[-1] for path in heads.values()}
    by_id: dict[str, dict] = {}
    for block in corpus:
        bid = block.get("_id")
        if isinstance(bid, str) and bid in wanted and bid not in by_id:
            by_id[bid] = block

    def fetch(block_id: str) -> dict | None:
        block = by_id.get(block_id)
        if block is None:
            return None
        tags = normalise_tags(block.get("Tags", ""))
        return {
            "_id": block_id,
            "type": get_block_type(block_id),
            "score": 0.0,
            "excerpt": get_excerpt(block),
            "speaker": _parse_speaker_from_tags(tags),
            "tags": tags,
            "file": block.get("_source_file", "?"),
            "line": block.get("_line", 0),
            **_filter_view(block),
        }

    return order_by_supersession(hits, heads, fetch)


def _apply_post_filters(
    hits: list[dict],
    *,
    since: str | None,
    until: str | None,
    lifecycle: str | None,
    event_id: str | None,
    min_maturity: float | None,
    limit: int,
    workspace: str | None = None,
    as_of: str | None = None,
    guardrail_context: GuardrailContext | None = None,
    guardrail_policy: GuardrailPolicy | None = None,
    admission_allow: frozenset[str] = frozenset(),
) -> list[dict]:
    """Apply the recall post-retrieval filter contract uniformly.

    Single source of truth for date/lifecycle/event_id/min_maturity
    filtering plus the ``as_of`` time-travel projection. Every recall
    dispatch path (sqlite, vector/RecallBackend, BM25 scan) MUST funnel
    through this so the contract can't diverge per backend.

    What changed under it is the INPUT. This used to be handed a list its
    caller had already cut to ``limit``, which made a filter a subtraction
    from the top-k rather than a choice of what the top-k is drawn from.
    Callers now push each filter as far up their own leg as it goes and hand
    this the WIDE pool. The funnel remains the only place the contract is
    stated, and it is still what makes
    a leg that can push nothing (a custom ``RecallBackend``) correct. Previously the
    sqlite and vector early-returns applied only the date filter, silently
    ignoring lifecycle/event_id/min_maturity — a backend-dependent
    correctness bug (e.g. a consolidation gate's min_maturity returned
    unfiltered results on PG/sqlite deployments). The result is narrowed once,
    after the conjunction, and ``as_of`` is applied after that so it rewinds
    the content of whatever survives the filters.

    ``guardrail_context`` runs *after* every filter, never before: a
    guardrail is a constraint on what the caller is about to do, so a
    date/lifecycle/maturity filter aimed at evidence must not be able to
    drop it. ``None`` (the default) skips the step entirely and returns
    the filtered hits untouched.
    """
    carrier = hits
    # Admissibility first: a block recall may not serve must never occupy
    # a result slot, whatever the other filters decide.
    hits = _withhold_inadmissible(hits, workspace, status_key="status", leg="funnel", allow=admission_allow)
    hits = _apply_recall_filters(hits, since=since, until=until, lifecycle=lifecycle, event_id=event_id, min_maturity=min_maturity)
    hits = _rank_replaced_below_live(hits)
    # A stage after the leg may have re-sorted by score (validity, fusion,
    # a score-only sort). Restore supersession order from the chain each
    # retired hit carries before the cut, so the cut can never keep a
    # superseded block and drop its superseder.
    hits = reapply_supersession(hits)
    # Apply the full conjunction before making the single result-size decision.
    # Slicing after each predicate can discard a later hit that satisfies all
    # filters and makes the answer depend on predicate order.
    if len(hits) > limit:
        hits = hits[:limit]
    if as_of is not None and workspace is not None:
        hits = _apply_as_of_projection(hits, workspace, as_of)
    if guardrail_context is not None:
        hits = apply_guardrail_surfacing(
            hits,
            workspace=workspace,
            context=guardrail_context,
            policy=guardrail_policy,
        )
    return _project_recall_carrier(carrier, mark_textless(hits))


@_traced("recall")
def recall(
    workspace: str,
    query: str,
    limit: int = 10,
    active_only: bool = False,
    graph_boost: bool = False,
    agent_id: str | None = None,
    retrieve_wide_k: int = 200,
    rerank: bool = True,
    rerank_debug: bool = False,
    include_pending: bool = False,
    *,
    since: str | None = None,
    until: str | None = None,
    lifecycle: str | None = None,
    event_id: str | None = None,
    min_maturity: float | None = None,
    as_of: str | None = None,
    scoring_instant: date | None = None,
    guardrail_context: Mapping[str, Any] | GuardrailContext | None = None,
    _allow_decompose: bool = True,
    _skip_validity: bool = False,
) -> list[dict]:
    """Search across all memory files using BM25 scoring. Returns ranked results.

    Args:
        workspace: Workspace root path.
        query: Search query.
        limit: Max results to return (final top-k after reranking).
        active_only: Only return blocks with active status.
        graph_boost: Enable cross-reference neighbor boosting.
        agent_id: Optional agent ID for namespace ACL filtering.
        retrieve_wide_k: Number of candidates to retrieve before reranking.
        rerank: Enable deterministic reranking (v7).
        rerank_debug: Log reranker feature breakdowns.
        include_pending: Include unreviewed SIGNALS.md proposals (default False).
        since: ISO-8601 lower bound on block ``Date``; None = no lower bound.
        until: ISO-8601 upper bound on block ``Date``; None = no upper bound.
            Time-bounded recall (roadmap v4.0.0 Group E). Comparison is
            string-based so ``YYYY-MM-DD`` and full timestamps both work.

            These bounds — and the three filters below — are applied to the
            CANDIDATE POOL, not to the served top-k. They used to be pure
            post-filters, and that was the defect: the funnel received a list
            already cut to ``limit``, so a filter could only subtract from the
            top-k and a query whose in-range matches ranked below it answered
            with almost nothing. Each leg now pushes what it can evaluate into
            candidate generation (a ``WHERE`` on ``blocks.date`` for sqlite, a
            corpus pre-filter for the scan leg) and widens its retrieval for
            what it cannot, so ``_apply_post_filters`` cuts to ``limit`` after
            filtering rather than before. Ranking quality is unaffected: an
            UNFILTERED query takes none of these paths and its served list is
            byte-for-byte the one it always returned.
        lifecycle: Optional lifecycle filter (``"durable"``, ``"ephemeral"``,
            or ``"generated"``).  When set, only blocks whose ``Lifecycle``
            field matches the value (case-insensitive) are returned.
            Blocks that have no ``Lifecycle`` field are treated as
            ``"durable"`` (the default).  ``None`` (default) = no filter,
            preserving existing behaviour exactly.
        event_id: Optional event identifier filter.  When set, only blocks
            whose ``EventId`` field matches (case-insensitive, exact) are
            returned.  Blocks without an ``EventId`` field are excluded.
            Applied as a post-rank filter after all scoring and reranking.
            ``None`` (default) = no filter, preserving existing behaviour.
        min_maturity: Optional maturity threshold in [0.0, 1.0] (Group H
            consolidation gate).  When set, only blocks whose computed
            maturity score is >= the threshold are returned.  The maturity
            score is derived from the ``Maturity`` frontmatter field (if
            present) or from the block's ``Status`` and ``Lifecycle`` fields.
            ``None`` (default) = no filter, preserving existing behaviour.
        as_of: Optional ISO-8601 date/timestamp for time-travel recall
            (roadmap Group B). When set, each returned block's ``content``
            is rewound to the revision in effect at ``as_of`` and a
            ``valid_as_of`` marker is added; blocks with no recorded edit
            history keep their current content. This is a projection, not a
            filter — the result set, ordering and scores are unchanged.
            Requires the ``self_editing`` v4 surface; when it is disabled the
            current content is returned unchanged (a warning is logged) so
            recall never fails because ``as_of`` was passed. ``None``
            (default) = live content.
        scoring_instant: The UTC **date** the recency layer scores against
            — ``date_score``'s ramp, the calibration manager's rolling
            window and the temporal hard filter's "today". ``None``
            (default) resolves to today in UTC, never local time.

            This is the third input recall is a function of. The
            deterministic core (BM25F + vector + RRF + validity gate +
            guardrails) reads no clock at all; every clock-sensitive term
            is fed from this one value, resolved once here at the boundary
            rather than read separately inside the scoring loop. The
            precise guarantee is therefore **deterministic given (corpus,
            config, scoring_instant)**: pass the same three and the served
            set, order and scores are identical on any host, on any day.
            The resolved value is bound into the recall attestation, so an
            attested run replays by passing its attested date back here.
        guardrail_context: Optional description of what the caller is
            about to do — ``{"tool": ..., "command": ..., "intent": ...,
            "paths": [...]}`` or a
            :class:`~mind_mem.guardrails.GuardrailContext`.  When set,
            ``[GR-...]`` guardrail blocks whose declarative triggers match
            that context are surfaced ahead of the ranked hits regardless
            of their similarity score (the ranker is bypassed), bounded by
            ``recall.guardrails.max_surfaced`` so they can displace only a
            fixed number of ranked hits.  ``None`` (default) skips the
            whole path — output is unchanged, byte for byte.
    """
    _store_backend = _backend_name(workspace, _get_config(workspace))
    # The store starts first: a failed encrypted start refuses before any read or index open.
    read = search_reader(workspace, _store_backend)
    _validate_recall_agent_id(agent_id)

    # THE clock boundary. Resolved once, before any ranking work, and threaded
    # into every recency term below. Nothing downstream reads a clock of its
    # own — see mind_mem.scoring_instant for why that split is the product.
    _scoring_instant = resolve_scoring_instant(scoring_instant)
    _scoring_moment = as_utc_datetime(_scoring_instant)
    # Set only when the corpus cap actually truncates (see MAX_BLOCKS_PER_QUERY
    # below). ``None`` on every other run, and a ``None`` marker costs one
    # identity test at the single return that reads it.
    _degraded_marker: dict[str, object] | None = None
    _guardrail_ctx = GuardrailContext.from_mapping(guardrail_context)
    _guardrail_policy = GuardrailPolicy.from_config(_get_config(workspace)) if _guardrail_ctx else None
    check_filters(since, until, lifecycle)
    query_tokens = tokenize(query)
    if not query_tokens:
        # A guardrail is context-triggered, not query-triggered: it must
        # still fire when the query itself retrieves nothing.
        return apply_guardrail_surfacing([], workspace=workspace, context=_guardrail_ctx, policy=_guardrail_policy)

    # #429: an unreviewed signal is unadmitted content like any other, so the
    # general admissibility rule now covers what a signals-only special case
    # used to. ``include_pending`` stays a caller-scoped widening of exactly
    # that, and it has to reach every dispatch path — the corpus filter on the
    # scan leg AND the funnel every leg exits through, or the funnel silently
    # re-withholds what the caller asked for.
    _admission_allow = frozenset({"pending"}) if include_pending else frozenset()

    # Resolve the authenticated ACL before any indexed backend can return an
    # answer. Indexed hits have no later filesystem discovery pass to enforce
    # this identity, so the filter below must run before validity, scoring or
    # model-processing stages. The unbound path remains byte-for-byte legacy.
    ns_manager = None
    if agent_id is not None and agent_id != "":
        try:
            from .namespaces import NamespaceManager

            ns_manager = NamespaceManager(workspace, agent_id=agent_id)
        except ImportError:
            _log.warning("namespaces_unavailable_for_indexed_recall", agent_id=agent_id)
            # An agent-bound request must never downgrade to the unscoped scan
            # if its ACL authority is unavailable.
            return []

    # Fix for #525: dispatch to the configured backend (sqlite / vector)
    # before falling through to the markdown-scan BM25 path.  This is the
    # same dispatch the `python3 -m mind_mem.recall` CLI does at line 1400
    # — without it, callers of mind_mem.recall.recall() (including the
    # `mm recall` CLI in mm_cli.py) always get the scan-only behaviour.
    _cfg_backend = _load_backend(workspace)

    # Filter push-down. A post-filter that receives an already-``limit``-sized
    # list can only subtract from the top-k, so a query whose in-range matches
    # all rank below the top-k answered with nothing at all. Filtered queries
    # use two complementary steps:
    #   * push what the leg can evaluate into candidate generation (a WHERE on
    #     ``blocks.date`` for sqlite, a corpus pre-filter for the scan leg), and
    #   * where the leg cannot evaluate it, widen the retrieval and let
    #     ``_apply_post_filters`` do the cut over the WIDE pool.
    # ``_apply_post_filters`` stays the single funnel either way: it now
    # confirms a decision already taken upstream instead of being the only
    # place the decision is taken. With no filters and validity disabled, the
    # requested candidate count is unchanged.
    _filters_on = _any_filter_set(since, until, lifecycle, event_id, min_maturity)
    _indexed_recall_cfg = _get_config(workspace).get("recall", {})
    if not isinstance(_indexed_recall_cfg, dict):
        # Match backend resolution: malformed optional recall settings do
        # not disable a backend selected through the block-store config.
        _indexed_recall_cfg = {}
    _validity_cfg = _indexed_recall_cfg.get("validity_gate")
    _validity_on = isinstance(_validity_cfg, dict) and bool(_validity_cfg.get("enabled", False))
    _namespace_props = _indexed_recall_cfg.get("namespace_properties")
    _namespace_on = isinstance(_namespace_props, dict) and bool(_namespace_props)
    # Demotion needs candidates outside the original top-k. Otherwise an
    # enabled gate can lower the first hit's score but cannot replace it.
    _wide_pool_k = max(retrieve_wide_k, limit) if _filters_on or _validity_on or _namespace_on else None

    if _cfg_backend == "sqlite":
        from .search_exits import current_rows
        from .sqlite_index import query_index

        def _index_step(width: int, again: bool) -> tuple[list[dict], int, bool]:
            hits = query_index(
                workspace,
                query,
                limit=limit,
                active_only=active_only,
                graph_boost=graph_boost,
                retrieve_wide_k=retrieve_wide_k,
                rerank=rerank,
                rerank_debug=rerank_debug,
                scoring_instant=_scoring_instant,
                # All five filters ride the SQL of the index.
                since=since,
                until=until,
                return_k=width if again else _wide_pool_k,
                lifecycle=lifecycle,
                event_id=event_id,
                min_maturity=min_maturity,
                agent_id=agent_id,
            )
            indexed_source = hits
            indexed_marker = getattr(hits, "degraded", None)
            hits = _filter_indexed_hits_for_agent(
                workspace,
                hits,
                agent_id=agent_id,
                namespace_manager=ns_manager,
            )
            hits = current_rows(hits, workspace, allow=_admission_allow, active_only=active_only)
            hits, floored = _enter_search_hits(hits, _get_config(workspace))
            hits = _apply_validity_and_resort(
                hits,
                workspace,
                _indexed_recall_cfg,
                _scoring_instant,
                skip_validity=_skip_validity,
            )
            filtered = _apply_post_filters(
                hits,
                since=since,
                until=until,
                lifecycle=lifecycle,
                event_id=event_id,
                min_maturity=min_maturity,
                limit=limit,
                workspace=workspace,
                as_of=as_of,
                guardrail_context=_guardrail_ctx,
                guardrail_policy=_guardrail_policy,
                admission_allow=_admission_allow,
            )
            answer = _project_recall_carrier(indexed_source, filtered, degraded=indexed_marker, execution_backend="bm25")
            return answer, _counted(filtered, _guardrail_ctx), getattr(indexed_source, "more", False) and not floored

        return read_on(_index_step, _wide_pool_k or limit, limit, "bm25")
    if isinstance(_cfg_backend, RecallBackend):
        try:
            # A backend of ours takes the conditions with the query. An arbitrary
            # one has no such surface: it gives the wide pool, the funnel cuts it
            # to ``limit``, and a short answer asks it for more. With no filters
            # and validity disabled, the first request remains ``limit``.
            _database = isinstance(_cfg_backend, PostgresRecallBackend)
            _takes_conditions = getattr(_cfg_backend, "accepts_conditions", False)
            _backend_config = _get_config(workspace)
            _entry = _readable_sources(workspace, _backend_config, agent_id, ns_manager, check_realpath=not _database)
            _filters = {"since": since, "until": until, "lifecycle": lifecycle, "event_id": event_id, "min_maturity": min_maturity}
            _conditions = RecallConditions.of(_filters, readable=_entry, allow=_admission_allow)
            _backend_answered = False

            def _backend_step(width: int, again: bool) -> tuple[list[dict], int, bool]:
                nonlocal _degraded_marker, _backend_answered
                asked = _conditions or (RecallConditions(allow=_admission_allow) if again else None)
                pushed: dict[str, Any] = {"conditions": asked} if asked is not None and _takes_conditions else {}
                backend_hits: list[dict] = _cfg_backend.search(workspace, query, limit=width, active_only=active_only, **pushed)
                # Capture before filtering or empty-result fallback. Either can
                # turn the carrier into a plain list or replace the provider's
                # result with the lexical scan below.
                backend_source = backend_hits
                _backend_marker = getattr(backend_hits, "degraded", None)
                more = bool(getattr(backend_hits, "more", False)) if _takes_conditions else len(backend_hits) >= width
                # Only built-in backends get a runtime label.  A third-party
                # RecallBackend cannot self-declare an attestation leg; it stays
                # unbound and a serving surface must report that proof is missing.
                _execution_backend = getattr(_cfg_backend, "execution_backend", None)
                if _execution_backend != "vector":
                    _execution_backend = None
                backend_hits = _filter_indexed_hits_for_agent(
                    workspace,
                    backend_hits,
                    agent_id=agent_id,
                    namespace_manager=ns_manager,
                    check_realpath=not _database,
                )
                if _backend_marker is not None and not again:
                    from .hybrid_recall import _merge_leg_markers

                    _degraded_marker = _merge_leg_markers(_degraded_marker, dict(_backend_marker))
                # A PostgreSQL workspace has a database as its source of record.
                # An empty result is a valid database answer, and a database
                # outage is an error; neither may fall through to the local
                # Markdown/custom-namespace walk below.  The generic fallback is
                # retained for the historical optional recall backends.
                if not backend_hits and not _database:
                    return backend_hits, 0, more
                _backend_answered = True
                floored = False
                if backend_hits:
                    if _execution_backend == "vector":
                        from .search_exits import current_rows

                        backend_hits = current_rows(backend_hits, workspace, allow=_admission_allow, active_only=active_only)
                    backend_hits, floored = _enter_search_hits(backend_hits, _backend_config)
                    backend_hits = _apply_validity_and_resort(
                        backend_hits,
                        workspace,
                        _indexed_recall_cfg,
                        _scoring_instant,
                        skip_validity=_skip_validity,
                    )
                filtered = _apply_post_filters(
                    backend_hits,
                    since=since,
                    until=until,
                    lifecycle=lifecycle,
                    event_id=event_id,
                    min_maturity=min_maturity,
                    limit=limit,
                    workspace=workspace,
                    as_of=as_of,
                    guardrail_context=_guardrail_ctx,
                    guardrail_policy=_guardrail_policy,
                    admission_allow=_admission_allow,
                )
                answer = _project_recall_carrier(
                    backend_source,
                    filtered,
                    degraded=_degraded_marker,
                    execution_backend=_execution_backend,
                )
                return answer, _counted(filtered, _guardrail_ctx), more and not floored

            _backend_leg = "vector" if getattr(_cfg_backend, "execution_backend", None) == "vector" else "backend"
            _backend_answer = read_on(_backend_step, _wide_pool_k or limit, limit, _backend_leg)
            if _backend_answered:
                return _backend_answer
        except Exception as exc:
            if isinstance(_cfg_backend, PostgresRecallBackend):
                # A configured source-of-record failure must remain visible;
                # scanning local files would disclose a shadow corpus and
                # falsely report a successful database-backed recall.
                raise
            # A configured indexed backend that fails is not equivalent to a
            # clean scan: the answer below is a BM25 fallback.  Keep that
            # fact on the existing RecallResults carrier so serving doors can
            # record the degradation instead of certifying a full request.
            _degraded_marker = {
                "leg": "vector" if getattr(_cfg_backend, "execution_backend", None) == "vector" else "backend",
                "reason": getattr(exc, "leg_reason", "backend_error_fallback_to_scan"),
            }
            _log.warning("recall_backend_error_fallback_to_scan", error=str(exc))

    # Load .mind kernel overrides if available
    _kernel_bm25_k1 = BM25_K1
    _kernel_bm25_b = BM25_B
    _kernel_field_weights = None
    _cognitive: dict = {}
    try:
        from .mind_ffi import get_kernel_param, get_mind_dir, load_kernel_config

        mind_dir = get_mind_dir(workspace)
        recall_kernel = load_kernel_config(os.path.join(mind_dir, "recall.mind"))
        if recall_kernel:
            _kernel_bm25_k1 = get_kernel_param(recall_kernel, "bm25", "k1", BM25_K1)
            _kernel_bm25_b = get_kernel_param(recall_kernel, "bm25", "b", BM25_B)
            fields_section = recall_kernel.get("fields", {})
            if fields_section:
                _kernel_field_weights = fields_section
        # Load cognitive kernel for agent-aware scoring overrides
        cognitive_kernel = load_kernel_config(os.path.join(mind_dir, "cognitive.mind"))
        if cognitive_kernel:
            _cognitive = cognitive_kernel
    except ImportError:
        _log.debug("mind_ffi_unavailable", hint="MIND kernels not installed")
    except Exception as e:
        _log.warning("mind_kernel_load_failed", error=str(e))

    # Apply cognitive kernel overrides to scoring constants
    _cog_scoring = _cognitive.get("scoring", {})
    _status_boost_active = float(_cog_scoring.get("status_boost_active", STATUS_BOOST_ACTIVE))
    _status_boost_wip = float(_cog_scoring.get("status_boost_wip", STATUS_BOOST_WIP))
    _priority_boost = float(_cog_scoring.get("priority_boost", PRIORITY_BOOST))
    _entity_boost = float(_cog_scoring.get("entity_boost_per_hit", ENTITY_BOOST_PER_HIT))
    _max_entity_hits = int(_cog_scoring.get("max_entity_hits", MAX_ENTITY_HITS))
    _graph_boost = float(_cog_scoring.get("graph_boost_factor", GRAPH_BOOST_FACTOR))

    # Cognitive context: domain keyword boosting
    _cog_context = _cognitive.get("context", {})
    _domain_keywords_raw = _cog_context.get("domain_keywords", "")
    _domain_keywords: set[str] = set()
    if isinstance(_domain_keywords_raw, list):
        _domain_keywords = {str(k).strip().lower() for k in _domain_keywords_raw if str(k).strip()}
    elif isinstance(_domain_keywords_raw, str) and _domain_keywords_raw.strip():
        _domain_keywords = {k.strip().lower() for k in _domain_keywords_raw.split(",") if k.strip()}
    _domain_keyword_boost = float(_cog_context.get("domain_keyword_boost", 1.0))
    _decision_boost = float(_cog_context.get("decision_boost", 1.0))

    # Cognitive proactive: auto-enable graph boost
    _cog_proactive = _cognitive.get("proactive", {})
    if _cog_proactive.get("auto_graph_boost", False):
        graph_boost = True

    # --- A-MEM block metadata manager (optional) ---
    #
    # The reader-side ``if os.path.isdir(meta_dir)`` that used to guard this
    # is gone. ``.mind-mem/`` was in no DIRS list until 5.0.2, so on EVERY
    # workspace ``mind-mem-init`` has ever produced the directory was absent,
    # the guard pre-empted BlockMetadataManager's own create-on-first-use, and
    # ``meta_mgr`` was permanently None: the importance boost was a constant
    # 1.0 and ``record_access`` / ``evolve_keywords`` never fired. Adding the
    # directory to DIRS fixes NEW workspaces only; creating it here is what
    # reaches the existing ones.
    meta_mgr = None
    if _HAS_BLOCK_META:
        try:
            meta_db = os.path.join(workspace, ".mind-mem", "block_meta.db")
            meta_dir = os.path.dirname(meta_db)
            os.makedirs(meta_dir, mode=0o700, exist_ok=True)
            meta_mgr = BlockMetadataManager(meta_db)
        except Exception as e:
            _log.warning("block_metadata_init_failed", error=str(e))

    # --- Calibration feedback loop (optional) ---
    cal_mgr = None
    if _HAS_CALIBRATION:
        try:
            cal_mgr = CalibrationManager(workspace)
        except Exception as e:
            _log.warning("calibration_init_failed", error=str(e))

    # --- Pipeline stage counters (#428) ---
    _stage_counts: dict[str, int | float] = {}
    _intent_type = ""

    # --- Intent classification ---
    intent_params = {}
    if _HAS_INTENT_ROUTER:
        try:
            intent_result = _get_intent_router(workspace=workspace).classify(query)
            query_type = _INTENT_TO_QUERY_TYPE.get(intent_result.intent, "single-hop")
            _intent_type = intent_result.intent
            intent_params = intent_result.params
            _stage_counts["intent_confidence"] = round(intent_result.confidence, 3)
            _stage_counts["sub_intents"] = len(intent_result.sub_intents)
            _log.info(
                "intent_classified",
                intent=intent_result.intent,
                confidence=intent_result.confidence,
                query_type=query_type,
            )
        except Exception as e:
            _log.warning("intent_classification_failed", error=str(e))
            query_type = detect_query_type(query)
    else:
        query_type = detect_query_type(query)
    qparams: dict[str, Any] = cast(dict[str, Any], _QUERY_TYPE_PARAMS.get(query_type, _QUERY_TYPE_PARAMS["single-hop"]))

    # --- Multi-hop query decomposition (#6) ---
    # For multi-hop queries, try decomposing into sub-queries.  If the query
    # decomposes into 2+ parts, run recall for each part independently with a
    # reduced limit, then merge and deduplicate by _id (keeping highest score).
    if query_type == "multi-hop" and _allow_decompose:
        sub_queries = decompose_query(query)
        if len(sub_queries) > 1:
            _log.info("multihop_decomposition", sub_queries=sub_queries, count=len(sub_queries))
            from .hybrid_recall import _merge_leg_markers

            markers = [_degraded_marker] if _degraded_marker else []
            merged: dict[str, dict] = {}  # _id -> best result
            sub_limit = max(5, limit // len(sub_queries))
            for sq in sub_queries:
                try:
                    sub_results = recall(
                        workspace,
                        sq,
                        limit=sub_limit,
                        active_only=active_only,
                        graph_boost=graph_boost,
                        agent_id=agent_id,
                        retrieve_wide_k=retrieve_wide_k,
                        rerank=rerank,
                        rerank_debug=rerank_debug,
                        # The sub-queries ARE the answer for a multi-hop query.
                        # Letting each one re-resolve its own instant would put
                        # the clock read back on the path one level down, and a
                        # decomposition straddling UTC midnight would merge two
                        # differently-dated rankings into one result set.
                        scoring_instant=_scoring_instant,
                        # A sub-query used to run UNFILTERED and return its own
                        # ``sub_limit``-sized top-k, which the merge below then
                        # filtered — the same after-the-slice mistake, one level
                        # down and compounded by the smaller slice. Threading
                        # the filters here lets each sub-query use its own leg's
                        # push-down; the merge's filters then confirm rather
                        # than cut. All ``None`` on an unfiltered query.
                        since=since,
                        until=until,
                        lifecycle=lifecycle,
                        event_id=event_id,
                        min_maturity=min_maturity,
                        include_pending=include_pending,
                        _allow_decompose=False,
                        _skip_validity=_skip_validity,
                    )
                except RecursionError:
                    # Never swallow RecursionError silently — it indicates a
                    # structural cycle (e.g. recall↔query_index mutual recursion
                    # when the sqlite index is missing).  Re-raise so the caller
                    # sees a loud failure rather than a silent empty result.
                    raise
                except Exception as e:
                    _log.warning("sub_query_recall_failed", sub_query=sq, error=str(e))
                    markers.append({"leg": "bm25", "reason": "sub_query_failed"})
                    continue
                marker = getattr(sub_results, "degraded", None)
                if marker and marker not in markers:
                    markers.append(marker)
                for r in sub_results:
                    rid = r["_id"]
                    if rid not in merged or r["score"] > merged[rid]["score"]:
                        merged[rid] = r
            # Sort merged results by score descending, return up to limit
            all_merged = sorted(merged.values(), key=lambda r: (r["score"], r.get("_id", "")), reverse=True)
            _log.info("multihop_merged", total=len(all_merged), limit=limit, sub_queries=len(sub_queries))
            if since is not None or until is not None:
                all_merged = _apply_date_filter(all_merged, since, until)
            if lifecycle is not None:
                all_merged = _apply_lifecycle_filter(all_merged, lifecycle)
            if event_id is not None:
                all_merged = _apply_event_id_filter(all_merged, event_id)
            if min_maturity is not None:
                all_merged = _apply_min_maturity_filter(all_merged, min_maturity)
            if as_of is not None:
                all_merged = _apply_as_of_projection(all_merged, workspace, as_of)
            all_merged = reapply_supersession(_rank_replaced_below_live(all_merged))
            surfaced = apply_guardrail_surfacing(
                all_merged[:limit],
                workspace=workspace,
                context=_guardrail_ctx,
                policy=_guardrail_policy,
            )
            return _project_recall_carrier(surfaced, surfaced, degraded=_merge_leg_markers(*markers), execution_backend="bm25")

    # Month normalization: inject numeric month tokens for date matching
    query_tokens = expand_months(query, query_tokens)

    # Skeptical mode: for distractor-prone queries, keep morph-only tokens
    # separate to penalize expansion-only matches later.
    skeptical = is_skeptical_query(query) and query_type in ("adversarial", "single-hop")

    # Query expansion: add domain synonyms
    # adversarial/verification queries use morph_only (no semantic synonyms)
    expand_mode = resolve_expand_mode(qparams, _get_config(workspace).get("recall", {}))
    if expand_mode:
        mode = expand_mode if isinstance(expand_mode, str) else "full"
        # In skeptical mode, force morph_only to suppress semantic drift
        if skeptical:
            mode = "morph_only"
        query_tokens = expand_query(query_tokens, mode=mode)

    # Force graph boost for multi-hop queries or high intent graph_depth
    if qparams.get("graph_boost_override", False) or intent_params.get("graph_depth", 0) >= 2:
        graph_boost = True

    # Adjust effective limit for retrieval (retrieve more candidates, trim later)
    limit = int(limit * qparams.get("extra_limit_factor", 1.0))

    # With a sealed file no word of the question is noted, and no text goes to a model that ranks or labels the hits.
    _sealed = holds_sealed(workspace, _store_backend)
    _noted_query = "" if _sealed else query

    # Load all blocks with source file tracking.
    #
    # I-14: discovery is the corpus TABLE plus the ``CORPUS_DIRS`` markdown
    # walk — exactly what ``MarkdownBlockStore._discover_files`` reads.
    # Iterating ``CORPUS_FILES`` alone left every unnamed ``.md`` in a
    # corpus directory readable by ``get_by_id``/``get_all``/``export`` and
    # invisible to recall; the table half comes first and whole, so an
    # existing workspace's result order does not move.
    all_blocks = []
    workspace_real = os.path.realpath(workspace)
    workspace_prefix = workspace_real + os.sep
    seen_corpus_realpaths: set[str] = set()
    for label, rel_path in discover_corpus_files(workspace):
        # ACL check: skip files the agent cannot read
        if ns_manager and not ns_manager.can_read(rel_path):
            continue

        candidate_real = os.path.realpath(os.path.join(workspace_real, rel_path))
        if not candidate_real.startswith(workspace_prefix):
            _log.warning("corpus_path_escaped", rel_path=rel_path)
            continue
        if ns_manager and not ns_manager.can_read(os.path.relpath(candidate_real, workspace_real)):
            continue
        if candidate_real in seen_corpus_realpaths:
            continue
        seen_corpus_realpaths.add(candidate_real)
        path = candidate_real
        if not os.path.isfile(path):
            continue
        try:
            blocks = read(path)
        except (OSError, UnicodeDecodeError, ValueError) as e:
            _log.debug("corpus_parse_failed", file=rel_path, error=str(e))
            continue
        if active_only:
            blocks = get_active(blocks)
        for b in blocks:
            b["_source_file"] = rel_path
            b["_source_label"] = label
            all_blocks.append(b)

    # If agent has namespace, search the ACL-visible shared corpus first.
    # ``discover_corpus_files`` describes the workspace-root corpus only; the
    # documented namespace layout stores the shared copy under
    # ``shared/<corpus-file>``.  Keep this loop table-shaped and deterministic:
    # it must not enumerate other agents, and each logical shared file is read
    # at most once.
    if ns_manager and agent_id:
        folders = [folder for folder in ("shared", f"agents/{agent_id}") if ns_manager.can_read(f"{folder}/decisions/DECISIONS.md")]
        refuse_a_gap(workspace, _store_backend, *(os.path.join(workspace_real, folder) for folder in folders))
        seen_shared_paths: set[str] = set()
        for label, rel_path in CORPUS_FILES.items():
            ns_path = os.path.join("shared", rel_path)
            if ns_path in seen_shared_paths:
                continue
            seen_shared_paths.add(ns_path)
            if not ns_manager.can_read(ns_path):
                continue
            candidate_real = os.path.realpath(os.path.join(workspace_real, ns_path))
            if not candidate_real.startswith(workspace_prefix):
                _log.warning("shared_corpus_path_escaped", ns_path=ns_path)
                continue
            # The logical path may be an intra-workspace alias.  The resolved
            # target must be ACL-readable too, or ``shared/x -> agents/other``
            # would turn a shared-only grant into another agent's disclosure.
            resolved_rel_path = os.path.relpath(candidate_real, workspace_real)
            if not ns_manager.can_read(resolved_rel_path):
                continue
            if candidate_real in seen_corpus_realpaths:
                continue
            seen_corpus_realpaths.add(candidate_real)
            if not os.path.isfile(candidate_real):
                continue
            try:
                blocks = read(candidate_real)
            except (OSError, UnicodeDecodeError, ValueError) as e:
                _log.debug("corpus_parse_failed", file=ns_path, error=str(e))
                continue
            if active_only:
                blocks = get_active(blocks)
            for b in blocks:
                b["_source_file"] = ns_path
                b["_source_label"] = f"{label}@shared"
                all_blocks.append(b)

    # If agent has namespace, also search agent-private corpus files.
    # CodeQL py/path-injection cleansing pattern: resolve to absolute
    # realpath, then verify the result is contained within the trusted
    # workspace root using `startswith(prefix + sep)`. Any path that
    # escapes is silently skipped — the regex on agent_id already
    # makes this branch unreachable, but the static check is required
    # for CodeQL to mark the path as cleansed.
    if ns_manager and agent_id:
        agent_ns = f"agents/{agent_id}"
        # The TABLE, deliberately, not ``discover_corpus_files``: this loop
        # mirrors the table's relpath *shapes* under ``agents/<id>/``, a
        # corpus root ``MarkdownBlockStore`` never discovers, so there is no
        # store-vs-recall equality to keep here. Widening it to a directory
        # walk would widen an ACL surface, which I-14 does not ask for.
        for label, rel_path in CORPUS_FILES.items():
            ns_path = os.path.join(agent_ns, rel_path)
            candidate_real = os.path.realpath(os.path.join(workspace_real, ns_path))
            if not candidate_real.startswith(workspace_prefix):
                _log.warning("agent_corpus_path_escaped", agent_id=agent_id, ns_path=ns_path)
                continue
            resolved_rel_path = os.path.relpath(candidate_real, workspace_real)
            if not ns_manager.can_read(resolved_rel_path):
                continue
            if candidate_real in seen_corpus_realpaths:
                continue
            seen_corpus_realpaths.add(candidate_real)
            safe_path = candidate_real
            if not os.path.isfile(safe_path):
                continue
            if not ns_manager.can_read(ns_path):
                continue
            try:
                blocks = read(safe_path)
            except (OSError, UnicodeDecodeError, ValueError) as e:
                _log.debug("corpus_parse_failed", file=ns_path, error=str(e))
                continue
            if active_only:
                blocks = get_active(blocks)
            for b in blocks:
                b["_source_file"] = ns_path
                b["_source_label"] = f"{label}@{agent_id}"
                all_blocks.append(b)

    # Explicit custom namespace roots are opt-in.  Do not recurse through the
    # workspace looking for arbitrary directories: a declaration is the
    # identity and the ACL remains the authority for an authenticated agent.
    # ``discover_corpus_files`` is reused below each declared root so custom
    # namespaces have the same registered corpus-file boundary as the root.
    try:
        custom_namespaces = declared_custom_namespaces(_get_config(workspace))
    except ValueError:
        custom_namespaces = ()
    custom_files: list[tuple[str, str, str, str]] = []
    for namespace in custom_namespaces:
        namespace_path = os.path.join(workspace_real, namespace)
        if os.path.islink(namespace_path):
            continue
        namespace_real = os.path.realpath(namespace_path)
        if not namespace_real.startswith(workspace_prefix) or not os.path.isdir(namespace_real):
            continue
        for label, local_rel_path in discover_corpus_files(namespace_real):
            path = os.path.join(namespace_real, *local_rel_path.split("/"))
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            candidate_real = os.path.realpath(path)
            if not candidate_real.startswith(workspace_prefix):
                continue
            rel_path = os.path.relpath(candidate_real, workspace_real).replace(os.sep, "/")
            if not rel_path == namespace and not rel_path.startswith(namespace + "/"):
                continue
            if ns_manager and not ns_manager.can_read(rel_path):
                continue
            if candidate_real in seen_corpus_realpaths:
                continue
            seen_corpus_realpaths.add(candidate_real)
            custom_files.append((namespace, label, rel_path, candidate_real))

    # Use the same configured corpus reader as the storage layer.  In
    # particular, an encrypted custom file must be decrypted here; a direct
    # ``parse_file`` call treats ciphertext as an empty Markdown document.
    # Pass the complete custom source set so encrypted-reader selection sees
    # ciphertext even when the root corpus is still plaintext.
    if custom_files:
        from .storage import _corpus_parse_fn

        custom_config = _get_config(workspace)
        custom_backend = _backend_name(workspace, custom_config)
        custom_parse = _corpus_parse_fn(
            workspace,
            custom_backend,
            sources=[rel_path for _namespace, _label, rel_path, _path in custom_files],
        )
    else:
        custom_parse = None
    for namespace, label, rel_path, candidate_real in custom_files:
        try:
            blocks = custom_parse(candidate_real) if custom_parse is not None else []
        except (OSError, UnicodeDecodeError, ValueError) as e:
            _log.debug("custom_namespace_parse_failed", namespace=namespace, file=rel_path, error=str(e))
            continue
        if active_only:
            blocks = get_active(blocks)
        for b in blocks:
            b["_source_file"] = rel_path
            b["_source_label"] = f"{label}@{namespace}"
            all_blocks.append(b)

    # Admissibility, once, over the whole corpus — after BOTH load loops so
    # the release decisions are visible whichever file order they arrived in,
    # and before anything reads the pool. Nothing recall may not serve enters
    # the candidate set, so it can neither reach the top-k nor shift the BM25
    # document frequencies computed below off it.
    # #429: an unreviewed signal is unadmitted content like any other, so
    # the general rule now covers what a signals-only special case used to.
    # ``include_pending`` stays a caller-scoped widening of exactly that.
    _pre_admission = len(all_blocks)
    all_blocks = admit_corpus(all_blocks, allow=_admission_allow)
    _stage_counts["withheld"] = _pre_admission - len(all_blocks)
    # Namespace retrieval declarations are a second, retrieval-only filter.
    # It runs after ACL + governance admission and before scoring so direct-only
    # and always-injected content cannot affect IDF, graph rescue, or ranking.
    _before_namespace = len(all_blocks)
    _namespace_config = _get_config(workspace)
    all_blocks = [block for block in all_blocks if namespace_search_allowed(block.get("_source_file", ""), _namespace_config)]
    _stage_counts["namespace_excluded"] = _before_namespace - len(all_blocks)

    # The scan leg's push-down: the five filters decide the CANDIDATE POOL,
    # not just which of an already-cut top-k survives. Placed after admission
    # (a filter must never be able to re-admit) and before every consumer of
    # ``all_blocks`` — scoring, the graph-boost neighbour pool and
    # ``context_pack``'s rescue set all read it, and each of those could
    # otherwise re-introduce an out-of-range block for the funnel to drop
    # again. Skipped entirely when nothing is filtered, so the unfiltered
    # corpus, its BM25 document frequencies and its served list are untouched.
    if _filters_on:
        _pre_filter = len(all_blocks)
        all_blocks = _prefilter_corpus(
            all_blocks,
            since=since,
            until=until,
            lifecycle=lifecycle,
            event_id=event_id,
            min_maturity=min_maturity,
        )
        _stage_counts["filter_excluded"] = _pre_filter - len(all_blocks)

    if not all_blocks:
        # Empty corpus is not a reason to withhold a constraint, or the note that the configured index did not answer.
        surfaced = apply_guardrail_surfacing([], workspace=workspace, context=_guardrail_ctx, policy=_guardrail_policy)
        return _project_recall_carrier(surfaced, surfaced, degraded=_degraded_marker) if _degraded_marker else surfaced

    _stage_counts["corpus_loaded"] = len(all_blocks)

    # --- Overlapping chunk expansion (1.7) — config-gated ---
    _recall_config = _get_config(workspace)
    _chunk_recall_cfg = _recall_config.get("recall", {})

    # Boundary source for the chunk-scoring boost below. Resolved ONCE, outside
    # the per-block loop, from the already-cached config: a pure read that
    # cannot log, raise, or touch the clock. Default-off — see
    # recall_smart_chunk.resolve_smart_chunking_config.
    _smart_chunk_cfg = resolve_smart_chunking_config(_recall_config)
    _chunk_overlap = 0
    _chunk_max_tokens = 400
    try:
        _chunk_overlap = config_number(_chunk_recall_cfg, "chunk_overlap", 0, int)
        _chunk_max_tokens = config_number(_chunk_recall_cfg, "max_chunk_tokens", 400, int)
    except (ValueError, AttributeError):
        pass
    if _chunk_overlap > 0:
        expanded = []
        for b in all_blocks:
            expanded.extend(chunk_block(b, max_tokens=_chunk_max_tokens, overlap=_chunk_overlap))
        all_blocks = expanded

    # Cap blocks to prevent memory/latency blowup on huge workspaces (#15)
    #
    # The cap keeps an ARBITRARY PREFIX of the corpus: the blocks past it are
    # never scored, so a query whose best answer lives at position 50,001 is
    # answered from a truncated corpus and the answer looks exactly like a
    # complete one. A log line the caller cannot see is not a disclosure, so
    # the truncation now also raises an in-band ``degraded`` marker in the
    # existing vocabulary (``{leg, reason}`` + the leg's own evidence keys,
    # the shape ``_bm25_empty_arm_marker`` / the vector-inertness gauge use),
    # carried on the returned ``RecallResults`` and lifted into the MCP
    # envelope beside ``degraded`` markers from the hybrid legs.
    if len(all_blocks) > MAX_BLOCKS_PER_QUERY:
        _log.warning(
            "blocks_capped",
            total=len(all_blocks),
            cap=MAX_BLOCKS_PER_QUERY,
            hint="consider using FTS5 index for large workspaces",
        )
        metrics.inc("recall_corpus_truncated")
        _degraded_marker = {
            "leg": "bm25",
            "reason": "corpus_truncated",
            "blocks_total": str(len(all_blocks)),
            "blocks_scored": str(MAX_BLOCKS_PER_QUERY),
        }
        all_blocks = all_blocks[:MAX_BLOCKS_PER_QUERY]

    # --- Kernel overrides: local aliases for BM25 params ---
    _fw = _kernel_field_weights if _kernel_field_weights else FIELD_WEIGHTS
    _k1 = float(_kernel_bm25_k1)
    _b = float(_kernel_bm25_b)

    # --- BM25F: per-field tokenization + flat token list for IDF ---
    doc_field_tokens = []  # [{field: [tokens]}] per block
    doc_flat_tokens = []  # [[all_tokens]] per block (for IDF + bigrams)
    for block in all_blocks:
        ft = extract_field_tokens(block)
        doc_field_tokens.append(ft)
        flat = []
        for tokens in ft.values():
            flat.extend(tokens)
        doc_flat_tokens.append(flat)

    # Document frequency + average weighted doc length.
    #
    # These are computed over ``all_blocks``, which the admissibility filter
    # above has already narrowed to what recall may serve — so a withheld
    # block contributes nothing to IDF, and a released one contributes from
    # the moment it is released. That ordering is load-bearing: move the
    # filter after this loop and withheld content silently re-enters the
    # term weights of every admitted document.
    df: Counter[str] = Counter()
    total_wdl = 0.0
    for i, ft in enumerate(doc_field_tokens):
        seen = set()
        wdl = 0.0
        for field, tokens in ft.items():
            w = _fw.get(field, 1.0)
            wdl += len(tokens) * w
            for t in tokens:
                seen.add(t)
        for t in seen:
            df[t] += 1
        total_wdl += wdl

    N = len(all_blocks)
    avg_wdl = total_wdl / N if N > 0 else 1.0

    # Pre-compute query bigrams for phrase matching
    query_bigrams = get_bigrams(query_tokens)
    digits = digit_neighbours(query)

    # Pre-compute IDF per query token (constant across all docs)
    _idf_cache = {}
    for qt in query_tokens:
        _df_qt = df.get(qt, 0)
        _idf_cache[qt] = math.log((N - _df_qt + 0.5) / (_df_qt + 0.5) + 1)

    results: list[dict[str, Any]] = []

    # Deferred per-candidate weights (see the batched pass after this loop).
    # ``_weighting`` is False whenever NEITHER optional manager loaded, which
    # is the default install: in that case nothing below is appended, nothing
    # is looked up, and the loop runs exactly the work it ran before.
    _weighting = bool(meta_mgr) or bool(cal_mgr)
    _pending_weights: list[tuple[int, str, float]] = []

    for i, block in enumerate(all_blocks):
        ft = doc_field_tokens[i]
        flat = doc_flat_tokens[i]
        if not flat:
            continue

        # --- BM25F: field-weighted term frequency ---
        weighted_tf, wdl = compute_weighted_tf(ft, _fw)
        doc_terms = terms_for(query_tokens, digits, ft.values())
        score = bm25f_score_terms(doc_terms, weighted_tf, wdl, _idf_cache, avg_wdl, k1=_k1, b=_b)

        if score <= 0:
            continue

        # --- Bigram phrase matching boost ---
        if query_bigrams:
            doc_bigrams = get_bigrams(flat)
            phrase_matches = len(query_bigrams & doc_bigrams)
            if phrase_matches > 0:
                score *= 1.0 + BIGRAM_BOOST_PER_MATCH * phrase_matches

        # --- Chunking boost: score best chunk separately, blend ---
        # For long blocks, check if a sub-chunk scores higher than the whole
        statement = block.get("Statement", "") or block.get("Title", "") or ""
        if len(statement) > 200:
            chunks = chunk_statement(statement, _smart_chunk_cfg)
            if len(chunks) > 1:
                best_chunk_score = 0.0
                for chunk in chunks:
                    ctokens = tokenize(chunk)
                    ctf = Counter(ctokens)
                    cdl = len(ctokens)
                    cs = bm25f_score_terms(
                        doc_terms,
                        ctf,
                        cdl,
                        _idf_cache,
                        max(avg_wdl, 1),
                        k1=_k1,
                        b=_b,
                    )
                    best_chunk_score = max(best_chunk_score, cs)
                if best_chunk_score > score:
                    score = CHUNK_BLEND_BEST * best_chunk_score + CHUNK_BLEND_FULL * score

        # --- Boost factors (query-type-aware) ---
        recency = date_score(block, now=_scoring_moment)
        rw = qparams.get("recency_weight", 0.3)
        score *= 1.0 - rw + rw * recency

        # Temporal queries: boost blocks that contain dates
        date_boost_val = qparams.get("date_boost", 1.0)
        if date_boost_val > 1.0 and block.get("Date", ""):
            score *= date_boost_val

        status = block.get("Status", "")
        if status == "active":
            score *= _status_boost_active
        elif status in (TaskStatus.TODO, TaskStatus.DOING):  # a tuple: a list status is unhashable
            score *= _status_boost_wip

        priority = block.get("Priority", "")
        if priority in ("P0", "P1"):
            score *= _priority_boost

        # --- Fact key boosting: entity overlap + adversarial negation ---
        block_entities = block.get("_entities", [])
        if block_entities:
            entity_hits = sum(1 for eid in block_entities if eid.lower() in query.lower())
            if entity_hits > 0:
                score *= 1.0 + _entity_boost * min(entity_hits, _max_entity_hits)

        # --- Cognitive kernel: domain keyword boosting ---
        if _domain_keywords and _domain_keyword_boost > 1.0:
            block_text = (block.get("Statement", "") or block.get("Title", "") or "").lower()
            if any(kw in block_text for kw in _domain_keywords):
                score *= _domain_keyword_boost

        # --- Cognitive kernel: decision block boosting ---
        block_id = block.get("_id", "")
        if _decision_boost > 1.0 and block_id.startswith("D-"):
            score *= _decision_boost

        if query_type == "adversarial" and block.get("_has_negation", False):
            score *= ADVERSARIAL_NEGATION_BOOST

        # --- A-MEM importance boost + calibration feedback weight ---
        # Both used to run HERE, once per surviving candidate: two SQLite
        # statements per block, on the innermost loop of the scan leg. They
        # are now deferred to one batched pass after the loop (see
        # ``_pending_weights`` below). The arithmetic is unchanged — the same
        # two multipliers, applied to the same unrounded score, in the same
        # order (importance, then calibration) — so the served ORDER is
        # identical; only the statement count moves.
        if _weighting:
            # ``len(results)`` is the index the result appended a few lines
            # below will occupy: nothing between here and that append can
            # ``continue``, so the pairing cannot drift.
            _pending_weights.append((len(results), block.get("_id", ""), score))

        # Build rich result payload with speaker + display text
        raw_excerpt = get_excerpt(block)
        tags_str = normalise_tags(block.get("Tags", ""))
        speaker = _parse_speaker_from_tags(tags_str)

        result = {
            "_id": block.get("_id", "?"),
            "type": get_block_type(block.get("_id", "")),
            "score": round(score, 4),
            "excerpt": raw_excerpt,
            "speaker": speaker,
            "tags": tags_str,
            "file": block.get("_source_file", "?"),
            "line": block.get("_line", 0),
            "status": status,
        }
        # Pass through DiaID and Date for benchmark evidence matching
        if block.get("DiaID"):
            result["DiaID"] = block["DiaID"]
        if block.get("Date"):
            result["Date"] = block["Date"]
        # Pass through Lifecycle for the lifecycle post-filter
        if block.get("Lifecycle"):
            result["Lifecycle"] = block["Lifecycle"]
        # Pass through EventId for the event_id post-filter
        if block.get("EventId"):
            result["EventId"] = block["EventId"]
        # Pass through Maturity for the min_maturity post-filter
        if block.get("Maturity"):
            result["Maturity"] = block["Maturity"]
        # Pass through provenance fields (Group E) when present
        for _prov_field in PROVENANCE_FIELD_NAMES:
            if block.get(_prov_field):
                result[_prov_field] = block[_prov_field]
        results.append(result)

    # --- Batched importance / calibration weights (one query per 900 ids) ---
    # Deliberately outside the scoring loop and deliberately keyed on the same
    # ``block.get("_id", "")`` the per-candidate calls used, so a block with no
    # id resolves to the same (absent -> 1.0) neutral multiplier it did before.
    if _pending_weights:
        _boosts: dict[str, float] = {}
        _weights: dict[str, float] = {}
        _weight_ids = [bid for _idx, bid, _raw in _pending_weights]
        if meta_mgr:
            try:
                _boosts = meta_mgr.get_importance_boosts(_weight_ids)
            except Exception as e:
                _log.warning("amem_importance_boost_failed", blocks=len(_weight_ids), error=str(e))
        if cal_mgr:
            try:
                _weights = batch_calibration_weights(cal_mgr, _weight_ids, now=_scoring_moment)
            except Exception as e:
                _log.warning("calibration_weight_failed", blocks=len(_weight_ids), error=str(e))
        if _boosts or _weights:
            for _idx, _bid, _raw in _pending_weights:
                _raw *= _boosts.get(_bid, 1.0)
                _raw *= _weights.get(_bid, 1.0)
                results[_idx]["score"] = round(_raw, 4)

    _stage_counts["bm25_passed"] = len(results)

    # Graph-based neighbor boosting: 2-hop traversal for multi-hop recall
    if graph_boost and results:
        xref_graph = build_xref_graph(all_blocks)
        score_by_id = {r["_id"]: r["score"] for r in results}
        block_by_id = {b.get("_id"): b for b in all_blocks if b.get("_id")}

        neighbor_scores: dict[str, float] = {}

        # Multi-hop traversal with progressive decay.
        # For multi-hop queries, extend to 3-hop with stronger propagation.
        hop_decays = [_graph_boost, _graph_boost * 0.5]
        if query_type == "multi-hop":
            hop_decays.append(_graph_boost * 0.25)  # 3rd hop

        for hop, decay in enumerate(hop_decays):
            # On first hop, seed from BM25 results; on later hops, seed from
            # newly discovered neighbors
            seeds = results if hop == 0 else [{"_id": nid, "score": ns} for nid, ns in neighbor_scores.items() if nid not in score_by_id]
            hop_added = 0
            for r in seeds:
                rid = str(r["_id"])
                neighbors = xref_graph.get(rid, set())
                for neighbor_id in neighbors:
                    if hop_added >= MAX_GRAPH_NEIGHBORS_PER_HOP:
                        break
                    score_val = r["score"]
                    boost = float(score_val) * decay  # type: ignore[arg-type]
                    if neighbor_id not in score_by_id:
                        neighbor_scores[neighbor_id] = neighbor_scores.get(neighbor_id, 0) + boost
                        hop_added += 1
                    else:
                        neighbor_scores[neighbor_id] = neighbor_scores.get(neighbor_id, 0) + boost * 0.5

        # Apply boosts to existing results
        for r in results:
            if r["_id"] in neighbor_scores:
                r["score"] = round(r["score"] + neighbor_scores[r["_id"]], 4)
                r["via_graph"] = True

        # Add new neighbors discovered via graph
        for nid, nscore in neighbor_scores.items():
            if nid not in score_by_id and nid in block_by_id:
                nb = block_by_id[nid]
                nb_tags = normalise_tags(nb.get("Tags", ""))
                results.append(
                    {
                        "_id": nid,
                        "type": get_block_type(nid),
                        "score": round(nscore, 4),
                        "excerpt": get_excerpt(nb),
                        "speaker": _parse_speaker_from_tags(nb_tags),
                        "tags": nb_tags,
                        "file": nb.get("_source_file", "?"),
                        "line": nb.get("_line", 0),
                        **_filter_view(nb),
                        "via_graph": True,
                    }
                )

    _stage_counts["graph_boosted"] = len(results)

    # --- RM3 Dynamic Query Expansion ---
    # When enabled via config, use RM3 (Relevance Model 3) instead of the
    # simpler PRF heuristic below.  RM3 estimates a relevance language model
    # from top-K feedback docs, then interpolates expansion terms with the
    # original query.  Skipped for adversarial queries (static expansions only).
    is_adversarial = query_type == "adversarial"
    _rm3_used = False

    _cfg = _get_config(workspace)
    _recall_section = _cfg.get("recall", {})
    rm3_config = _recall_section.get("rm3", {})
    ce_config = _recall_section.get("cross_encoder", {})
    temporal_hard_filter_enabled = _recall_section.get("temporal_hard_filter", True)

    if rm3_config.get("enabled", False) and not is_adversarial and results:
        results.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)

        # Build collection frequency from all flat doc tokens
        collection_freq: Counter[str] = Counter()
        total_collection_tokens = 0
        for flat_toks in doc_flat_tokens:
            for t in flat_toks:
                collection_freq[t] += 1
                total_collection_tokens += 1

        # Prepare top docs as (doc_tokens, score) tuples
        result_id_to_idx = {}
        for i, block in enumerate(all_blocks):
            result_id_to_idx[block.get("_id", "")] = i

        top_doc_tokens = []
        for r in results[: rm3_config.get("fb_docs", 5)]:
            idx = result_id_to_idx.get(r["_id"])
            if idx is not None:
                top_doc_tokens.append((doc_flat_tokens[idx], r["score"]))

        expanded_weights = rm3_expand(
            query_tokens,
            top_doc_tokens,
            collection_freq,
            total_collection_tokens,
            alpha=rm3_config.get("alpha", 0.6),
            fb_terms=rm3_config.get("fb_terms", 10),
            fb_docs=rm3_config.get("fb_docs", 5),
            min_idf=rm3_config.get("min_idf", 1.0),
            doc_freq={t: c for t, c in df.items()},
            N=N,
        )

        # Re-score all blocks using RM3-expanded weighted query
        expansion_terms_rm3 = [t for t in expanded_weights if t not in set(query_tokens)]
        if expansion_terms_rm3:
            _rm3_used = True
            rm3_weight = RM3_BLEND_WEIGHT
            # Build O(1) lookup index to avoid O(N^2) linear scan
            result_by_id = {r["_id"]: r for r in results}
            # Pre-compute IDF for expansion terms (not in original query idf_cache)
            _rm3_idf = {}
            for et in expansion_terms_rm3:
                _rm3_idf[et] = math.log((N - df.get(et, 0) + 0.5) / (df.get(et, 0) + 0.5) + 1)
            for i, block in enumerate(all_blocks):
                ft = doc_field_tokens[i]
                flat = doc_flat_tokens[i]
                if not flat:
                    continue

                weighted_tf_rm3, wdl = compute_weighted_tf(ft, _fw)

                # Score expansion terms with term-level weight from RM3 model
                rm3_score = 0.0
                for et in expansion_terms_rm3:
                    wtf = weighted_tf_rm3.get(et, 0)
                    if wtf > 0:
                        idf = _rm3_idf[et]
                        numerator = wtf * (BM25_K1 + 1)
                        denominator = wtf + BM25_K1 * (1 - BM25_B + BM25_B * wdl / avg_wdl)
                        rm3_score += idf * numerator / denominator * expanded_weights[et]

                if rm3_score > 0:
                    bid = block.get("_id", "?")
                    existing = result_by_id.get(bid)
                    if existing:
                        existing["score"] = round(existing["score"] + rm3_score * rm3_weight, 4)
                    else:
                        result = {
                            "_id": bid,
                            "type": get_block_type(bid),
                            "score": round(rm3_score * rm3_weight, 4),
                            "excerpt": get_excerpt(block),
                            "file": block.get("_source_file", "?"),
                            "line": block.get("_line", 0),
                            **_filter_view(block),
                        }
                        if block.get("DiaID"):
                            result["DiaID"] = block["DiaID"]
                        results.append(result)
                        result_by_id[bid] = result

            _log.info("rm3_expansion", expansion_terms=expansion_terms_rm3[:5], alpha=rm3_config.get("alpha", 0.6))

    _stage_counts["rm3_expanded"] = len(results)

    # --- Pseudo-Relevance Feedback (PRF) ---
    # For single-hop, open-domain, and multi-hop queries, bridge the lexical
    # gap by extracting expansion terms from top-5 initial results and
    # re-scoring.  Multi-hop benefits from PRF because scattered facts often
    # use different vocabulary than the query.
    # Skipped when RM3 was used (they serve the same purpose).
    if not _rm3_used and query_type in ("single-hop", "open-domain", "multi-hop") and results:
        results.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)
        prf_top = results[:5]

        # Extract expansion terms: high-TF tokens from top-5 statements,
        # excluding query tokens and very common terms (low IDF).
        prf_terms: Counter[str] = Counter()
        for r in prf_top:
            # Tokenize the excerpt (which is the Statement/Description)
            prf_tokens = tokenize(r.get("excerpt", ""))
            for t in prf_tokens:
                if t not in query_tokens and len(t) > 2:
                    prf_terms[t] += 1

        # Keep terms that appear in 2+ of top-5 docs (co-occurring = relevant)
        # and have moderate IDF (not too common, not too rare)
        expansion_terms = []
        for term, count in prf_terms.most_common(15):
            if count >= 2 and df.get(term, 0) < N * 0.3:
                expansion_terms.append(term)
            if len(expansion_terms) >= 8:
                break

        if expansion_terms:
            # Re-score all blocks with expanded query (original + PRF terms).
            # Multi-hop uses lower weight to avoid drifting away from the query.
            prf_weight = PRF_WEIGHT_MULTIHOP if query_type == "multi-hop" else PRF_WEIGHT_DEFAULT
            result_by_id = {r["_id"]: r for r in results}
            # Pre-compute IDF for expansion terms
            _prf_idf = {}
            for et in expansion_terms:
                _prf_idf[et] = math.log((N - df.get(et, 0) + 0.5) / (df.get(et, 0) + 0.5) + 1)
            for i, block in enumerate(all_blocks):
                ft = doc_field_tokens[i]
                flat = doc_flat_tokens[i]
                if not flat:
                    continue

                weighted_tf_prf, wdl = compute_weighted_tf(ft, _fw)
                prf_score = bm25f_score_terms(
                    expansion_terms,
                    weighted_tf_prf,
                    wdl,
                    _prf_idf,
                    avg_wdl,
                )

                if prf_score > 0:
                    bid = block.get("_id", "?")
                    # Find existing result and boost, or add new result
                    found = bid in result_by_id
                    if found:
                        result_by_id[bid]["score"] = round(result_by_id[bid]["score"] + prf_score * prf_weight, 4)
                    if not found:
                        result = {
                            "_id": bid,
                            "type": get_block_type(bid),
                            "score": round(prf_score * prf_weight, 4),
                            "excerpt": get_excerpt(block),
                            "file": block.get("_source_file", "?"),
                            "line": block.get("_line", 0),
                            **_filter_view(block),
                        }
                        if block.get("DiaID"):
                            result["DiaID"] = block["DiaID"]
                        results.append(result)
                        result_by_id[bid] = result

    # --- Chain-of-retrieval for multi-hop queries ---
    # Emulates iterative search deterministically:
    # 1. Take top-N from first pass
    # 2. Extract bridge terms (capitalized entities, rare shared tokens)
    # 3. Re-score all blocks using bridge terms
    # 4. Merge new hits into results
    if query_type == "multi-hop" and results:
        results.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)
        hop1_top = results[:10]

        # Extract bridge terms: capitalized entities from top-10 that aren't in query
        query_lower_set = set(re.findall(r"[a-z]+", query.lower()))
        bridge_terms: Counter[str] = Counter()
        for r in hop1_top:
            excerpt = r.get("excerpt", "")
            # Capitalized entities
            for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", excerpt):
                term = m.group(1).lower()
                if term not in query_lower_set and term not in _STOPWORDS:
                    bridge_terms[term] += 1
            # Rare content tokens (appear in 2+ of top-10)
            for tok in tokenize(excerpt):
                if tok not in set(query_tokens) and len(tok) > 3:
                    bridge_terms[tok] = cast(int, bridge_terms[tok] + 0.5)

        # Keep bridge terms that appear in 2+ top-10 results
        bridge_tokens = [t for t, c in bridge_terms.most_common(12) if c >= 2]

        if bridge_tokens:
            # Pre-compute IDF for bridge terms
            _bridge_idf = {}
            for bt in bridge_tokens:
                _bridge_idf[bt] = math.log((N - df.get(bt, 0) + 0.5) / (df.get(bt, 0) + 0.5) + 1)
            # Second retrieval pass using bridge terms
            existing_ids = {r["_id"] for r in results}
            for i, block in enumerate(all_blocks):
                bid = block.get("_id", "?")
                if bid in existing_ids:
                    continue  # already in results

                ft = doc_field_tokens[i]
                flat = doc_flat_tokens[i]
                if not flat:
                    continue

                weighted_tf_br, wdl = compute_weighted_tf(ft, _fw)
                bridge_score = bm25f_score_terms(
                    bridge_tokens,
                    weighted_tf_br,
                    wdl,
                    _bridge_idf,
                    avg_wdl,
                )

                if bridge_score > 0:
                    # Require original query overlap — bridge-only hits with
                    # zero original query overlap are likely noise
                    orig_overlap = sum(1 for qt in query_tokens if qt in weighted_tf_br)
                    if orig_overlap > 0:
                        tags_str = normalise_tags(block.get("Tags", ""))
                        result = {
                            "_id": bid,
                            "type": get_block_type(bid),
                            "score": round(bridge_score * BRIDGE_SCORE_WEIGHT, 4),
                            "excerpt": get_excerpt(block),
                            "speaker": _parse_speaker_from_tags(tags_str),
                            "tags": tags_str,
                            "file": block.get("_source_file", "?"),
                            "line": block.get("_line", 0),
                            **_filter_view(block),
                            "via_chain": True,
                        }
                        if block.get("DiaID"):
                            result["DiaID"] = block["DiaID"]
                        results.append(result)

            _log.info(
                "chain_of_retrieval",
                bridge_terms=bridge_tokens[:5],
                new_hits=sum(1 for r in results if r.get("via_chain")),
            )

    # --- Temporal hard filter (#13) ---
    # For temporal queries, resolve date range from the query and exclude
    # blocks whose Date falls outside the range. Undated blocks pass through.
    if temporal_hard_filter_enabled and query_type == "temporal" and results:
        t_start, t_end = resolve_time_reference(query, reference_date=_scoring_instant)
        if t_start is not None or t_end is not None:
            pre_count = len(results)
            filtered = apply_temporal_filter(results, t_start, t_end)
            if filtered:
                results = filtered
            else:
                # A block is dated by when it was RECORDED; the event it mentions ("last month") is often
                # earlier. A window that removes every candidate would turn an answerable question into
                # "no record", so keep the unfiltered ranking instead.
                _log.info("temporal_hard_filter_empty_fallback", start=str(t_start), end=str(t_end), pre=pre_count)
            _log.info("temporal_hard_filter", start=str(t_start), end=str(t_end), pre=pre_count, post=len(results))

    _stage_counts["temporal_filtered"] = len(results)
    # Apply per-namespace floors after the score-producing legs and before the
    # wide candidate cut. This keeps numeric/none/inherit-global declarations
    # effective on scan and indexed backends alike.
    results = filter_search_hits(results, _get_config(workspace))

    # Sort by score descending
    results.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)

    # --- v7: Two-stage pipeline — wide BM25 retrieve -> dedup -> rerank -> top-k ---
    # Stage 1: Take wide candidate set (retrieve_wide_k)
    wide_k = max(retrieve_wide_k, limit)  # never retrieve fewer than final limit
    # Dead-status hits do not count against the window (see _live_aware_window).
    wide_candidates = _live_aware_window(results, wide_k)

    # Deduplicate by (file, line) stable key — prevents near-duplicate slots
    seen_keys = set()
    seen_dia: list = []  # (DiaID, prefix) keys of a DiaID that is not text: a list does not hash, so compare by ==
    deduped = []
    for r in wide_candidates:
        # Primary dedup: file+line
        stable_key = (r.get("file", ""), r.get("line", 0))
        if stable_key != ("", 0) and stable_key in seen_keys:
            continue
        if stable_key != ("", 0):
            seen_keys.add(stable_key)

        # Secondary dedup: (DiaID, id_prefix), so one FACT and one DIA can coexist for a dialog turn.
        dia = r.get("DiaID", "")
        if dia:
            rid = r.get("_id", "")
            prefix = "FACT" if rid.startswith("FACT-") else "DIA" if rid.startswith("DIA-") else rid[:4]
            dia_key = (dia, prefix)
            if dia_key in (seen_keys if isinstance(dia, str) else seen_dia):
                continue
            (seen_keys.add if isinstance(dia, str) else seen_dia.append)(dia_key)

        deduped.append(r)

    # Stage 1.5: Chunk dedup — merge overlapping chunk results by base block ID
    if _chunk_overlap > 0:
        deduped = deduplicate_chunks(deduped)

    _stage_counts["wide_candidates"] = len(wide_candidates)
    _stage_counts["deduped"] = len(deduped)

    # Stage 2: Deterministic rerank (v7) — cap candidates to prevent latency (#9)
    if rerank and len(deduped) > limit:
        rerank_cap = min(len(deduped), MAX_RERANK_CANDIDATES)
        deduped = rerank_hits(query, _live_aware_window(deduped, rerank_cap), debug=rerank_debug)

    # Stage 2.5: Optional cross-encoder neural reranking — capped (#9)
    if ce_config.get("enabled", False):
        try:
            from .cross_encoder_reranker import CrossEncoderReranker, ce_model_args

            if CrossEncoderReranker.is_available():
                ce = CrossEncoderReranker(**ce_model_args(ce_config))
                ce_cap = min(len(deduped), MAX_RERANK_CANDIDATES)
                ce_input = _live_aware_window(deduped, ce_cap)
                for r in ce_input:
                    if "content" not in r:
                        r["content"] = r.get("excerpt", "")
                # The reranker returns only its own top-k, so a dead-status
                # candidate it keeps on top would take a live replacement's
                # slot before the later demotion could see it. Ask for one
                # extra slot per dead candidate (bounded by the pool), demote,
                # then cut back to the historical size. With no dead candidate
                # the request and the result are exactly the historical ones.
                ce_top_k = ce_config.get("top_k", limit)
                ce_dead = sum(1 for r in ce_input if _is_replaced(r))
                ce_request = min(len(ce_input), ce_top_k + ce_dead) if ce_dead else ce_top_k
                deduped = ce.rerank(
                    query,
                    ce_input,
                    top_k=ce_request,
                    blend_weight=ce_config.get("blend_weight", 0.6),
                )
                if ce_dead:
                    deduped = _rank_replaced_below_live(deduped)[:ce_top_k]
                _log.info("cross_encoder_rerank", candidates=len(ce_input), blend_weight=ce_config.get("blend_weight", 0.6))
                # #429: Record hard negatives — blocks BM25 liked but CE rejected
                try:
                    record_hard_negatives(workspace, _noted_query, deduped)
                except Exception as hn_exc:
                    _log.debug("hard_negative_recording_failed", error=str(hn_exc))
        except ImportError:
            _log.debug("cross_encoder_import_failed", hint="cross_encoder_reranker not installed")
        except Exception as e:
            _log.warning("cross_encoder_unavailable", error=str(e))

    # Stage 2.6: Hard negative penalty — demote blocks flagged as misleading
    # Pinned to the run's scoring instant, not the wall clock: this set
    # demotes scores, so a clock here would make the same attested run
    # return a different answer on a different day.
    hard_neg_ids = get_hard_negative_ids(workspace, scoring_instant=_scoring_instant)
    if hard_neg_ids and deduped:
        for r in deduped:
            if r.get("_id") in hard_neg_ids:
                r["score"] = round(r["score"] * HARD_NEGATIVE_PENALTY, 4)
                r["_hard_negative"] = True

    _stage_counts["reranked"] = len(deduped)
    _stage_counts["hard_neg_penalized"] = sum(1 for r in deduped if r.get("_hard_negative"))

    recall_cfg = _get_config(workspace).get("recall", {})

    # Stage 2.65: Validity gate — deterministic corroboration/status/
    # contradiction/staleness composite (Phase 2, flag-gated, default off).
    # Runs after cross-encoder blending (2.5) so it demotes the final
    # blended score, and before the 2.8/2.9 re-sort + knee cutoff so
    # demotion actually moves blocks below the knee. A complete no-op
    # (no annotation, no DB reads) when disabled.
    if not _skip_validity:
        apply_validity_gate(deduped, workspace, recall_cfg, scoring_instant=_scoring_instant)
    _stage_counts["validity_demoted"] = sum(1 for r in deduped if r.get("_validity_demoted"))

    # Stage 2.7: Optional LLM-based reranking — config-gated, stdlib only
    if recall_cfg.get("llm_rerank", False) and _sealed:
        _log.info("llm_rerank_left_out", reason="sealed_files")
    elif recall_cfg.get("llm_rerank", False) and deduped:
        # llm_rerank_url (full endpoint) wins; else the shared resolver:
        # recall.ollama_url > OLLAMA_HOST env > http://localhost:11434.
        from .ollama_host import ollama_base_url

        llm_url = recall_cfg.get("llm_rerank_url") or (ollama_base_url(recall_cfg) + "/api/generate")
        llm_model = recall_cfg.get("llm_rerank_model", "qwen3-coder:30b")
        llm_weight = config_number(recall_cfg, "llm_rerank_weight", 0.3)
        llm_cap = min(len(deduped), limit * 2)
        try:
            deduped[:llm_cap] = llm_rerank(
                query,
                deduped[:llm_cap],
                url=llm_url,
                model=llm_model,
                weight=llm_weight,
                workspace=workspace,
            )
        except DailyTokenCapExceeded as exc:
            # The day's model-call token cap is spent, so this rerank is
            # refused rather than made. Recall itself does not depend on it:
            # the deterministic order stands, unmodified. Logged at ERROR
            # (not the usual warning) because a refused paid call is an
            # operator decision taking effect, not a transient failure --
            # `mm usage` shows the same ceiling.
            _log.error("llm_rerank_refused_daily_token_cap", detail=str(exc))

    # Stage 2.8: Co-retrieval graph propagation — boost co-occurring blocks
    if deduped:
        initial = {r["_id"]: r["score"] for r in deduped if r.get("_id")}
        propagated = propagate_scores(workspace, initial)
        for r in deduped:
            rid = r.get("_id")
            if rid and rid in propagated and propagated[rid] > r["score"]:
                r["score"] = round(propagated[rid], 4)
                r["_co_retrieval_boost"] = True

    # Re-sort after propagation + hard negative adjustment
    deduped.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)

    # Stage 2.9: Knee score cutoff — adaptive truncation before context packing
    if recall_cfg.get("knee_cutoff", True) and deduped:
        min_sc = config_number(recall_cfg, "min_score", 0.0)
        deduped = _knee_cutoff_live_aware(deduped, min_results=min(3, limit), min_score=min_sc)

    # Superseded/revoked hits are re-scored below every live hit BEFORE the
    # limit cut: the funnel's own demotion runs on a list this leg has already
    # narrowed, so a replacement cut here never reaches it. Returns the same
    # list when no hit needs demoting.
    deduped = _rank_replaced_below_live(deduped)
    # Supersession by link, from the blocks this call already parsed and
    # admitted (no second corpus read): a block a readable, admitted, live
    # block supersedes gets the head of its chain directly above it.
    deduped = _scan_supersession(deduped, all_blocks)

    _stage_counts["knee_cutoff"] = len(deduped)

    # Stage 2.10: 4-layer dedup filter — opt-in (cosine layer can eliminate
    # status-distinct blocks that share wording; leaving it off by default
    # preserves backward-compatible recall semantics for alpha callers).
    dedup_cfg = recall_cfg.get("dedup")
    if isinstance(dedup_cfg, dict) and dedup_cfg.get("enabled", False):
        try:
            from .dedup import DedupConfig, deduplicate_results

            dc = DedupConfig(dedup_cfg)
            pre_dedup = len(deduped)
            unfiltered = not RecallConditions(since, until, lifecycle, event_id, min_maturity).filtered
            deduped = deduplicate_results(deduped, config=dc, capped=unfiltered)
            _stage_counts["dedup_filter"] = pre_dedup - len(deduped)
        except Exception as e:
            _log.warning("dedup_filter_failed", error=str(e))

    top = deduped[:limit]
    _stage_counts["final"] = len(top)

    # Stage 3: Context packing — augment top-K with adjacency/diversity/rescue
    top = context_pack(query, top, all_blocks, deduped, limit)

    # Stage 3.1: Feedback-quality credit — deterministic four-component
    # per-hit annotation (Group I, flag-gated, default off). Runs on the
    # final packed list; log_retrieval persists it for diagnostics.
    feedback_quality_credit(top, workspace, recall_cfg)
    _stage_counts["feedback_credited"] = sum(1 for r in top if "feedback_credit" in r)

    # Stage 3.2: Recall-sufficiency score (Group I item 2) — ONE [0,1]
    # float per query: effective credited-hit mass vs INTENT_DEMAND for
    # the routed class. Rides Stage 3.1's flag (credit presence IS the
    # gate); `recall.feedback_credit.sufficiency: false` opts out.
    fc_cfg = recall_cfg.get("feedback_credit")
    if isinstance(fc_cfg, dict) and fc_cfg.get("sufficiency", True):
        _suff = recall_sufficiency(top, _intent_type)
        if _suff is not None:
            _stage_counts["sufficiency"] = _suff["score"]
            _stage_counts["sufficiency_effective_hits"] = _suff["effective_hits"]
            _stage_counts["sufficiency_demand"] = _suff["demand"]

    # --- A-MEM: record access and evolve keywords for returned blocks ---
    if meta_mgr and top:
        try:
            returned_ids = [r["_id"] for r in top]
            # The instant THIS function already resolved at its clock
            # boundary, threaded through rather than re-read. ``record_access``
            # refuses to invent one (a second clock read after ranking, inside
            # the deterministic core, is exactly what the clock sentinel
            # catches), so without this pass-through ``last_accessed`` was
            # never written and the consolidation planner's recency half was
            # inert. ``_scoring_moment`` is already ``as_utc_datetime`` of the
            # resolved instant — no new read, no new resolution.
            meta_mgr.record_access(returned_ids, query=_noted_query, now=_scoring_moment)
            for r in top if _noted_query else []:
                meta_mgr.evolve_keywords(r["_id"], query_tokens, r.get("excerpt", ""))
        except Exception as e:
            _log.warning("amem_access_record_failed", error=str(e))

    # --- Optional LLM extraction enrichment (config-gated) ---
    if _HAS_LLM_EXTRACTOR and top and not _sealed:
        try:
            top = _llm_enrich_results(top, workspace=workspace)
        except DailyTokenCapExceeded as e:
            # Same contract as the rerank stage above: refused, not failed,
            # and said so at ERROR. Enrichment only adds metadata, so nothing
            # is truncated.
            _log.error("llm_enrichment_refused_daily_token_cap", detail=str(e))
        except Exception as e:
            # Unrelated failure keeps the documented fallback, unchanged.
            _log.warning("llm_enrichment_failed", error=str(e))

    _log.info(
        "query_complete",
        query=query,
        query_type=query_type,
        blocks_searched=N,
        wide_k=wide_k,
        reranked=rerank,
        results=len(top),
        top_score=top[0]["score"] if top else 0,
    )
    metrics.inc("recall_queries")
    metrics.inc("recall_results", len(top))

    # --- Retrieval logging (fire-and-forget) ---
    try:
        from .compliance.door_screen import kept_question

        log_retrieval(
            workspace,
            _noted_query,
            top,
            intent_type=_intent_type,
            stage_counts=_stage_counts,
            kept=kept_question(workspace, _noted_query, _get_config(workspace)),
        )
    except Exception as exc:
        _log.debug("retrieval_log_skipped", error=str(exc))

    # --- Adaptive intent feedback (#470) ---
    if _HAS_INTENT_ROUTER and _intent_type:
        try:
            avg_sc = sum(r["score"] for r in top) / len(top) if top else 0.0
            _get_intent_router().record_feedback(
                query=query,
                intent=_intent_type,
                result_count=len(top),
                avg_score=avg_sc,
            )
        except Exception as exc:
            _log.debug("intent_feedback_skipped", error=str(exc))

    top = _apply_post_filters(
        top,
        since=since,
        until=until,
        lifecycle=lifecycle,
        event_id=event_id,
        min_maturity=min_maturity,
        limit=limit,
        workspace=workspace,
        as_of=as_of,
        guardrail_context=_guardrail_ctx,
        guardrail_policy=_guardrail_policy,
        admission_allow=_admission_allow,
    )
    return _project_recall_carrier(top, top, degraded=_degraded_marker, execution_backend="bm25")


#: Every direct ``recall.backend`` value this loader has a case for. Values
#: delegated to a selected block-store backend are listed separately below so
#: the warning names the actual route rather than a guessed fallback.
# ``bm25`` is the name ``mind-mem-init`` writes for the built-in BM25 scan (the
#: same route as ``scan``); it must not be reported as unknown on every recall.
_KNOWN_RECALL_BACKENDS = frozenset({"scan", "bm25", "tfidf", "sqlite", "vector"})
# PostgreSQL's source-of-record backend owns a hybrid BM25/pgvector path.  It
# is selected after the explicit sqlite/vector cases below, so it is not a
# direct loader return value but is still a valid requested backend there.
_POSTGRES_DELEGATED_RECALL_BACKENDS = frozenset({"hybrid"})


def _load_backend(workspace: str) -> str | RecallBackend | None:
    """Load recall backend from config. Falls back to BM25 scan.

    Supported backends:
        "scan" / "tfidf" — in-memory BM25 scan (default, O(corpus))
        "sqlite"          — SQLite FTS5 index (O(log N))
        "vector"          — vector embedding backend (requires recall_vector)

    Backend resolution order:

    1. An explicit ``recall.backend`` of ``sqlite`` / ``vector`` always
       wins (a user who opted into a recall index for a PG workspace —
       e.g. via ``mm doctor --rebuild-cache`` — keeps that path).
    2. Otherwise, when ``block_store.backend == "postgres"`` the blocks of
       record live in Postgres, not the local Markdown corpus, so recall
       must query the store. Return a :class:`PostgresRecallBackend` that
       delegates to ``PostgresBlockStore.hybrid_search``. Without this a
       PG user's blocks are invisible to ``recall`` (audit bug 1).
    3. Otherwise fall through to the built-in BM25 Markdown scan.
    """
    cfg = _get_config(workspace)
    recall_backend: str | None = None
    if isinstance(cfg, dict):
        recall_cfg = cfg.get("recall", {})
        # Defensive: an old or hand-edited mind-mem.json can have
        # `recall` as a string / list / null.  Treat anything non-dict
        # as "no recall config" — but still honour a postgres block_store
        # below so a PG workspace with a malformed recall section is not
        # silently downgraded to the (empty) Markdown scan.
        if not isinstance(recall_cfg, dict):
            _log.warning("recall_config_not_dict", got_type=type(recall_cfg).__name__)
        else:
            unknown = set(recall_cfg.keys()) - _VALID_RECALL_KEYS
            if unknown:
                _log.warning("unknown_recall_config_keys", keys=sorted(unknown))
            recall_backend = recall_cfg.get("backend", "scan")
            # Defer this diagnostic until the block-store route is known.
            # ``hybrid`` is delegated to PostgreSQL below; warning here would
            # falsely claim a BM25 scan even though the loader returns a
            # PostgresRecallBackend.
            if recall_backend == "sqlite":
                from .sqlite_index import _in_index_fallback

                if not _in_index_fallback(workspace):
                    return "sqlite"
            if recall_backend == "vector":
                try:
                    from .recall_vector import VectorBackend

                    return VectorBackend(recall_cfg)
                except ImportError:
                    _log.warning("vector_backend_unavailable", hint="recall_vector not installed, falling back to BM25 scan")
                    return None

    # No explicit sqlite/vector recall backend selected. If the block
    # store is a non-Markdown backend (postgres), route recall through it
    # so the store's blocks are visible. Markdown / encrypted backends
    # keep the default BM25 Markdown scan (None) — the zero-config path is
    # byte-for-byte unchanged.
    try:
        # Preserve a captured empty dict. ``cfg or None`` would discard a valid snapshot and make
        # this selector reread the mutable workspace file, allowing a backend/corpus switch mid-run.
        block_backend = _backend_name(workspace, cfg)
    except Exception as exc:  # pragma: no cover — config read is best-effort
        _log.debug("block_store_backend_probe_failed", error=str(exc))
        block_backend = "markdown"
    if block_backend == "postgres":
        if (
            isinstance(recall_backend, str)
            and recall_backend not in _KNOWN_RECALL_BACKENDS
            and recall_backend not in _POSTGRES_DELEGATED_RECALL_BACKENDS
        ):
            _log.warning(
                "unknown_recall_backend",
                backend=recall_backend,
                known=sorted(_KNOWN_RECALL_BACKENDS | _POSTGRES_DELEGATED_RECALL_BACKENDS),
                selected_backend="postgres",
                fallback="postgres",
            )
        return PostgresRecallBackend(workspace, config=cfg)

    if isinstance(recall_backend, str) and recall_backend not in _KNOWN_RECALL_BACKENDS:
        _log.warning("unknown_recall_backend", backend=recall_backend, known=sorted(_KNOWN_RECALL_BACKENDS), fallback="bm25_scan")

    return None  # use built-in BM25 scan


# ---------------------------------------------------------------------------
# Prefetch Context — anticipatory pre-assembly for proactive memory
# ---------------------------------------------------------------------------


@one_search()
def prefetch_context(
    workspace: str,
    recent_signals: list[str],
    limit: int = 5,
    *,
    scoring_instant: date | str | None = None,
    agent_id: str | None = None,
) -> list[dict]:
    """Given recent conversation signals (entity mentions, topic keywords),
    pre-fetch memory blocks likely to be needed next.

    Uses intent routing + category summaries to anticipate needs.
    Returns pre-ranked blocks ready for context injection.

    Args:
        workspace: Workspace root path.
        recent_signals: List of recent entity mentions, topic keywords, or
            short phrases from the conversation that hint at upcoming needs.
        limit: Maximum number of blocks to return.
        scoring_instant: The UTC date every pass here scores against,
            resolved ONCE and threaded into all of them.

            This function is N+1 recalls — one per signal, fanned out over a
            thread pool, plus a category pass — and each one used to resolve
            its own "today". A prefetch running across a UTC midnight
            therefore fused rankings from two different days into one answer,
            and the attestation its caller derives afterwards could name a
            third. One instant for the whole assembly makes the merged result
            a function of (corpus, config, instant) like every other served
            ranking, and lets the caller bind the value it actually used.

    Returns:
        Deduplicated list of blocks ranked by relevance to the signals.
    """
    if not recent_signals:
        return []

    instant = resolve_scoring_instant(scoring_instant)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .request_context import bind_current

    # Strip and filter empty signals upfront
    signals = [s.strip() for s in recent_signals if s.strip()]
    if not signals:
        return []

    seen_ids: set[str] = set()
    results: list[dict] = []

    # 1. Parallel recall for each signal (#477 — avoid N+1 serial calls)
    def _recall_signal(sig: str) -> list[dict]:
        try:
            return recall(
                workspace,
                sig,
                limit=limit,
                rerank=True,
                scoring_instant=instant,
                agent_id=agent_id,
            )
        except RecursionError:
            raise  # structural cycle — never swallow silently
        except Exception as e:
            pass_refusal(e)
            _log.warning("prefetch_recall_failed", signal=sig, error=str(e))
            return []

    # Preserve signal order: collect results by index, then flatten in order
    ordered_hits: list[list[dict]] = [[] for _ in signals]
    # One store opens the sealed files of all signals, one after the other: each thread would derive the key again.
    one_store = encryption_selected(_backend_name(workspace, _get_config(workspace)))
    for idx, sig in enumerate(signals if one_store else ()):
        ordered_hits[idx] = _recall_signal(sig)
    if not one_store:
        with ThreadPoolExecutor(max_workers=min(len(signals), 4)) as executor:
            # ``bind_current`` and not ``_recall_signal`` directly: a ThreadPoolExecutor worker starts
            # with a FRESH context, so a worker submitted bare would read live config while the request
            # that spawned it is bound — N+1 signal recalls each ranking under whatever is on disk when
            # its thread happens to run, under a row claiming the captured snapshot. Re-binding inside
            # the worker also means the parent's receipt counts the worker's reads, so a fan-out that
            # ignored the context cannot be reported as proven.
            futures = {executor.submit(bind_current(_recall_signal), sig): idx for idx, sig in enumerate(signals)}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    ordered_hits[idx] = future.result()
                except RecursionError:
                    # A structural recursion in a worker must surface loudly,
                    # exactly as in the synchronous multi-hop path. Propagate
                    # it (the executor context-exit joins the other workers)
                    # rather than letting it be masked as an empty prefetch.
                    raise
                except Exception as e:  # noqa: BLE001 — one bad signal must not sink prefetch
                    pass_refusal(e)
                    _log.warning("prefetch_future_failed", error=str(e))
                    ordered_hits[idx] = []

    # Audit R-11: reserve slots for category-aware hits before
    # flushing per-signal hits into ``results``. The previous order
    # filled ``results`` up to ``limit`` from signal recall alone, so
    # the category-aware boost in step 2 ran but its hits were
    # silently truncated at ``results[:limit]`` and never reached the
    # caller. We compute a per-bucket budget and cap signal hits at
    # the reserved share, leaving room for category hits to land
    # before the final trim.
    _CATEGORY_RESERVE_FRACTION = 0.3  # ~30% of the limit reserved
    category_reserve = max(0, min(limit - 1, int(round(limit * _CATEGORY_RESERVE_FRACTION))))
    signal_budget = max(1, limit - category_reserve)

    for hits in ordered_hits:
        for block in hits:
            bid = block.get("_id", "")
            if bid and bid not in seen_ids:
                seen_ids.add(bid)
                results.append(block)
                if len(results) >= signal_budget:
                    break
        if len(results) >= signal_budget:
            break

    # 2. Category-aware boost: if category distiller is available,
    #    pull in category context blocks that match the signals.
    #    Up to ``category_reserve`` slots are reserved for this path
    #    so category hits can compete with signal hits.
    try:
        from .category_distiller import CategoryDistiller

        distiller = CategoryDistiller()
        combined_query = " ".join(signals)
        relevant_cats = distiller.get_categories_for_query(combined_query)
        if relevant_cats and category_reserve > 0:
            cat_query = " ".join(relevant_cats[:3])
            try:
                cat_hits = recall(
                    workspace,
                    cat_query,
                    limit=category_reserve,
                    rerank=True,
                    scoring_instant=instant,
                    agent_id=agent_id,
                )
                added = 0
                for block in cat_hits:
                    if added >= category_reserve:
                        break
                    bid = block.get("_id", "")
                    if bid and bid not in seen_ids:
                        seen_ids.add(bid)
                        results.append(block)
                        added += 1
            except RecursionError:
                raise  # structural cycle — never swallow silently
            except Exception as e:
                pass_refusal(e)
                _log.warning("prefetch_category_recall_failed", error=str(e))
    except ImportError:
        _log.debug("category_distiller_unavailable", hint="prefetch categories skipped")

    # 3. Trim to limit and return
    return results[:limit]


def main():
    parser = argparse.ArgumentParser(description="mind-mem Recall Engine (BM25 + Graph)")
    parser.add_argument("--query", "-q", required=True, help="Search query")
    parser.add_argument(
        "--workspace",
        "-w",
        default=None,
        help="Workspace path (default: $MIND_MEM_WORKSPACE > nearest mind-mem.json upward > cwd)",
    )
    parser.add_argument("--limit", "-l", type=int, default=10, help="Max results")
    parser.add_argument("--active-only", action="store_true", help="Only search active blocks")
    parser.add_argument("--graph", action="store_true", help="Enable graph-based neighbor boosting")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--retrieve-wide-k", type=int, default=200, help="Candidates to retrieve before reranking (default 200)")
    parser.add_argument("--no-rerank", action="store_true", help="Disable v7 deterministic reranking (use pure BM25)")
    parser.add_argument("--rerank-debug", action="store_true", help="Show reranker feature breakdowns in JSON output")
    parser.add_argument(
        "--backend",
        choices=["scan", "sqlite", "auto"],
        default="auto",
        help="Recall backend: scan (O(corpus)), sqlite (O(log N)), auto (config)",
    )
    args = parser.parse_args()

    # Resolve workspace: --workspace > $MIND_MEM_WORKSPACE > nearest
    # mind-mem.json upward from cwd > cwd. (#recall-workspace-default — the
    # recall CLI was the one component that never honoured the env var or
    # discovered the workspace, unlike mm_cli / mcp / api.)
    from ._recall_workspace import resolve_workspace
    from .storage.corpus_files import cli_door

    with cli_door(lambda: resolve_workspace(args.workspace)):  # a refused start: ERROR, the cause and the workspace on stderr, exit 1
        workspace = resolve_workspace(args.workspace)
        # The CLI is a door: what it prints is served to whoever ran it, so it owes the same proof every other door owes.
        # The scope is claimed for the whole retrieval below because the sqlite
        # branch can fall back into the serving entry from underneath (a missing
        # FTS database sends ``query_index`` there), and a fallback leg is not a
        # serve — recording it would put a candidate set nobody was handed into the
        # ledger the outcome join reads.
        #
        # The record is then derived ONCE, after the branch, over whichever
        # backend actually answered. Deriving it inside a branch would leave the
        # other two backends serving unrecorded, which is precisely the shape of
        # the defect this closes. Imported here rather than at module scope: the
        # serving entry re-exports this module, and the write-side ledger it
        # reaches must stay out of the scoring path's import closure
        # (``tests/test_recall_attestation_v2.py`` fails the build on that edge).
        from .recall import attest_and_record, capture_policy_snapshot, serving_scope
        from .request_context import RequestContext, bind_request_context

        _snap_config, _snap_hash, _snap_anchor = capture_policy_snapshot(workspace)
        _request_context = RequestContext(
            workspace=workspace,
            config=_snap_config if isinstance(_snap_config, dict) else {},
            config_hash=_snap_hash,
            index_anchor=_snap_anchor,
        )

        with bind_request_context(_request_context), serving_scope(), one_search(workspace):
            # Resolve backend: CLI flag > config > default scan
            backend = args.backend
            if backend == "auto":
                cfg_backend = _load_backend(workspace)
                if cfg_backend == "sqlite":
                    backend = "sqlite"
                elif cfg_backend is not None and isinstance(cfg_backend, RecallBackend):
                    # Vector or other custom backend
                    try:
                        results = cfg_backend.search(workspace, args.query, args.limit, args.active_only)
                    except (OSError, ValueError, TypeError) as e:
                        print(f"recall: backend error ({e}), falling back to scan", file=sys.stderr)
                        backend = "scan"
                    else:
                        backend = None  # already have results
                else:
                    backend = "scan"

            ranking = {"retrieve_wide_k": args.retrieve_wide_k, "rerank": not args.no_rerank, "rerank_debug": args.rerank_debug}
            if backend == "sqlite":
                from .sqlite_index import query_index

                results = query_index(
                    workspace, args.query, limit=args.limit, active_only=args.active_only, graph_boost=args.graph, **ranking
                )
            elif backend == "scan":
                results = recall(workspace, args.query, args.limit, args.active_only, args.graph, **ranking)
            if backend != "scan":  # rows of an index or a custom backend: ``recall()`` did not check them
                from .search_exits import current_rows

                results = current_rows(results, workspace, active_only=args.active_only)

        # Reuse the pre-retrieval coordinates; no post-ranking workspace reread can create a mixed row.
        from .mcp.infra.constants import MCP_SCHEMA_VERSION
        from .prefetch import anticipation_generation_identity

        _snap_generation = anticipation_generation_identity(_snap_config, str(MCP_SCHEMA_VERSION)) if _snap_config is not None else None
        attest_and_record(
            workspace,
            args.query,
            results,
            # ``scan`` and ``sqlite`` are the lexical engines — neither runs a dense
            # leg — so reporting the config's vector flags for them would mark a leg
            # degraded that this run never requested. A configured custom backend
            # (the vector one) is the case where those flags ARE the run's own.
            backend="bm25" if backend in ("scan", "sqlite") else "auto",
            config=_snap_config,
            config_hash=_snap_hash,
            index_anchor=_snap_anchor,
            # Derived from the captured config, like every other door that holds a snapshot. This site
            # used to pass the NOT_BOUND literal while ALSO passing config_hash above, which is the
            # incoherence an independent control caught on the axis door: a recorded row carrying a
            # bound hash beside an unbound generation. NOT_BOUND stays correct only for a door that
            # captures nothing. ``None`` means "not derivable for this config" and the recorder turns it
            # into an explicit unproven reference rather than a silent v1 downgrade.
            generation=_snap_generation,
        )

        if args.json:
            print(json.dumps(results, indent=2))
        else:
            if not results:
                # Distinguish "0 because wrong/empty/missing store" from a genuine
                # "0 of N matched" by probing the RESOLVED workspace's block count.
                # A populated store with a real miss keeps the quiet stdout line;
                # an empty/unconfigured store warns LOUDLY to stderr (path + fix).
                from ._recall_workspace import empty_workspace_warning, probe_block_count

                health = probe_block_count(workspace)
                if health.probe_error is not None:
                    print(
                        f"recall: note — could not verify workspace block count ({health.probe_error})",
                        file=sys.stderr,
                    )
                elif health.is_empty_or_unbuilt:
                    print(empty_workspace_warning(health), file=sys.stderr)
                print("No results found.")
            else:
                for r in results:
                    graph_tag = " [graph]" if r.get("via_graph") else ""
                    rerank_tag = ""
                    if args.rerank_debug and "_rerank_features" in r:
                        feats = r["_rerank_features"]
                        rerank_tag = (
                            f" [rerank: ent={feats['entity_overlap']:.2f}"
                            f" time={feats['time_overlap']:.2f}"
                            f" bi={feats['bigram_bonus']:.2f}"
                            f" rec={feats['recency_bonus']:.2f}"
                            f" spk={feats['speaker_bonus']:.2f}]"
                        )
                    print(f"[{r['score']:.3f}] {r['_id']} ({r['type']}{graph_tag}) — {r['excerpt'][:80]}{rerank_tag}")
                    print(f"        {r['file']}:{r['line']}")


if __name__ == "__main__":
    main()
