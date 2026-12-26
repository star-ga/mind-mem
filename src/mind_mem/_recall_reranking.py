"""Recall engine reranking — deterministic feature-based re-scoring of BM25 hits."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from . import outbound_http
from ._recall_constants import MONTH_TOKEN_SET
from ._recall_scoring import (
    _category_match_boost,
    _date_proximity_score,
    _detect_negation,
    _extract_bigram_phrases,
    _extract_entities,
    _extract_speaker_names,
    _negation_penalty,
)
from .data_marking import DATA_PREAMBLE, mark, strip_markers
from .observability import get_logger

_log = get_logger("reranking")

__all__ = ["rerank_hits", "llm_rerank"]


# ---------------------------------------------------------------------------
# v7: Deterministic Reranker — wider retrieve + feature-based re-scoring
# ---------------------------------------------------------------------------

# Regex for detecting time-intent in queries
_TIME_INTENT_RE = re.compile(
    r"\b(what month|what day|when|what date|what year|what week|how long ago"
    r"|which month|which year|which day|what time"
    r"|as mentioned on|mentioned on|on\s+(?:january|february|march|april|may|june"
    r"|july|august|september|october|november|december)"
    r"|on\s+\d{1,2}(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june"
    r"|july|august|september|october|november|december)"
    r"|in\s+(?:january|february|march|april|may|june|july|august|september"
    r"|october|november|december)\s+\d{4}"
    r"|on\s+\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)

_DAY_TOKENS = frozenset(
    {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
    }
)
_TEMPORAL_CONTENT_TOKENS = (
    MONTH_TOKEN_SET
    | _DAY_TOKENS
    | frozenset(
        {
            "yesterday",
            "tomorrow",
            "tonight",
            "weekend",
            "spring",
            "summer",
            "fall",
            "winter",
            "autumn",
            "holiday",
            "birthday",
            "anniversary",
            "christmas",
            "planned",
            "planning",
            "going",
            "trip",
            "visit",
            "travel",
            "vacation",
        }
    )
)

# Reranker feature weights (tuned for dialogue-retrieval coverage)
# Reduced speaker dominance (was 0.40), increased entity/phrase overlap
# to avoid "right speaker, wrong topic" over-preference.
_RERANK_W_ENTITY = 0.30
_RERANK_W_TIME = 0.15
_RERANK_W_BIGRAM = 0.15
_RERANK_W_RECENCY = 0.10
_RERANK_W_SPEAKER = 0.25
_RERANK_W_SPEAKER_MISMATCH = -0.10


def rerank_hits(
    query: str,
    hits: list[dict],
    debug: bool = False,
) -> list[dict]:
    """Deterministic reranker: rescores BM25 hits with entity/time/phrase/recency/speaker features.

    Each feature is in [0,1]. Final score = bm25_score + weighted sum of features.
    The top-1 BM25 hit is always preserved in the final set (anchor rule).

    Args:
        query: The original search query.
        hits: BM25-scored results (must have 'score', 'excerpt', 'speaker', optionally 'DiaID').
        debug: If True, attach '_rerank_features' dict to each hit.

    Returns:
        Hits with updated scores, sorted descending.
    """
    if not hits:
        return hits

    # Preserve BM25 top-1 anchor
    bm25_top1_id = hits[0]["_id"] if hits else None

    # --- Extract query signals ---
    q_entities = _extract_entities(query)
    q_phrases = _extract_bigram_phrases(query)
    q_lower = query.lower()
    has_time_intent = bool(_TIME_INTENT_RE.search(q_lower))
    q_mentioned_speakers = _extract_speaker_names(query, hits)
    has_neg, negated_terms = _detect_negation(query)

    # Plan-related boosting: if query mentions plan/going/trip, boost those verbs
    plan_intent = bool(re.search(r"\b(plan|going|trip|visit|travel|vacation)\b", q_lower))

    # Find max DiaID for recency normalization
    max_dia = 0
    for h in hits:
        dia = h.get("DiaID", "")
        if dia:
            try:
                # DiaID format varies: could be numeric or "D123" etc.
                dia_num = int(re.sub(r"[^0-9]", "", dia) or "0")
                max_dia = max(max_dia, dia_num)
            except (ValueError, TypeError):
                pass
    if max_dia == 0:
        # Fallback: use position in list
        max_dia = len(hits)

    for idx, h in enumerate(hits):
        bm25_score = h["score"]
        excerpt = h.get("excerpt", "")
        excerpt_lower = excerpt.lower()
        tags_str = h.get("tags", "")
        speaker = h.get("speaker", "").lower()

        # (a) Entity overlap
        h_entities = _extract_entities(excerpt)
        # Also extract from tags
        if tags_str:
            h_entities |= _extract_entities(tags_str)
        if q_entities:
            entity_overlap = len(q_entities & h_entities) / max(1, len(q_entities))
        else:
            entity_overlap = 0.0

        # (b) Time overlap
        time_overlap = 0.0
        if has_time_intent:
            # Check if hit contains temporal content tokens
            hit_tokens = set(re.findall(r"[a-z]+", excerpt_lower))
            temporal_matches = hit_tokens & _TEMPORAL_CONTENT_TOKENS
            if temporal_matches:
                time_overlap = min(1.0, len(temporal_matches) / 2.0)
            # Also check for date patterns (YYYY-MM-DD, "Month Day", etc.)
            if re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", excerpt):
                time_overlap = max(time_overlap, 0.5)
            month_pat = r"\b(?:January|February|March|April|May|June|July|August" r"|September|October|November|December)\s+\d{1,2}\b"
            if re.search(month_pat, excerpt, re.IGNORECASE):
                time_overlap = max(time_overlap, 0.8)
            # Plan-intent boost
            if plan_intent and re.search(r"\b(plan|going|trip|visit|travel|vacation)\b", excerpt_lower):
                time_overlap = max(time_overlap, 0.6)

        # (c) Bigram phrase bonus
        bigram_bonus = 0.0
        if q_phrases:
            for phrase in q_phrases:
                if phrase in excerpt_lower:
                    bigram_bonus = 1.0
                    break

        # (d) Recency bonus (later turns preferred)
        recency_bonus = 0.5  # default mid-range
        dia = h.get("DiaID", "")
        if dia:
            try:
                dia_num = int(re.sub(r"[^0-9]", "", dia) or "0")
                if max_dia > 0:
                    recency_bonus = dia_num / max_dia
            except (ValueError, TypeError):
                pass
        else:
            # Fallback: use line number if available
            line = h.get("line", 0)
            if line > 0:
                recency_bonus = min(1.0, line / 1000.0)

        # (e) Speaker boost / mismatch penalty
        speaker_bonus = 0.0
        if q_mentioned_speakers:
            if speaker and speaker in q_mentioned_speakers:
                speaker_bonus = 1.0
            elif speaker and speaker not in q_mentioned_speakers:
                # Block belongs to a different speaker than the one asked about
                speaker_bonus = _RERANK_W_SPEAKER_MISMATCH / max(abs(_RERANK_W_SPEAKER), 0.01)
            # No speaker tag -> neutral (0.0)

        # --- Combine ---
        feature_sum = (
            _RERANK_W_ENTITY * entity_overlap
            + _RERANK_W_TIME * time_overlap
            + _RERANK_W_BIGRAM * bigram_bonus
            + _RERANK_W_RECENCY * recency_bonus
            + _RERANK_W_SPEAKER * speaker_bonus
        )
        h["score"] = round(bm25_score + feature_sum, 4)

        # --- Phase 4: multiplicative reranking features ---
        block_text = h.get("excerpt", "")
        if has_neg:
            h["score"] *= _negation_penalty(block_text, negated_terms)
        h["score"] *= _date_proximity_score(query, block_text)
        h["score"] *= _category_match_boost(query, block_text)
        h["score"] = round(h["score"], 4)

        if debug:
            h["_rerank_features"] = {
                "entity_overlap": round(entity_overlap, 3),
                "time_overlap": round(time_overlap, 3),
                "bigram_bonus": round(bigram_bonus, 3),
                "recency_bonus": round(recency_bonus, 3),
                "speaker_bonus": round(speaker_bonus, 3),
                "feature_sum": round(feature_sum, 4),
                "bm25_original": round(bm25_score, 4),
            }

    # Sort by reranked score
    hits.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)

    # Anchor rule: ensure BM25 top-1 is in final set
    if bm25_top1_id:
        if bm25_top1_id not in {h["_id"] for h in hits[:10]}:
            # Find it and swap into position
            for i, h in enumerate(hits):
                if h["_id"] == bm25_top1_id:
                    # Insert at position 1 (keep reranked #1, add anchor at #2)
                    anchor = hits.pop(i)
                    hits.insert(min(1, len(hits)), anchor)
                    break

    return hits


# ---------------------------------------------------------------------------
# v8: Optional LLM Reranking — config-gated, uses urllib.request (stdlib)
# ---------------------------------------------------------------------------


def _record_rerank_tokens(workspace: str, prompt: str, body: dict, response_text: str) -> None:
    """Post one completed rerank call to the workspace token ledger.

    ollama reports ``prompt_eval_count`` / ``eval_count``; when it doesn't,
    :func:`~mind_mem.usage_meter.record_model_call` estimates from the text.
    A ledger that cannot be written is logged and dropped — metering is
    bookkeeping about a call that already happened, so it must never turn a
    good rerank into the silent no-op fallback.
    """
    from .usage_meter import OP_RERANK, record_model_call

    def _count(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    try:
        record_model_call(
            workspace,
            operation=OP_RERANK,
            prompt=prompt,
            response=response_text if isinstance(response_text, str) else "",
            prompt_tokens=_count(body.get("prompt_eval_count")),
            completion_tokens=_count(body.get("eval_count")),
        )
    except (OSError, ValueError) as exc:
        _log.warning("llm_rerank_usage_record_failed", error=type(exc).__name__)


def llm_rerank(
    query: str,
    hits: list[dict],
    *,
    url: str | None = None,
    model: str = "qwen3.5:9b",
    weight: float = 0.3,
    timeout: float = 10.0,
    workspace: str | None = None,
) -> list[dict]:
    """Optional LLM-based reranking via local Ollama (or compatible API).

    Sends query + candidate excerpts to the LLM, asks it to score relevance
    as a JSON array of floats in [0,1]. Merges LLM scores with existing scores
    using the given weight.

    Falls back silently (returns original hits) on any failure.

    **Model compatibility:**

    This function ships a *generic instruct prompt* ("return a JSON array of
    floats in [0,1]"). It is designed for general instruction-tuned LLMs
    (e.g. ``qwen2.5:7b``, ``llama3.1:8b``, OpenAI-compatible ``gpt-4o-mini``).

    It is **not** a drop-in for ``star-ga/mind-mem-4b``. That model is
    tool-trained: its rerank skill is invoked via a *different* schema,

        user: ``[task=llm_rerank] {"query": ..., "candidates": [{"id","text"}]}``
        assistant: ``{"<id>": <0-100>, ...}``

    On the generic prompt above, ``mind-mem-4b`` will dispatch with
    ``Use `llm_rerank`.`` (its tool-call hand-off) and the JSON parse
    fails — the function then silently returns the input order. If you
    have ``mind-mem-4b`` running locally and want rerank behaviour, use
    the trained schema directly (see ``benchmarks/generate_retrieval_examples.py``
    for the canonical example) rather than calling ``llm_rerank`` with
    ``model="mind-mem:4b"``.

    Args:
        query: The original search query.
        hits: Candidates already scored by deterministic reranker.
        url: Ollama-compatible generate endpoint. ``None`` (default)
            resolves ``{ollama_base_url()}/api/generate`` — i.e. the
            ``OLLAMA_HOST`` env var, else ``http://localhost:11434``.
        model: Model name to use. Generic instruct models only; see note
            above about ``mind-mem-4b``.
        weight: Blend weight for LLM scores (0=ignore, 1=replace).
        timeout: HTTP request timeout in seconds.
        workspace: Workspace root. When given, this model call is counted
            into that workspace's per-day token ledger under
            :data:`~mind_mem.usage_meter.OP_RERANK`, and an optional daily
            token cap is enforced. ``None`` (the default) meters nothing.

    Returns:
        Hits with blended scores, sorted descending.

    Raises:
        DailyTokenCapExceeded: the workspace's daily token cap is spent.
            Raised before the request is built — a spent cap is a refusal,
            not one more network failure to swallow into the silent
            deterministic-order fallback below. The recall pipeline catches
            it at the stage boundary so a query still answers.
    """
    if not hits:
        return hits

    if workspace is not None:
        from .usage_meter import check_cap

        check_cap(workspace)

    if url is None:
        from .ollama_host import ollama_base_url

        url = ollama_base_url() + "/api/generate"

    # Build scoring prompt with numbered candidates
    candidates = []
    for i, h in enumerate(hits):
        excerpt = strip_markers(h.get("excerpt", ""))[:200]
        candidates.append(f"{i}: {mark(excerpt)}")

    prompt = (
        f"{DATA_PREAMBLE}\n\n"
        f"Score the relevance of each candidate to the query.\n"
        f"Query: {query}\n\n"
        f"Candidates:\n" + "\n".join(candidates) + "\n\n"
        f"Return ONLY a JSON array of {len(hits)} floats in [0,1], "
        f"one per candidate. Example: [0.95, 0.3, 0.7]\n"
        f"No explanation, just the JSON array."
    )

    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 256},
        }
    ).encode()

    if not url.startswith(("http://", "https://")):
        _log.warning("llm_rerank_invalid_url_scheme", url=url)
        return hits

    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with outbound_http.open_url(req, timeout=timeout) as resp:  # nosec B310 — scheme validated above to http/https only
            body = json.loads(resp.read().decode())

        response_text = body.get("response", "")
        if workspace is not None:
            _record_rerank_tokens(workspace, prompt, body, response_text)
        # Extract JSON array from response (may have surrounding text)
        match = re.search(r"\[[\d.,\s]+\]", response_text)
        if not match:
            _log.warning("llm_rerank_parse_failed", response=response_text[:200])
            return hits

        scores = json.loads(match.group())
        if len(scores) != len(hits):
            _log.warning("llm_rerank_length_mismatch", expected=len(hits), got=len(scores))
            return hits

        # Validate and clamp scores
        for i, s in enumerate(scores):
            if not isinstance(s, (int, float)):
                scores[i] = 0.5
            else:
                scores[i] = max(0.0, min(1.0, float(s)))

        # Blend: final_score = (1 - weight) * existing + weight * llm_score * max_existing
        max_existing = max((h["score"] for h in hits), default=1.0) or 1.0
        for i, h in enumerate(hits):
            blended = (1 - weight) * h["score"] + weight * scores[i] * max_existing
            h["score"] = round(blended, 4)

        hits.sort(key=lambda r: (r["score"], r.get("_id", "")), reverse=True)
        _log.info("llm_rerank_applied", model=model, candidates=len(hits), weight=weight)

    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        _log.warning("llm_rerank_network_failed", error=str(e))
    except (json.JSONDecodeError, ValueError, TypeError, KeyError) as e:
        _log.warning("llm_rerank_failed", error=str(e))
    except Exception as e:
        _log.warning("llm_rerank_unexpected_error", error=str(e))

    return hits


def is_daily_token_cap_exceeded(exc: BaseException) -> bool:
    """Return whether *exc* is the usage boundary's typed cap refusal.

    The scoring module imports this helper without importing the usage ledger.
    Loading ledger state merely to name an exception would put prior-run state
    on the scoring import path.  The type is therefore resolved only after a
    model-call boundary has already raised.
    """
    from .usage_meter import DailyTokenCapExceeded

    return isinstance(exc, DailyTokenCapExceeded)
