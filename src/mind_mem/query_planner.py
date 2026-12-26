"""Query decomposition for multi-hop questions (v3.3.0 Tier 1 #1).

LoCoMo multi-hop queries like "What did X say about Y after Z?" need
their reasoning steps split into retrievable sub-queries. The raw
BM25 / hybrid recall stacks can't span multi-hop evidence in a single
pass — each sub-clause is better answered by a dedicated retrieval.

This module provides two decomposers:

* :class:`NLPQueryDecomposer` — regex/rule-based, zero network cost,
  enabled by default. Handles conjunction ("A and B"), temporal
  ordering ("A after B"), comparative ("A vs B"), and causal
  ("A because B") patterns.
* :class:`LLMQueryDecomposer` — LLM-backed via an OpenAI-compatible
  endpoint (includes a local OpenAI-compatible proxy for local routing).
  Opt-in via ``retrieval.query_decomposition.provider``.

``decompose_query()`` is the public entry point — it auto-selects the
decomposer from config and always includes the original query as the
first element of the returned list so RRF fusion treats the original
as another signal rather than discarding it.
"""

from __future__ import annotations

import re
from typing import Any, Protocol, runtime_checkable

from ._recall_detection import _QUERY_DECOMPOSE_MAX_LEN
from .observability import get_logger
from .path_redact import config_number

_log = get_logger("query_planner")


# ---------------------------------------------------------------------------
# Public Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class QueryDecomposer(Protocol):
    """Protocol for query decomposers. Returns [original, ...sub_queries]."""

    def decompose(self, query: str, max_subqueries: int = 4) -> list[str]: ...


# ---------------------------------------------------------------------------
# NLP (rule-based) decomposer
# ---------------------------------------------------------------------------


# Patterns that reliably split a multi-hop query. Order matters — the
# first match wins, so more-specific patterns come first.
# A match starts only at the first character of a white-space run, so a long
# run is read one time and not one time from each of its characters.
_SPLIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(rf"(?<!\s)\s+(?:{words})\s+", re.IGNORECASE))
    for name, words in (
        ("temporal_after", r"after|following|once"),
        ("temporal_before", r"before|prior to|until"),
        ("causal", r"because|since|due to|as a result of|caused by"),
        ("contrastive", r"but|however|although|though|whereas"),
        ("comparison", r"vs\.?|versus|compared to|compared with"),
        ("conjunction", r"and then|then|and also|and"),
    )
]


# Minimum length (in words) each sub-query must have to be usable —
# avoids producing "X" from "A and X" where X is a one-letter tail.
_MIN_SUBQUERY_WORDS = 2


class NLPQueryDecomposer:
    """Rule-based decomposer. Zero network cost, always available."""

    def decompose(self, query: str, max_subqueries: int = 4) -> list[str]:
        if not query or not query.strip():
            return [query] if query else [""]
        original = query.strip()
        # The split reads each white-space run as one space. A text past the split length is
        # no multi-hop question: it is retrieved whole, never refused.
        spaced = " ".join(original.split())
        parts = self._split_on_patterns(spaced, max_subqueries) if len(spaced) <= _QUERY_DECOMPOSE_MAX_LEN else []
        # Always lead with the original so the retrieval pipeline keeps
        # the verbatim question as one RRF signal.
        results: list[str] = [original]
        seen: set[str] = {original.lower()}
        for p in parts:
            p_clean = p.strip(" ?.!,;")
            if len(p_clean.split()) < _MIN_SUBQUERY_WORDS:
                continue
            key = p_clean.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(p_clean)
            if len(results) >= max_subqueries:
                break
        return results

    def _split_on_patterns(self, query: str, max_out: int) -> list[str]:
        """Return the split fragments in source order, or [query] on no match."""
        for name, pat in _SPLIT_PATTERNS:
            if pat.search(query):
                fragments = pat.split(query)
                if len(fragments) > 1:
                    _log.info(
                        "query_decomposed",
                        pattern=name,
                        fragments=len(fragments),
                    )
                    return fragments
        # Last-resort heuristic: multiple question marks → split on ?
        if query.count("?") > 1:
            fragments = [f.strip() for f in query.split("?") if f.strip()]
            _log.info("query_decomposed", pattern="multi_qmark", fragments=len(fragments))
            return fragments
        return []


# ---------------------------------------------------------------------------
# LLM-backed decomposer (opt-in)
# ---------------------------------------------------------------------------


_DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def _validate_base_url(url: str, allow_external: bool = False) -> str:
    """Reject non-loopback / non-http(s) URLs unless the operator opted in.

    Closes SSRF where a tampered ``mind-mem.json`` could point
    ``base_url`` at an internal metadata service (AWS 169.254.169.254,
    etc.). Raises :class:`ValueError` on any disallowed URL.
    """
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"disallowed scheme: {parsed.scheme!r}")
    if allow_external:
        return url
    host = (parsed.hostname or "").lower()
    if host not in _DEFAULT_ALLOWED_HOSTS:
        raise ValueError(f"non-loopback base_url blocked: {host!r} (set retrieval.query_decomposition.allow_external: true to override)")
    return url


class LLMQueryDecomposer:
    """LLM-backed decomposer via OpenAI-compatible endpoint.

    Pointed at ``http://127.0.0.1:8766/v1/chat/completions`` with
    model ``claude-proxy/claude-opus-4-8`` for local routing through a
    proxy, or at any other OpenAI-compatible endpoint with an API key.

    Fails open to :class:`NLPQueryDecomposer` on any error. Enforces
    a loopback-only URL allowlist by default; operators that deliberately
    hit an external provider set ``retrieval.query_decomposition.allow_external: true``.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = config or {}
        raw_url = cfg.get("base_url", "http://127.0.0.1:8766/v1/chat/completions")
        allow_external = bool(cfg.get("allow_external", False))
        try:
            self.base_url: str = _validate_base_url(raw_url, allow_external=allow_external)
        except ValueError as exc:
            _log.warning("llm_decomposer_url_rejected", url=raw_url, error=str(exc))
            # Force fallback: base_url is never called.
            self.base_url = ""
        self.model: str = cfg.get("model", "claude-proxy/claude-opus-4-8")
        self.api_key_env: str = cfg.get("api_key_env", "")
        self.timeout: float = config_number(cfg, "timeout", 20.0)
        self._fallback = NLPQueryDecomposer()

    def decompose(self, query: str, max_subqueries: int = 4) -> list[str]:
        if not query or not query.strip():
            return [query] if query else [""]
        if not self.base_url:
            # URL rejected at init time — never attempted, go straight to NLP.
            return self._fallback.decompose(query, max_subqueries)
        try:
            subs = self._call_llm(query.strip(), max_subqueries - 1)
        except (OSError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            # Narrowed from bare ``Exception`` — programming errors (AttributeError,
            # etc.) now surface instead of silently degrading to NLP.
            _log.warning("llm_decomposition_failed", error=str(exc), fallback="nlp")
            return self._fallback.decompose(query, max_subqueries)
        results: list[str] = [query.strip()]
        seen: set[str] = {query.strip().lower()}
        for s in subs:
            s_clean = s.strip(" ?.!,;")
            if len(s_clean.split()) < _MIN_SUBQUERY_WORDS:
                continue
            key = s_clean.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(s_clean)
            if len(results) >= max_subqueries:
                break
        if len(results) == 1:
            return self._fallback.decompose(query, max_subqueries)
        return results

    def _call_llm(self, query: str, n: int) -> list[str]:
        import json
        import os
        import urllib.request

        from . import outbound_http

        prompt = (
            "Decompose this multi-hop search query into up to "
            f"{n} atomic sub-queries that a retrieval system could answer independently. "
            "Preserve entities and dates verbatim. Return one sub-query per line, "
            "no numbering, no extra commentary.\n\n"
            f"Query: {query}"
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 400,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with outbound_http.open_url(req, timeout=self.timeout) as resp:  # nosec B310 — URL scheme validated by _validate_base_url (http/https only, loopback-only unless allow_external)
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        return [ln.strip() for ln in text.splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Factory + public entry point
# ---------------------------------------------------------------------------


def create_decomposer(config: dict[str, Any] | None = None) -> QueryDecomposer:
    """Return the appropriate decomposer per config.

    ``retrieval.query_decomposition.provider`` selects:
      * ``"nlp"`` (default) — :class:`NLPQueryDecomposer`
      * ``"llm"`` — :class:`LLMQueryDecomposer`

    Unknown providers fall back to NLP.
    """
    cfg = (config or {}).get("retrieval", {}) if config else {}
    dec_cfg = cfg.get("query_decomposition", {}) if isinstance(cfg, dict) else {}
    provider = dec_cfg.get("provider", "nlp")
    if provider == "llm":
        return LLMQueryDecomposer(dec_cfg)
    return NLPQueryDecomposer()


def decompose_query(
    query: str,
    config: dict[str, Any] | None = None,
    max_subqueries: int = 4,
) -> list[str]:
    """Return [original, ...sub_queries].

    When ``config`` omits ``retrieval.query_decomposition`` entirely,
    NLP decomposition is used. Length of the returned list is at most
    ``max_subqueries``. On any failure, returns ``[query]`` alone.
    """
    if not query or not query.strip():
        return [query] if query else [""]
    try:
        return create_decomposer(config).decompose(query, max_subqueries)
    except Exception as exc:  # pragma: no cover — defensive
        _log.warning("decompose_query_failed", error=str(exc))
        return [query.strip()]


__all__ = [
    "QueryDecomposer",
    "NLPQueryDecomposer",
    "LLMQueryDecomposer",
    "create_decomposer",
    "decompose_query",
]
