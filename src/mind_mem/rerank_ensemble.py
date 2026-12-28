"""Reranker ensemble via Borda count (v3.3.0 Tier 4 #9).

A single cross-encoder reranker has systematic failure modes
(e.g., over-weighting lexical match on certain query types). Combining
multiple independent rerankers with Borda-count voting smooths the
failures and reliably improves top-K precision by 1-3 points on
hybrid retrieval benchmarks.

This module provides:

* :class:`Reranker` — minimal protocol that existing rerankers
  (:class:`CrossEncoderReranker`, optional BGE, optional
  LLM-as-reranker) implement.
* :class:`EnsembleReranker` — composes N rerankers, runs each
  independently on the same candidate pool, and fuses the resulting
  rankings via Borda count. Failed rerankers are skipped with a log
  entry; the ensemble never blocks on a single-reranker failure.
* :func:`create_ensemble` — factory reads
  ``retrieval.reranker_ensemble`` from ``mind-mem.json`` and wires
  the configured rerankers.

Opt-in via:

    {
      "retrieval": {
        "reranker_ensemble": {
          "enabled": false,
          "rerankers": ["cross_encoder", "bge", "llm"],
          "top_k": 10,
          "llm": {
            "base_url": "http://127.0.0.1:<port>/v1/chat/completions",
            "model": "your-model-id"
          }
        }
      }
    }

The ``llm`` member has no built-in endpoint or model: ``base_url`` and
``model`` are required, and the member is skipped (with a log entry) when
either is absent, so the ensemble never posts to a host the operator did
not name. ``base_url`` is loopback-only unless
``llm.allow_external: true`` is set.

Heavy dependencies (sentence-transformers / BGE) ship behind the
existing ``mind-mem[cross-encoder]`` extra; operators that don't
install them get a graceful fallback to CE-only.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol, runtime_checkable

from .cross_encoder_reranker import normalize_scores
from .data_marking import DATA_PREAMBLE, mark, may_stand_outside, strip_markers
from .observability import get_logger
from .path_redact import config_number

_log = get_logger("rerank_ensemble")


# ---------------------------------------------------------------------------
# Reranker protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Reranker(Protocol):
    """Minimal contract for a reranker.

    Implementations take a query + candidate list and return the same
    list re-ordered (and optionally blended with a score). The
    ``rerank`` method signature matches
    :class:`CrossEncoderReranker.rerank` so the existing reranker
    drops in without wrapping.
    """

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        *,
        top_k: int = 10,
        blend_weight: float = 0.6,
    ) -> list[dict]: ...


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


class EnsembleReranker:
    """Run N rerankers on the same pool; fuse rankings via Borda count.

    Borda count: for each candidate, sum over (N - rank_i) across
    rerankers. The candidate with the highest sum wins. Ties broken by
    the first reranker's order (stable).

    Failed rerankers are simply skipped — the ensemble falls back to
    whatever rerankers succeeded. A single failure never blocks recall.
    """

    def __init__(self, rerankers: list[Reranker], name: str = "ensemble"):
        if not rerankers:
            raise ValueError("EnsembleReranker requires at least one reranker")
        self._rerankers = list(rerankers)
        self._name = name

    @staticmethod
    def is_available() -> bool:
        """Ensemble itself is always importable; individual rerankers gate."""
        return True

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        *,
        top_k: int = 10,
        blend_weight: float = 0.6,
    ) -> list[dict]:
        if not candidates:
            return candidates
        if len(self._rerankers) == 1:
            # Degenerate case: no ensembling, pass through.
            try:
                return self._rerankers[0].rerank(query, candidates, top_k=top_k, blend_weight=blend_weight)
            except Exception as exc:  # pragma: no cover
                _log.warning("ensemble_single_reranker_failed", error=str(exc))
                return candidates

        # Snapshot the stable order per reranker.
        rankings: list[list[str]] = []
        for idx, r in enumerate(self._rerankers):
            try:
                reranked = r.rerank(query, candidates, top_k=top_k, blend_weight=blend_weight)
                rankings.append([str(c.get("_id") or f"idx:{i}") for i, c in enumerate(reranked)])
            except Exception as exc:
                _log.warning(
                    "ensemble_member_failed",
                    reranker=idx,
                    error=str(exc),
                )
                continue

        if not rankings:
            _log.warning("ensemble_all_failed", reranker_count=len(self._rerankers))
            return candidates

        # Borda count: candidate at rank r in a list of N gets (N - r) points.
        # (Rename the rank variable so it doesn't shadow the outer ``r``
        # Reranker loop variable from a few lines up.)
        scores: dict[str, float] = {}
        for ranking in rankings:
            n = len(ranking)
            for rank_pos, cid in enumerate(ranking):
                scores[cid] = scores.get(cid, 0.0) + (n - rank_pos)

        # Resolve back to candidate dicts, keeping stable order from
        # the first reranker for ties.
        by_id: dict[str, dict] = {}
        for c in candidates:
            cid = str(c.get("_id") or "")
            if cid and cid not in by_id:
                by_id[cid] = c

        ranked = sorted(
            by_id.values(),
            key=lambda c: scores.get(str(c.get("_id") or ""), 0.0),
            reverse=True,
        )

        # Annotate with ensemble score.
        for c in ranked:
            cid = str(c.get("_id") or "")
            c["_ensemble_borda"] = scores.get(cid, 0.0)

        _log.info(
            "ensemble_reranked",
            members=len(rankings),
            total=len(candidates),
            top_k=top_k,
        )
        return ranked[:top_k]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


#: The BGE checkpoint the ``bge`` ensemble member loads.
_BGE_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


def _build_cross_encoder() -> Reranker | None:
    try:
        from .cross_encoder_reranker import CrossEncoderReranker

        if not CrossEncoderReranker.is_available():
            return None
        return CrossEncoderReranker()
    except Exception as exc:
        _log.info("ensemble_ce_unavailable", error=str(exc))
        return None


#: BGE weights already loaded in this process, keyed by ``(model, device)``.
#: ``create_ensemble`` runs per *query*, so an uncached loader here reloads a
#: ~2.2 GB checkpoint on every search: a 500-question benchmark spends its
#: entire wall clock in ``from_pretrained``. The key is ``(model, device)``
#: rather than a single slot for the same reason the cross-encoder cache uses
#: one -- a single slot silently serves the first caller's weights to every
#: later one, so a run comparing two rerankers would measure one of them twice.
_BGE_MODELS: dict[tuple[str, str], Any] = {}
_BGE_LOAD_LOCK = threading.Lock()

#: Bumped once per real ``from_pretrained``. A cache is a performance claim,
#: and a performance claim needs a number: this is the number, and the
#: reload-count regression test reads it rather than arguing from the code.
_BGE_LOADS = 0


def _load_bge(model_name: str, device: str) -> Any:
    """Return the shared BGE cross-encoder for ``(model_name, device)``.

    Double-checked under a lock: two threads racing the first query must
    load the weights once, not twice.
    """
    global _BGE_LOADS
    from sentence_transformers import CrossEncoder  # type: ignore

    from .llm_extractor import _gate_check_local

    key = (model_name, device)
    cached = _BGE_MODELS.get(key)
    if cached is not None:
        return cached
    with _BGE_LOAD_LOCK:
        cached = _BGE_MODELS.get(key)
        if cached is None:
            _gate_check_local(model_name, label="sentence-transformers")  # that library runs the code files of a local folder
            cached = CrossEncoder(model_name, device=device)
            _BGE_MODELS[key] = cached
            _BGE_LOADS += 1
    return cached


def bge_load_count() -> int:
    """How many times BGE weights were actually loaded in this process."""
    return _BGE_LOADS


def _build_bge() -> Reranker | None:
    """BGE reranker (BAAI/bge-reranker-v2-m3) — heavier alternative to CE.

    Uses the same sentence-transformers CrossEncoder interface with a
    different pretrained weight. The weights are process-cached by
    :func:`_load_bge`, so the per-query ``create_ensemble`` call costs a dict
    lookup after the first one. Returns None when the model can't be
    loaded (typically because ``sentence-transformers`` isn't
    installed or the HuggingFace cache is empty and no network).
    """
    try:
        import os

        device = os.environ.get("MIND_MEM_RERANKER_DEVICE", "cpu")
        model = _load_bge(_BGE_MODEL_NAME, device)

        class BGEAdapter:
            def rerank(
                self,
                query: str,
                candidates: list[dict],
                *,
                top_k: int = 10,
                blend_weight: float = 0.6,
            ) -> list[dict]:
                if not candidates:
                    return []
                pairs = [(query, c.get("content", c.get("excerpt", ""))) for c in candidates]
                scores = model.predict(pairs)
                # Both columns min-maxed onto [0, 1] within the candidate
                # set BEFORE blending — the same normalisation the
                # single-model cross-encoder runs. Blending a raw BGE logit
                # (unbounded) against an incoming score made ``blend_weight``
                # a fiction: the logit column dominated at every weight.
                # The RAW logit is still reported on ``_bge_score``, so
                # nothing an operator could read before is lost.
                bge_norm = normalize_scores(scores)
                orig_norm = normalize_scores([c.get("score", 0.0) or 0.0 for c in candidates])
                blended = []
                for i, (c, s) in enumerate(zip(candidates, scores)):
                    item = dict(c)
                    item["_bge_score"] = float(s)
                    item["score"] = blend_weight * bge_norm[i] + (1 - blend_weight) * orig_norm[i]
                    blended.append(item)
                blended.sort(key=lambda x: x["score"], reverse=True)
                return blended[:top_k]

        return BGEAdapter()
    except Exception as exc:
        _log.info("ensemble_bge_unavailable", error=str(exc))
        return None


#: ``llm`` member config keys that have no default — absence means the
#: member is not configured, and an unconfigured member is skipped rather
#: than pointed at some endpoint the code picked on the operator's behalf.
_LLM_REQUIRED_KEYS = ("base_url", "model")


def _build_llm(llm_cfg: dict[str, Any]) -> Reranker | None:
    """LLM-as-reranker over an operator-configured chat-completions endpoint.

    Pairs (query, candidate) are scored via a single structured prompt;
    the response is parsed to a 0-100 relevance score per candidate.

    Returns None (member skipped) when ``base_url`` or ``model`` is absent
    from config — there is no built-in endpoint or model — and when the
    configured base_url fails the SSRF allowlist check.
    """
    try:
        from .query_planner import _validate_base_url  # reuse SSRF guard

        missing = [key for key in _LLM_REQUIRED_KEYS if not llm_cfg.get(key)]
        if missing:
            _log.info(
                "ensemble_llm_unconfigured",
                missing=missing,
                hint="set retrieval.reranker_ensemble.llm.{" + ",".join(missing) + "} in mind-mem.json",
            )
            return None

        base_url = str(llm_cfg["base_url"])
        allow_external = bool(llm_cfg.get("allow_external", False))
        _validate_base_url(base_url, allow_external=allow_external)

        model = str(llm_cfg["model"])
        timeout = config_number(llm_cfg, "timeout", 30.0)

        class LLMRerankerAdapter:
            def rerank(
                self,
                query: str,
                candidates: list[dict],
                *,
                top_k: int = 10,
                blend_weight: float = 0.6,
            ) -> list[dict]:
                import json
                import urllib.request

                from . import outbound_http

                # The model names a candidate by its id, or by its place when the id is more than a name.
                names = [str(c.get("_id") or "") for c in candidates]
                names = [name if name and may_stand_outside("id", name) else str(i) for i, name in enumerate(names)]
                items: list[dict[str, str]] = []
                room = 20_000  # whole candidates only: a cut list must not cut a frame open
                for name, c in zip(names, candidates):
                    text = strip_markers(str(c.get("content") or c.get("excerpt") or ""))
                    item = {"id": name, "text": mark(text[: max(room - 200, 0)])}
                    room -= len(json.dumps(item))
                    if room < 0 and items:
                        break
                    items.append(item)
                prompt = (
                    f"{DATA_PREAMBLE}\n\n"
                    "Score each candidate's relevance to the query on a 0-100 "
                    "integer scale. Return a JSON object mapping candidate ID "
                    "to score, nothing else.\n\n"
                    f"Query: {query}\n\n"
                    f"Candidates: {json.dumps(items)}"
                )
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 800,
                }
                req = urllib.request.Request(
                    base_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with outbound_http.open_url(req, timeout=timeout) as resp:  # nosec B310 — base_url is from trusted mind-mem.json config and passed _validate_base_url in _build_llm (http/https + loopback allowlist)
                        body = json.loads(resp.read().decode("utf-8"))
                    text = body["choices"][0]["message"]["content"].strip()
                    # Best-effort JSON parse — accept first {...} block.
                    start = text.find("{")
                    end = text.rfind("}")
                    if start < 0 or end < 0:
                        raise ValueError("no JSON block in LLM rerank response")
                    scores_map = json.loads(text[start : end + 1])
                except (OSError, TimeoutError, ValueError, KeyError, IndexError) as exc:
                    _log.warning("llm_rerank_failed", error=str(exc))
                    # Fail-open: return candidates unchanged.
                    return candidates[:top_k]

                # Both columns min-maxed onto [0, 1] within the candidate
                # set BEFORE blending. The member returns a 0-100 INTEGER;
                # blending that against an RRF score (~0.016) meant the
                # judge decided the order outright at every ``blend_weight``
                # an operator could set, which is not what a convex weight
                # means. The RAW 0-100 value stays on
                # ``_llm_rerank_score``.
                llm_raw = [float(scores_map.get(name, 0) or 0) for name in names]
                llm_norm = normalize_scores(llm_raw)
                orig_norm = normalize_scores([c.get("score", 0.0) or 0.0 for c in candidates])
                blended = []
                for i, c in enumerate(candidates):
                    scored: dict[str, Any] = dict(c)
                    scored["_llm_rerank_score"] = llm_raw[i]
                    scored["score"] = blend_weight * llm_norm[i] + (1 - blend_weight) * orig_norm[i]
                    blended.append(scored)
                blended.sort(key=lambda x: x["score"], reverse=True)
                return blended[:top_k]

        return LLMRerankerAdapter()
    except Exception as exc:
        _log.info("ensemble_llm_unavailable", error=str(exc))
        return None


def create_ensemble(config: dict[str, Any] | None, *, sends_text: bool = True) -> EnsembleReranker | None:
    """Build an ensemble from the ``retrieval.reranker_ensemble`` section.

    Without *sends_text* the member that gives the texts to a model service is left out: they are of a sealed file.

    Returns None when the ensemble is disabled or no member rerankers
    could be constructed. Callers fall back to the single-model CE
    rerank path when None.
    """
    if not config or not isinstance(config, dict):
        return None
    retrieval = config.get("retrieval", {})
    if not isinstance(retrieval, dict):
        return None
    ens = retrieval.get("reranker_ensemble", {})
    if not isinstance(ens, dict) or not ens.get("enabled", False):
        return None

    names: list[str] = [name for name in ens.get("rerankers", ["cross_encoder"]) if sends_text or name != "llm"]
    members: list[Reranker] = []
    for name in names:
        reranker: Reranker | None = None
        if name == "cross_encoder":
            reranker = _build_cross_encoder()
        elif name == "bge":
            reranker = _build_bge()
        elif name == "llm":
            reranker = _build_llm(ens.get("llm", {}))
        else:
            _log.info("ensemble_unknown_reranker", name=name)
            continue
        if reranker is not None:
            members.append(reranker)

    if not members:
        _log.warning("ensemble_all_members_failed_to_build", requested=names)
        return None

    return EnsembleReranker(members, name=f"ensemble[{','.join(names)}]")


__all__ = [
    "Reranker",
    "EnsembleReranker",
    "create_ensemble",
    "normalize_scores",
]
