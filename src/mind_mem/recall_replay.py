# Copyright 2026 STARGA, Inc.
"""Opt-in, local exact-search replay of sampled live recalls (P7390).

Observability only. A sample of plain served recalls (the serving entry
``mind_mem.recall.recall`` and the MCP recall tool, which REST also calls) is appended to a file inside the
workspace when ``recall.replay_sample.enabled`` is true; nothing leaves the
machine. A recall is plain when every argument but the query, the limit, the scoring instant and
the agent id has its default VALUE. A sampled recall that is not plain (a filter, another
non-default argument) is counted, without its query, and reported as unverified. A recall served to an agent is recorded with that agent's
scope and replayed in the same scope. ``mm recall-replay`` later reruns each recorded query
with exact vector search over the same admitted corpus (``admit_corpus``) and reports the
mean overlap@k against the served top-k, next to the exact chance row. The
numbers never change a ranked list and never gate a recall.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import os
import random
from datetime import date
from fractions import Fraction
from typing import Any, Callable, Sequence, TypeVar

from .admissibility import admit_corpus
from .observability import get_logger
from .recall_replay_scope import load_scoped_blocks, scope_record
from .recall_replay_store import append_row, read_rows, sample_path, write_report

__all__ = ["add_replay_parser", "record_engine_serve", "replay_sampled_mcp", "replay_samples", "sample_path"]

_log = get_logger("recall_replay")

DEFAULT_K = 10
#: Arguments that may differ from the default and still leave a recall comparable to a replay.
_FREE_ENGINE_ARGS = frozenset({"workspace", "query", "limit", "scoring_instant", "agent_id"})
_FREE_MCP_ARGS = frozenset({"query", "limit", "scoring_instant", "agent_id"})
#: Reason (and row marker) of a sampled recall that cannot be replayed through the same pipeline.
NOT_PLAIN = "not_plain_recall"
#: Prefix of mind-mem.json that is scanned for the sampler key; a config larger than this is not scanned past it.
_CONFIG_PEEK_BYTES = 1 << 20
#: Vector providers whose search is a brute-force cosine scan over the local index (exact).
_EXACT_PROVIDERS = frozenset({"local", "llama_cpp"})

_R = TypeVar("_R", bound=Sequence)
LoadBlocks = Callable[[str], list[dict]]
#: ``(workspace, sampled row, admitted blocks) -> block ids, best first``.
ExactRank = Callable[[str, dict, Sequence[dict]], list[str]]


def _block_id(block: dict) -> str:
    return str(block.get("_id") or block.get("id") or "")


def load_workspace_blocks(workspace: str) -> list[dict]:
    """Raw parsed blocks of the workspace-root corpus (before admission)."""
    from .block_parser import parse_file
    from .corpus_registry import discover_corpus_files

    blocks: list[dict] = []
    for _label, rel_path in discover_corpus_files(workspace):
        try:
            blocks.extend(parse_file(os.path.join(workspace, rel_path)))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _log.debug("replay_corpus_parse_failed", file=rel_path, error=str(exc))
    return blocks


def corpus_digest(blocks: Sequence[dict]) -> str:
    """Order-free digest of the admitted corpus: ids plus content digests."""
    from .recall_vector import source_content_digest

    rows = sorted((_block_id(b), source_content_digest(b)) for b in blocks)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def expected_chance_overlap(corpus_size: int, k: int = DEFAULT_K) -> Fraction:
    """Exact expected overlap@k (fraction of k) of two uniform k-subsets of N blocks.

    E|A and B| = k_eff^2 / N, so the fraction of k_eff is k_eff / N. Exact, not sampled.
    """
    if corpus_size <= 0:
        return Fraction(0)
    return Fraction(min(k, corpus_size), corpus_size)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _config_names_sampler(workspace: str) -> bool:
    """True when mind-mem.json mentions the sampler key. A byte scan: no parse and no log.

    This keeps the OFF path free on every served recall; a file that never names the key is
    never parsed here, so a malformed one is not logged a second time per call.
    """
    try:
        with open(os.path.join(workspace, "mind-mem.json"), "rb") as handle:
            return b"replay_sample" in handle.read(_CONFIG_PEEK_BYTES)
    except OSError:
        return False


def _sampling_rate(workspace: str) -> float:
    from .mcp.infra.config import _load_config

    if not _config_names_sampler(workspace):
        return 0.0
    recall_cfg = _load_config(workspace).get("recall", {})
    cfg = recall_cfg.get("replay_sample") if isinstance(recall_cfg, dict) else None
    if not isinstance(cfg, dict) or not cfg.get("enabled", False):
        return 0.0
    rate = cfg.get("rate", 1.0)
    return float(rate) if isinstance(rate, (int, float)) and math.isfinite(rate) else 0.0


def _scoped_corpus(workspace: str, agent_id: str | None, load_blocks: LoadBlocks) -> list[dict] | None:
    """Raw blocks the recall was served from: the workspace corpus, or the agent's readable files."""
    return load_blocks(workspace) if agent_id is None else load_scoped_blocks(workspace, agent_id)


def record_sample(
    workspace: str,
    query: str,
    limit: int,
    served_ids: Sequence[str],
    *,
    entry: str = "engine",
    scoring_instant: str = "",
    agent_id: str | None = None,
    load_blocks: LoadBlocks = load_workspace_blocks,
    admit: Callable[[Sequence[dict]], list[dict]] = admit_corpus,
) -> None:
    """Append one served recall with the digest of the corpus (and agent scope) it was served from."""
    blocks = _scoped_corpus(workspace, agent_id, load_blocks)
    row: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "served": list(served_ids),
        "corpus_digest": "" if blocks is None else corpus_digest(admit(blocks)),
        "entry": entry,
        "scoring_instant": scoring_instant,
    }
    if agent_id is not None:
        row.update(scope_record(workspace, agent_id))
        row["scope_bound"] = row["scope_bound"] and blocks is not None
    append_row(workspace, row)


def record_not_plain(workspace: str, entry: str) -> None:
    """Count a sampled recall that a replay cannot reproduce. The row keeps no query text."""
    append_row(workspace, {"entry": entry, "dropped": NOT_PLAIN})


def _should_sample(workspace: str) -> bool:
    rate = _sampling_rate(workspace)
    return rate > 0.0 and random.random() < rate


def _plain_call(signature: inspect.Signature, free: frozenset[str], args: tuple, kwargs: dict) -> dict | None:
    """Bound arguments of a call whose non-free arguments all equal their defaults, else None.

    Compares VALUES, not names: a caller that passes ``active_only=False`` is plain, one that
    passes ``since="2026-01-01"`` is not. A call that does not bind is not plain either.
    """
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    for name, param in signature.parameters.items():
        if name not in free and bound.arguments[name] != param.default:
            return None
    limit = bound.arguments["limit"]
    return dict(bound.arguments) if isinstance(limit, int) and limit > 0 else None


@functools.lru_cache(maxsize=1)
def _engine_signature() -> inspect.Signature:
    from .recall import _engine_recall  # the ranking function the serving entry fronts

    return inspect.signature(_engine_recall)


def record_engine_serve(workspace: str, query: str, args: tuple, kwargs: dict, results: _R) -> _R:
    """Hook of the serving entry ``mind_mem.recall.recall``: sample a plain served recall, return *results*.

    Never raises: a failure to record is logged, since observability must not fail a recall.
    """
    try:
        if _should_sample(workspace):
            plain = _plain_call(_engine_signature(), _FREE_ENGINE_ARGS, (workspace, query, *args), kwargs)
            if plain is None:
                record_not_plain(workspace, "engine")
                return results
            instant = plain["scoring_instant"]
            record_sample(
                workspace,
                query,
                plain["limit"],
                [_block_id(r) for r in results],
                scoring_instant=instant.isoformat() if instant else "",
                agent_id=plain["agent_id"] or None,
            )
    except Exception as exc:  # noqa: BLE001 - observability must not fail a recall
        _log.warning("recall_replay_record_failed", error=type(exc).__name__)
    return results


def _record_mcp_serve(signature: inspect.Signature, args: tuple, kwargs: dict, raw: str) -> None:
    from .mcp.infra.acl import authenticated_agent_id
    from .mcp.infra.workspace import _workspace

    workspace = _workspace()
    if not _should_sample(workspace):
        return
    envelope = json.loads(raw)
    results = envelope.get("results") if isinstance(envelope, dict) else None
    if not isinstance(results, list) or "error" in envelope:
        return
    plain = _plain_call(signature, _FREE_MCP_ARGS, args, kwargs)
    if plain is None:
        record_not_plain(workspace, "mcp")
        return
    served = [_block_id(r) for r in results if isinstance(r, dict)]
    record_sample(
        workspace,
        plain["query"],
        plain["limit"],
        served,
        entry="mcp",
        scoring_instant=str(envelope.get("scoring_instant", "")),
        agent_id=plain["agent_id"] or authenticated_agent_id(),
    )


def replay_sampled_mcp(fn: Callable[..., str]) -> Callable[..., str]:
    """Decorator for the MCP ``_recall_impl``: sample a plain served recall, result untouched."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        raw = fn(*args, **kwargs)
        try:
            _record_mcp_serve(signature, args, kwargs, raw)
        except Exception as exc:  # noqa: BLE001 - observability must not fail a recall
            _log.warning("recall_replay_record_failed", error=type(exc).__name__)
        return raw

    return wrapper


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def _parse_instant(text: str) -> date | None:
    try:
        return date.fromisoformat(text[:10]) if text else None
    except ValueError:
        return None


def _rerun_ids(workspace: str, row: dict) -> list[str]:
    """Rerun the pipeline that served *row*, uncached and unrecorded, in its scope; return block ids."""
    query, limit = row["query"], int(row.get("limit", DEFAULT_K))
    instant = _parse_instant(str(row.get("scoring_instant", "")))
    agent = row.get("agent_id") or None
    if row.get("entry") == "mcp":
        from .mcp.infra.workspace import use_workspace
        from .mcp.tools.recall import _recall_impl_uncached

        with use_workspace(workspace):
            envelope = json.loads(_recall_impl_uncached(query, limit=limit, scoring_instant=instant, agent_id=agent))
        return [_block_id(r) for r in envelope.get("results", []) if isinstance(r, dict)]
    from .recall import recall as serving_recall
    from .recall import serving_scope

    with serving_scope():  # the replay owns the call: it neither attests nor records a sample
        return [_block_id(r) for r in serving_recall(workspace, query, limit=limit, scoring_instant=instant, agent_id=agent)]


def exact_pipeline_rank(workspace: str, row: dict, blocks: Sequence[dict]) -> list[str]:
    """Block ids from the SAME pipeline and scope as the served recall, kept to the admitted *blocks*.

    The vector leg of this pipeline is a brute-force cosine scan of the local index, which is
    exact; :func:`replay_samples` reports "unverified" for a provider that is not.
    """
    admitted_ids = {_block_id(b) for b in blocks}
    return [bid for bid in _rerun_ids(workspace, row) if bid in admitted_ids]


def _vector_provider(workspace: str) -> str:
    from .mcp.infra.config import _load_config

    recall_cfg = _load_config(workspace).get("recall", {})
    return str(recall_cfg.get("provider", "local")) if isinstance(recall_cfg, dict) else "local"


def _unverified(samples: int, k: int, reasons: dict[str, int], capped: bool) -> dict[str, Any]:
    counts = {"recalls": samples, "verified": 0, "unverified": samples, "unverified_reasons": reasons}
    return {"k": k, **counts, "status": "unverified", "sample_capped": capped}


def replay_samples(
    workspace: str,
    *,
    k: int = DEFAULT_K,
    load_blocks: LoadBlocks = load_workspace_blocks,
    admit: Callable[[Sequence[dict]], list[dict]] = admit_corpus,
    exact_rank: ExactRank = exact_pipeline_rank,
    provider: Callable[[str], str] = _vector_provider,
) -> dict[str, Any]:
    """Overlap@k of served vs rerun-exact top-k, averaged, with the exact chance row.

    Every sampled row is counted: a row that cannot be replayed in its own scope (corpus
    changed, scope not bound, vector provider not exact) is "unverified" with its reason.
    """
    samples, capped = read_rows(workspace)
    if provider(workspace) not in _EXACT_PROVIDERS:
        return {**_unverified(len(samples), k, {"vector_provider_not_exact": len(samples)}, capped), "reason": "vector_provider_not_exact"}
    corpora: dict[str | None, tuple[list[dict], str] | None] = {}

    def admitted_for(agent: str | None) -> tuple[list[dict], str] | None:
        if agent not in corpora:
            blocks = _scoped_corpus(workspace, agent, load_blocks)
            admitted = None if blocks is None else admit(blocks)
            corpora[agent] = None if admitted is None else (admitted, corpus_digest(admitted))
        return corpora[agent]

    overlaps: list[Fraction] = []
    reasons: dict[str, int] = {}
    sizes: list[int] = []
    for row in samples:
        if "dropped" in row:
            reasons[NOT_PLAIN] = reasons.get(NOT_PLAIN, 0) + 1
            continue
        scoped = admitted_for(row.get("agent_id") or None)
        if scoped is None or row.get("scope_bound") is False:
            reasons["scope_not_bound"] = reasons.get("scope_not_bound", 0) + 1
            continue
        admitted, digest = scoped
        if row.get("corpus_digest") != digest:
            reasons["corpus_changed"] = reasons.get("corpus_changed", 0) + 1
            continue
        exact = exact_rank(workspace, row, admitted)[:k]
        served = [str(i) for i in row.get("served", [])][:k]
        overlaps.append(Fraction(len(set(served) & set(exact)), max(1, min(k, len(admitted)))))
        sizes.append(len(admitted))
    report: dict[str, Any] = {
        "k": k,
        "recalls": len(samples),
        "verified": len(overlaps),
        "unverified": len(samples) - len(overlaps),
        "unverified_reasons": reasons,
        "sample_capped": capped,
    }
    if not overlaps:
        return {**report, "status": "unverified"}
    chance = sum((expected_chance_overlap(size, k) for size in sizes), Fraction(0)) / len(sizes)
    return {
        **report,
        "status": "ok",
        "overlap_at_k": float(sum(overlaps) / len(overlaps)),
        "chance_overlap_at_k": float(chance),
        "chance_overlap_at_k_exact": f"{chance.numerator}/{chance.denominator}",
    }


# ---------------------------------------------------------------------------
# CLI (registered from mm_cli)
# ---------------------------------------------------------------------------


def _cmd_recall_replay(args: Any) -> int:
    from .mm_cli import _workspace

    workspace = _workspace()
    report = replay_samples(workspace, k=args.k)
    write_report(workspace, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def add_replay_parser(subparsers: Any) -> None:
    """Register ``mm recall-replay`` on *subparsers*."""
    parser = subparsers.add_parser(
        "recall-replay",
        help="Rerun sampled live recalls with exact vector search and report overlap@k (observability only).",
    )
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-k size compared (default 10).")
    parser.set_defaults(func=_cmd_recall_replay)
