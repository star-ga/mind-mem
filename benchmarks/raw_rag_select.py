# Copyright 2026 STARGA, Inc.
"""The plain-retrieval (Raw-RAG) baseline's selection step, in integer arithmetic only.

Fixed before any run, in ``benchmarks/raw_rag_config.json`` (its hash goes into
every result row): serialise the conversation with its timestamps, split it
into 256-token windows with a 32-token overlap, keep the 128 windows the
pinned embedder scores nearest the question, rerank those with the pinned
cross-encoder and keep the top 15, then cut to the context-token budget.

The model scores are input artifacts: they are quantised to integers
(``round(score * score_scale)``) when the artifact is written and pinned by
hash, so everything here (windowing, the nearest-neighbour cut with its total
tie-break order, the reranked order, the top-k and budget cuts) is integer
work and gives the same bytes on every machine. A float handed to a selection
function is refused, never rounded here.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_rag_config.json")
SCHEMA = "mind-mem/raw-rag-config/1"
REQUIRED = (
    "window_tokens",
    "overlap_tokens",
    "first_stage_k",
    "final_k",
    "score_scale",
    "context_token_budget",
    "embedder",
    "cross_encoder",
)


class SelectionError(ValueError):
    """An input the selection step cannot use without guessing."""


def load_config(path: str = DEFAULT_CONFIG) -> tuple[dict[str, Any], str]:
    """The config and the sha256 of its exact bytes (the hash that goes into each row)."""
    with open(path, "rb") as handle:
        raw = handle.read()
    config = json.loads(raw.decode("utf-8"))
    if config.get("schema") != SCHEMA:
        raise SelectionError(f"{path}: schema is not {SCHEMA}")
    missing = [k for k in REQUIRED if k not in config]
    if missing:
        raise SelectionError(f"{path}: missing {missing}")
    if not 0 <= int(config["overlap_tokens"]) < int(config["window_tokens"]):
        raise SelectionError("overlap must be at least 0 and smaller than the window")
    return config, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Window:
    index: int
    start: int
    end: int
    text: str
    turn_ids: tuple[str, ...]

    @property
    def n_tokens(self) -> int:
        return self.end - self.start


def serialise(turns: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """Whitespace tokens of the conversation, and the turn id each token came from."""
    tokens: list[str] = []
    owner: list[str] = []
    for turn in turns:
        line = f"[{turn.get('time', '')}] {turn.get('speaker', '')}: {turn.get('text', '')}"
        for tok in line.split():
            tokens.append(tok)
            owner.append(str(turn["id"]))
    return tokens, owner


def window_spans(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """``[start, end)`` spans: stride ``size - overlap``; the last window ends at the last token."""
    if size <= 0 or not 0 <= overlap < size:
        raise SelectionError(f"window {size} with overlap {overlap} is not a valid split")
    spans: list[tuple[int, int]] = []
    start = 0
    while n_tokens > 0:
        end = min(start + size, n_tokens)
        spans.append((start, end))
        if end == n_tokens:
            break
        start += size - overlap
    return spans


def make_windows(turns: Sequence[Mapping[str, Any]], size: int, overlap: int) -> list[Window]:
    tokens, owner = serialise(turns)
    windows = []
    for i, (start, end) in enumerate(window_spans(len(tokens), size, overlap)):
        ids = tuple(dict.fromkeys(owner[start:end]))
        windows.append(Window(i, start, end, " ".join(tokens[start:end]), ids))
    return windows


def _check_int(score: Any, where: str) -> int:
    if not isinstance(score, int) or isinstance(score, bool):
        raise SelectionError(f"{where}: score {score!r} is not an integer (quantise when the artifact is written)")
    return score


def top_k(scores: Mapping[int, int], k: int) -> list[int]:
    """Window indices by score descending, then window index ascending; the first ``k``."""
    for idx, score in scores.items():
        _check_int(score, f"window {idx}")
    return sorted(scores, key=lambda i: (-scores[i], i))[: max(k, 0)]


def fit_budget(order: Sequence[int], windows: Sequence[Window], budget: int) -> list[int]:
    """Keep windows in rank order while their total tokens stay within the budget."""
    kept: list[int] = []
    used = 0
    for idx in order:
        cost = windows[idx].n_tokens
        if used + cost > budget:
            break
        kept.append(idx)
        used += cost
    return kept


def select(windows: Sequence[Window], first_stage: Sequence[int], rerank: Mapping[int, int], config: Mapping[str, Any]) -> dict[str, Any]:
    """The whole selection: nearest ``first_stage_k``, rerank, ``final_k``, budget. Pure and integer-only."""
    if len(first_stage) != len(windows):
        raise SelectionError(f"{len(first_stage)} first-stage scores for {len(windows)} windows")
    nearest = top_k(dict(enumerate(first_stage)), int(config["first_stage_k"]))
    missing = [i for i in nearest if i not in rerank]
    if missing:
        raise SelectionError(f"no reranker score for selected windows {missing[:5]}")
    reranked = top_k({i: rerank[i] for i in nearest}, int(config["final_k"]))
    kept = fit_budget(reranked, windows, int(config["context_token_budget"]))
    return {
        "first_stage": nearest,
        "reranked": reranked,
        "selected": kept,
        "context_tokens": sum(windows[i].n_tokens for i in kept),
        "turn_ids": sorted({t for i in kept for t in windows[i].turn_ids}),
    }


def quantise(score: float, scale: int) -> int:
    """Used once, when a score artifact is written; selection never sees the float."""
    return int(round(float(score) * scale))
