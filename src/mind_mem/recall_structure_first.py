#!/usr/bin/env python3
"""Structure-first recall: route a query to a heading path, then favour its blocks.

``retrieval.structure_first`` is **off by default**::

    {"retrieval": {"structure_first": {"enabled": true, "mode": "boost", "top_k": 3}}}

The heading tree of a source file is derived data, built from the file text on
demand (cached on file mtime, never persisted). Every block sits under the
heading path in force at its ``_line`` (``file > ## A > ### B``). The query is
scored against those paths with plain BM25 (no model); the top-k sections are
then used to either ``boost`` the scores of blocks inside them or ``restrict``
the result set to them. Both modes fail open: when no hit has a heading path, or
the query matches no heading, the list is returned unchanged.

Default-off contract: :func:`resolve_structure_first_config` is a pure read of
an already-loaded mapping; the caller does nothing else (no file read, no
parse, no clock) unless it returns ``enabled=True``.

Copyright STARGA, Inc.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._recall_tokenization import tokenize

__all__ = [
    "DEFAULT_BOOST",
    "DEFAULT_TOP_K",
    "StructureFirstConfig",
    "apply_structure_first",
    "heading_path_at",
    "parse_heading_tree",
    "resolve_structure_first_config",
    "structure_first_leg",
]

DEFAULT_TOP_K = 3
DEFAULT_BOOST = 1.5
_MODES = ("boost", "restrict")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_BM25_K1 = 1.2
_BM25_B = 0.75
_MAX_FILE_BYTES = 8 * 1024 * 1024
_MAX_CACHED_TREES = 256

#: ``(mtime_ns, size) -> headings`` per real path; derived data only, at most
#: ``_MAX_CACHED_TREES`` entries (oldest dropped first).
_tree_cache: dict[str, tuple[tuple[int, int], list[tuple[int, tuple[str, ...]]]]] = {}
_tree_cache_lock = threading.Lock()


@dataclass(frozen=True)
class StructureFirstConfig:
    """Resolved ``retrieval.structure_first`` settings (default-OFF)."""

    enabled: bool = False
    mode: str = "boost"
    top_k: int = DEFAULT_TOP_K
    boost: float = DEFAULT_BOOST


def resolve_structure_first_config(config: Mapping[str, Any] | None) -> StructureFirstConfig:
    """Read ``retrieval.structure_first`` defensively; unknown shapes mean OFF."""
    if not isinstance(config, Mapping):
        return StructureFirstConfig()
    retrieval = config.get("retrieval")
    section = retrieval.get("structure_first") if isinstance(retrieval, Mapping) else None
    if not isinstance(section, Mapping) or section.get("enabled") is not True:
        return StructureFirstConfig()
    mode = section.get("mode")
    top_k = section.get("top_k")
    boost = section.get("boost")
    return StructureFirstConfig(
        enabled=True,
        mode=mode if mode in _MODES else "boost",
        top_k=top_k if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k >= 1 else DEFAULT_TOP_K,
        boost=float(boost) if isinstance(boost, (int, float)) and not isinstance(boost, bool) and boost > 1 else DEFAULT_BOOST,
    )


def parse_heading_tree(text: str) -> list[tuple[int, tuple[str, ...]]]:
    """Return ``[(line, path)]``: the heading path in force from each heading line on.

    Lines are 1-based. Headings inside fenced code are ignored.
    """
    stack: list[tuple[int, str]] = []
    tree: list[tuple[int, tuple[str, ...]]] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(1) + " " + match.group(2)))
        tree.append((lineno, tuple(title for _lvl, title in stack)))
    return tree


def heading_path_at(tree: Sequence[tuple[int, tuple[str, ...]]], line: int) -> tuple[str, ...]:
    """Heading path in force at *line* (empty before the first heading)."""
    path: tuple[str, ...] = ()
    for start, candidate in tree:
        if start > line:
            break
        path = candidate
    return path


def _file_tree(workspace: str, rel_path: str) -> list[tuple[int, tuple[str, ...]]]:
    """Heading tree of *rel_path*; empty when it leaves the workspace root or is too large."""
    root = os.path.realpath(workspace)
    full = os.path.realpath(os.path.join(root, rel_path))
    if not full.startswith(root + os.sep):
        return []
    try:
        stat = os.stat(full)
        if stat.st_size > _MAX_FILE_BYTES:
            return []
        stamp = (stat.st_mtime_ns, stat.st_size)
        with _tree_cache_lock:
            cached = _tree_cache.get(full)
        if cached and cached[0] == stamp:
            return cached[1]
        with open(full, encoding="utf-8") as handle:
            tree = parse_heading_tree(handle.read(_MAX_FILE_BYTES))
    except (OSError, UnicodeDecodeError):
        return []
    with _tree_cache_lock:  # two threads may evict at once; the pop-then-insert must not interleave
        _tree_cache.pop(full, None)
        while len(_tree_cache) >= _MAX_CACHED_TREES:
            _tree_cache.pop(next(iter(_tree_cache)))
        _tree_cache[full] = (stamp, tree)
    return tree


def _section_of(workspace: str, hit: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    rel = str(hit.get("file") or "")
    line = hit.get("line") or 0
    path = heading_path_at(_file_tree(workspace, rel), int(line)) if rel and rel != "?" else ()
    return (rel, path)


_Section = tuple[str, tuple[str, ...]]


def _bm25_sections(query_tokens: Sequence[str], sections: Sequence[_Section]) -> dict[_Section, float]:
    """Plain BM25 of *query_tokens* over ``file > heading`` strings."""
    docs = {sec: tokenize(" ".join((os.path.basename(sec[0]), *sec[1]))) for sec in sections}
    count = len(docs)
    avg_len = (sum(len(toks) for toks in docs.values()) / count) or 1.0
    doc_freq = Counter(tok for toks in docs.values() for tok in set(toks))
    scores: dict[tuple[str, tuple[str, ...]], float] = {}
    for sec, toks in docs.items():
        tf = Counter(toks)
        total = 0.0
        for tok in set(query_tokens):
            if tf[tok] == 0:
                continue
            idf = math.log((count - doc_freq[tok] + 0.5) / (doc_freq[tok] + 0.5) + 1)
            denom = tf[tok] + _BM25_K1 * (1 - _BM25_B + _BM25_B * len(toks) / avg_len)
            total += idf * tf[tok] * (_BM25_K1 + 1) / denom
        scores[sec] = total
    return scores


def apply_structure_first(
    results: list[dict[str, Any]],
    *,
    workspace: str,
    query_tokens: Sequence[str],
    config: StructureFirstConfig,
) -> list[dict[str, Any]]:
    """Return *results* re-weighted (or narrowed) by the top-k heading sections.

    Pure with respect to its inputs: a new list of new dicts. Hits whose
    heading path is empty never gain a boost; with no query heading match the
    input order and scores are returned unchanged.
    """
    if not config.enabled or not results or not query_tokens:
        return results
    sections = [_section_of(workspace, hit) for hit in results]
    headed = sorted({sec for sec in sections if sec[1]})
    if not headed:
        return results
    scored = _bm25_sections(query_tokens, headed)
    ranked = sorted((sec for sec, val in scored.items() if val > 0), key=lambda sec: (-scored[sec], sec))
    top = set(ranked[: config.top_k])
    if not top:
        return results
    inside = [sec in top for sec in sections]
    if config.mode == "restrict":
        kept = [hit for hit, flag in zip(results, inside) if flag]
        return kept
    return [{**hit, "score": round(hit["score"] * config.boost, 4)} if flag else hit for hit, flag in zip(results, inside)]


def structure_first_leg(
    results: list[dict[str, Any]],
    *,
    workspace: str,
    config: Mapping[str, Any] | None,
    query_tokens: Sequence[str] | str,
) -> list[dict[str, Any]]:
    """Run the leg on one result list; OFF returns *results* itself with no other work.

    A string query is tokenised only after the flag is known to be on. Hits come
    back ordered by score (stable), so a boost reorders them on a door that does
    not sort again. Every door calls this AFTER its agent and admission filters,
    so a hit the caller may not read never shapes the section ranking.
    """
    cfg = resolve_structure_first_config(config)
    if not cfg.enabled:
        return results
    tokens = tokenize(query_tokens) if isinstance(query_tokens, str) else query_tokens
    ranked = apply_structure_first(results, workspace=workspace, query_tokens=tokens, config=cfg)
    return sorted(ranked, key=lambda hit: -float(hit.get("score") or 0.0))
