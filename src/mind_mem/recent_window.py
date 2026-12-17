# Copyright 2026 STARGA, Inc.
"""Opt-in A/B arm: the recent window as its own lane (default off).

Recency is today a score multiplier inside recall (``recency_weight``). This
arm treats it as a separate lane instead: the last ``n`` blocks of the active
session (the latest session in the corpus) go into the context unscored, in
time order, and the top ``k`` of the ranked recall list are taken only from
blocks of older sessions. Nothing calls this unless a benchmark selects the
arm, so the default recall path and every packed context are unchanged.

When the active session holds fewer than ``n`` blocks the arm does not apply,
and the ranked list is returned unchanged (as a new list).

Blocks are identified by their dialogue id ``D<session>:<turn>``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_DIA_RE = re.compile(r"^D(\d+):(\d+)$")


class RecentWindowError(ValueError):
    """A size or a block identity the arm cannot use."""


def _dia_key(block: dict) -> tuple[int, int]:
    m = _DIA_RE.match(str(block.get("DiaID", "")))
    if not m:
        raise RecentWindowError(f"block has no dialogue id D<session>:<turn>: {block.get('DiaID')!r}")
    return int(m.group(1)), int(m.group(2))


def _active_session(corpus: Sequence[dict]) -> int:
    if not corpus:
        raise RecentWindowError("empty corpus")
    return max(_dia_key(b)[0] for b in corpus)


def recent_window_blocks(corpus: Sequence[dict], n: int) -> list[dict]:
    """The last *n* blocks of the active session, in time order."""
    if n < 1:
        raise RecentWindowError(f"window size must be at least 1, got {n}")
    active = _active_session(corpus)
    session = sorted((b for b in corpus if _dia_key(b)[0] == active), key=_dia_key)
    return session[-n:]


def apply_recent_window(ranked: Sequence[dict], corpus: Sequence[dict], *, n: int, k: int) -> list[dict]:
    """Window lane first (unscored), then the top *k* ranked blocks of older sessions."""
    if n < 1:
        raise RecentWindowError(f"window size must be at least 1, got {n}")
    if k < 0:
        raise RecentWindowError(f"top-k must be non-negative, got {k}")
    active = _active_session(corpus)
    session_size = sum(1 for b in corpus if _dia_key(b)[0] == active)
    if session_size < n:
        return list(ranked)
    window = [dict(b, score=0.0, recent_window=True) for b in recent_window_blocks(corpus, n)]
    older = [b for b in ranked if _dia_key(b)[0] != active]
    return window + older[:k]
