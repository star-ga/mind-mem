# Copyright 2026 STARGA, Inc.
"""Limits on the time of a piece of work that one pause of a shared host can not break.

The clock is the processor time of this process: the time in which the host runs something else does not
count. The best of a few runs decides, and a run after a good one is not made. Work that is too slow is too
slow in each run, so it still fails.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
RUNS = 5


def _timed(work: Callable[[], T]) -> tuple[float, T]:
    start = time.process_time()
    result = work()
    return time.process_time() - start, result


def within(limit: float, work: Callable[[], T], what: str = "the work") -> T:
    """Run *work* until one run takes less than *limit* seconds, at most ``RUNS`` times, and return its result."""
    best = float("inf")
    for _ in range(RUNS):
        seconds, result = _timed(work)
        best = min(best, seconds)
        if best < limit:
            return result
    raise AssertionError(f"{what} took {best:.3f}s at best of {RUNS} runs, the limit is {limit}s")


def assert_linear(half: Callable[[], object], full: Callable[[], object], cap: float = 30.0) -> None:
    """*full* is the work of *half* on twice the input: it takes at most three times as long, and less than *cap*."""
    low = high = float("inf")
    for _ in range(RUNS):
        low, high = min(low, _timed(half)[0]), min(high, _timed(full)[0])
        if high < cap and high <= 3.0 * low + 0.25:
            return
    raise AssertionError(f"doubling the input took {high:.2f}s vs {low:.2f}s at best of {RUNS} runs: super-linear")
