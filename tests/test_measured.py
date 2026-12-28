# Copyright 2026 STARGA, Inc.
"""The time limits of the tests: slow work fails, a pause of the host does not."""

from __future__ import annotations

import time
from collections.abc import Callable

import _measured
import pytest


def _clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Replace the processor clock by one that only moves when the work says so."""
    now = [0.0]
    monkeypatch.setattr(_measured.time, "process_time", lambda: now[0])

    def spend(seconds: float) -> None:
        now[0] += seconds

    return spend


def test_quadratic_work_fails_and_one_slow_run_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    spend = _clock(monkeypatch)
    with pytest.raises(AssertionError, match="super-linear"):
        _measured.assert_linear(lambda: spend(1.0), lambda: spend(4.0))
    pauses = iter([0.6, 0.0])  # the first run of the full input meets a pause
    _measured.assert_linear(lambda: spend(0.1), lambda: spend(0.2 + next(pauses)))
    with pytest.raises(AssertionError, match="super-linear"):
        _measured.assert_linear(lambda: spend(20.0), lambda: spend(40.0))  # linear and over the cap


def test_work_over_its_limit_fails_and_gives_its_result_under_it(monkeypatch: pytest.MonkeyPatch) -> None:
    spend = _clock(monkeypatch)
    runs: list[int] = []
    with pytest.raises(AssertionError, match="at best of 5 runs"):
        _measured.within(1.0, lambda: (spend(1.5), runs.append(1)))
    assert len(runs) == _measured.RUNS
    assert _measured.within(1.0, lambda: (spend(0.5), "value")[1]) == "value"


def test_time_in_which_the_process_waits_does_not_count() -> None:
    _measured.within(0.2, lambda: time.sleep(0.5))
