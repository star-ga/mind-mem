#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Judge the benchmark step of the benchmark workflow: exit 0 only when the run passed and measured something.

Usage: ``benchmark_outcome.py <pytest exit code> <benchmark json>``. The suite
may not be empty: ``tests/test_mic_map_bench.py`` holds benchmarks, so pytest's
"no test collected" (exit 5) fails here like any other failure. A run that
exits 0 must also have written its JSON with at least one benchmark, so a
selection that skips every benchmark cannot pass as a measurement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NO_TESTS_COLLECTED = 5


def judge(code: int, report: Path) -> tuple[bool, str]:
    """``(passed, why)`` for one benchmark run."""
    if code == NO_TESTS_COLLECTED:
        return False, "pytest collected no test, and this suite holds benchmarks"
    if code != 0:
        return False, f"the benchmark run failed with pytest exit code {code}"
    try:
        benchmarks = json.loads(report.read_text(encoding="utf-8")).get("benchmarks")
    except (OSError, ValueError) as exc:
        return False, f"the run passed but its report {report} cannot be read ({exc})"
    if not isinstance(benchmarks, list) or not benchmarks:
        return False, f"the run passed but {report} holds no benchmark: every benchmark was skipped or deselected"
    return True, f"{len(benchmarks)} benchmark(s) measured"


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not argv[0].lstrip("-").isdigit():
        print("usage: benchmark_outcome.py <pytest exit code> <benchmark json>", file=sys.stderr)
        return 2
    passed, why = judge(int(argv[0]), Path(argv[1]))
    print(("benchmark step passed: " if passed else "::error::benchmark step failed: ") + why)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
