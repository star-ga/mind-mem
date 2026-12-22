"""The benchmark step fails on a failed, crashed, empty or unmeasured run, and shows its stderr.

The step ran ``pytest ... 2>/dev/null || echo "No benchmark tests found"``, so
every failure, a crash and a missing plugin printed that line and passed. Its
``-k "benchmark or perf"`` also matched no test that takes the benchmark
fixture, so it measured nothing. ``scripts/benchmark_outcome.py`` now judges the
exit code and the report.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "benchmark_outcome.py"
WORKFLOW = ROOT / ".github" / "workflows" / "benchmark.yml"


def _judge(code: str, report: Path) -> tuple[int, str]:
    done = subprocess.run([sys.executable, str(SCRIPT), code, str(report)], capture_output=True, text=True, encoding="utf-8", check=False)
    return done.returncode, done.stdout.strip()


def _report(tmp_path: Path, benchmarks: object) -> Path:
    path = tmp_path / "benchmark-results.json"
    path.write_text(json.dumps({"benchmarks": benchmarks}), encoding="utf-8")
    return path


def test_a_run_that_measured_benchmarks_passes(tmp_path: Path) -> None:
    code, line = _judge("0", _report(tmp_path, [{"name": "test_small"}]))
    assert code == 0 and "1 benchmark(s) measured" in line


@pytest.mark.parametrize("pytest_code", ["1", "2", "3", "4"])
def test_a_failed_or_crashed_run_fails(tmp_path: Path, pytest_code: str) -> None:
    code, line = _judge(pytest_code, _report(tmp_path, [{"name": "test_small"}]))
    assert code == 1 and f"exit code {pytest_code}" in line


def test_no_test_collected_fails_because_the_suite_holds_benchmarks(tmp_path: Path) -> None:
    code, line = _judge("5", tmp_path / "absent.json")
    assert code == 1 and "collected no test" in line


@pytest.mark.parametrize("benchmarks", [[], None])
def test_a_passed_run_that_measured_nothing_fails(tmp_path: Path, benchmarks: object) -> None:
    code, line = _judge("0", _report(tmp_path, benchmarks))
    assert code == 1 and "holds no benchmark" in line


def test_a_passed_run_without_its_report_fails(tmp_path: Path) -> None:
    code, line = _judge("0", tmp_path / "absent.json")
    assert code == 1 and "cannot be read" in line


def test_a_bad_call_fails() -> None:
    assert _judge("x", Path("y"))[0] == 2


def test_the_suite_holds_tests_that_take_the_benchmark_fixture() -> None:
    """What makes exit 5 a failure: the suite cannot be empty."""
    assert "def test_small(self, benchmark" in (ROOT / "tests" / "test_mic_map_bench.py").read_text(encoding="utf-8")


def test_the_step_shows_stderr_and_lets_the_judge_decide() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    step = text[text.index("- name: Run benchmark suite") : text.index("# Then the recall timing test")]
    assert "2>/dev/null" not in step and "|| echo" not in step and " -k " not in step
    assert "python -m pytest tests/ --benchmark-only --benchmark-json=benchmark-results.json -q || rc=$?" in step
    assert 'python scripts/benchmark_outcome.py "$rc" benchmark-results.json' in step
