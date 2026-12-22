"""The stress job's floor fails a run that passed too few tests, or failed any."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "require_passed_floor.py"


def _report(tmp_path: Path, passed: int, skipped: int = 0, failed: int = 0, errored: int = 0) -> str:
    cases = ["<testcase name='p'/>"] * passed
    cases += ["<testcase name='s'><skipped message='no db'/></testcase>"] * skipped
    cases += ["<testcase name='f'><failure message='x'/></testcase>"] * failed
    cases += ["<testcase name='e'><error message='x'/></testcase>"] * errored
    path = tmp_path / "results.xml"
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>", encoding="utf-8")
    return str(path)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8", check=False)


def test_a_run_at_or_above_the_floor_passes(tmp_path: Path) -> None:
    done = _run(_report(tmp_path, passed=5, skipped=2), "5")
    assert done.returncode == 0 and "passed 5" in done.stdout and "skipped 2" in done.stdout


def test_a_mass_skip_below_the_floor_fails(tmp_path: Path) -> None:
    done = _run(_report(tmp_path, passed=4, skipped=400), "5")
    assert done.returncode == 1 and "below the floor of 5" in done.stderr


def test_a_failure_or_an_error_fails_above_the_floor(tmp_path: Path) -> None:
    assert _run(_report(tmp_path, passed=9, failed=1), "5").returncode == 1
    assert _run(_report(tmp_path, passed=9, errored=1), "5").returncode == 1


def test_a_floor_that_is_not_a_number_is_refused(tmp_path: Path) -> None:
    assert _run(_report(tmp_path, passed=9), "many").returncode == 2
