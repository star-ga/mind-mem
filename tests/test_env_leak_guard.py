"""The root conftest fails a test that leaves a MIND_MEM_* variable changed, and names it without its value."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "tests" / "fixtures" / "env_leak_probe" / "leak_probe.py"


def _run(selector: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "pytest", f"{PROBE}::{selector}", "-q", "-p", "no:cacheprovider", "-o", "python_files=leak_probe.py"]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)  # nosec B603 - fixed argv


def test_a_direct_write_is_named_and_fails() -> None:
    done = _run("test_probe_leaks_the_config_path")
    assert done.returncode != 0, done.stdout
    assert "MIND_MEM_CONFIG" in done.stdout
    assert "probe-value" not in done.stdout and "probe-value" not in done.stderr


def test_a_monkeypatched_write_passes() -> None:
    done = _run("test_probe_restores_through_monkeypatch")
    assert done.returncode == 0, done.stdout
