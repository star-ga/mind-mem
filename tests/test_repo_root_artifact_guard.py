# Copyright 2026 STARGA, Inc.
"""Guard: a test run that leaves a key folder (``.mind-mem-keys``) in the repo root fails.

A test that starts an encrypted store on a relative or default workspace writes
the salt into the folder it runs from, and a commit of the tree then carries a
test artifact. The root ``conftest.py`` checks the repo root when the session
ends. These tests run that same ``conftest.py`` in a copy of the root with a
planted test, so the check is seen to fail and to pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import mind_mem

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(mind_mem.__file__).resolve().parents[1]

PLANT = """
import os


def test_writes_a_key_folder_where_it_runs():
    os.makedirs(".mind-mem-keys", exist_ok=True)
    with open(os.path.join(".mind-mem-keys", "salt"), "wb") as fh:
        fh.write(bytes(32))
"""
CLEAN = """
def test_writes_nothing():
    assert True
"""


def _run(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(ROOT / "conftest.py", root / "conftest.py")
    (root / "tests").mkdir()
    shutil.copy(ROOT / "tests" / "_network_guard.py", root / "tests" / "_network_guard.py")  # the plugin that conftest.py loads
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "test_planted.py").write_text(body, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("MIND_MEM_WORKSPACE", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_planted.py"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
        check=False,
    )


def test_a_planted_key_folder_in_the_root_fails_the_session(tmp_path) -> None:
    result = _run(tmp_path, PLANT)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 passed" in result.stdout, result.stdout
    assert ".mind-mem-keys" in result.stdout, result.stdout


def test_control_a_clean_run_passes(tmp_path) -> None:
    result = _run(tmp_path, CLEAN)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_repo_ignores_a_key_folder() -> None:
    probe = subprocess.run(
        ["git", "check-ignore", "-q", ".mind-mem-keys/salt"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if probe.returncode == 128:  # not a git checkout (an sdist): nothing to ignore
        return
    assert probe.returncode == 0, "add .mind-mem-keys/ to .gitignore"
