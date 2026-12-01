"""The anatomy generator never leaves a cut-short ANATOMY.md.

Fault (2026-11-30): the pre-commit hook hung at load 62 and left ANATOMY.md
truncated, because the generator wrote the output file in place.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "anatomy.sh"
HOOK = ROOT / "scripts" / "anatomy-hook.sh"
OLD = b"OLD ANATOMY BYTES\n"


def _failing_cat_path(tmp: Path) -> str:
    """A PATH whose `cat` writes a partial line and then fails."""
    stub_dir = tmp / "stubs"
    stub_dir.mkdir()
    cat = stub_dir / "cat"
    cat.write_text("#!/bin/sh\necho PARTIAL\nexit 1\n")
    cat.chmod(cat.stat().st_mode | stat.S_IXUSR)
    return f"{stub_dir}{os.pathsep}{os.environ['PATH']}"


def _project(tmp: Path) -> Path:
    proj = tmp / "proj"
    proj.mkdir()
    (proj / "a.py").write_text('"""doc"""\nx = 1\n')
    (proj / "ANATOMY.md").write_bytes(OLD)
    return proj


def test_failing_generator_keeps_old_bytes(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    env = {**os.environ, "PATH": _failing_cat_path(tmp_path)}
    res = subprocess.run(
        ["bash", str(SCRIPT), ".", "--output", "ANATOMY.md"],
        cwd=proj,
        env=env,
        capture_output=True,
        timeout=60,
    )
    assert res.returncode != 0
    assert (proj / "ANATOMY.md").read_bytes() == OLD
    assert [p.name for p in proj.iterdir() if p.name.startswith(".anatomy.")] == []


def test_successful_run_replaces_file(tmp_path: Path) -> None:
    proj = _project(tmp_path)
    res = subprocess.run(
        ["bash", str(SCRIPT), ".", "--output", "ANATOMY.md"],
        cwd=proj,
        capture_output=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    out = (proj / "ANATOMY.md").read_bytes()
    assert out != OLD and out.startswith(b"# ANATOMY.md")
    assert (proj / "ANATOMY.md").stat().st_mode & 0o777 == 0o644


def test_hook_timeout_keeps_old_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    slow = repo / "scripts" / "anatomy.sh"
    slow.write_text("#!/bin/bash\nsleep 30\n")
    slow.chmod(0o755)
    (repo / "ANATOMY.md").write_bytes(OLD)
    (repo / "f.txt").write_text("x\n")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True, env=env)
    res = subprocess.run(
        ["bash", str(HOOK)],
        cwd=repo,
        env={**env, "ANATOMY_TIMEOUT": "1"},
        capture_output=True,
        timeout=60,
    )
    assert res.returncode == 0
    assert (repo / "ANATOMY.md").read_bytes() == OLD
