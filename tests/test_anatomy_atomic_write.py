"""The anatomy generator never leaves a cut-short ANATOMY.md.

Fault (2026-11-30): the pre-commit hook hung at load 62 and left ANATOMY.md
truncated, because the generator wrote the output file in place.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "anatomy.sh"
HOOK = ROOT / "scripts" / "anatomy-hook.sh"
OLD = b"OLD ANATOMY BYTES\n"


def _bash_actually_works() -> bool:
    """True only if `bash` runs a command (a bare Windows `bash` is the WSL launcher)."""
    try:
        r = subprocess.run(
            ["bash", "-c", "echo mm_bash_ok"], capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "mm_bash_ok" in (r.stdout or "")


pytestmark = pytest.mark.skipif(not _bash_actually_works(), reason="no usable bash (on Windows a bare `bash` is the WSL launcher)")
needs_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="no `timeout` command (base macOS)")


def _failing_cat_path(tmp: Path) -> str:
    """A PATH whose `cat` writes a partial line and then fails."""
    stub_dir = tmp / "stubs"
    stub_dir.mkdir()
    cat = stub_dir / "cat"
    cat.write_text("#!/bin/sh\necho PARTIAL\nexit 1\n", encoding="utf-8")
    cat.chmod(cat.stat().st_mode | stat.S_IXUSR)
    return f"{stub_dir}{os.pathsep}{os.environ['PATH']}"


def _project(tmp: Path) -> Path:
    proj = tmp / "proj"
    proj.mkdir()
    (proj / "a.py").write_text('"""doc"""\nx = 1\n', encoding="utf-8")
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


def _hook_repo(tmp: Path, generator_body: str) -> tuple[Path, dict[str, str]]:
    repo = tmp / "repo"
    (repo / "scripts").mkdir(parents=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    gen = repo / "scripts" / "anatomy.sh"
    gen.write_text(generator_body, encoding="utf-8")
    gen.chmod(0o755)
    (repo / "ANATOMY.md").write_bytes(OLD)
    (repo / "f.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True, env=env)
    return repo, env


@needs_timeout
def test_hook_timeout_keeps_old_bytes(tmp_path: Path) -> None:
    # The stub sleeps far longer than the subprocess timeout below: without the
    # hook's own `timeout`, subprocess.run raises TimeoutExpired and the test fails.
    repo, env = _hook_repo(tmp_path, "#!/bin/bash\nsleep 300\n")
    res = subprocess.run(["bash", str(HOOK)], cwd=repo, env={**env, "ANATOMY_TIMEOUT": "1"}, capture_output=True, timeout=30)
    assert res.returncode == 0
    assert b"left unchanged" in res.stderr
    assert (repo / "ANATOMY.md").read_bytes() == OLD


def test_hook_generator_error_keeps_old_bytes_and_exits_zero(tmp_path: Path) -> None:
    repo, env = _hook_repo(tmp_path, "#!/bin/bash\necho partial\nexit 1\n")
    res = subprocess.run(["bash", str(HOOK)], cwd=repo, env=env, capture_output=True, timeout=30)
    assert res.returncode == 0
    assert b"left unchanged" in res.stderr
    assert (repo / "ANATOMY.md").read_bytes() == OLD
