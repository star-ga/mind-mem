# Copyright (c) 2026 STARGA, Inc. All rights reserved.
"""The pre-push identity hook checks only commits that origin does not have yet.

A branch that merges main must not be refused for commits main already
published, and a new commit with a foreign identity must still be refused.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOOK = REPO / "scripts" / "pre-push-hook.sh"
GUARD = REPO / "scripts" / "check_author_identity.sh"
ZERO = "0" * 40
STARGA = ("STARGA Inc", "noreply@star.ga")
FOREIGN = ("Someone Else", "someone@example.com")

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="the hook is a POSIX shell script",
)


def _git(cwd: Path, *args: str, who: tuple[str, str] = STARGA) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": who[0],
        "GIT_AUTHOR_EMAIL": who[1],
        "GIT_COMMITTER_NAME": who[0],
        "GIT_COMMITTER_EMAIL": who[1],
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }
    out = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True, encoding="utf-8")
    return out.stdout.strip()


def _commit(cwd: Path, name: str, who: tuple[str, str] = STARGA) -> str:
    (cwd / name).write_text(name, encoding="utf-8")
    _git(cwd, "add", name, who=who)
    _git(cwd, "commit", "-q", "-m", f"add {name}", who=who)
    return _git(cwd, "rev-parse", "HEAD")


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """A clone whose origin main holds one published foreign-identity commit."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "scripts").mkdir()
    shutil.copy2(GUARD, work / "scripts" / "check_author_identity.sh")
    _git(work, "add", "scripts")
    _git(work, "commit", "-q", "-m", "guard")
    _commit(work, "published.txt", who=FOREIGN)  # already on origin: not this push's business
    _git(work, "push", "-q", "origin", "HEAD:main")
    _git(work, "checkout", "-q", "-b", "feature", "HEAD~1")
    _commit(work, "feature.txt")
    _git(work, "push", "-q", "origin", "feature")
    return work


def _run_hook(work: Path, remote_sha: str) -> subprocess.CompletedProcess[str]:
    local_sha = _git(work, "rev-parse", "HEAD")
    line = f"refs/heads/feature {local_sha} refs/heads/feature {remote_sha}\n"
    return subprocess.run(
        ["bash", str(HOOK), "origin", "unused-url"],
        cwd=work,
        input=line,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull},
    )


def test_merging_main_with_a_published_foreign_commit_is_not_refused(clone: Path) -> None:
    remote_sha = _git(clone, "rev-parse", "origin/feature")
    _git(clone, "merge", "-q", "--no-edit", "origin/main")
    res = _run_hook(clone, remote_sha)
    assert res.returncode == 0, res.stderr


def test_a_new_foreign_commit_on_an_existing_branch_is_refused(clone: Path) -> None:
    remote_sha = _git(clone, "rev-parse", "origin/feature")
    _git(clone, "merge", "-q", "--no-edit", "origin/main")
    _commit(clone, "leak.txt", who=FOREIGN)
    res = _run_hook(clone, remote_sha)
    assert res.returncode == 1
    assert "someone@example.com" in res.stderr + res.stdout


def test_a_new_foreign_commit_on_a_new_branch_is_refused(clone: Path) -> None:
    _commit(clone, "leak.txt", who=FOREIGN)
    res = _run_hook(clone, ZERO)
    assert res.returncode == 1
