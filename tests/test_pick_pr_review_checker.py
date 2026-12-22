"""The pull request review runs the base branch's leak checker; the pull request's own only when the base has none.

The step ran ``git show "$BASE:<checker>" > ... 2>/dev/null || cp <checker> ...``,
so every failure of the read (a base commit outside the clone among them) ran
the pull request's own checker, which is then free to weaken its check.
``scripts/pick_pr_review_checker.py`` now decides, in real git repositories here.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "pick_pr_review_checker.py"
WORKFLOW = ROOT / ".github" / "workflows" / "pr-review.yml"
CHECKER = ".github/scripts/pr_review.py"


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, encoding="utf-8", env=env
    ).stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _commit(path, "README.md", "one")
    return path


def _pick(repo: Path, base: str, tmp_path: Path) -> tuple[int, str, str]:
    out = tmp_path / "picked.py"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), base, str(out)], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return done.returncode, out.read_text(encoding="utf-8") if out.exists() else "", done.stderr


def test_the_base_checker_runs_when_the_base_holds_one(repo: Path, tmp_path: Path) -> None:
    base = _commit(repo, CHECKER, "base checker")
    _commit(repo, CHECKER, "weakened by the pull request")
    assert _pick(repo, base, tmp_path)[:2] == (0, "base checker")


def test_the_pull_request_checker_runs_only_while_the_base_has_none(repo: Path, tmp_path: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, CHECKER, "first checker")
    code, text, why = _pick(repo, base, tmp_path)
    assert (code, text) == (0, "first checker") and "has no" in why


def test_a_base_commit_outside_the_clone_fails(repo: Path, tmp_path: Path) -> None:
    _commit(repo, CHECKER, "base checker")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--depth", "1", repo.as_uri(), str(clone)], check=True, capture_output=True)
    _commit(repo, CHECKER, "later")
    code, text, why = _pick(clone, "a" * 40, tmp_path)
    assert (code, text) == (1, "") and "not in this clone" in why


@pytest.mark.parametrize("base", ["", "not-a-commit"])
def test_no_base_fails(repo: Path, tmp_path: Path, base: str) -> None:
    _commit(repo, CHECKER, "checker")
    assert _pick(repo, base, tmp_path)[:2] == (1, "")


def test_a_bad_call_fails() -> None:
    assert subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, check=False).returncode == 2


def test_the_review_step_picks_the_checker_with_the_script() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'python3 scripts/pick_pr_review_checker.py "$BASE" /tmp/pr_review.py' in text
    assert "|| cp .github/scripts/pr_review.py" not in text
