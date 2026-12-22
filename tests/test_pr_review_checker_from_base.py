"""The pull request review runs the base branch's leak checker and nothing of the pull request before it.

The step read ``git show "$BASE:<checker>" 2>/dev/null || cp <checker>``: any
failed read ran the pull request's own checker. The step now reads the checker
of the base only, with stderr shown, and a failed read fails the job. These
cells run the step's own text, from the workflow file, up to the line that
starts the checker, in real git repositories.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "pr-review.yml"
CHECKER = ".github/scripts/pr_review.py"
READ = 'git show "$BASE:.github/scripts/pr_review.py" > /tmp/pr_review.py'

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the step is bash")


def _before_the_checker() -> list[str]:
    """The step's command lines, in order, up to the line that runs the checker."""
    text = WORKFLOW.read_text(encoding="utf-8")
    step = text[text.index("- name: Review and leak check") :]
    lines = []
    for raw in step[step.index("run: |") + len("run: |") :].splitlines()[1:]:
        line = raw.strip()
        if "python3 /tmp/pr_review.py" in line:
            return lines
        if line and not line.startswith("#"):
            lines.append(line)
    raise AssertionError("the step never runs /tmp/pr_review.py")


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


def _run(repo: Path, tmp_path: Path, base: str) -> tuple[int, str, str]:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    script = "\n".join(_before_the_checker()).replace("/tmp/", f"{out}/")
    env = {**os.environ, "BASE": base, "CLAUDE_CODE_OAUTH_TOKEN": ""}
    done = subprocess.run(["bash", "-e", "-c", script], cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
    picked = out / "pr_review.py"
    return done.returncode, picked.read_text(encoding="utf-8") if picked.exists() else "", done.stderr


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    return path


def test_the_base_checker_runs_and_not_the_one_the_pull_request_changed(repo: Path, tmp_path: Path) -> None:
    base = _commit(repo, CHECKER, "print('base checker')\n")
    _commit(repo, CHECKER, "print('changed by the pull request')\n")
    code, picked, _ = _run(repo, tmp_path, base)
    assert code == 0 and picked == "print('base checker')\n"


def test_a_base_that_is_absent_fails_the_step_with_its_error_shown(repo: Path, tmp_path: Path) -> None:
    _commit(repo, CHECKER, "print('checker')\n")
    code, _, err = _run(repo, tmp_path, "deadbeef" * 5)
    assert code != 0 and err.strip()


def test_a_base_without_the_checker_fails_the_step(repo: Path, tmp_path: Path) -> None:
    base = _commit(repo, "README.md", "one")
    _commit(repo, CHECKER, "print('the pull request adds one')\n")
    code, _, err = _run(repo, tmp_path, base)
    assert code != 0 and "pr_review.py" in err


def test_the_step_runs_no_file_of_the_checkout_before_the_checker() -> None:
    lines = _before_the_checker()
    assert READ in lines and not any("2>/dev/null" in line or "|| cp" in line for line in lines)
    for line in lines:
        rest = line.replace('"$BASE:.github/scripts/pr_review.py"', "")
        assert not re.search(r"scripts/|\.github/|(^|\s)\./", rest), line
