"""On a new branch the identity check reads every commit that origin/main does not have, not only the tip.

The step checked ``HEAD~1..HEAD`` when the event's base was zero or empty, so
the earlier commits of a new branch's first push were never read.
``scripts/author_identity_range.py`` now names every commit of the head that
``origin/main`` does not have, and fails when ``origin/main`` cannot be read.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "author_identity_range.py"
CHECK = ROOT / "scripts" / "check_author_identity.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
HOUSE = ("STARGA Inc", "noreply@star.ga")
OTHER = ("Other Person", "other@example.invalid")


def _git(repo: Path, *args: str, who: tuple[str, str] = HOUSE) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": who[0], "GIT_AUTHOR_EMAIL": who[1], "GIT_COMMITTER_NAME": who[0], "GIT_COMMITTER_EMAIL": who[1]}
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, encoding="utf-8", env=env
    ).stdout.strip()


def _commit(repo: Path, name: str, who: tuple[str, str] = HOUSE) -> str:
    (repo / name).write_text(name, encoding="utf-8")
    _git(repo, "add", name, who=who)
    _git(repo, "commit", "-q", "-m", name, who=who)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """A clone with the full history and origin/main, as the job checks it out, on a new branch of three commits."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _commit(origin, "README.md")
    path = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", origin.as_uri(), str(path)], check=True, capture_output=True)
    _git(path, "checkout", "-q", "-b", "feature")
    _commit(path, "one.txt", who=OTHER)
    _commit(path, "two.txt")
    _commit(path, "three.txt")
    return path


def _range(repo: Path, base: str, head: str) -> tuple[int, str]:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), base, head], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return done.returncode, done.stdout.strip()


@pytest.mark.parametrize("base", ["0" * 40, ""])
def test_a_new_branch_checks_every_commit_that_origin_main_does_not_have(clone: Path, base: str) -> None:
    head = _git(clone, "rev-parse", "HEAD")
    code, found = _range(clone, base, head)
    assert code == 0
    assert _git(clone, "rev-list", "--count", found) == "3"


def test_a_base_is_used_as_it_is(clone: Path) -> None:
    head = _git(clone, "rev-parse", "HEAD")
    assert _range(clone, "abc123", head) == (0, f"abc123..{head}")


def test_no_origin_main_fails(clone: Path) -> None:
    _git(clone, "update-ref", "-d", "refs/remotes/origin/main")
    assert _range(clone, "0" * 40, _git(clone, "rev-parse", "HEAD")) == (1, "")


def test_no_head_fails(clone: Path) -> None:
    assert _range(clone, "0" * 40, "")[0] == 1


@pytest.mark.skipif(shutil.which("bash") is None, reason="the identity check is a bash script")
def test_an_earlier_commit_of_a_new_branch_with_another_identity_fails_the_check(clone: Path) -> None:
    head = _git(clone, "rev-parse", "HEAD")
    tip_only = subprocess.run(["bash", str(CHECK), "range", f"{head}~1..{head}"], cwd=clone, capture_output=True, check=False)
    assert tip_only.returncode == 0  # what the step checked before: the tip passes
    found = _range(clone, "0" * 40, head)[1]
    every = subprocess.run(["bash", str(CHECK), "range", found], cwd=clone, capture_output=True, check=False)
    assert every.returncode == 1


def test_the_step_takes_its_range_from_the_script() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    step = text[text.index("- name: Check commit author identity") :][:1200]
    assert 'RANGE=$(python3 scripts/author_identity_range.py "$BASE" "$HEAD_SHA")' in step
    assert "~1.." not in step
