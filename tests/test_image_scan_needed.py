"""The image scan of the security workflow is skipped only by a diff that succeeded and names no image file.

The old step piped ``git diff`` into ``grep ... || true``. In the shallow
checkout (depth 2) a base commit outside the clone made the diff fail, the
pipe hid it, the result was empty and the scan was a no-op on a green job.
A push of more than one commit, or of a new branch whose ``before`` is all
zeros, did the same. ``scripts/image_scan_needed.py`` now decides, in real
git repositories here: each case that cannot be compared runs the scan.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "image_scan_needed.py"
WORKFLOW = ROOT / ".github" / "workflows" / "security.yml"
ZEROS = "0" * 40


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
def origin(tmp_path: Path) -> Path:
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "README.md", "one")
    return repo


def _shallow(origin: Path, tmp_path: Path) -> Path:
    """A clone of depth 2, as the workflow's checkout makes it."""
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--depth", "2", origin.as_uri(), str(clone)], check=True, capture_output=True)
    return clone


def _run(clone: Path, **env: str) -> tuple[str, str]:
    full = {k: v for k, v in os.environ.items() if k not in ("EVENT_NAME", "BASE_SHA", "HEAD_SHA", "BEFORE_SHA")}
    done = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=clone, env={**full, **env}, capture_output=True, text=True, encoding="utf-8", check=True
    )
    return done.stdout.strip(), done.stderr.strip()


def test_a_pull_request_whose_base_is_not_in_the_clone_runs_the_scan(origin: Path, tmp_path: Path) -> None:
    base = _commit(origin, "src/a.py", "a")
    for n in range(3):
        _commit(origin, f"src/b{n}.py", "b")
    head = _git(origin, "rev-parse", "HEAD")
    out, why = _run(_shallow(origin, tmp_path), EVENT_NAME="pull_request", BASE_SHA=base, HEAD_SHA=head)
    assert out == "changed=true" and "failed" in why


def test_a_new_branch_runs_the_scan(origin: Path, tmp_path: Path) -> None:
    _commit(origin, "src/a.py", "a")
    clone = _shallow(origin, tmp_path)
    assert _run(clone, EVENT_NAME="push", BEFORE_SHA=ZEROS)[0] == "changed=true"
    assert _run(clone, EVENT_NAME="push", BEFORE_SHA="")[0] == "changed=true"


def test_a_push_of_more_than_one_commit_runs_the_scan_when_its_base_is_not_in_the_clone(origin: Path, tmp_path: Path) -> None:
    before = _git(origin, "rev-parse", "HEAD")
    for n in range(3):
        _commit(origin, f"src/c{n}.py", "c")
    out, why = _run(_shallow(origin, tmp_path), EVENT_NAME="push", BEFORE_SHA=before)
    assert out == "changed=true" and "failed" in why


def test_a_push_whose_first_commit_changes_an_image_file_runs_the_scan(origin: Path, tmp_path: Path) -> None:
    before = _git(origin, "rev-parse", "HEAD")
    _commit(origin, "Dockerfile", "FROM scratch")
    _commit(origin, "src/d.py", "d")
    clone = tmp_path / "full"
    subprocess.run(["git", "clone", "-q", origin.as_uri(), str(clone)], check=True, capture_output=True)
    assert _run(clone, EVENT_NAME="push", BEFORE_SHA=before)[0] == "changed=true"


def test_a_diff_that_succeeds_with_no_image_file_skips_the_scan(origin: Path, tmp_path: Path) -> None:
    before = _git(origin, "rev-parse", "HEAD")
    head = _commit(origin, "src/e.py", "e")
    clone = _shallow(origin, tmp_path)
    expected = f"skipping the image scan: the diff of {before}..HEAD succeeded and names no image file"
    assert _run(clone, EVENT_NAME="push", BEFORE_SHA=before) == ("changed=false", expected)
    assert _run(clone, EVENT_NAME="pull_request", BASE_SHA=before, HEAD_SHA=head)[0] == "changed=false"


@pytest.mark.parametrize("name", ["Dockerfile", "deploy/docker/entrypoint.sh", "deploy/docker/Dockerfile"])
def test_an_image_change_runs_the_scan(origin: Path, tmp_path: Path, name: str) -> None:
    before = _git(origin, "rev-parse", "HEAD")
    head = _commit(origin, name, "x")
    clone = _shallow(origin, tmp_path)
    assert _run(clone, EVENT_NAME="pull_request", BASE_SHA=before, HEAD_SHA=head)[0] == "changed=true"
    assert _run(clone, EVENT_NAME="push", BEFORE_SHA=before)[0] == "changed=true"


def test_a_pull_request_without_a_base_runs_the_scan(origin: Path, tmp_path: Path) -> None:
    head = _git(origin, "rev-parse", "HEAD")
    assert _run(_shallow(origin, tmp_path), EVENT_NAME="pull_request", BASE_SHA="", HEAD_SHA=head)[0] == "changed=true"


def test_a_dockerfile_renamed_away_runs_the_scan(origin: Path, tmp_path: Path) -> None:
    _commit(origin, "Dockerfile", "FROM scratch\nRUN true\n" * 20)
    before = _git(origin, "rev-parse", "HEAD")
    (origin / "build").mkdir()
    _git(origin, "mv", "Dockerfile", "build/image.txt")
    _git(origin, "commit", "-q", "-m", "move")
    head = _git(origin, "rev-parse", "HEAD")
    clone = _shallow(origin, tmp_path)
    assert _run(clone, EVENT_NAME="pull_request", BASE_SHA=before, HEAD_SHA=head)[0] == "changed=true"


def test_a_scheduled_run_scans(origin: Path, tmp_path: Path) -> None:
    assert _run(_shallow(origin, tmp_path), EVENT_NAME="schedule")[0] == "changed=true"


def test_the_workflow_decides_with_the_script_and_passes_event_values_through_env() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    step = text[text.index("id: df_changed") : text.index("- name: Build Docker image")]
    run = step[step.index("run:") :]
    assert run.strip() == 'run: python3 scripts/image_scan_needed.py >> "$GITHUB_OUTPUT"'
    assert "${{" not in run and "|| true" not in step
    assert re.search(r"BEFORE_SHA: \$\{\{ github\.event\.before \}\}", step)
