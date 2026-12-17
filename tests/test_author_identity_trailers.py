# Copyright 2026 STARGA, Inc.
"""Gate G-9: the range check of ``check_author_identity.sh`` refuses a message trailer.

Positive control: a commit whose message carries a co-author line fails the
range check. Negative control: the same commit without it passes. The trailer
text is built from parts, so this file holds no such line itself.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


def _bash_actually_works() -> bool:
    """True only if `bash` runs a command; on Windows a bare `bash` can be the WSL launcher."""
    try:
        r = subprocess.run(
            ["bash", "-c", "echo mm_bash_ok"], capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace", check=False
        )  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "mm_bash_ok" in (r.stdout or "")


pytestmark = pytest.mark.skipif(not _bash_actually_works(), reason="no usable bash (on Windows a bare `bash` is the WSL launcher)")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_author_identity.sh"
ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "STARGA Inc",
    "GIT_AUTHOR_EMAIL": "noreply@star.ga",
    "GIT_COMMITTER_NAME": "STARGA Inc",
    "GIT_COMMITTER_EMAIL": "noreply@star.ga",
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()  # noqa: S603, S607


def _range_status(tmp_path: Path, message: str) -> subprocess.CompletedProcess[str]:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "chore: base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    _git(tmp_path, "commit", "-q", "-a", "-m", message)
    return subprocess.run(  # noqa: S603
        ["bash", str(SCRIPT), "range", f"{base}..HEAD"],
        cwd=tmp_path,
        env=ENV,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def test_a_clean_message_passes(tmp_path: Path) -> None:
    out = _range_status(tmp_path, "feat: add x")
    assert out.returncode == 0, out.stderr


def test_a_co_author_line_is_refused(tmp_path: Path) -> None:
    out = _range_status(tmp_path, "feat: add x\n\nCo-Authored-" + "By: Someone <someone@example.com>")
    assert out.returncode == 1 and "co-author or generated-with" in out.stderr


def test_a_generated_with_line_is_refused(tmp_path: Path) -> None:
    out = _range_status(tmp_path, "feat: add x\n\nGenerated wi" + "th [Claude Code](https://example.com)")
    assert out.returncode == 1
