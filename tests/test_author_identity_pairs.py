# Copyright 2026 STARGA, Inc.
"""The identity guard accepts a name AND e-mail pair, never a name or e-mail alone.

Two pairs are allowed for author and committer: the house pair
(``STARGA Inc`` or ``STARGA Inc.`` with ``noreply@star.ga``) and one more pair
(``Nikolai Nedovodin`` with ``info@star.ga``). A commit passes only when its
author pair and its committer pair are each an allowed pair. The test drives
the real script in a temporary repository, in range mode and in staged mode.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="the guard is a POSIX shell script",
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_author_identity.sh"
Pair = tuple[str, str]
STARGA: Pair = ("STARGA Inc", "noreply@star.ga")
STARGA_DOT: Pair = ("STARGA Inc.", "noreply@star.ga")
OWNER: Pair = ("Nikolai Nedovodin", "info@star.ga")
BOT: Pair = ("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com")

OTHER: list[Pair] = [
    ("Someone Else", "someone@example.com"),
    ("Nikolai Nedovodin", "noreply@star.ga"),  # owner name, house e-mail
    ("STARGA Inc", "info@star.ga"),  # house name, owner e-mail
    ("STARGA Inc.", "info@star.ga"),
    ("Nikolai Nedovodin", "someone@example.com"),
    ("nikolai nedovodin", "info@star.ga"),  # the name is case sensitive
    ("STARGA, Inc.", "noreply@star.ga"),
]
EMPTY: Pair = ("", "")  # git refuses to commit with it; only the staged mode can see it


def _env(author: Pair, committer: Pair) -> dict[str, str]:
    return {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_AUTHOR_NAME": author[0],
        "GIT_AUTHOR_EMAIL": author[1],
        "GIT_COMMITTER_NAME": committer[0],
        "GIT_COMMITTER_EMAIL": committer[1],
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }


def _git(cwd: Path, *args: str, author: Pair = STARGA, committer: Pair | None = None) -> str:
    env = _env(author, committer or author)
    out = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True, encoding="utf-8")  # noqa: S603, S607
    return out.stdout.strip()


def _commit(cwd: Path, name: str, author: Pair = STARGA, committer: Pair | None = None) -> None:
    (cwd / name).write_text(name, encoding="utf-8")
    _git(cwd, "add", name)
    _git(cwd, "-c", "user.useConfigOnly=false", "commit", "-q", "--no-verify", "-m", f"chore: {name}", author=author, committer=committer)


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "base.txt")
    return tmp_path


def _range(repo: Path, base: str = "HEAD~1") -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603, S607
        ["bash", str(SCRIPT), "range", f"{base}..HEAD"],
        cwd=repo,
        env=_env(STARGA, STARGA),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def _staged(repo: Path, author: Pair, committer: Pair) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603, S607
        ["bash", str(SCRIPT), "staged"],
        cwd=repo,
        env=_env(author, committer),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def _label(pair: Pair) -> str:
    return f"{pair[0] or 'empty'}|{pair[1] or 'empty'}"


# ---- range mode ---------------------------------------------------------------


@pytest.mark.parametrize("pair", [STARGA, STARGA_DOT, OWNER], ids=_label)
def test_range_allowed_pair_passes(tmp_path: Path, pair: Pair) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", pair)
    out = _range(repo)
    assert out.returncode == 0, out.stderr
    assert "checked 1 commit" in out.stdout


@pytest.mark.parametrize("pair", OTHER, ids=_label)
def test_range_other_identity_is_refused(tmp_path: Path, pair: Pair) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", pair)
    out = _range(repo)
    assert out.returncode == 1, out.stdout
    assert "non-STARGA identity" in out.stderr


@pytest.mark.parametrize("bad", OTHER, ids=_label)
def test_range_bad_committer_is_refused_with_good_author(tmp_path: Path, bad: Pair) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", OWNER, bad)
    assert _range(repo).returncode == 1


@pytest.mark.parametrize("bad", OTHER, ids=_label)
def test_range_bad_author_is_refused_with_good_committer(tmp_path: Path, bad: Pair) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", bad, STARGA)
    assert _range(repo).returncode == 1


@pytest.mark.parametrize(("author", "committer"), [(OWNER, STARGA), (STARGA, OWNER), (STARGA_DOT, OWNER)], ids=str)
def test_range_owner_and_house_pairs_may_mix_across_roles(tmp_path: Path, author: Pair, committer: Pair) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", author, committer)
    out = _range(repo)
    assert out.returncode == 0, out.stderr


def test_range_one_bad_commit_among_good_ones_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    good: list[str] = []
    _commit(repo, "a.txt", OWNER)
    good.append(_git(repo, "rev-parse", "HEAD"))
    _commit(repo, "b.txt", STARGA)
    good.append(_git(repo, "rev-parse", "HEAD"))
    _commit(repo, "c.txt", ("Nikolai Nedovodin", "noreply@star.ga"))
    bad = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "d.txt", STARGA_DOT)
    good.append(_git(repo, "rev-parse", "HEAD"))
    out = _range(repo, base)
    assert out.returncode == 1
    assert bad in out.stderr
    assert not any(sha in out.stderr for sha in good)  # only the bad commit is named


def test_range_good_commits_only_pass_and_count_them(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "a.txt", OWNER)
    _commit(repo, "b.txt", STARGA)
    _commit(repo, "c.txt", STARGA_DOT, OWNER)
    out = _range(repo, base)
    assert out.returncode == 0, out.stderr
    assert "checked 3 commit" in out.stdout


def test_range_bot_author_is_still_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _commit(repo, "a.txt", BOT, STARGA)
    out = _range(repo)
    assert out.returncode == 0, out.stderr


# ---- staged mode --------------------------------------------------------------


@pytest.mark.parametrize("pair", [STARGA, STARGA_DOT, OWNER], ids=_label)
def test_staged_allowed_pair_passes(tmp_path: Path, pair: Pair) -> None:
    out = _staged(_repo(tmp_path), pair, pair)
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize("pair", [*OTHER, EMPTY], ids=_label)
def test_staged_other_identity_is_refused(tmp_path: Path, pair: Pair) -> None:
    repo = _repo(tmp_path)
    assert _staged(repo, pair, pair).returncode == 1
    assert _staged(repo, pair, STARGA).returncode == 1
    assert _staged(repo, STARGA, pair).returncode == 1


def test_staged_owner_author_with_house_committer_passes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert _staged(repo, OWNER, STARGA).returncode == 0
    assert _staged(repo, STARGA, OWNER).returncode == 0
