#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Print the commit range whose author and committer identities CI checks.

Usage: ``author_identity_range.py <base sha> <head sha>``, run in a checkout
with the history of ``origin/main`` (fetch-depth 0). With a base, the range is
``<base>..<head>``. With a zero or empty base (a new branch, a first push),
it is every commit of the head that ``origin/main`` does not have, not only
the tip. When ``origin/main`` cannot be read, the script exits 1 and the job
fails, because the commits to check cannot be named.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence

MAIN = "refs/remotes/origin/main"

Git = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _git(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=False)


def commit_range(base: str, head: str, git: Git = _git) -> tuple[str | None, str]:
    """``(range, why)``; ``range`` is ``None`` when the commits to check cannot be named."""
    if not head:
        return None, "no head commit to check"
    if base.strip("0"):
        return f"{base}..{head}", "the commits since the event's base"
    main = git(["rev-parse", "--verify", "--quiet", f"{MAIN}^{{commit}}"])
    if main.returncode != 0 or not main.stdout.strip():
        return None, f"{MAIN} cannot be read, so the commits that this new branch adds cannot be named"
    return f"{main.stdout.strip()}..{head}", "every commit of the head that origin/main does not have"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: author_identity_range.py <base sha> <head sha>", file=sys.stderr)
        return 2
    found, why = commit_range(argv[0], argv[1])
    if found is None:
        print(f"::error::{why}", file=sys.stderr)
        return 1
    print(f"checking {why}", file=sys.stderr)
    print(found)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
