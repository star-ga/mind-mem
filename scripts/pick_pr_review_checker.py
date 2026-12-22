#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Write the leak checker that the pull request review runs: the base branch's, unless the base has none yet.

Usage: ``pick_pr_review_checker.py <base sha> <destination>``, run in the
checkout. The checker of the base decides, so a pull request cannot weaken its
own check. The pull request's own checker (``.github/scripts/pr_review.py`` in
the checkout) is used only when the base commit is present and holds no such
file, which ``git cat-file -e`` tells apart. A base commit that is not in the
clone, and every other failure of the read, exit 1, which fails the job.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

CHECKER = ".github/scripts/pr_review.py"

Git = Callable[[Sequence[str]], "subprocess.CompletedProcess[bytes]"]


def _git(args: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], capture_output=True, check=False)


def pick(base: str, destination: Path, git: Git = _git) -> tuple[bool, str]:
    """``(written, why)``: the checker is written to *destination*, or nothing is and the job is to fail."""
    if not base or git(["cat-file", "-e", f"{base}^{{commit}}"]).returncode != 0:
        return False, f"the base commit {base or '(none)'} is not in this clone"
    if git(["cat-file", "-e", f"{base}:{CHECKER}"]).returncode != 0:
        listed = git(["ls-tree", "--name-only", base, "--", CHECKER])
        if listed.returncode != 0 or listed.stdout.strip():
            return False, f"the base {base} cannot be read for {CHECKER}"
        shutil.copyfile(CHECKER, destination)
        return True, f"the base {base} has no {CHECKER} yet: this pull request's checker runs"
    shown = git(["show", f"{base}:{CHECKER}"])
    if shown.returncode != 0:
        return False, f"{CHECKER} of the base {base} cannot be read"
    destination.write_bytes(shown.stdout)
    return True, f"the checker of the base {base} runs"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: pick_pr_review_checker.py <base sha> <destination>", file=sys.stderr)
        return 2
    written, why = pick(argv[0], Path(argv[1]))
    print(why if written else f"::error::{why}", file=sys.stderr)
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
