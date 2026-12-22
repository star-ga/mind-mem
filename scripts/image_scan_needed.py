#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Decide whether the image scan of the security workflow runs: print ``changed=true`` or ``changed=false``.

Only a diff that ran and succeeded, and that names no image file, skips the
scan; renames are off, so a file moved away from an image path is named too.
A scheduled run, a push with no earlier commit to compare (a new branch,
whose ``before`` is all zeros or empty), a range with no end, and a diff that
fails (for example because the base commit is not in a shallow clone) each
run it. The event values come in through the environment, never through the
text of a shell command: ``EVENT_NAME``, ``BASE_SHA`` and ``HEAD_SHA`` (a pull
request) and ``BEFORE_SHA`` (a push). Run in the checkout; the line for
``$GITHUB_OUTPUT`` goes to stdout and the reason to stderr. Any error of this
script itself exits non-zero, which fails the job.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence

IMAGE_FILE = re.compile(r"Dockerfile|deploy/docker/")

Git = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _git(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=False)


def decide(env: Mapping[str, str], git: Git = _git) -> tuple[bool, str]:
    """``(scan, why)`` for one run of the workflow."""
    event = env.get("EVENT_NAME", "")
    if event == "schedule":
        return True, "a scheduled run scans every time"
    if event == "pull_request":
        base, head = env.get("BASE_SHA", ""), env.get("HEAD_SHA", "")
    else:
        base, head = env.get("BEFORE_SHA", ""), "HEAD"  # all zeros on a new branch: the diff fails and the scan runs
    if not base or not head:
        return True, "the range to compare has no start or no end (a first push or an event without one)"
    diff = git(["diff", "--name-only", "--no-renames", "--end-of-options", base, head, "--"])
    if diff.returncode != 0:
        first = (diff.stderr.strip().splitlines() or ["no message"])[0]
        return True, f"the diff of {base}..{head} failed ({first}), so its result cannot skip the scan"
    hits = [name for name in diff.stdout.splitlines() if IMAGE_FILE.search(name)]
    if hits:
        return True, f"an image file changed: {', '.join(hits[:5])}"
    return False, f"the diff of {base}..{head} succeeded and names no image file"


def main() -> int:
    scan, why = decide(os.environ)
    print(f"changed={'true' if scan else 'false'}")
    print(("running the image scan: " if scan else "skipping the image scan: ") + why, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
