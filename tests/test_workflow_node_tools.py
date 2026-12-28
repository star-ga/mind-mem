# Copyright 2026 STARGA, Inc.
"""A CI job with a secret of the repository takes its node tools from a lock file, in a step that is given no secret."""

from __future__ import annotations

import json
import re

from test_workflow_rights import ROOT, SECRET, _commands, _secret_jobs

#: An install that resolves packages at run time, with no lock file that names a hash for each of them.
UNLOCKED = re.compile(r"\bnpm\s+(?:install|i|add)\b|\bnpx\b|\byarn\s+global\b|\bpnpm\s+add\b")
LOCKED = re.compile(r"\bnpm\s+ci\b")


def test_a_job_that_holds_a_secret_installs_no_node_package_outside_of_a_lock_file() -> None:
    found = {name: [c for c in _commands(job) if UNLOCKED.search(c)] for name, job in _secret_jobs().items()}
    assert {name: commands for name, commands in found.items() if commands} == {}


def test_the_step_that_installs_from_the_lock_file_is_given_no_secret() -> None:
    steps = [
        (name, job, step)
        for name, job in _secret_jobs().items()
        for step in job.get("steps", [])
        if LOCKED.search(str(step.get("run", "")))
    ]
    assert [name for name, _job, _step in steps] == ["pr-review.yml:review"]
    assert [name for name, job, step in steps if SECRET.search(f"{job.get('env')} {step}")] == []


def test_the_lock_file_of_the_review_command_has_a_hash_for_each_package() -> None:
    lock = json.loads((ROOT / ".github" / "pr-review" / "package-lock.json").read_text(encoding="utf-8"))
    packages = {name: entry for name, entry in lock["packages"].items() if name}
    assert packages
    assert [name for name, entry in packages.items() if not str(entry.get("integrity", "")).startswith("sha512-")] == []
