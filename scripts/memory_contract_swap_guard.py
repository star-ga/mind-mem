#!/usr/bin/env python3
"""Migration behind parity (memory contract v1, Group U.4).

A change that swaps a Python graph or vector leg for a MIND engine, or that
moves a Pure-MIND port increment of a scoring or graph unit, ships only when
the U.2 gate holds both before and after it.

The guard lists the paths a change touches between ``--base`` and ``--head``.
When none of them is a swap path, it reports ``not-a-swap`` and passes. When
one is, it runs the head's U.2 gate (gate script, corpus and goldens from the
head) twice: once against the base tree's source and once against the head
tree's source. It passes only when both runs pass. A run that failed, crashed or
could not prove which source it imported counts against the change.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Paths whose change swaps a leg for a MIND engine or moves the Pure-MIND port.
SWAP_PATHS = (
    "mind/",
    "lib/",
    "libmindmem.so",
    "src/mind_mem/mind_ffi.py",
    "src/mind_mem/mind_kernels.py",
)

#: The head's contract files; both runs use these, so both check one contract.
CONTRACT_FILES = (
    "scripts/memory_contract_gate.py",
    "tests/fixtures/memory_contract_v1/corpus.json",
    "tests/fixtures/memory_contract_v1/goldens.json",
)


def swap_paths(paths: Iterable[str]) -> list[str]:
    """The changed paths that make the change a swap."""
    hits = [p for p in paths if any(p == s or (s.endswith("/") and p.startswith(s)) for s in SWAP_PATHS)]
    return sorted(set(hits))


def decide(swaps: list[str], before: str | None, after: str | None) -> str:
    """``not-a-swap``, ``pass`` (U.2 held before and after) or ``fail``."""
    if not swaps:
        return "not-a-swap"
    return "pass" if before == "pass" and after == "pass" else "fail"


def changed_paths(base: str, head: str, cwd: Path = ROOT) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def run_gate(tree: Path, contract_root: Path = ROOT) -> str:
    """Run the contract root's gate against *tree*'s ``src``: pass, fail or unverified."""
    gate = contract_root / CONTRACT_FILES[0]
    corpus = contract_root / CONTRACT_FILES[1]
    goldens = contract_root / CONTRACT_FILES[2]
    cmd = [sys.executable, str(gate), "--source", str(tree / "src"), "--corpus", str(corpus), "--goldens", str(goldens)]
    proc = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "HF_HUB_OFFLINE": "1"})
    return {0: "pass", 1: "fail"}.get(proc.returncode, "unverified")


def checkout(rev: str, into: Path, name: str, cwd: Path = ROOT) -> Path:
    """A detached worktree of *rev* at ``into/name``."""
    tree = into / name
    subprocess.run(["git", "worktree", "add", "--detach", str(tree), rev], cwd=cwd, check=True, capture_output=True)
    return tree


def guard(
    base: str,
    head: str,
    *,
    repo: Path = ROOT,
    paths: Callable[[str, str], list[str]] | None = None,
    gate: Callable[[Path], str] | None = None,
) -> dict[str, object]:
    """Check one change of *repo* from *base* to *head*.

    Both sides are checked out as their own worktrees, so the guard checks the
    commits named and never the working tree: a pre-push hook can check the
    ref it is about to publish wherever the checkout stands. The default gate
    is the head's own gate, corpus and goldens.
    """
    listed = paths(base, head) if paths is not None else changed_paths(base, head, cwd=repo)
    swaps = swap_paths(listed)
    if not swaps:
        return {"verdict": decide(swaps, None, None), "swap_paths": []}
    with tempfile.TemporaryDirectory(prefix="swap-guard-") as tmp:
        trees = [checkout(base, Path(tmp), "base", cwd=repo), checkout(head, Path(tmp), "head", cwd=repo)]
        run = gate if gate is not None else (lambda tree: run_gate(tree, trees[1]))
        try:
            before, after = run(trees[0]), run(trees[1])
        finally:
            for tree in trees:
                subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=repo, capture_output=True)
                shutil.rmtree(tree, ignore_errors=True)
    return {"verdict": decide(swaps, before, after), "swap_paths": swaps, "before": before, "after": after}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base commit or ref of the change")
    parser.add_argument("--head", default="HEAD", help="head commit or ref of the change")
    args = parser.parse_args(argv)
    report = guard(args.base, args.head)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["verdict"] in {"pass", "not-a-swap"} else 1


if __name__ == "__main__":
    sys.exit(main())
