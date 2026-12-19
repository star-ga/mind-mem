# Copyright (c) 2026 STARGA, Inc. All rights reserved.
"""The pre-push hook runs the memory contract swap guard (U.4) on a push to main.

Main lands by direct push, so a swap that breaks U.2 must be refused before it
reaches main. The hook checks the commit main holds now against the commit the
push would make it hold, and leaves pushes to other branches to the identity
check alone.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOOK = REPO / "scripts" / "pre-push-hook.sh"
INVERTED = 'return (-score, "".join(chr(0x10FFFF - ord(c)) for c in stable_id))'
CORRECT = "return (-score, stable_id)"
COPIED = [
    "scripts/check_author_identity.sh",
    "scripts/memory_contract_swap_guard.py",
    "scripts/memory_contract_gate.py",
    "tests/fixtures/memory_contract_v1/corpus.json",
    "tests/fixtures/memory_contract_v1/goldens.json",
]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="the hook is a POSIX shell script",
)


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "STARGA Inc",
        "GIT_AUTHOR_EMAIL": "noreply@star.ga",
        "GIT_COMMITTER_NAME": "STARGA Inc",
        "GIT_COMMITTER_EMAIL": "noreply@star.ga",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def _commit(work: Path, key_body: str, message: str, port_unit: str | None = None) -> str:
    order = work / "src" / "mind_mem" / "topk_order.py"
    order.write_text(order.read_text(encoding="utf-8").replace(INVERTED, key_body).replace(CORRECT, key_body), encoding="utf-8")
    if port_unit:
        (work / "mind").mkdir(exist_ok=True)
        (work / "mind" / port_unit).write_text(f"fn {port_unit.split('.')[0]}() {{}}\n", encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "--allow-empty", "-m", message)
    return _git(work, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pre-push-swap")
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.c"))
    for rel in COPIED:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, root / rel)
    _git(root, "init", "-q", "-b", "main")
    return root


def _push(work: Path, remote_ref: str, local_sha: str, remote_sha: str) -> subprocess.CompletedProcess[str]:
    line = f"refs/heads/x {local_sha} {remote_ref} {remote_sha}\n"
    return subprocess.run(
        ["bash", str(HOOK), "origin", "unused-url"], cwd=work, input=line, capture_output=True, text=True, encoding="utf-8"
    )


def test_a_push_to_main_of_a_swap_that_breaks_u2_is_refused(work: Path) -> None:
    base = _commit(work, CORRECT, "main: canonical")
    head = _commit(work, INVERTED, "swap that breaks the tie-break", port_unit="bm25.mind")
    result = _push(work, "refs/heads/main", head, base)
    assert result.returncode == 1, result.stdout + result.stderr
    assert '"verdict": "fail"' in result.stdout
    assert "memory contract swap guard did not pass" in result.stderr


def test_a_push_to_main_of_a_swap_that_holds_u2_passes(work: Path) -> None:
    base = _commit(work, CORRECT, "main: canonical again")
    head = _commit(work, CORRECT, "swap that keeps U.2", port_unit="rrf.mind")
    result = _push(work, "refs/heads/main", head, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"verdict": "pass"' in result.stdout


def test_a_push_to_another_branch_does_not_run_the_swap_guard(work: Path) -> None:
    base = _commit(work, CORRECT, "base")
    head = _commit(work, INVERTED, "broken swap on a work branch", port_unit="dense.mind")
    result = _push(work, "refs/heads/mm/topic", head, base)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "verdict" not in result.stdout


def test_a_push_to_main_without_the_guard_script_is_refused(work: Path, tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    shutil.copytree(work, bare)
    (bare / "scripts" / "memory_contract_swap_guard.py").unlink()
    head = _git(bare, "rev-parse", "HEAD")
    result = _push(bare, "refs/heads/main", head, _git(bare, "rev-parse", "HEAD~1"))
    assert result.returncode == 1
    assert "refusing to push main unguarded" in result.stderr
