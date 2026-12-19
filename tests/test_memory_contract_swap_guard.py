"""Memory contract v1, U.4: no backend swap ships unless U.2 holds before and after.

The end-to-end cases build a throwaway git repository from this checkout's
``src``: one commit whose vector tie-break is inverted and one whose tie-break is
correct. The guard must refuse a swap whose base did not hold U.2, pass one whose
base and head both hold it, and never run the gate for a change that swaps
nothing.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import memory_contract_swap_guard as swap  # noqa: E402

INVERTED = 'return (-score, "".join(chr(0x10FFFF - ord(c)) for c in stable_id))'
CORRECT = "return (-score, stable_id)"


def test_swap_paths_cover_the_mind_engine_and_the_port() -> None:
    changed = ["mind/bm25.mind", "lib/kernels.c", "libmindmem.so", "src/mind_mem/mind_ffi.py", "src/mind_mem/mind_kernels.py"]
    assert swap.swap_paths(changed + ["README.md", "src/mind_mem/recall.py", "mindful.txt"]) == sorted(changed)


def test_decide_needs_both_before_and_after() -> None:
    assert swap.decide([], None, None) == "not-a-swap"
    assert swap.decide(["mind/rrf.mind"], "pass", "pass") == "pass"
    for before, after in [("fail", "pass"), ("pass", "fail"), ("unverified", "pass"), ("pass", "unverified"), (None, "pass")]:
        assert swap.decide(["mind/rrf.mind"], before, after) == "fail"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _commit_tree(repo: Path, key_body: str, message: str) -> str:
    order = repo / "src" / "mind_mem" / "topk_order.py"
    text = order.read_text(encoding="utf-8")
    text = text.replace(INVERTED, key_body).replace(CORRECT, key_body)
    order.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("swap-guard-repo")
    shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.c"))
    _git(root, "init", "-q")
    return root


def _gate(tree: Path) -> str:
    return swap.run_gate(tree, ROOT)


def test_a_swap_whose_base_broke_u2_is_refused(repo: Path) -> None:
    base = _commit_tree(repo, INVERTED, "base: inverted tie-break")
    head = _commit_tree(repo, CORRECT, "head: canonical tie-break")
    report = swap.guard(base, head, repo=repo, paths=lambda *_: ["mind/bm25.mind"], gate=_gate)
    assert (report["before"], report["after"], report["verdict"]) == ("fail", "pass", "fail")


def test_a_swap_that_holds_u2_before_and_after_passes(repo: Path) -> None:
    base = _commit_tree(repo, CORRECT, "base: canonical")
    head = _commit_tree(repo, CORRECT, "head: canonical")
    report = swap.guard(base, head, repo=repo, paths=lambda *_: ["src/mind_mem/mind_kernels.py"], gate=_gate)
    assert (report["before"], report["after"], report["verdict"]) == ("pass", "pass", "pass")


def test_a_swap_that_breaks_u2_at_head_is_refused(repo: Path) -> None:
    base = _commit_tree(repo, CORRECT, "base: canonical")
    head = _commit_tree(repo, INVERTED, "head: inverted")
    report = swap.guard(base, head, repo=repo, paths=lambda *_: ["lib/kernels.c"], gate=_gate)
    assert (report["before"], report["after"], report["verdict"]) == ("pass", "fail", "fail")


def test_a_change_that_swaps_nothing_never_runs_the_gate(repo: Path) -> None:
    def no_gate(_tree: Path) -> str:
        raise AssertionError("the gate ran for a change that swaps nothing")

    report = swap.guard("HEAD", "HEAD", repo=repo, paths=lambda *_: ["docs/x.md"], gate=no_gate)
    assert report == {"verdict": "not-a-swap", "swap_paths": []}


def test_changed_paths_reads_the_change_range(repo: Path) -> None:
    base = _commit_tree(repo, CORRECT, "base")
    (repo / "mind").mkdir(exist_ok=True)
    (repo / "mind" / "rrf.mind").write_text("fn rrf() {}\n", encoding="utf-8")
    head = _commit_tree(repo, CORRECT, "head adds a port unit")
    assert swap.changed_paths(base, head, cwd=repo) == ["mind/rrf.mind"]


def test_the_guard_checks_the_named_head_not_the_working_tree(repo: Path) -> None:
    base = _commit_tree(repo, CORRECT, "base: canonical")
    head = _commit_tree(repo, INVERTED, "head: inverted, pushed from elsewhere")
    _git(repo, "checkout", "-q", "--detach", base)  # the working tree holds a tree that passes
    try:
        report = swap.guard(base, head, repo=repo, paths=lambda *_: ["mind/bm25.mind"], gate=_gate)
    finally:
        _git(repo, "checkout", "-q", "--detach", head)
    assert (report["before"], report["after"], report["verdict"]) == ("pass", "fail", "fail")


def test_ci_runs_u2_on_both_architectures_and_guards_pull_requests_and_pushes_to_main() -> None:
    text = (ROOT / ".github" / "workflows" / "memory-contract.yml").read_text(encoding="utf-8")
    assert "os: [ubuntu-24.04, ubuntu-24.04-arm]" in text
    assert "python3 scripts/memory_contract_reference.py --check" in text
    assert "python3 scripts/memory_contract_gate.py --source src" in text
    assert 'python3 scripts/memory_contract_swap_guard.py --base "$BASE" --head "$HEAD_SHA"' in text
    assert "continue-on-error" not in text
    job = text[text.index("  swap-guard:") :]
    assert "if:" not in job.split("steps:")[0], "the swap guard must not be limited to pull requests"
    assert "github.event.before" in job and "github.sha" in job
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in text
    assert "|| github.sha }}" in text.split("concurrency:")[1].split("\n")[1]
