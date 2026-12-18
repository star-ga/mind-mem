# Copyright 2026 STARGA, Inc.
"""No tier, ranking, truth or compaction code reads the served ledger.

The served ledger is the evidence every receipt is built from. A reader of it
inside the promotion ladder, the scorer, the truth model or compaction would
turn "what was served" into a ranking input. The rail checks every import form
(``import``, ``from ... import``, ``from . import``, ``importlib.import_module``
and ``__import__``) in each protected module, and a meta-test plants a reader
in each kind of protected code and asserts the rail turns red.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
LEDGER_MODULES = frozenset({"served_ledger"})

#: Tier, ranking, truth and compaction modules. Each must exist, so a rename
#: cannot drop a module from the rail silently.
PROTECTED = frozenset(
    {
        # tiers and lifecycle
        "memory_tiers",
        "consolidation_maturity_gate",
        "cognitive_forget",
        "block_metadata",
        # ranking
        "_recall_core",
        "_recall_scoring",
        "_recall_reranking",
        "hybrid_recall",
        "cross_encoder_reranker",
        "rerank_ensemble",
        "kg_fusion",
        "session_boost",
        # truth
        "truth_score",
        "compiled_truth",
        "trust_scores",
        # compaction
        "compaction",
        "recompaction",
        "recompact_cli",
        "mcp.tools.consolidation",
    }
)


@functools.lru_cache(maxsize=1)
def _read_sources() -> tuple[tuple[str, str], ...]:
    return tuple(_walk())


def _sources() -> dict[str, str]:
    return dict(_read_sources())


def _walk() -> list[tuple[str, str]]:
    return [(".".join(p.relative_to(_SRC).with_suffix("").parts), p.read_text(encoding="utf-8")) for p in sorted(_SRC.rglob("*.py"))]


def _names_the_ledger(text: str) -> bool:
    return any(text == m or text.endswith(f".{m}") for m in LEDGER_MODULES)


def ledger_readers(sources: dict[str, str]) -> set[str]:
    """Every module that imports the served ledger, in any static spelling."""
    found: set[str] = set()
    for module, text in sources.items():
        for node in ast.walk(ast.parse(text)):
            hit = False
            if isinstance(node, ast.Import):
                hit = any(_names_the_ledger(a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                hit = _names_the_ledger(node.module or "") or any(a.name in LEDGER_MODULES for a in node.names)
            elif isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                if func.endswith("import_module") or func == "__import__":
                    strings = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    hit = any(_names_the_ledger(value) for value in strings)
            if hit:
                found.add(module)
    return found


def test_every_protected_module_exists() -> None:
    missing = PROTECTED - set(_sources())
    assert not missing, f"protected modules renamed or removed: {sorted(missing)}; update the rail"


def test_the_rail_sees_the_known_readers() -> None:
    """Not vacuous: the recall entry and the receipt exporter read the ledger today."""
    readers = ledger_readers(_sources())
    assert {"recall", "retrieval_receipts", "receipt_occurrences"} <= readers


def test_no_tier_ranking_truth_or_compaction_module_reads_the_ledger() -> None:
    stray = ledger_readers(_sources()) & PROTECTED
    assert not stray, f"the served ledger is imported by {sorted(stray)}; it must not feed tiers, ranking, truth or compaction"


@pytest.mark.parametrize(
    ("module", "planted"),
    [
        ("memory_tiers", "from mind_mem.served_ledger import read_served_runs as _rs\n"),
        ("compaction", "from . import served_ledger\n"),
        ("truth_score", "import importlib\n_m = importlib.import_module('mind_mem.served_ledger')\n"),
        ("hybrid_recall", "_m = __import__('mind_mem.served_ledger')\n"),
        ("_recall_scoring", "import mind_mem.served_ledger\n"),
        ("mcp.tools.consolidation", "from mind_mem.served_ledger import verify_served_chain\n"),
    ],
)
def test_the_rail_turns_red_on_a_planted_reader(module: str, planted: str) -> None:
    sources = _sources()
    assert module in sources, f"the planted module {module} no longer exists; pick another protected module"
    assert module not in ledger_readers({module: sources[module]})
    assert module in ledger_readers({module: sources[module] + "\n" + planted}), f"rail missed a planted reader in {module}"


#: Receipt modules, for the runtime probe below (the static receipt rail lives
#: in ``test_receipt_isolation_rail.py``).
RECEIPT_MODULES = frozenset({"retrieval_receipts", "receipt_identity", "receipt_occurrences", "mm_cli_receipt_identity"})

_PROBE = """
import importlib, sys
importlib.import_module(sys.argv[1])
watched = set(sys.argv[2].split(","))
print(",".join(sorted(k for k in sys.modules if k.startswith("mind_mem.") and k.rsplit(".", 1)[-1] in watched)))
"""


@pytest.mark.parametrize("module", sorted(PROTECTED))
def test_importing_a_protected_module_loads_no_receipt_or_ledger_module(module: str) -> None:
    """A static rail cannot see a computed module name; a fresh interpreter can.

    Each protected module is imported alone, and the probe lists every receipt
    or served-ledger module that the import loaded, by whatever route.
    """
    import subprocess
    import sys

    watched = ",".join(sorted(RECEIPT_MODULES | LEDGER_MODULES))
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, f"mind_mem.{module}", watched],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env={"PYTHONPATH": str(_SRC.parent), "PATH": "/usr/bin:/bin", "HOME": str(_SRC.parent)},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = proc.stdout.strip()
    assert not loaded, f"importing mind_mem.{module} loaded {loaded}"
