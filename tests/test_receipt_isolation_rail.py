# Copyright 2026 STARGA, Inc.
"""RE-A7: no ranking, tier, truth, store or governance code reads a receipt module.

A receipt reader inside the promotion ladder or the scorer would make receipts
a promotion input. The rail covers every receipt module and every import form
(``import``, ``from ... import``, ``from . import``, ``importlib.import_module``
and ``__import__``), and is pinned to the exact modules that read receipts
today. A meta-test plants a reader in each kind of protected code and asserts
the rail turns red.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
RECEIPT_MODULES = frozenset({"retrieval_receipts", "receipt_identity", "receipt_occurrences", "mm_cli_receipt_identity"})

#: The only modules that may import a receipt module: the receipt modules
#: themselves and the command line that exposes them.
ALLOWED_READERS = frozenset(RECEIPT_MODULES | {"mm_cli"})


def _sources() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).with_suffix("")
        out[".".join(rel.parts)] = path.read_text(encoding="utf-8")
    return out


def _names_a_receipt_module(text: str) -> bool:
    return any(text == m or text.endswith(f".{m}") for m in RECEIPT_MODULES)


def receipt_readers(sources: dict[str, str]) -> set[str]:
    """Every module that imports a receipt module, in any spelling."""
    found: set[str] = set()
    for module, text in sources.items():
        for node in ast.walk(ast.parse(text)):
            hit = False
            if isinstance(node, ast.Import):
                hit = any(_names_a_receipt_module(a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                hit = _names_a_receipt_module(node.module or "") or any(a.name in RECEIPT_MODULES for a in node.names)
            elif isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                if func.endswith("import_module") or func == "__import__":
                    strings = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    hit = any(_names_a_receipt_module(value) for value in strings)
            if hit:
                found.add(module)
    return found


def test_the_rail_sees_the_known_readers() -> None:
    """Not vacuous: the command line and the occurrence exporter are seen."""
    readers = receipt_readers(_sources())
    assert {"mm_cli", "mm_cli_receipt_identity", "receipt_occurrences"} <= readers


def test_only_receipt_code_and_the_command_line_read_receipts() -> None:
    stray = receipt_readers(_sources()) - ALLOWED_READERS
    assert not stray, f"receipt modules imported by {sorted(stray)}; receipts must not feed ranking, tiers or governance"


@pytest.mark.parametrize(
    ("module", "planted"),
    [
        ("memory_tiers", "from mind_mem.retrieval_receipts import verify_receipt as _vr\n"),
        ("memory_tiers", "import importlib as _il\n_occ = _il.import_module('mind_mem.receipt_occurrences')\n"),
        ("compaction", "import mind_mem.retrieval_receipts\n"),
        ("_recall_core", "from .receipt_identity import load_identity\n"),
        ("truth_score", "from . import receipt_occurrences\n"),
        ("block_metadata", "_m = __import__('mind_mem.mm_cli_receipt_identity')\n"),
        ("mcp.tools.consolidation", "import importlib\n_m = importlib.import_module('mind_mem.retrieval_receipts')\n"),
    ],
)
def test_the_rail_turns_red_on_a_planted_reader(module: str, planted: str) -> None:
    sources = _sources()
    assert module in sources, f"the planted module {module} no longer exists; pick another protected module"
    sources[module] = sources[module] + "\n" + planted
    assert module in receipt_readers(sources) - ALLOWED_READERS, f"rail missed a planted reader in {module}"
