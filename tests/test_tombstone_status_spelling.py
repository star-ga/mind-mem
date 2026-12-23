# Copyright 2026 STARGA, Inc.
"""Every tombstone check of the erase path ignores the spelling of the status.

A block file is hand-editable, so ``Status: Tombstoned`` or ``TOMBSTONED`` is
the same tombstone as ``tombstoned``. Each check goes through the one helper
:func:`mind_mem.derivation_closure.is_tombstoned`:

* the SQL predicate of the released-row window (``mm_is_tombstoned``),
* the withheld count of the index status,
* the copies a tombstone write skips, and the copies a write check skips.

The late pass and the plan are pinned in ``test_erase_already_tombstoned``,
the release set and the admission predicate in ``test_erase_index_seams`` and
``test_derivation_closure``. The static check closes the class: no module of
the erase path compares a status with the tombstone text by itself.
"""

from __future__ import annotations

import ast
import os
import sqlite3
from pathlib import Path

import pytest
from test_erase_already_tombstoned import DERIVED, SOURCE, _respell, seed_one_derivation

from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init

TERM = "zqprobespell"
T = "INBOX-20260101-001"
CAPITALISED = ("Tombstoned", "TOMBSTONED", " tombstoned ")
#: The modules of the erase path whose status checks must go through the one helper.
ERASE_PATH = (
    "admissibility",
    "block_lineage",
    "derivation_closure",
    "derivation_corpora",
    "governance_gate",
    "lineage_kinds",
    "read_own_write",
    "sqlite_index",
)
SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"


@pytest.mark.parametrize("status", ("tombstoned", *CAPITALISED, "Tombstoned\n"))
def test_the_helper_reads_every_spelling_as_a_tombstone(status: str) -> None:
    from mind_mem.derivation_closure import is_tombstoned

    assert is_tombstoned(status)


@pytest.mark.parametrize("status", ("active", "pending", "tombstone", "", None, 0))
def test_the_helper_reads_other_statuses_as_live(status: object) -> None:
    from mind_mem.derivation_closure import is_tombstoned

    assert not is_tombstoned(status)


def _released(tmp_path: Path, status: str) -> list[str]:
    from mind_mem.sqlite_index import build_index, query_index

    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    blk = {"_id": T, "Statement": f"{TERM} erased", "Date": "2026-01-01", "Status": status, "Type": "inbox"}
    (Path(ws) / "memory" / "INBOX.md").write_text(_render_block(blk), encoding="utf-8")
    build_index(ws, incremental=False)
    rel = {"_id": "D-20260102-001", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
    rel["Releases"] = [T]
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(rel), encoding="utf-8")  # no reindex
    return [hit["_id"] for hit in query_index(ws, TERM, limit=10, rerank=False)]


def test_positive_control_a_released_pending_row_is_served(tmp_path: Path) -> None:
    assert _released(tmp_path, "pending") == [T]


@pytest.mark.parametrize("status", CAPITALISED[:2])
def test_a_capitalised_tombstone_is_not_released(tmp_path: Path, status: str) -> None:
    hits = _released(tmp_path, status)
    assert T not in hits, f"the released-row window served a tombstone spelled {status!r}: {hits}"


def test_the_withheld_count_holds_a_released_capitalised_tombstone(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sqlite_index

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE blocks (id TEXT, status TEXT)")
    rows = [("A", "active"), ("P", "pending"), ("T1", "Tombstoned"), ("T2", "TOMBSTONED")]
    conn.executemany("INSERT INTO blocks VALUES (?, ?)", rows)
    monkeypatch.setattr(sqlite_index, "_release_set", lambda _ws: frozenset({"P", "T1", "T2"}))
    assert sqlite_index._indexed_block_counts(conn, "unused") == (2, 2), "a released tombstone was counted as admitted"


def _corpus_copy(status: object, *, writable: bool) -> object:
    from mind_mem.derivation_corpora import Copy, Corpus

    return Copy(Corpus("shared", None, None, writable=writable), None, status)


@pytest.mark.parametrize("status", CAPITALISED)
def test_a_write_check_skips_a_capitalised_tombstone(status: str) -> None:
    from mind_mem.derivation_corpora import unwritable

    assert unwritable("IMP-X", [_corpus_copy("active", writable=False)]) is not None, "positive control"
    assert unwritable("IMP-X", [_corpus_copy(status, writable=False)]) is None


@pytest.mark.parametrize("status", CAPITALISED[:2])
def test_a_tombstone_write_skips_a_capitalised_tombstone(tmp_path: Path, status: str) -> None:
    from mind_mem.derivation_closure import plan_delete, tombstone_closure
    from mind_mem.governance_gate import get_gate

    ws, path = seed_one_derivation(tmp_path)
    plan = plan_delete(ws, {SOURCE})
    assert tombstone_closure(get_gate(ws), plan, "test", "") == (DERIVED,), "positive control: a live copy is written"
    _respell(path, status)
    assert tombstone_closure(get_gate(ws), plan, "test", "") == (), f"a tombstone spelled {status!r} was written again"
    assert f"Status: {status}" in path.read_text(encoding="utf-8")


def _own_comparisons(tree: ast.AST) -> list[int]:
    """Lines that compare with the tombstone text outside :func:`is_tombstoned`, in code or in SQL text."""
    found: list[int] = []

    def visit(node: ast.AST, inside_helper: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inside_helper = node.name == "is_tombstoned"
        if not inside_helper and isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                text = side.value if isinstance(side, ast.Constant) and isinstance(side.value, str) else None
                name = side.id if isinstance(side, ast.Name) else side.attr if isinstance(side, ast.Attribute) else None
                if (text is not None and text.strip().lower() == "tombstoned") or name == "TOMBSTONE_STATUS":
                    found.append(node.lineno)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "'tombstoned'" in node.value.lower():
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, inside_helper)

    visit(tree, False)
    return found


def test_the_scan_finds_a_status_compared_by_itself() -> None:
    planted = 'def f(s, c):\n    g = lambda x: x == "tombstoned"\n    return c.status != TOMBSTONE_STATUS or "status = \'Tombstoned\'"\n'
    assert _own_comparisons(ast.parse(planted)) == [2, 3, 3], "positive control: the scan sees each own comparison"
    assert _own_comparisons(ast.parse('def is_tombstoned(s):\n    return s.lower() == "tombstoned"\n')) == []


@pytest.mark.parametrize("module", ERASE_PATH)
def test_no_erase_path_module_compares_a_status_by_itself(module: str) -> None:
    tree = ast.parse((SRC / f"{module}.py").read_text(encoding="utf-8"))
    assert _own_comparisons(tree) == [], f"{module} compares a status with the tombstone text outside is_tombstoned"
