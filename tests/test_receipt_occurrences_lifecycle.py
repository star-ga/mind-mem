# Copyright 2026 STARGA, Inc.
"""RE-A2/RE-A3 on the real lifecycle path, and the exporter's single source.

* A copy whose operator records a move while the old copy keeps writing gives
  two continuous ledgers under one id; the code cannot see the other copy, so
  writer exclusivity is the operator's duty and ``compare_occurrences`` is its
  named detector: it reports the shared seq as ``conflict``.
* The exporter reads only the durable served ledger. A retrieval-log
  observation of the same run changes no exported byte and is never joined in.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import mind_mem.receipt_identity as rid
import mind_mem.receipt_occurrences as occ
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run

_SRC = Path(occ.__file__).resolve().parent


def _append(ws: Path, tag: str) -> None:
    ids = (f"D-{tag}",)
    append_served_run(
        ws,
        query_hash="1" * 64,
        served_digest=served_set_digest(ids),
        ids=ids,
        pipeline_hash="2" * 64,
        index_anchor="3" * 64,
        scoring_instant="2026-12-16",
    )


def _workspace(root: Path) -> Path:
    root.mkdir()
    (root / ".mind-mem-ledger").mkdir()
    (root / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    _append(root, "0")
    rid.provision(root)
    _append(root, "1")
    return root


def test_a_moved_copy_and_a_still_writing_original_are_caught_by_compare(tmp_path: Path) -> None:
    original = _workspace(tmp_path / "a")
    copy = tmp_path / "b"
    shutil.copytree(original, copy)
    rid.record_move(copy)  # the operator asserts the move; the original is not told
    _append(original, "2-original")
    _append(copy, "2-copy")

    assert rid.identity_status(original)["continuity"]["verdict"] == "continuous"
    assert rid.identity_status(copy)["continuity"]["verdict"] == "continuous"
    a, b = occ.export_occurrences(original), occ.export_occurrences(copy)
    assert json.loads(a)["identity"]["ledger_id"] == json.loads(b)["identity"]["ledger_id"]
    assert occ.verify_occurrences(a)["status"] == occ.verify_occurrences(b)["status"] == "locally_consistent"
    verdict = occ.compare_occurrences(a, b)
    assert verdict["verdict"] == "conflict" and verdict["conflicting_seqs"] == [2]


def test_a_retrieval_log_observation_changes_no_exported_byte(tmp_path: Path) -> None:
    from mind_mem.retrieval_graph import log_retrieval

    ws = _workspace(tmp_path / "w")
    before = occ.export_occurrences(ws)
    log_retrieval(str(ws), "a query", [{"_id": "D-1", "score": 1.0}])
    import sqlite3

    with sqlite3.connect(ws / ".mind-mem-index" / "recall.db") as conn:  # the observation really exists
        assert conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0] == 1
    assert occ.export_occurrences(ws) == before


def test_the_exporter_imports_no_other_retrieval_view() -> None:
    """No join with the retrieval log or the accountability views can exist in the receipt code."""
    views = ("retrieval_graph", "accountability_views", "sqlite3", "sqlite_index")
    for name in ("receipt_occurrences", "receipt_identity", "retrieval_receipts"):
        tree = ast.parse((_SRC / f"{name}.py").read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not {m for m in imported if any(m.endswith(v) for v in views)}, (name, sorted(imported))


def test_the_frozen_decisions_claim_no_more_than_the_code_enforces() -> None:
    """N4: writer exclusivity after a move is stated as the operator's duty, with compare as its detector."""
    spec = json.loads((_SRC.parents[1] / "docs/specs/retrieval-receipt-identity-v1.json").read_text(encoding="utf-8"))
    duty = spec["decisions"]["writer_exclusivity"]
    assert "operator" in duty["reason"] and "compare_occurrences" in duty["reason"] and "conflict" in duty["reason"]
    text = json.dumps(spec) + (_SRC.parents[1] / "docs/specs/retrieval-receipt-contract.md").read_text(encoding="utf-8")
    assert "can never share one ledger id" not in text and "cannot share the identity" not in text
