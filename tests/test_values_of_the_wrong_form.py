# Copyright 2026 STARGA, Inc.
"""A value of the wrong form is refused or left out where it is read; it never becomes a good value or a crash."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mind_mem import block_parser, hybrid_recall
from mind_mem.block_maturity import maturity_score
from mind_mem.block_parser import parse_blocks, parse_text
from mind_mem.hybrid_recall import HybridBackend, validate_recall_config
from mind_mem.recall_attestation import RecallAttestation, resolve_index_anchor, verify_recall_attestation
from mind_mem.verify_cli import EXIT_SNAPSHOT, verify_workspace


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", float("nan"), 10**400])
def test_a_maturity_that_is_no_number_does_not_count(value: Any) -> None:
    block = {"_id": "D-20260101-001", "Status": "active"}
    assert maturity_score({**block, "Maturity": value}) == maturity_score(block)
    assert maturity_score({**block, "Maturity": "0.25"}) == 0.25


RANGE = """[P-20260101-001]
ProposalId: P-20260101-001
Ops:
- op: replace_range
{pad}file: decisions/DECISIONS.md
{pad}range:
{pad}  start: first line
{pad}  end: last line
{pad}target: D-20260101-001
{pad}patch: |
{pad}  new text
"""


@pytest.mark.parametrize("pad", ["  ", "    "])
def test_the_ends_of_a_range_belong_to_the_range(pad: str) -> None:
    op = parse_blocks(RANGE.format(pad=pad))[0]["Ops"][0]
    assert op["range"] == {"start": "first line", "end": "last line"}
    assert op["target"] == "D-20260101-001"
    assert "start" not in op and "end" not in op
    assert "new text" in str(op["patch"])


def test_the_text_of_a_signature_counts_for_the_facts_of_a_block() -> None:
    signature = "- id: CS-one\n  domain: store\n  object: PRJ-store from 2026-02-03\n"
    text = f"[D-20260101-001]\nStatement: one value\nConstraintSignatures:\n{signature}"
    block = parse_blocks(text)[0]
    assert block["_dates"] == ["2026-02-03"]
    assert "PRJ-store" in block["_entities"]


def test_a_block_that_the_size_limit_cuts_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """The line that withholds a block can be behind the cut, so a part of a block is never served."""
    monkeypatch.setattr(block_parser, "MAX_PARSE_SIZE", 400)
    long_block = "[D-20260101-002]\nStatement: " + "x " * 300 + "\nStatus: quarantined\n"
    assert parse_text(long_block, "DECISIONS.md") == []
    first = "[D-20260101-001]\nStatement: a value\nStatus: active\n\n"
    assert [block["_id"] for block in parse_text(first + long_block, "DECISIONS.md")] == ["D-20260101-001"]
    linked = first + "[D-20260101-002]\nStatement: text\n[a link](x) " + "y " * 300 + "\nStatus: quarantined\n"
    assert [block["_id"] for block in parse_text(linked, "DECISIONS.md")] == ["D-20260101-001"]


def _attestation() -> dict[str, Any]:
    from test_recall_attestation_v2 import _att  # the one builder of a good record

    return dict(_att().to_dict())


def test_an_attestation_with_a_value_of_another_type_is_refused() -> None:
    good = _attestation()
    assert verify_recall_attestation(good) is True
    for field, value in (
        ("attestation_hash", 7),
        ("attestation_hash", None),
        ("result_count", float("inf")),
        ("result_count", float("nan")),
    ):
        assert verify_recall_attestation({**good, field: value}) is False, field
    with pytest.raises(ValueError):
        RecallAttestation.from_dict({**good, "result_count": float("inf")})


def test_a_head_row_of_another_form_is_no_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import recall_attestation

    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "hash_chain_v2.db").write_bytes(b"x")

    class Chain:
        def get_latest(self, n: int) -> list[Any]:
            return [object()]

    monkeypatch.setattr(recall_attestation.HashChainV2, "open_readonly", staticmethod(lambda path: Chain()))
    assert resolve_index_anchor(str(tmp_path)).resolved is False


@pytest.mark.parametrize("value", ["nan", float("nan"), float("inf"), "inf"])
@pytest.mark.parametrize("key", ["rrf_k", "bm25_weight", "vector_weight"])
def test_a_search_weight_that_is_no_number_falls_back(key: str, value: Any) -> None:
    given = {key: value, "vector_enabled": False}
    assert validate_recall_config(given) == [f"{key} must be a finite number, got {float(value)}"]
    backend = HybridBackend(given)
    assert getattr(backend, key) == {"rrf_k": 60, "bm25_weight": 1.0, "vector_weight": 1.0}[key]
    assert given == {key: value, "vector_enabled": False}, "the settings of the caller stay as they are"


def test_a_rerank_depth_below_the_limit_does_not_shorten_the_answer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[int] = []
    backend = HybridBackend({"vector_enabled": False})
    monkeypatch.setattr(backend, "_cross_encoder_active", lambda *a, **k: True)
    monkeypatch.setattr(backend, "_bm25_search", lambda *a, **k: [{"_id": f"D-20260101-{n:03d}", "score": 1.0} for n in range(20)])

    def rerank(query: str, hits: list[dict[str, Any]], limit: int, *, rerank_depth: int, **_: Any) -> list[dict[str, Any]]:
        seen.append(rerank_depth)
        return hits[:rerank_depth][:limit]

    monkeypatch.setattr(backend, "_maybe_cross_encoder_rerank", rerank)
    backend.search("a value", str(tmp_path), limit=10, rerank_depth=3)
    assert seen and min(seen) >= 10


def test_a_dropped_vector_leg_puts_no_block_into_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_hybrid_degraded_marker import _make_workspace, _seed_inert_index

    from mind_mem import vector_inertness

    vector_inertness.reset_cache()
    ws = _make_workspace()
    _seed_inert_index(ws)
    backend = HybridBackend({"vector_enabled": True})
    backend._vector_available = True
    monkeypatch.setattr(backend, "_vector_search", lambda *a, **k: [{"_id": "D-20990101-001", "score": 0.9}])
    lists: list[list[list[dict[str, Any]]]] = []
    fuse = hybrid_recall.rrf_fuse
    monkeypatch.setattr(hybrid_recall, "rrf_fuse", lambda **k: (lists.append(k["ranked_lists"]), fuse(**k))[1])
    backend.search("capital of France", ws, limit=5)
    vector_inertness.reset_cache()
    assert lists and all(ranked[1] == [] for ranked in lists)


def test_the_metadata_table_of_an_old_version_gets_its_column_and_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.v4 import block_metadata

    monkeypatch.setattr(block_metadata, "require_enabled", lambda flag: None)
    db = sqlite3.connect(tmp_path / "index.db")
    db.execute("CREATE TABLE block_metadata (block_id TEXT PRIMARY KEY, tags TEXT NOT NULL, ttl_seconds INTEGER, created_at TEXT NOT NULL)")
    db.execute(
        "INSERT INTO block_metadata VALUES ('D-20260101-001', ?, NULL, '2026-01-01')", (json.dumps({"team.owner": "a", 'a"b': "c"}),)
    )
    db.commit()
    db.close()
    block_metadata.ensure_metadata_schema(tmp_path)
    block_metadata.ensure_metadata_schema(tmp_path)
    db = sqlite3.connect(tmp_path / "index.db")
    names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    db.close()
    assert {"idx_block_metadata_created", "idx_block_metadata_updated"} <= names
    # A dot or a quote in a tag name is part of the name.
    assert block_metadata.list_blocks_by_tag(tmp_path, "team.owner", "a") == ["D-20260101-001"]
    assert block_metadata.list_blocks_by_tag(tmp_path, 'a"b', "c") == ["D-20260101-001"]
    assert block_metadata.list_blocks_by_tag(tmp_path, "team", "a") == []


@pytest.mark.parametrize(
    "manifest",
    [
        [],
        "text",
        {"chain_head": 7},
        {"merkle_root": ["a"], "merkle_leaves": [{"block_id": "a", "content_hash": "b"}]},
        {"merkle_root": "a", "merkle_leaves": ["leaf"]},
        {"merkle_root": "a", "merkle_leaves": [{"block_id": "a"}]},
        {"merkle_root": "a", "merkle_leaves": {"block_id": "a", "content_hash": "b"}},
    ],
)
def test_a_snapshot_manifest_of_another_form_is_a_failed_check(tmp_path: Path, manifest: Any) -> None:
    snap = tmp_path / "snapshots" / "one"
    snap.mkdir(parents=True)
    (snap / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_workspace(str(tmp_path), snapshot="snapshots/one")
    assert report.checks["snapshot_anchor"] is False
    assert report.exit_code == EXIT_SNAPSHOT
