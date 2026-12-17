# Copyright 2026 STARGA, Inc.
"""RE-A5/RE-A6: the occurrence verifier enforces the published schema's field types.

A resealed local-audit package whose identity or disclosure block holds a value
the schema rejects must not verify ``locally_consistent``. Each case is checked
against the published schema too, so the verifier and the schema agree.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import mind_mem.receipt_identity as rid
import mind_mem.receipt_occurrences as occ
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run

_SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "docs/specs/retrieval-receipt-occurrences-v1.json").read_text(encoding="utf-8"))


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


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    ws = tmp_path_factory.mktemp("ws")
    (ws / ".mind-mem-ledger").mkdir()
    (ws / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    _append(ws, "0")
    rid.provision(ws)
    _append(ws, "1")
    return json.loads(occ.export_occurrences(ws))


def _resealed(package: dict[str, Any], block: str, field: str, value: Any) -> dict[str, Any]:
    tampered = copy.deepcopy(package)
    tampered[block][field] = value
    tampered["package_sha256"] = occ._digest_of(tampered)
    return tampered


def _schema_accepts(value: dict[str, Any]) -> bool:
    try:
        jsonschema.validate(value, _SCHEMA)
    except jsonschema.ValidationError:
        return False
    return True


def test_the_untampered_package_meets_the_schema_and_verifies(package: dict[str, Any]) -> None:
    assert _schema_accepts(package)
    assert occ.verify_occurrences(occ._canonical(package))["status"] == "locally_consistent"


_BAD = [
    ("identity", "continuity", "refused"),
    ("identity", "continuity", "anything"),
    ("identity", "continuity", None),
    ("identity", "role", "admin"),
    ("identity", "role", 1),
    ("identity", "predecessor", {"x": 1}),
    ("identity", "predecessor", "fork"),
    ("identity", "predecessor", {"ledger_id": "z" * 32, "at_seq": 1, "anchor_row_hash": "a" * 64, "reason": "fork"}),
    ("identity", "predecessor", {"ledger_id": "a" * 32, "at_seq": -1, "anchor_row_hash": "a" * 64, "reason": "fork"}),
    ("identity", "predecessor", {"ledger_id": "a" * 32, "at_seq": True, "anchor_row_hash": "a" * 64, "reason": "fork"}),
    ("identity", "predecessor", {"ledger_id": "a" * 32, "at_seq": 1, "anchor_row_hash": "a" * 63, "reason": "fork"}),
    ("identity", "predecessor", {"ledger_id": "a" * 32, "at_seq": 1, "anchor_row_hash": "a" * 64, "reason": "merge"}),
    ("identity", "predecessor", {"ledger_id": "a" * 32, "at_seq": 1, "anchor_row_hash": "a" * 64, "reason": "fork", "extra": 1}),
    ("identity", "provisioned_at_seq", "1"),
    ("disclosure", "tenant", 12345),
    ("disclosure", "tenant", ""),
    ("disclosure", "tenant", "t" * 129),
    ("disclosure", "tenant", ["a"]),
]


@pytest.mark.parametrize(("block", "field", "value"), _BAD, ids=[f"{b}.{f}={v!r}"[:60] for b, f, v in _BAD])
def test_a_value_the_schema_rejects_does_not_verify(package: dict[str, Any], block: str, field: str, value: Any) -> None:
    tampered = _resealed(package, block, field, value)
    assert not _schema_accepts(tampered), "the case must be one the published schema rejects"
    report = occ.verify_occurrences(occ._canonical(tampered))
    assert report["status"] == "malformed", report
    assert report["checks"] == {"shape": False}


def test_a_well_formed_predecessor_is_accepted_by_the_shape_check(package: dict[str, Any]) -> None:
    """The positive control: a schema-valid predecessor passes the shape check (the digest still binds it)."""
    pred = {"ledger_id": "a" * 32, "at_seq": 1, "anchor_row_hash": "a" * 64, "reason": "recovery"}
    tampered = _resealed(package, "identity", "predecessor", pred)
    assert _schema_accepts(tampered)
    assert occ._shape(tampered, None) is None


def test_the_report_says_continuity_is_asserted_by_the_exporter(package: dict[str, Any]) -> None:
    """N8: local-audit verify cannot re-derive continuity; the report says whose claim it is."""
    report = occ.verify_occurrences(occ._canonical(package))
    assert report["claims"]["continuity"] == "exporter_asserted"
