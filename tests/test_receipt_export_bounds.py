# Copyright 2026 STARGA, Inc.
"""Each export refuses a package over its size limit instead of writing it.

The limits are module constants read at call time, so the test lowers one to a
size the fixture package exceeds and expects the refusal. The unlowered export
is the positive control.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mind_mem.receipt_identity as rid
import mind_mem.receipt_occurrences as occ
import mind_mem.retrieval_receipts as receipts
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".mind-mem-ledger").mkdir(parents=True)
    (root / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    for tag in ("0", "1"):
        ids = (f"D-{tag}",)
        append_served_run(
            root,
            query_hash="1" * 64,
            served_digest=served_set_digest(ids),
            ids=ids,
            pipeline_hash="2" * 64,
            index_anchor="3" * 64,
            scoring_instant="2026-12-16",
        )
        if tag == "0":
            rid.provision(root)
    return root


def test_the_receipt_export_refuses_a_package_over_its_limit(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size = len(receipts.export_receipt(ws))
    monkeypatch.setattr(receipts, "DEFAULT_MAX_PACKAGE_BYTES", size - 1)
    with pytest.raises(receipts.ReceiptUnavailable, match="package limit"):
        receipts.export_receipt(ws)


def test_the_receipt_export_accepts_a_package_at_its_limit(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size = len(receipts.export_receipt(ws))
    monkeypatch.setattr(receipts, "DEFAULT_MAX_PACKAGE_BYTES", size)
    assert len(receipts.export_receipt(ws)) == size


def test_the_occurrence_export_refuses_a_package_over_its_limit(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size = len(occ.export_occurrences(ws))
    monkeypatch.setattr(occ, "DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES", size - 1)
    with pytest.raises(occ.ReceiptUnavailable, match="size limit"):
        occ.export_occurrences(ws)


def test_the_occurrence_export_accepts_a_package_at_its_limit(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size = len(occ.export_occurrences(ws))
    monkeypatch.setattr(occ, "DEFAULT_MAX_OCCURRENCE_PACKAGE_BYTES", size)
    assert len(occ.export_occurrences(ws)) == size
