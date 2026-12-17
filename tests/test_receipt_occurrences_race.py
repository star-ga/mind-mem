# Copyright 2026 STARGA, Inc.
"""RE-A3/RE-A8: an identity change racing the capture can never mint a package.

The identity is read before the ledger capture and again after it. A fork (a
new ``ledger_id``) plus one append landing between the two reads used to let
the old id claim a row written after the fork, while the new id claimed the same
seq. Now the export refuses, and a retry exports under the new id only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mind_mem.receipt_identity as rid
import mind_mem.receipt_occurrences as occ
from mind_mem.recall_digests import served_set_digest
from mind_mem.retrieval_receipts import ReceiptUnavailable
from mind_mem.served_ledger import append_served_run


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


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / ".mind-mem-ledger").mkdir()
    (tmp_path / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    _append(tmp_path, "0")
    rid.provision(tmp_path)
    _append(tmp_path, "1")
    return tmp_path


@pytest.mark.parametrize("when", ["before_capture", "after_capture"])
def test_a_fork_racing_the_capture_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    ws = _workspace(tmp_path)
    old_id = rid.load_identity(ws)["ledger_id"]
    real = occ.export_receipt

    def racing(workspace, **kwargs):  # type: ignore[no-untyped-def]
        if when == "before_capture":
            rid.fork(ws)
            _append(ws, "2")
        out = real(workspace, **kwargs)
        if when == "after_capture":
            rid.fork(ws)
            _append(ws, "2")
        return out

    monkeypatch.setattr(occ, "export_receipt", racing)
    with pytest.raises(ReceiptUnavailable, match="identity changed during the capture"):
        occ.export_occurrences(ws)
    monkeypatch.setattr(occ, "export_receipt", real)

    retried = json.loads(occ.export_occurrences(ws))
    new = retried["identity"]
    assert new["ledger_id"] != old_id and new["predecessor"]["ledger_id"] == old_id
    assert [e["seq"] for e in retried["occurrences"]] == [2]  # the new id claims only rows written after the fork
    assert occ.verify_occurrences(occ._canonical(retried))["status"] == "locally_consistent"


def test_an_unchanged_identity_exports_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: an append (no identity change) between the reads is just another row."""
    ws = _workspace(tmp_path)
    real = occ.export_receipt

    def appending(workspace, **kwargs):  # type: ignore[no-untyped-def]
        _append(ws, "2")
        return real(workspace, **kwargs)

    monkeypatch.setattr(occ, "export_receipt", appending)
    package = json.loads(occ.export_occurrences(ws))
    assert [e["seq"] for e in package["occurrences"]] == [1, 2]
