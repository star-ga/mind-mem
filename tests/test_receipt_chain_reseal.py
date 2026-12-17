# Copyright 2026 STARGA, Inc.
"""RE-A4: the chain layer catches tampering on its own, after the digest layer is resealed.

Every case here rewrites the captured ledger or head, then reseals the package
(ledger_sha256, ledger_bytes, ledger_rows, ledger_identity.size, the head
digests and manifest_sha256) so the byte-digest layer passes. What is left to
catch the tamper is the chain check: the predecessor link or the head sidecar.
Each case is built so exactly one of those two checks can catch it.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

import mind_mem.retrieval_receipts as receipts
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run, decode_row, row_hash


def _workspace(tmp_path: Path, rows: int = 3) -> Path:
    (tmp_path / ".mind-mem-ledger").mkdir()
    (tmp_path / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    for n in range(rows):
        ids = (f"D-20260914-{n:03d}",)
        append_served_run(
            tmp_path,
            query_hash=f"{n + 1}" * 64,
            served_digest=served_set_digest(ids),
            ids=ids,
            pipeline_hash="2" * 64,
            index_anchor="3" * 64,
            scoring_instant="2026-09-14",
        )
    return tmp_path


def _unpack(payload: bytes) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    package = json.loads(payload)
    lines = base64.b64decode(package["ledger_b64"]).decode("utf-8").splitlines()
    head = base64.b64decode(package["head_b64"]).decode("utf-8").strip()
    return package, [json.loads(line) for line in lines], head


def _reseal(package: dict[str, Any], rows: list[dict[str, Any]], head: str) -> bytes:
    """Rewrite the captured bytes and recompute every digest the manifest carries."""
    ledger_raw = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    head_raw = (head + "\n").encode("utf-8")
    manifest = package["manifest"]
    manifest.update(
        ledger_bytes=len(ledger_raw),
        ledger_rows=len(rows),
        ledger_sha256=receipts._sha256(ledger_raw),
        head_bytes=len(head_raw),
        head_sha256=receipts._sha256(head_raw),
    )
    manifest["ledger_identity"]["size"] = len(ledger_raw)
    package["ledger_b64"] = base64.b64encode(ledger_raw).decode("ascii")
    package["head_b64"] = base64.b64encode(head_raw).decode("ascii")
    package["manifest_sha256"] = receipts._sha256(receipts._package_bytes(receipts._manifest_payload(package)))
    return receipts._package_bytes(package)


def _hash(row: dict[str, Any]) -> str:
    return row_hash(decode_row(row))


def _chain_failure(payload: bytes, reason: str) -> None:
    report = receipts.verify_receipt(payload)
    assert report["checks"]["ledger_digest"] is True and report["checks"]["manifest"] is True, report
    assert report["checks"]["local_chain"] is False, report
    assert report["status"] == "integrity_failed"
    assert reason in report["reason"], report


def test_an_untouched_reseal_still_verifies(tmp_path: Path) -> None:
    """The reseal helper itself is honest: resealing the real bytes changes nothing."""
    package, rows, head = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    assert receipts.verify_receipt(_reseal(package, rows, head))["status"] == "locally_consistent"


def test_an_edited_predecessor_link_fails_the_chain(tmp_path: Path) -> None:
    package, rows, _ = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    rows[-1]["prev_row_hash"] = "e" * 64
    _chain_failure(_reseal(package, rows, _hash(rows[-1])), "predecessor link does not match")


def test_reordered_rows_fail_the_chain(tmp_path: Path) -> None:
    package, rows, _ = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    rows[1], rows[2] = rows[2], rows[1]
    rows[1]["seq"], rows[2]["seq"] = 1, 2
    _chain_failure(_reseal(package, rows, _hash(rows[-1])), "predecessor link does not match")


def test_a_replaced_head_fails_the_chain(tmp_path: Path) -> None:
    package, rows, _ = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    _chain_failure(_reseal(package, rows, _hash(rows[0])), "head sidecar does not match")


def test_a_truncated_tail_fails_the_chain(tmp_path: Path) -> None:
    package, rows, head = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    _chain_failure(_reseal(package, rows[:-1], head), "head sidecar does not match")


def test_the_row_bound_refuses_at_export(tmp_path: Path) -> None:
    """N5: the snapshot row bound is an explicit refusal, never a silent cut."""
    with pytest.raises(receipts.ReceiptError, match="2-row snapshot limit"):
        receipts.export_receipt(_workspace(tmp_path), max_rows=2)


def test_the_row_bound_refuses_at_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N5: a package whose ledger holds more rows than the bound is refused when its rows are decoded."""
    package, rows, head = _unpack(receipts.export_receipt(_workspace(tmp_path)))
    monkeypatch.setattr(receipts, "DEFAULT_MAX_ROWS", 2)
    package = json.loads(_reseal(package, rows, head))
    package["manifest"]["ledger_rows"] = 2  # passes the manifest bound; the decoder must still refuse
    package["manifest_sha256"] = receipts._sha256(receipts._package_bytes(receipts._manifest_payload(package)))
    report = receipts.verify_receipt(receipts._package_bytes(package))
    assert report["status"] == "integrity_failed" and "2-row snapshot limit" in report["reason"], report


def test_a_manifest_over_the_row_bound_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = receipts.export_receipt(_workspace(tmp_path))
    monkeypatch.setattr(receipts, "DEFAULT_MAX_ROWS", 2)
    report = receipts.verify_receipt(payload)
    assert report["status"] == "malformed" and report["checks"]["manifest_values"] is False, report
