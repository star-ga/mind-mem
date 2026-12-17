# Copyright 2026 STARGA, Inc.
"""Occurrence receipts (RE.2): export, offline verify, compare and disclosure (RE-A2, RE-A3, RE-A6).

Controls: a full local-audit package verifies and rebinds every digest to its row;
a tampered digest, row hash, embedded row or package digest is integrity_failed;
the digest-only profile is a reduced claim; full rows never go to an external
audience; a wrong tenant is refused at export and at verify; a refused
continuity refuses export; compare tells idempotent, consistent, conflict and
distinct apart.
"""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

import pytest

import mind_mem.receipt_identity as rid
import mind_mem.receipt_occurrences as occ
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run


def _workspace(path: Path, rows: int = 2, *, tenant: str | None = None, provision_after: int = 0) -> Path:
    (path / ".mind-mem-ledger").mkdir(parents=True)
    (path / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    _append(path, provision_after or 1)
    rid.provision(path, tenant=tenant)
    _append(path, rows)
    return path


def _append(ws: Path, n: int, tag: str = "A") -> None:
    for i in range(n):
        ids = (f"D-{tag}-{i:03d}",)
        append_served_run(
            ws,
            query_hash="1" * 64,
            served_digest=served_set_digest(ids),
            ids=ids,
            pipeline_hash="2" * 64,
            index_anchor="3" * 64,
            scoring_instant="2026-12-17",
        )


def _reseal(package: dict) -> bytes:
    package["package_sha256"] = occ._digest_of(package)
    return occ._canonical(package)


def test_local_audit_package_verifies_and_binds_every_row(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=3)
    raw = occ.export_occurrences(ws)
    package = json.loads(raw)
    assert [e["seq"] for e in package["occurrences"]] == [1, 2, 3]  # row 0 predates provisioning
    report = occ.verify_occurrences(raw)
    assert report["status"] == "locally_consistent" and report["occurrences"] == 3
    assert report["claims"] == {
        "issuer_trust": "unauthenticated-local",
        "external_anchor": "unknown",
        "continuity": "exporter_asserted",
        "chain": "verified",
        "occurrence_binding": "verified",
    }
    assert occ.verify_occurrences(raw, expected_package_sha256=package["package_sha256"])["status"] == "locally_consistent"
    assert occ.verify_occurrences(raw, expected_package_sha256="0" * 64)["status"] == "integrity_failed"


def test_export_is_deterministic_for_unchanged_evidence(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    assert occ.export_occurrences(ws) == occ.export_occurrences(ws)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda p: p["occurrences"][0].update(occurrence="f" * 64),
        lambda p: p["occurrences"][1].update(row_hash="e" * 64),
        lambda p: p["identity"].update(ledger_id="0" * 32),
        lambda p: p["occurrences"].pop(),
    ],
)
def test_a_resealed_tamper_still_fails_the_binding(tmp_path: Path, tamper) -> None:
    package = json.loads(occ.export_occurrences(_workspace(tmp_path / "w", rows=2)))
    tamper(package)
    assert occ.verify_occurrences(_reseal(package))["status"] == "integrity_failed"


def test_an_edited_embedded_row_fails_the_embedded_receipt(tmp_path: Path) -> None:
    package = json.loads(occ.export_occurrences(_workspace(tmp_path / "w")))
    ledger = base64.b64decode(package["receipt"]["ledger_b64"]).replace(b"D-A-000", b"D-A-999")
    package["receipt"]["ledger_b64"] = base64.b64encode(ledger).decode("ascii")
    report = occ.verify_occurrences(_reseal(package))
    assert report["status"] == "integrity_failed" and "embedded receipt" in report["reason"]


def test_an_unsealed_edit_fails_the_package_digest(tmp_path: Path) -> None:
    package = json.loads(occ.export_occurrences(_workspace(tmp_path / "w")))
    package["disclosure"]["purpose"] = "debugging"
    report = occ.verify_occurrences(occ._canonical(package))
    assert report["status"] == "integrity_failed" and report["checks"]["package_digest"] is False


def test_digest_profile_carries_no_rows_and_is_a_reduced_claim(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=2)
    raw = occ.export_occurrences(ws, profile="occurrence-digest-v1", audience="external")
    package = json.loads(raw)
    assert set(package) == {"schema", "profile", "disclosure", "identity", "occurrences", "package_sha256"}
    assert all(set(e) == {"seq", "occurrence"} for e in package["occurrences"])
    assert b"D-A-" not in raw and b"ledger_b64" not in raw
    report = occ.verify_occurrences(raw)
    assert report["status"] == "unavailable" and report["reduced_claim"] is True
    assert report["claims"]["chain"] == "unavailable_in_profile"


def test_unauthorized_fields_in_a_profile_are_refused(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    digest = json.loads(occ.export_occurrences(ws, profile="occurrence-digest-v1", audience="external"))
    digest["occurrences"][0]["row_hash"] = "a" * 64  # a row hash smuggled into the digest-only profile
    assert occ.verify_occurrences(_reseal(digest))["status"] == "malformed"
    full = json.loads(occ.export_occurrences(ws))
    full["disclosure"]["audience"] = "external"  # full rows relabelled for an external audience
    assert occ.verify_occurrences(_reseal(full))["status"] == "malformed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"audience": "external"},
        {"profile": "everything"},
        {"purpose": "marketing"},
        {"profile": "occurrence-digest-v1", "audience": "public"},
    ],
)
def test_export_refuses_a_disallowed_disclosure(tmp_path: Path, kwargs) -> None:
    with pytest.raises(occ.DisclosureRefused):
        occ.export_occurrences(_workspace(tmp_path / "w"), **kwargs)


def test_tenant_scope_is_enforced_at_export_and_verify(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", tenant="team-a")
    with pytest.raises(occ.DisclosureRefused, match="tenant"):
        occ.export_occurrences(ws)
    with pytest.raises(occ.DisclosureRefused, match="tenant"):
        occ.export_occurrences(ws, tenant="team-b")
    raw = occ.export_occurrences(ws, tenant="team-a")
    assert occ.verify_occurrences(raw, tenant="team-a")["status"] == "locally_consistent"
    assert occ.verify_occurrences(raw, tenant="team-b")["status"] == "malformed"


def test_a_claimed_issuer_is_untrusted(tmp_path: Path) -> None:
    package = json.loads(occ.export_occurrences(_workspace(tmp_path / "w")))
    package["identity"]["issuer"] = {"id": "issuer:example", "trust": "trusted"}
    assert occ.verify_occurrences(_reseal(package))["status"] == "untrusted_issuer"


def test_export_refuses_without_identity_or_continuity(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    (bare / ".mind-mem-ledger").mkdir(parents=True)
    (bare / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    _append(bare, 1)
    with pytest.raises(occ.ReceiptUnavailable, match="identity"):
        occ.export_occurrences(bare)
    ws = _workspace(tmp_path / "w")
    clone = tmp_path / "clone"
    shutil.copytree(ws, clone)
    with pytest.raises(occ.ReceiptUnavailable, match="binding_changed"):
        occ.export_occurrences(clone)


def test_export_refuses_when_nothing_was_recorded_since_provisioning(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=0)
    with pytest.raises(occ.ReceiptUnavailable, match="since the identity was provisioned"):
        occ.export_occurrences(ws)


def test_a_replica_exports_its_copied_rows_under_the_shared_id(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=2)
    replica = tmp_path / "replica"
    shutil.copytree(ws, replica)
    rid.mark_replica(replica)
    a, b = occ.export_occurrences(ws), occ.export_occurrences(replica)
    assert occ.verify_occurrences(b)["status"] == "locally_consistent"
    assert json.loads(b)["identity"]["role"] == "replica"
    assert occ.compare_occurrences(a, b)["verdict"] == "idempotent"


def test_compare_redelivery_extension_conflict_and_lineage(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=2)
    first = occ.export_occurrences(ws)
    assert occ.compare_occurrences(first, occ.export_occurrences(ws))["verdict"] == "idempotent"
    digest = occ.export_occurrences(ws, profile="occurrence-digest-v1", audience="external")
    assert occ.compare_occurrences(first, digest)["verdict"] == "idempotent"
    _append(ws, 1, tag="B")
    later = occ.export_occurrences(ws)
    assert occ.compare_occurrences(first, later)["verdict"] == "consistent"
    # RE-A2: one ledger id, one seq, another row: a writable clone that kept writing under the old id.
    clone = tmp_path / "clone"
    shutil.copytree(tmp_path / "w", clone)
    forged = json.loads(later)
    forged["occurrences"][-1]["occurrence"] = rid.occurrence_digest(None, forged["identity"]["ledger_id"], 3, "d" * 64)
    forged["occurrences"][-1]["row_hash"] = "d" * 64
    result = occ.compare_occurrences(later, _reseal(forged))
    assert result["verdict"] == "conflict" and result["conflicting_seqs"] == [3]
    rid.fork(clone)
    with pytest.raises(occ.ReceiptUnavailable):  # the new lineage claims nothing before the fork
        occ.export_occurrences(clone)
    _append(clone, 1, tag="C")
    assert occ.compare_occurrences(later, occ.export_occurrences(clone))["verdict"] == "distinct"


def test_compare_rejects_an_invalid_package(tmp_path: Path) -> None:
    raw = occ.export_occurrences(_workspace(tmp_path / "w"))
    assert occ.compare_occurrences(raw, b"{}")["verdict"] == "invalid"
    package = json.loads(raw)
    package["occurrences"][0]["occurrence"] = "0" * 64  # not resealed
    assert occ.compare_occurrences(raw, occ._canonical(package))["verdict"] == "invalid"


def test_malformed_and_oversized_input(tmp_path: Path) -> None:
    assert occ.verify_occurrences(b"not json")["status"] == "malformed"
    assert occ.verify_occurrences(b"[]")["status"] == "malformed"
    assert occ.verify_occurrences(b'{"schema":"other"}')["status"] == "unsupported"
    assert occ.verify_occurrences(b'{"a":1,"a":2}')["status"] == "malformed"
    raw = occ.export_occurrences(_workspace(tmp_path / "w"))
    assert occ.verify_occurrences(raw, max_package_bytes=10)["status"] == "unavailable"
    path = tmp_path / "p.json"
    path.write_bytes(raw)
    assert occ.verify_occurrences(path)["status"] == "locally_consistent"
    link = tmp_path / "link.json"
    link.symlink_to(path)
    assert occ.verify_occurrences(link)["status"] == "unavailable"


def test_real_packages_match_the_schema_file(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "specs" / "retrieval-receipt-occurrences-v1.json").read_text(encoding="utf-8")
    )
    ws = _workspace(tmp_path / "w", tenant="t")
    for kwargs in ({}, {"profile": "occurrence-digest-v1", "audience": "external"}):
        package = json.loads(occ.export_occurrences(ws, tenant="t", **kwargs))
        jsonschema.validate(package, spec)
    package["occurrences"][0]["row_hash"] = "a" * 64
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(package, spec)


def test_re_a2_distinct_sequences_sharing_one_run_id_stay_distinct(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w", rows=0)
    _append(ws, 1, tag="SAME")
    _append(ws, 1, tag="SAME")  # same query, same answer: one run_id, two occurrences
    package = json.loads(occ.export_occurrences(ws))
    entries = package["occurrences"]
    assert [e["seq"] for e in entries] == [1, 2] and entries[0]["occurrence"] != entries[1]["occurrence"]
    rows = [json.loads(line) for line in base64.b64decode(package["receipt"]["ledger_b64"]).decode().splitlines()]
    assert rows[1]["run_id"] == rows[2]["run_id"]


def _tree_digest(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith(".lock")}


def test_re_a7_export_and_verify_change_no_workspace_file(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    before = _tree_digest(ws)
    raw = occ.export_occurrences(ws, tenant=None)
    occ.verify_occurrences(raw)
    occ.compare_occurrences(raw, raw)
    rid.identity_status(ws)
    assert _tree_digest(ws) == before


def test_re_a7_no_ranking_tier_or_store_code_imports_the_receipt_identity() -> None:
    """Only the receipt modules and their CLI verbs may import them; a ranking reader would be a promotion input."""
    import ast

    pkg = Path(occ.__file__).resolve().parent
    allowed = {"receipt_occurrences.py", "mm_cli_receipt_identity.py", "receipt_identity.py"}
    readers = []
    for path in pkg.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            names = [a.name for a in node.names] + ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any("receipt_identity" in n or "receipt_occurrences" in n for n in names):
                readers.append(path.name)
    assert set(readers) <= allowed | {"mm_cli.py"}, sorted(set(readers) - allowed)


def test_re_a8_exports_during_appends_are_each_consistent(tmp_path: Path) -> None:
    import threading

    ws = _workspace(tmp_path / "w", rows=1)
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set() and i < 40:
            _append(ws, 1, tag=f"T{i}")
            i += 1

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        packages = [occ.export_occurrences(ws) for _ in range(8)]
    finally:
        stop.set()
        thread.join()
    assert all(occ.verify_occurrences(p)["status"] == "locally_consistent" for p in packages)
    for a, b in zip(packages, packages[1:]):
        assert occ.compare_occurrences(a, b)["verdict"] in ("idempotent", "consistent")


def test_module_stays_small() -> None:
    assert len(Path(occ.__file__).read_text(encoding="utf-8").splitlines()) <= 400
