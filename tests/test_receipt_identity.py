# Copyright 2026 STARGA, Inc.
"""Portable occurrence identity of the local served ledger (receipt contract §4.1, RE.1).

Controls: the occurrence digest reproduces the frozen vectors and the formula the
contract states; restart keeps the lineage; a copied file is refused until the
operator records a move, a replica or a fork; a read-only replica refuses rows it
did not copy; a shortened or rewritten history is refused; a fork names its
predecessor; provisioning later claims no earlier row.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

import mind_mem.receipt_identity as rid
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import GENESIS_ROW_HASH, append_served_run, ledger_path, read_served_runs, row_hash

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "docs" / "specs" / "retrieval-receipt-identity-vectors.json"
SCHEMA = ROOT / "docs" / "specs" / "retrieval-receipt-identity-v1.json"


def _workspace(path: Path) -> Path:
    (path / ".mind-mem-ledger").mkdir(parents=True)
    (path / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    return path


def _append(ws: Path, n: int = 1) -> None:
    for i in range(n):
        ids = (f"D-20261217-{i:03d}",)
        row = append_served_run(
            ws,
            query_hash="1" * 64,
            served_digest=served_set_digest(ids),
            ids=ids,
            pipeline_hash="2" * 64,
            index_anchor="3" * 64,
            scoring_instant="2026-12-17",
        )
        assert row is not None


def _hashes(ws: Path) -> tuple[str, ...]:
    return tuple(row_hash(r) for r in read_served_runs(ws))


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


# --- the occurrence digest -------------------------------------------------------------------------------


def test_occurrence_digest_reproduces_the_frozen_vectors() -> None:
    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert vectors["tag"] == rid.OCCURRENCE_TAG
    assert len(vectors["occurrence_digest"]) >= 3
    for case in vectors["occurrence_digest"]:
        got = rid.occurrence_digest(case["issuer_id"], case["ledger_id"], case["seq"], case["row_hash"])
        assert got == case["digest"], case


def test_occurrence_digest_matches_the_stated_formula() -> None:
    """Re-derived from the contract text alone: sha256(tag NUL len:issuer len:ledger_id len:seq len:row_hash)."""

    def lp(*parts: object) -> bytes:
        return b"".join(str(len(str(p).encode())).encode() + b":" + str(p).encode() for p in parts)

    lid, rh = "a" * 32, "b" * 64
    want = hashlib.sha256(b"MM_OCCURRENCE_v1\0" + lp("", lid, 7, rh)).hexdigest()
    assert rid.occurrence_digest(None, lid, 7, rh) == want
    assert rid.occurrence_digest("issuer-x", lid, 7, rh) != want
    assert rid.occurrence_digest(None, lid, 8, rh) != want


def test_the_vectors_hold_a_conflict_case() -> None:
    """RE-A2: the same key with a different row hash gives a different digest, so a compare sees a conflict."""
    conflict = json.loads(VECTORS.read_text(encoding="utf-8"))["conflict"]
    a, b = conflict["first"], conflict["second"]
    assert (a["ledger_id"], a["seq"]) == (b["ledger_id"], b["seq"]) and a["row_hash"] != b["row_hash"]
    assert rid.occurrence_digest(a["issuer_id"], a["ledger_id"], a["seq"], a["row_hash"]) == a["digest"]
    assert rid.occurrence_digest(b["issuer_id"], b["ledger_id"], b["seq"], b["row_hash"]) == b["digest"]
    assert a["digest"] != b["digest"]


# --- lifecycle ---------------------------------------------------------------------------------------------


def test_provision_binds_the_ledger_and_claims_no_earlier_row(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 2)
    record = rid.provision(ws, tenant="team-a")
    assert record["role"] == "writer" and record["provisioned_at_seq"] == 2 and record["predecessor"] is None
    assert len(record["ledger_id"]) == 32 and record["issuer"] == {"id": None, "trust": "unauthenticated-local"}
    assert rid.load_identity(ws) == record
    verdict = rid.identity_status(ws)["continuity"]
    assert verdict["verdict"] == "continuous" and verdict["claim_from"] == 2 and verdict["claim_to"] == 2


def test_provision_needs_a_ledger_and_happens_once(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    with pytest.raises(rid.IdentityError, match="ledger"):
        rid.provision(ws)
    _append(ws)
    rid.provision(ws)
    with pytest.raises(rid.IdentityError, match="already"):
        rid.provision(ws)


def test_restart_and_appends_keep_the_lineage(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    lid = rid.provision(ws)["ledger_id"]
    _append(ws, 3)
    status = rid.identity_status(ws)
    assert status["identity"]["ledger_id"] == lid
    assert status["continuity"]["verdict"] == "continuous" and status["continuity"]["claim_to"] == 4


def test_a_copy_is_refused_until_the_operator_says_what_happened(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    rid.provision(ws)
    clone = _copy(ws, tmp_path / "clone")
    verdict = rid.identity_status(clone)["continuity"]
    assert verdict["verdict"] == "refused" and verdict["reason"] == "binding_changed"
    # The original is untouched by the copy.
    assert rid.identity_status(ws)["continuity"]["verdict"] == "continuous"


def test_an_exclusive_move_keeps_the_ledger_id(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 2)
    lid = rid.provision(ws)["ledger_id"]
    moved = _copy(ws, tmp_path / "moved")
    shutil.rmtree(ws)
    record = rid.record_move(moved)
    assert record["ledger_id"] == lid and record["epochs"][-1]["kind"] == "moved"
    _append(moved)
    assert rid.identity_status(moved)["continuity"]["verdict"] == "continuous"


def test_move_is_refused_when_nothing_moved(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    rid.provision(ws)
    with pytest.raises(rid.IdentityError, match="move refused"):
        rid.record_move(ws)


def test_a_read_only_replica_exports_but_cannot_mint(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 2)
    lid = rid.provision(ws)["ledger_id"]
    replica = _copy(ws, tmp_path / "replica")
    record = rid.mark_replica(replica)
    assert record["role"] == "replica" and record["ledger_id"] == lid and record["replica_of_seq"] == 2
    ok = rid.identity_status(replica)["continuity"]
    assert ok["verdict"] == "replica" and ok["claim_to"] == 2
    _append(replica)  # a writer on the replica: the new row has no claim under the shared id
    bad = rid.identity_status(replica)["continuity"]
    assert bad["verdict"] == "refused" and bad["reason"] == "replica_minted"


def test_a_replica_cannot_become_the_writer_by_move(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    rid.provision(ws)
    replica = _copy(ws, tmp_path / "replica")
    rid.mark_replica(replica)
    again = _copy(replica, tmp_path / "again")
    with pytest.raises(rid.IdentityError, match="fork"):
        rid.record_move(again)


def test_a_shortened_history_is_a_sequence_reset(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 3)
    rid.provision(ws)
    path = Path(ledger_path(ws))
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    with open(path, "r+", encoding="utf-8") as handle:  # same inode, fewer rows
        handle.truncate(0)
        handle.write("".join(lines[:1]))
    verdict = rid.identity_status(ws)["continuity"]
    assert verdict["verdict"] == "refused" and verdict["reason"] == "sequence_reset"


def test_a_rewritten_history_of_the_same_length_is_a_sequence_reset(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 2)
    rid.provision(ws)
    other = _workspace(tmp_path / "other")
    for i in range(3):  # different ids, so different row hashes, one row more
        ids = (f"D-OTHER-{i:03d}",)
        append_served_run(
            other,
            query_hash="9" * 64,
            served_digest=served_set_digest(ids),
            ids=ids,
            pipeline_hash="2" * 64,
            index_anchor="3" * 64,
            scoring_instant="2026-12-17",
        )
    path = Path(ledger_path(ws))
    with open(path, "r+", encoding="utf-8") as handle:  # same inode, rewritten rows
        handle.truncate(0)
        handle.write(Path(ledger_path(other)).read_text(encoding="utf-8"))
    verdict = rid.identity_status(ws)["continuity"]
    assert verdict["verdict"] == "refused" and verdict["reason"] == "sequence_reset"


def test_fork_mints_a_new_id_and_names_its_predecessor(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws, 2)
    old = rid.provision(ws)
    clone = _copy(ws, tmp_path / "clone")
    _append(clone)
    new = rid.fork(clone, reason="recovery")
    assert new["ledger_id"] != old["ledger_id"] and new["role"] == "writer"
    assert new["predecessor"] == {
        "ledger_id": old["ledger_id"],
        "at_seq": 3,
        "anchor_row_hash": _hashes(clone)[-1],
        "reason": "recovery",
    }
    assert new["provisioned_at_seq"] == 3
    assert rid.identity_status(clone)["continuity"]["verdict"] == "continuous"
    with pytest.raises(rid.IdentityError, match="reason"):
        rid.fork(clone, reason="because")


def test_fork_without_an_identity_is_refused(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    with pytest.raises(rid.IdentityError, match="provision"):
        rid.fork(ws)


def test_status_without_identity_is_explicit(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    assert rid.identity_status(ws) == {"identity": None, "continuity": {"verdict": "no_identity", "reason": "no_identity"}}


# --- the stored record -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(extra=1),
        lambda r: r.update(schema="mind-mem/ledger-identity/2"),
        lambda r: r.update(ledger_id="Z" * 32),
        lambda r: r.update(issuer={"id": "me", "trust": "trusted"}),
        lambda r: r.update(role="owner"),
        lambda r: r["epochs"].clear(),
        lambda r: r.update(provisioned_at_seq=-1),
        lambda r: r.update(replica_of_seq=1),
    ],
)
def test_a_tampered_record_is_refused(tmp_path: Path, mutate) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    record = rid.provision(ws)
    mutate(record)
    (ws / rid.IDENTITY_RELPATH).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(rid.IdentityError):
        rid.load_identity(ws)


def test_a_duplicate_key_or_symlinked_record_is_refused(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    _append(ws)
    rid.provision(ws)
    path = ws / rid.IDENTITY_RELPATH
    text = path.read_text(encoding="utf-8")
    path.write_text(text[:-2] + ',"role":"writer"}\n', encoding="utf-8")
    with pytest.raises(rid.IdentityError):
        rid.load_identity(ws)
    path.unlink()
    target = tmp_path / "elsewhere.json"
    target.write_text(text, encoding="utf-8")
    path.symlink_to(target)
    with pytest.raises(rid.IdentityError):
        rid.load_identity(ws)


def test_genesis_anchor_for_a_provision_at_zero_rows(tmp_path: Path) -> None:
    ws = _workspace(tmp_path / "w")
    Path(ledger_path(ws)).write_text("", encoding="utf-8")
    record = rid.provision(ws)
    assert record["epochs"][0]["anchor_row_hash"] == GENESIS_ROW_HASH and record["provisioned_at_seq"] == 0


def test_the_schema_file_accepts_a_real_record_and_states_the_decisions(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    spec = json.loads(SCHEMA.read_text(encoding="utf-8"))
    ws = _workspace(tmp_path / "w")
    _append(ws)
    jsonschema.validate(rid.provision(ws, tenant="t"), spec["identity_record"])
    assert spec["identity_record"]["properties"]["schema"]["const"] == rid.IDENTITY_SCHEMA
    assert spec["decisions"]["issuer_trust"]["value"] == rid.ISSUER_TRUST
    assert spec["decisions"]["occurrence_tag"]["value"] == rid.OCCURRENCE_TAG


def test_module_stays_small() -> None:
    assert len(Path(rid.__file__).read_text(encoding="utf-8").splitlines()) <= 400
