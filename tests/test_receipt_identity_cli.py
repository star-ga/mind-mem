# Copyright 2026 STARGA, Inc.
"""``mm receipt identity`` at the real CLI entry point (RE.1 lifecycle, RE-A3)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import mind_mem.mm_cli as mm_cli
from mind_mem.recall_digests import served_set_digest
from mind_mem.served_ledger import append_served_run


def _workspace(path: Path) -> Path:
    (path / ".mind-mem-ledger").mkdir(parents=True)
    (path / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    ids = ("D-20261217-001",)
    append_served_run(
        path,
        query_hash="1" * 64,
        served_digest=served_set_digest(ids),
        ids=ids,
        pipeline_hash="2" * 64,
        index_anchor="3" * 64,
        scoring_instant="2026-12-17",
    )
    return path


def _mm(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    code = mm_cli.main(["receipt", "identity", *argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_provision_show_copy_move_and_fork(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path / "w")
    code, out = _mm(ws, monkeypatch, capsys, "provision", "--tenant", "team-a")
    assert code == 0 and out["status"] == "provisioned" and out["identity"]["tenant"] == "team-a"
    lid = out["identity"]["ledger_id"]
    code, out = _mm(ws, monkeypatch, capsys, "show")
    assert code == 0 and out["continuity"]["verdict"] == "continuous"
    code, out = _mm(ws, monkeypatch, capsys, "provision")
    assert code == 1 and out["status"] == "refused"

    moved = tmp_path / "moved"
    shutil.copytree(ws, moved)
    shutil.rmtree(ws)
    code, out = _mm(moved, monkeypatch, capsys, "show")
    assert code == 1 and out["continuity"]["reason"] == "binding_changed"
    code, out = _mm(moved, monkeypatch, capsys, "move")
    assert code == 0 and out["identity"]["ledger_id"] == lid
    code, out = _mm(moved, monkeypatch, capsys, "move")
    assert code == 1 and "move refused" in out["reason"]

    code, out = _mm(moved, monkeypatch, capsys, "fork", "--reason", "recovery")
    assert code == 0 and out["identity"]["predecessor"]["ledger_id"] == lid and out["identity"]["ledger_id"] != lid


def test_replica_at_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path / "w")
    _mm(ws, monkeypatch, capsys, "provision")
    replica = tmp_path / "replica"
    shutil.copytree(ws, replica)
    code, out = _mm(replica, monkeypatch, capsys, "replica")
    assert code == 0 and out["identity"]["role"] == "replica"
    code, out = _mm(replica, monkeypatch, capsys, "show")
    assert code == 0 and out["continuity"]["verdict"] == "replica"
    code, out = _mm(ws, monkeypatch, capsys, "replica")  # the bound ledger itself is not a replica
    assert code == 1 and out["status"] == "refused"


def test_show_without_identity_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path / "w")
    code, out = _mm(ws, monkeypatch, capsys, "show")
    assert code == 1 and out == {"identity": None, "continuity": {"verdict": "no_identity", "reason": "no_identity"}}


def _occ(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    code = mm_cli.main(["receipt", "occurrences", *argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_occurrences_export_verify_compare_at_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path / "w")
    _mm(ws, monkeypatch, capsys, "provision", "--tenant", "team-a")
    append_served_run(
        ws,
        query_hash="1" * 64,
        served_digest=served_set_digest(("D-20261217-002",)),
        ids=("D-20261217-002",),
        pipeline_hash="2" * 64,
        index_anchor="3" * 64,
        scoring_instant="2026-12-17",
    )
    full, digest = tmp_path / "full.json", tmp_path / "digest.json"
    code, out = _occ(ws, monkeypatch, capsys, "export", "--out", str(full), "--tenant", "team-a")
    assert code == 0 and out["status"] == "exported" and out["occurrences"] == 1
    code, out = _occ(ws, monkeypatch, capsys, "export", "--out", str(full), "--tenant", "team-a")
    assert code == 1 and out["status"] == "refused"  # never replaces a file
    argv = ["export", "--out", str(digest), "--tenant", "team-a", "--profile", "occurrence-digest-v1", "--audience", "external"]
    assert _occ(ws, monkeypatch, capsys, *argv)[0] == 0
    code, out = _occ(ws, monkeypatch, capsys, "verify", "--input", str(full), "--tenant", "team-a")
    assert code == 0 and out["status"] == "locally_consistent"
    code, out = _occ(ws, monkeypatch, capsys, "verify", "--input", str(digest))
    assert code == 1 and out["status"] == "unavailable" and out["reduced_claim"] is True
    code, out = _occ(ws, monkeypatch, capsys, "compare", str(full), str(digest))
    assert code == 0 and out["verdict"] == "idempotent"


def test_occurrences_cli_refuses_disallowed_disclosure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path / "w")
    _mm(ws, monkeypatch, capsys, "provision")
    code, out = _occ(ws, monkeypatch, capsys, "export", "--out", str(tmp_path / "x.json"), "--audience", "external")
    assert code == 1 and out["status"] == "refused" and not (tmp_path / "x.json").exists()
    code, out = _occ(ws, monkeypatch, capsys, "export", "--out", str(tmp_path / "y.json"), "--tenant", "team-b")
    assert code == 1 and "tenant" in out["reason"]


def test_occurrences_compare_conflict_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import mind_mem.receipt_identity as rid
    import mind_mem.receipt_occurrences as occ

    ws = _workspace(tmp_path / "w")
    _mm(ws, monkeypatch, capsys, "provision")
    append_served_run(
        ws,
        query_hash="1" * 64,
        served_digest=served_set_digest(("D-X",)),
        ids=("D-X",),
        pipeline_hash="2" * 64,
        index_anchor="3" * 64,
        scoring_instant="2026-12-17",
    )
    good = occ.export_occurrences(ws)
    forged = json.loads(good)
    forged["occurrences"][0]["row_hash"] = "d" * 64
    forged["occurrences"][0]["occurrence"] = rid.occurrence_digest(None, forged["identity"]["ledger_id"], 1, "d" * 64)
    forged["package_sha256"] = occ._digest_of(forged)
    (tmp_path / "a.json").write_bytes(good)
    (tmp_path / "b.json").write_bytes(occ._canonical(forged))
    code, out = _occ(ws, monkeypatch, capsys, "compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"))
    assert code == 1 and out["verdict"] == "conflict"
