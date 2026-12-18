# Copyright 2026 STARGA, Inc.
"""A sealed workspace scans, stages and applies with its passphrase.

On a workspace sealed by ``encrypt_workspace``, with the passphrase, the scan,
the staging of a supersede proposal and a governed apply (with its
precondition scan and its rollback) give the results of the plain twin, and
every sealed file is sealed at the end. The files that these paths decrypt are
the files that ``encrypt_workspace`` seals. With a wrong or an absent
passphrase each entry refuses with the cause, exits non-zero, reports no
finding count and changes no file.

The two ``test_this_base_*`` tests pin the defect as it stands on this base: the
scan reads the sealed corpus as text, writes a snapshot that reports it empty
and then fails, and the staging fails. The fix replaces them with nothing: the
acceptance tests above them cover the same paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _row_r_helpers import FIRST, SECOND, STAMP, TOKEN, WRONG, corpus_markdown, digest, flow, make_workspace, run, sealed, tree

PLANTED = "decisions/notes/PLANTED.md"


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    """The plain twin's flow and the sealed workspace's flow, with every decrypt the sealed flow made."""
    root = tmp_path_factory.mktemp("row_r")
    plain = make_workspace(root / "plain" / "ws", sealed=False)
    locked = make_workspace(root / "sealed" / "ws", sealed=True)
    start = {"walk": corpus_markdown(locked), "sealed": sealed(locked)}
    log, seen = root / "decrypts.log", {}
    out = {"plain": flow(plain), "start": start, "ws": locked, "seen": seen, "log": log}
    out["sealed"] = flow(locked, log=log, seen=seen)
    return out


def _sealed_flow(twins) -> dict:
    result = twins["sealed"]
    assert "error" not in result, result.get("error")
    return result


def test_plain_twin_runs_every_entry(twins) -> None:
    plain = twins["plain"]
    assert plain["scan"]["status"] == 0
    assert plain["scan"]["snapshot"]["decisions"]["active"] == [FIRST, SECOND]
    assert any(line.startswith("TOTAL:") for line in plain["scan"]["report"])
    assert plain["apply_fail"]["ok"] is False and "Post-checks failed" in plain["apply_fail"]["message"]
    assert plain["rolled_back"] is True
    assert plain["apply"]["ok"] is True
    new_id = plain["staged"][SECOND]["new_id"]
    assert plain["blocks"][SECOND][0] == "superseded" and plain["blocks"][new_id][0] == "active"
    assert plain["blocks"][FIRST][0] == "active"


def test_the_scan_of_a_sealed_workspace_reports_what_the_plain_twin_reports(twins) -> None:
    assert twins["start"]["sealed"], "the fixture sealed no file"
    assert twins["sealed"]["scan"] == twins["plain"]["scan"]


def test_staging_and_apply_on_a_sealed_workspace_match_the_plain_twin(twins) -> None:
    result, plain = _sealed_flow(twins), twins["plain"]
    assert result["staged"] == plain["staged"]
    assert result["apply_fail"]["ok"] is False and "Post-checks failed" in result["apply_fail"]["message"]
    assert result["rolled_back"] is True
    assert result["apply"] == plain["apply"]
    assert result["blocks"] == plain["blocks"]


def test_every_sealed_file_is_sealed_at_the_end(twins) -> None:
    _sealed_flow(twins)
    ws = twins["ws"]
    assert twins["start"]["sealed"] <= sealed(ws)
    assert corpus_markdown(ws) <= sealed(ws), sorted(corpus_markdown(ws) - sealed(ws))
    assert not [rel for rel, data in tree(ws).items() if TOKEN.encode() in data and rel.endswith(".md")]


def test_the_files_these_paths_decrypt_are_the_files_encrypt_workspace_seals(twins) -> None:
    """One definition of the set: the ``encrypt_workspace`` walk. Every file in it is read through the decrypt path."""
    assert twins["start"]["walk"] == twins["start"]["sealed"]
    _sealed_flow(twins)
    sealed_seen = set(twins["start"]["sealed"])
    sealed_seen |= {rel for rel in twins["seen"].values() if rel in corpus_markdown(twins["ws"])}
    decrypted = _decrypted(twins["log"], twins["seen"])
    assert decrypted == sealed_seen, {"sealed, never decrypted": sorted(sealed_seen - decrypted), "extra": sorted(decrypted - sealed_seen)}


def _decrypted(log: Path, seen: dict[str, str]) -> set[str]:
    digests = set(log.read_text(encoding="utf-8").split()) if log.exists() else set()
    return {seen[d] for d in digests if d in seen}


def test_a_planted_file_that_no_path_reads_makes_the_set_test_red(tmp_path) -> None:
    """Control: a sealed ``.md`` in a corpus subfolder that no entry reads is in the walk and not in the decrypted set."""
    ws = make_workspace(tmp_path / "ws", sealed=True, planted=PLANTED)
    assert PLANTED in corpus_markdown(ws) and PLANTED in sealed(ws)
    log = tmp_path / "decrypts.log"
    seen = {digest(data): rel for rel, data in tree(ws).items()}
    run("scan", ws, log=log)
    seen.update({digest(data): rel for rel, data in tree(ws).items()})
    decrypted = _decrypted(log, seen)
    assert PLANTED not in decrypted
    assert sealed(ws) != decrypted


@pytest.mark.parametrize("passphrase", [WRONG, None], ids=["wrong", "absent"])
@pytest.mark.parametrize("step", ["scan", "stage", "apply"])
def test_a_wrong_or_absent_passphrase_refuses_with_the_cause_and_changes_no_file(tmp_path, step, passphrase) -> None:
    ws = make_workspace(tmp_path / "ws", sealed=True)
    args: tuple[str, ...] = ()
    if step == "stage":
        args = (FIRST, STAMP)
    if step == "apply":
        status, out, staged = run("stage", ws, FIRST, STAMP)
        assert status == 0, f"staging with the good passphrase failed (exit {status}):\n{out[-3000:]}"
        args = (staged["proposal"],)
    before = tree(ws)
    status, out, _ = run(step, ws, *args, passphrase=passphrase)
    assert tree(ws) == before, sorted(k for k in set(before) | set(tree(ws)) if before.get(k) != tree(ws).get(k))
    assert status != 0
    assert "passphrase" in out.lower(), out[-2000:]
    assert "TOTAL:" not in out
    assert TOKEN not in out


def test_this_base_scan_reports_a_sealed_corpus_as_empty_and_fails(tmp_path) -> None:
    ws = make_workspace(tmp_path / "ws", sealed=True)
    status, out, _ = run("scan", ws)
    assert status == 1 and "UnicodeDecodeError" in out
    snaps = sorted((ws / "intelligence" / "state" / "snapshots").glob("S-*.json"))
    assert len(snaps) == 1
    snapshot = json.loads(snaps[0].read_text(encoding="utf-8"))
    assert all(ids == [] for ids in snapshot["decisions"].values())
    assert all(ids == [] for ids in snapshot["tasks"].values())
    assert (ws / ".mind-mem-audit" / "drift.db").is_file()
    assert TOKEN not in out


def test_this_base_staging_fails_and_changes_no_file(tmp_path) -> None:
    ws = make_workspace(tmp_path / "ws", sealed=True)
    before = tree(ws)
    status, out, _ = run("stage", ws, FIRST, STAMP)
    assert status != 0 and "UnicodeDecodeError" in out
    assert tree(ws) == before
    assert TOKEN not in out
