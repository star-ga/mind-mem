# Copyright 2026 STARGA, Inc.
"""Planted cases of a rotation: the caller list, the record, a link, a failed swap and a damaged line.

Each cell plants one case and runs the rotation in a child process: a caller
list that names the sealed record, a complete last record line with no
newline, the end log line, a listed file that does not open, a link to a
sealed file outside the walk, a failure at the first swap and at a later
swap, a record line that matches its digest but opens under no key, and a
record line whose digest does not match.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE, THIRD_PASSPHRASE, data_tree, leftovers, open_all, open_record, rotate
from _sealed_graph_helpers import graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_graph_rows import RECORD_REL, _append, read_records


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    ws = graph_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(ws))
    return ws, sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, "decisions/DECISIONS.md"))


def _refused(proc, words: str) -> None:  # type: ignore[no-untyped-def]
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert words in json.loads(proc.stdout.strip().splitlines()[-1])["message"]


def test_a_caller_list_that_names_the_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    record = str((ws / RECORD_REL).resolve())
    before = data_tree(ws)
    _refused(rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus + [record]), "sealed graph record")
    assert data_tree(ws) == before
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="swap", after=2).returncode == 17
    stopped = data_tree(ws)
    _refused(rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus + [record]), "sealed graph record")
    assert data_tree(ws) == stopped
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    assert len(read_records(str(ws), NEW_PASSPHRASE)) == 1


def test_a_complete_last_line_with_no_newline_is_resealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    path = ws / RECORD_REL
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    assert len(read_records(str(ws), PASSPHRASE)) == 1  # the read function reads the line
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    assert None not in open_record(ws, NEW_PASSPHRASE, RECORD_REL)
    assert len(read_records(str(ws), NEW_PASSPHRASE)) == 1


def test_the_end_log_line_counts_the_sealed_line_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 0, proc.stderr
    end = [json.loads(line) for line in proc.stderr.splitlines() if '"key_rotation_complete"' in line]
    assert len(end) == 1
    assert end[0]["data"] == {"files": 2, "line_files": 1, "sealed_lines": 1, "resumed": False}


def test_a_listed_file_that_does_not_open_aborts_with_the_tree_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    odd = ws / "decisions" / "ODD.md"
    odd.write_bytes(EncryptionManager(str(ws), THIRD_PASSPHRASE).encrypt(b"[D-20260601-009]\nStatement: odd\n"))
    before = data_tree(ws)
    _refused(rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus + [str(odd.resolve())]), "decrypt failed")
    assert data_tree(ws) == before


def test_the_guard_writes_through_no_link_and_refuses_an_unlisted_sealed_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(EncryptionManager(str(ws), PASSPHRASE).encrypt(b"held elsewhere"))
    os.symlink(outside, ws / "linked.bin")
    held, before = outside.read_bytes(), data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    _refused(proc, "linked.bin (a link to")  # its target would be left under a key that no passphrase opens
    assert outside.read_bytes() == held and data_tree(ws) == before


def test_a_failure_at_the_first_swap_leaves_the_tree_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="raise", after=1)
    assert proc.returncode == 3 and "injected failure" in proc.stdout
    assert leftovers(ws) == []
    assert data_tree(ws) == before


def test_a_failure_after_a_swap_says_to_run_again_and_a_second_run_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    plain = open_all(ws, PASSPHRASE, corpus)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="raise", after=2)
    _refused(proc, "run the rotation again with the same new passphrase")
    assert [p for p in leftovers(ws) if p.endswith(".rotate.tmp")] == []
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    assert open_all(ws, NEW_PASSPHRASE, corpus) == plain
    assert leftovers(ws) == []


def test_a_line_that_matches_its_digest_but_opens_under_no_key_stops_the_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import key_check

    ws, corpus = _sealed(tmp_path, monkeypatch)
    with monkeypatch.context() as planted:  # a line that an earlier release or another tool wrote under a foreign key
        planted.setattr(key_check, "problem", lambda em: None)
        _append(str(ws), RECORD_REL, "decisions/OTHER.md", {"edges": [(1, {"subject": "x"})]}, EncryptionManager(str(ws), THIRD_PASSPHRASE))
    before = data_tree(ws)
    _refused(rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus), "line 2 of memory/graph_sealed_rows.jsonl opens under neither")
    assert data_tree(ws) == before


def test_a_line_whose_digest_does_not_match_stops_the_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    record = ws / RECORD_REL
    lines = record.read_bytes().splitlines(keepends=True)
    first = json.loads(lines[0])
    first["sha256"] = "0" * 64  # the sealed field is whole; only its digest is changed
    record.write_bytes(json.dumps(first).encode() + b"\n" + b"".join(lines[1:]))
    before = data_tree(ws)
    _refused(rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus), "line 1 of memory/graph_sealed_rows.jsonl does not match its digest")
    assert data_tree(ws) == before
