"""Passphrase rotation: a failed staging write, the record named by another
spelling, the end log with no record, a resumed run that fails, and a manager
that still holds the outgoing key.

A write of the staging phase that fails removes every staged file and leaves
each original as it was. A manager made before a rotation, in this process or
another, holds the outgoing key: an append to the sealed graph record checks,
under the record's lock, that the key it holds is the workspace's key now,
and refuses with the record unchanged, so no line is ever sealed under a key
that no passphrase opens and the next rotation is not stopped by one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE, THIRD_PASSPHRASE, data_tree, leftovers, open_record, rotate
from _sealed_graph_helpers import graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_graph_rows import RECORD_REL, SealedRecordError, _append


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_graph: bool = True) -> tuple[Path, list[str]]:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=with_graph)
    encrypt_workspace(str(ws))
    return ws, sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, "decisions/DECISIONS.md"))


def _last(proc) -> dict:  # type: ignore[no-untyped-def]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("call", [1, 2, 3])
def test_a_staging_write_that_fails_leaves_no_staged_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: int) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="fsync", after=call)
    assert proc.returncode == 3 and "No space left" in _last(proc)["message"], proc.stdout + proc.stderr
    assert leftovers(ws) == []
    assert data_tree(ws) == before


def test_the_record_named_by_another_spelling_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    other = os.path.join(str(ws), "memory", "..", RECORD_REL)
    assert other != str((ws / RECORD_REL).resolve())
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, [*corpus, other])
    assert proc.returncode == 3 and "sealed graph record" in _last(proc)["message"]
    assert data_tree(ws) == before


def test_the_end_log_counts_no_line_file_when_there_is_no_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch, with_graph=False)
    assert not (ws / RECORD_REL).exists()
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 0, proc.stderr
    end = [json.loads(line) for line in proc.stderr.splitlines() if '"key_rotation_complete"' in line]
    assert [e["data"] for e in end] == [{"files": 2, "line_files": 0, "sealed_lines": 0, "resumed": False}]


def test_a_resumed_run_that_fails_at_its_first_swap_says_to_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="swap", after=1).returncode == 17
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="raise", after=1)
    assert proc.returncode == 3
    assert _last(proc) == {
        "error": "RuntimeError",
        "message": "key rotation stopped part way: run the rotation again with the same new passphrase",
    }
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    assert None not in open_record(ws, NEW_PASSPHRASE, RECORD_REL)


MOVED = {"edges": [(1, {"src": "D-20260601-001", "dst": "T-20260601-001", "rel": "supports"})]}


@pytest.mark.parametrize("where", ["another process", "this process"])
def test_a_manager_made_before_the_rotation_cannot_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    if where == "another process":
        assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    else:
        EncryptionManager(str(ws), PASSPHRASE).rotate_key(NEW_PASSPHRASE, corpus)
    record = (ws / RECORD_REL).read_bytes()
    with pytest.raises(SealedRecordError, match="rotated"):
        _append(str(ws), RECORD_REL, "decisions/DECISIONS.md", MOVED, stale)
    assert (ws / RECORD_REL).read_bytes() == record
    _append(str(ws), RECORD_REL, "decisions/DECISIONS.md", MOVED, EncryptionManager(str(ws), NEW_PASSPHRASE))
    assert None not in open_record(ws, NEW_PASSPHRASE, RECORD_REL) and len(open_record(ws, NEW_PASSPHRASE, RECORD_REL)) == 2
    assert rotate(ws, NEW_PASSPHRASE, THIRD_PASSPHRASE, corpus).returncode == 0  # the next rotation is not stopped


def test_sealing_with_a_manager_made_before_the_rotation_leaves_the_file_plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from _sealed_graph_helpers import graph_tables

    from mind_mem.sealed_purge import seal_workspace

    ws = graph_workspace(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, []).returncode == 0
    plain, rows = (ws / SEALED_REL).read_bytes(), graph_tables(ws)
    report = seal_workspace(str(ws), stale)
    assert report["failed"] >= 1
    assert (ws / SEALED_REL).read_bytes() == plain
    assert graph_tables(ws) == rows and not (ws / RECORD_REL).exists()


def test_an_unreadable_workspace_key_refuses_the_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _corpus = _sealed(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    record = (ws / RECORD_REL).read_bytes()
    (ws / ".mind-mem-keys" / "salt").unlink()
    with pytest.raises(SealedRecordError, match="cannot be read"):
        _append(str(ws), RECORD_REL, "decisions/DECISIONS.md", MOVED, em)
    assert (ws / RECORD_REL).read_bytes() == record


_HOLD = """
import os, sys, time
sys.path.insert(0, sys.argv[1])
from mind_mem.mind_filelock import FileLock
record, salt, ready = sys.argv[2], sys.argv[3], sys.argv[4]
with FileLock(record):
    open(ready, "w").close()
    time.sleep(1.5)
    size = len(open(salt, "rb").read())
    with open(salt, "wb") as fh:  # what a rotation's last phase does while it holds the lock: a new salt
        fh.write(os.urandom(size))
"""


def test_the_key_is_checked_under_the_record_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys
    import time

    ws, _corpus = _sealed(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    record_path, ready = ws / RECORD_REL, tmp_path / "ready"
    record = record_path.read_bytes()
    src = str(Path(__file__).resolve().parents[1] / "src")
    child = subprocess.Popen([sys.executable, "-c", _HOLD, src, str(record_path), str(ws / ".mind-mem-keys" / "salt"), str(ready)])
    try:
        deadline = time.monotonic() + 30
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        with pytest.raises(SealedRecordError, match="rotated"):
            _append(str(ws), RECORD_REL, "decisions/DECISIONS.md", MOVED, em)  # waits for the lock, then sees the new key
    finally:
        child.wait(timeout=60)
    assert record_path.read_bytes() == record
