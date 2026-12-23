"""`encrypt_workspace` removes what each derived store holds of a file, and the
bytes those rows held, before it seals the file, and repeats the removal for
each file that is already sealed."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from _sealed_purge_helpers import SEALED_REL, TOKENS, files_holding, indexed_workspace, rows_of
from _sealed_workspace import PASSPHRASE, SEALED_ID, seal

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import has_magic


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(path: Path) -> bool:
    return has_magic(path.read_bytes()[:16])


@pytest.mark.parametrize("sealed", [False, True], ids=["plain-twin-control", "sealed"])
def test_no_plaintext_of_a_sealed_file_stays_in_a_derived_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sealed: bool) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    tmp_dir = tmp_path / "tmpdir"
    tmp_dir.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_dir))
    reader = sqlite3.connect(str(ws / ".mind-mem-index" / "recall.db"))
    reader.execute("SELECT count(*) FROM blocks").fetchone()
    try:
        if sealed:
            assert encrypt_workspace(str(ws)) == {"encrypted": 2, "skipped": 0, "failed": 0}
        with_open = {t: files_holding(ws, t, tmp_dir) for t in TOKENS}
    finally:
        reader.close()
    after_close = {t: files_holding(ws, t, tmp_dir) for t in TOKENS}
    if sealed:
        assert with_open == after_close == {t: [] for t in TOKENS}
        assert rows_of(ws) == {}
    else:
        # The control: the search and the count see what they look for in the same stores.
        for found in (with_open, after_close):
            assert all(any(n.startswith(".mind-mem-index/recall.db") for n in found[t]) for t in TOKENS), found
            assert any(n.startswith(".mind-mem-vectors") for n in found[TOKENS[0]]), found
        counts = rows_of(ws)
        assert counts.get("blocks") and counts.get("index_meta") and counts.get("vectors"), counts


def test_the_index_tracks_the_ciphertext_and_reports_the_sealed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_index import index_sealed_count

    ws = indexed_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(ws))
    conn = sqlite3.connect(str(ws / ".mind-mem-index" / "recall.db"))
    try:
        stored = conn.execute("SELECT hash FROM file_state WHERE path = ?", (SEALED_REL,)).fetchone()[0]
    finally:
        conn.close()
    assert stored == hashlib.sha256((ws / SEALED_REL).read_bytes()).hexdigest()
    assert index_sealed_count(str(ws)) == 2


def test_a_file_an_earlier_release_sealed_loses_its_rows_on_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    seal(ws)  # sealed the way an earlier release did: in place, rows left behind
    assert rows_of(ws) and files_holding(ws, TOKENS[0])
    assert encrypt_workspace(str(ws)) == {"encrypted": 1, "skipped": 1, "failed": 0}
    assert {t: files_holding(ws, t) for t in TOKENS} == {t: [] for t in TOKENS}
    assert rows_of(ws) == {}


def test_a_removal_that_fails_leaves_the_file_plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_purge

    ws = indexed_workspace(tmp_path, monkeypatch)
    real = sealed_purge.remove_derived

    def fail_on_tasks(workspace: str, rel: str, ids: list[str], em: object) -> None:
        if rel == SEALED_REL:
            raise OSError("forced removal failure")
        real(workspace, rel, ids, em)

    monkeypatch.setattr(sealed_purge, "remove_derived", fail_on_tasks)
    assert encrypt_workspace(str(ws)) == {"encrypted": 1, "skipped": 0, "failed": 1}
    assert not _sealed(ws / SEALED_REL)
    assert _sealed(ws / "decisions" / "DECISIONS.md")


_CRASH = textwrap.dedent(
    """
    import os, sys
    point, ws = sys.argv[1], sys.argv[2]
    from mind_mem import sealed_index, sealed_purge
    from mind_mem.encryption import EncryptionManager
    def die(*a, **k):
        os._exit(9)
    if point == "during-removal":
        real = sealed_index.purge_file
        def purge_then_die(conn, rel, *args, **kwargs):
            real(conn, rel, *args, **kwargs)
            os._exit(9)
        sealed_index.purge_file = purge_then_die
    elif point == "between-removal-and-seal":
        EncryptionManager.encrypt_file = die
    elif point == "before-last-pass":
        sealed_purge.last_pass = die
    from mind_mem.block_store_encrypted import encrypt_workspace
    encrypt_workspace(ws)
    """
)


@pytest.mark.parametrize("point", ["during-removal", "between-removal-and-seal", "before-last-pass"])
def test_a_crash_at_any_step_leaves_no_sealed_file_with_a_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, "-c", _CRASH, point, str(ws)], env=env, capture_output=True, timeout=180)
    assert proc.returncode == 9, proc.stderr.decode()[-2000:]
    corpus = {"tasks/TASKS.md": (SEALED_ID,), "decisions/DECISIONS.md": ("D-20260601-001",)}
    for rel, ids in corpus.items():
        if _sealed(ws / rel):
            assert rows_of(ws, rel, ids) == {}, (rel, point)
    encrypt_workspace(str(ws))
    for rel, ids in corpus.items():
        assert _sealed(ws / rel) and rows_of(ws, rel, ids) == {}
    assert {t: files_holding(ws, t) for t in TOKENS} == {t: [] for t in TOKENS}
