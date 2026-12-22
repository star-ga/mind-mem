"""The rotation lock, cell by cell, with a holder that lets go only when told.

A child process holds the workspace's rotation lock until the test creates a
go file, so each wait below runs out because the lock is held, never because
of how long something took. The lock's timeout is shortened for the waiting
side only. A seal that waits too long is refused with the workspace key error;
a rotation that waits too long for a seal is refused with nothing written and
the derived rows kept; the encrypted block store holds the lock across its
write, on the create path too; it refuses before it unseals; and a rotation
reads the pending key state under the lock.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE
from _sealed_purge_helpers import SEALED_REL, indexed_workspace, rows_of
from _sealed_workspace import PASSPHRASE, PLAIN_ID
from test_rotation_seal_window import DECISIONS, _env, _one_sealed, _sealed

from mind_mem import key_check, key_rotation
from mind_mem.encryption import EncryptionManager
from mind_mem.key_check import WorkspaceKeyError
from mind_mem.mind_filelock import FileLock

_HOLD = textwrap.dedent(
    """
    import os, sys, time
    from mind_mem.mind_filelock import FileLock
    path, ready, go = sys.argv[1], sys.argv[2], sys.argv[3]
    with FileLock(path, timeout=60):
        open(ready, "w").close()
        while not os.path.exists(go):
            time.sleep(0.01)
    """
)

_PROBE = textwrap.dedent(
    """
    import sys
    from mind_mem.mind_filelock import FileLock, LockTimeout
    lock = FileLock(sys.argv[1], timeout=0)
    try:
        lock.acquire()
    except LockTimeout:
        print("held")
    else:
        lock.release()
        print("free")
    """
)


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _lock_path(ws: Path) -> str:
    return os.path.realpath(os.path.join(ws, ".mind-mem-keys", key_check.ROTATION_LOCK))


@contextmanager
def _held(ws: Path, tmp_path: Path) -> Iterator[None]:
    """The rotation lock of *ws*, held by another process until the block ends."""
    ready, go = tmp_path / "held.ready", tmp_path / "held.go"
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLD, _lock_path(ws), str(ready), str(go)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=_env(),
    )
    try:
        while not ready.exists():
            assert child.poll() is None, child.communicate()
            time.sleep(0.01)
        yield
    finally:
        go.touch()
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, out + err


def _short_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_check, "FileLock", functools.partial(FileLock, timeout=0.2))


def _lock_state(ws: Path) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, _lock_path(ws)], capture_output=True, text=True, encoding="utf-8", env=_env(), timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _keys(ws: Path) -> dict[str, bytes]:
    keys = ws / ".mind-mem-keys"
    return {p.name: p.read_bytes() for p in sorted(keys.iterdir()) if p.is_file() and p.name != key_check.ROTATION_LOCK}


def test_a_seal_that_waits_past_the_timeout_is_refused_with_the_key_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    plain = (ws / DECISIONS).read_bytes()
    _short_wait(monkeypatch)
    with _held(ws, tmp_path), pytest.raises(WorkspaceKeyError, match="^a passphrase rotation of this workspace is still running"):
        em.encrypt_file(str(ws / DECISIONS))
    assert (ws / DECISIONS).read_bytes() == plain


def test_a_rotation_that_waits_past_the_timeout_for_a_seal_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    keys, files = _keys(ws), {rel: (ws / rel).read_bytes() for rel in (DECISIONS, SEALED_REL)}
    rows = rows_of(ws, DECISIONS, (PLAIN_ID,))
    assert rows
    _short_wait(monkeypatch)
    with _held(ws, tmp_path), pytest.raises(RuntimeError, match="^key rotation refused: the workspace is being sealed"):
        em.rotate_key(NEW_PASSPHRASE, [str(ws / SEALED_REL)])
    assert _keys(ws) == keys
    assert {rel: (ws / rel).read_bytes() for rel in files} == files
    assert rows_of(ws, DECISIONS, (PLAIN_ID,)) == rows


def _sealed_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = indexed_workspace(tmp_path, monkeypatch)
    assert encrypt_workspace(str(ws))["encrypted"] == 2
    return ws


@pytest.mark.parametrize("path", ["write into a sealed file", "create a file in a sealed corpus"])
def test_the_block_store_holds_the_rotation_lock_across_its_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.enums import IngestTier
    from mind_mem.governance_gate import get_gate

    ws = _sealed_store(tmp_path, monkeypatch)
    store = EncryptedBlockStore(str(ws), passphrase=PASSPHRASE)
    real, seen = store._inner.write_block, []

    def write_and_probe(block):  # type: ignore[no-untyped-def]
        seen.append(_lock_state(ws))  # another process asks for the lock while the file may be plain
        return real(block)

    monkeypatch.setattr(store._inner, "write_block", write_and_probe)
    gate = get_gate(str(ws))
    if path == "write into a sealed file":
        with gate.admit_proposal(proposal_id="P-TEST", content="[]", actor="pytest"):
            store.write_block({"_id": "D-20260601-002", "Date": "2026-06-01", "Status": "active", "Rationale": "lanternwindowtoken"})
        written = ws / DECISIONS
    else:
        block = {"_id": "MSG-20260410-001", "Date": "2026-04-13", "Status": "quarantined", "Rationale": "hellosecretword"}
        with gate.admit_block(action="WRITE", block_id=block["_id"], content="hello", tier=IngestTier.AGENT_MESSAGE):
            store.write_block(block)
        written = ws / "memory" / "MESSAGES.md"
    assert seen == ["held"]
    assert _lock_state(ws) == "free"
    assert _sealed(written)


def test_a_create_in_a_sealed_corpus_while_the_lock_is_held_writes_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.enums import IngestTier
    from mind_mem.governance_gate import get_gate

    ws = _sealed_store(tmp_path, monkeypatch)
    store = EncryptedBlockStore(str(ws), passphrase=PASSPHRASE)
    messages = ws / "memory" / "MESSAGES.md"
    block = {"_id": "MSG-20260410-001", "Date": "2026-04-13", "Status": "quarantined", "Rationale": "hellosecretword"}
    _short_wait(monkeypatch)
    with _held(ws, tmp_path):
        with get_gate(str(ws)).admit_block(action="WRITE", block_id=block["_id"], content="hello", tier=IngestTier.AGENT_MESSAGE):
            with pytest.raises(WorkspaceKeyError, match="still running"):
                store.write_block(block)
        assert not messages.exists()


def test_the_block_store_refuses_before_it_unseals_a_sealed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.governance_gate import get_gate

    ws = _sealed_store(tmp_path, monkeypatch)
    store = EncryptedBlockStore(str(ws), passphrase=PASSPHRASE)
    check = ws / ".mind-mem-keys" / key_check.CHECK_NAME
    check.unlink()
    check.mkdir()  # not a file: the key check cannot be read
    sealed = (ws / DECISIONS).read_bytes()
    unsealed: list[str] = []
    real = store._em.decrypt_file_in_place
    monkeypatch.setattr(store._em, "decrypt_file_in_place", lambda target: (unsealed.append(target), real(target))[1])
    with get_gate(str(ws)).admit_proposal(proposal_id="P-TEST", content="[]", actor="pytest"):
        with pytest.raises(WorkspaceKeyError, match="cannot be read"):
            store.write_block({"_id": "D-20260601-002", "Date": "2026-06-01", "Status": "active", "Rationale": "lanternwindowtoken"})
    assert unsealed == []
    assert (ws / DECISIONS).read_bytes() == sealed


def test_a_rotation_reads_the_pending_key_state_under_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    real, seen = key_rotation._incoming, []

    def spy(em, new_passphrase):  # type: ignore[no-untyped-def]
        seen.append(_lock_path(ws) in key_check._HELD.get() and _lock_state(ws) == "held")
        return real(em, new_passphrase)

    monkeypatch.setattr(key_rotation, "_incoming", spy)
    assert EncryptionManager(str(ws), PASSPHRASE).rotate_key(NEW_PASSPHRASE, [str(ws / SEALED_REL)]) == 1
    assert seen == [True]
