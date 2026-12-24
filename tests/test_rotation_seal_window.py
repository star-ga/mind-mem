"""A seal waits for a running rotation and checks the key after it.

A passphrase rotation holds the workspace's rotation lock from its first read
to its last key write. Each seal of a corpus file, the sealing pass and each
write of the encrypted block store take that lock, and the file's own lock,
before they check the key: a manager made before the rotation, in another
process, waits and is then refused, and nothing is written. A refused sealing
pass keeps the derived rows of each plain file, and a refused write of the
encrypted block store leaves no plain file behind. A file that is already
sealed, or empty, is left as it is whatever the key.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE, THIRD_PASSPHRASE, open_all, rotate, rotate_in_background
from _sealed_purge_helpers import SEALED_REL, indexed_workspace, rows_of
from _sealed_workspace import PASSPHRASE, PLAIN_ID

from mind_mem.encryption import _MAGIC, EncryptionManager
from mind_mem.key_check import WorkspaceKeyError

DECISIONS = "decisions/DECISIONS.md"
OTHER_PASSPHRASE = "another-passphrase-of-no-one"

_HOLD_AND_REKEY = textwrap.dedent(
    """
    import os, sys, time
    from mind_mem.mind_filelock import FileLock
    path, keys, ready = sys.argv[1], sys.argv[2], sys.argv[3]
    with FileLock(path):
        open(ready, "w").close()
        time.sleep(0.5)
        with open(os.path.join(keys, "salt"), "wb") as fh:  # another key, written under the file's lock
            fh.write(os.urandom(32))
        time.sleep(1.0)
    """
)


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(path: Path) -> bool:
    return path.read_bytes()[: len(_MAGIC)] == _MAGIC


def _one_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An indexed workspace whose tasks file is sealed and whose decisions file is plain."""
    ws = indexed_workspace(tmp_path, monkeypatch)
    EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(ws / SEALED_REL))
    return ws


def _wait_for(ready: Path, child: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 60
    while not ready.exists() and time.monotonic() < deadline and child.poll() is None:
        time.sleep(0.05)
    assert ready.exists(), child.communicate()


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    return env


def test_a_stale_seal_waits_for_a_running_rotation_and_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    plain = (ws / DECISIONS).read_bytes()
    ready = tmp_path / "ready"
    child = rotate_in_background(ws, PASSPHRASE, NEW_PASSPHRASE, [str(ws / SEALED_REL)], "key-pause:salt.next", 3, ready)
    try:
        _wait_for(ready, child)
        started = time.monotonic()
        with pytest.raises(WorkspaceKeyError, match="rotated"):
            stale.encrypt_file(str(ws / DECISIONS))
        assert time.monotonic() - started > 1.5  # it waited for the rotation
    finally:
        out, err = child.communicate(timeout=120)
    assert child.returncode == 0, out + err
    assert (ws / DECISIONS).read_bytes() == plain
    assert rotate(ws, NEW_PASSPHRASE, THIRD_PASSPHRASE, [str(ws / SEALED_REL)]).returncode == 0


def test_a_stale_sealing_pass_during_a_rotation_seals_nothing_and_keeps_the_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_purge import seal_workspace

    ws = _one_sealed(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    plain, rows = (ws / DECISIONS).read_bytes(), rows_of(ws, DECISIONS, (PLAIN_ID,))
    assert rows
    ready = tmp_path / "ready"
    child = rotate_in_background(ws, PASSPHRASE, NEW_PASSPHRASE, [str(ws / SEALED_REL)], "key-pause:salt.next", 3, ready)
    try:
        _wait_for(ready, child)
        report = seal_workspace(str(ws), stale)
    finally:
        out, err = child.communicate(timeout=120)
    assert child.returncode == 0, out + err
    assert report["encrypted"] == 0 and report["failed"] == 1, report
    assert (ws / DECISIONS).read_bytes() == plain
    assert rows_of(ws, DECISIONS, (PLAIN_ID,)) == rows


def test_a_refused_encrypt_workspace_keeps_the_derived_rows_of_each_plain_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws = indexed_workspace(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, []).returncode == 0
    files = {rel: (ws / rel).read_bytes() for rel in (DECISIONS, SEALED_REL)}
    rows = {rel: rows_of(ws, rel, ids) for rel, ids in ((DECISIONS, (PLAIN_ID,)), (SEALED_REL, ()))}
    assert all(rows.values()) and "vectors" in rows[DECISIONS]
    report = encrypt_workspace(str(ws))  # the passphrase in the environment is still the outgoing one
    assert report == {"encrypted": 0, "skipped": 0, "failed": 2}, report
    assert {rel: (ws / rel).read_bytes() for rel in files} == files
    assert {rel: rows_of(ws, rel, ids) for rel, ids in ((DECISIONS, (PLAIN_ID,)), (SEALED_REL, ()))} == rows


def test_the_key_is_checked_under_the_file_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    plain = (ws / DECISIONS).read_bytes()
    ready = tmp_path / "ready"
    args = [sys.executable, "-c", _HOLD_AND_REKEY, str((ws / DECISIONS).resolve()), str(ws / ".mind-mem-keys"), str(ready)]
    child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=_env())
    try:
        _wait_for(ready, child)
        with pytest.raises(WorkspaceKeyError, match="rotated"):
            stale.encrypt_file(str(ws / DECISIONS))  # waits for the file's lock, then sees the other key
    finally:
        out, err = child.communicate(timeout=60)
    assert child.returncode == 0, out + err
    assert (ws / DECISIONS).read_bytes() == plain


def test_a_check_value_that_cannot_be_read_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = indexed_workspace(tmp_path, monkeypatch)
    EncryptionManager(str(ws), PASSPHRASE)
    check = ws / ".mind-mem-keys" / "salt.check"
    check.unlink()
    check.mkdir()  # not a file: it cannot be read
    plain = (ws / DECISIONS).read_bytes()
    with pytest.raises(WorkspaceKeyError, match="cannot be read"):
        EncryptionManager(str(ws), OTHER_PASSPHRASE).encrypt_file(str(ws / DECISIONS))
    assert (ws / DECISIONS).read_bytes() == plain


def test_a_rotation_stopped_between_its_two_key_writes_seals_nothing_until_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    tasks, decisions = str((ws / SEALED_REL).resolve()), str((ws / DECISIONS).resolve())
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, [tasks], point="key-after:salt.check").returncode == 17
    with pytest.raises(WorkspaceKeyError, match="run it again"):  # no key can be checked there: a mistyped one sealed too
        EncryptionManager(str(ws), PASSPHRASE).encrypt_file(decisions)
    assert not _sealed(ws / DECISIONS)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, [tasks]).returncode == 0  # the second run finishes it
    EncryptionManager(str(ws), NEW_PASSPHRASE).encrypt_file(decisions)
    assert None not in open_all(ws, NEW_PASSPHRASE, [tasks, decisions]).values()


def test_a_stale_manager_leaves_a_sealed_or_empty_file_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _one_sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, [str(ws / SEALED_REL)]).returncode == 0
    late = EncryptionManager(str(ws), PASSPHRASE)
    empty = ws / "decisions" / "EMPTY.md"
    empty.write_bytes(b"")
    sealed = (ws / SEALED_REL).read_bytes()
    assert late.encrypt_file(str(ws / SEALED_REL)) is None
    assert late.encrypt_file(str(empty)) is None
    assert (ws / SEALED_REL).read_bytes() == sealed and empty.read_bytes() == b""
    with pytest.raises(WorkspaceKeyError):
        late.encrypt_file(str(ws / DECISIONS))  # a plain file is refused


def test_a_refused_block_store_write_leaves_no_plain_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore, encrypt_workspace
    from mind_mem.enums import IngestTier
    from mind_mem.governance_gate import get_gate

    ws = indexed_workspace(tmp_path, monkeypatch)
    assert encrypt_workspace(str(ws))["encrypted"] == 2
    corpus = [str((ws / rel).resolve()) for rel in (DECISIONS, SEALED_REL)]
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    messages = ws / "memory" / "MESSAGES.md"
    block = {"_id": "MSG-20260410-001", "Date": "2026-04-13", "Status": "quarantined", "Rationale": "hellosecretword"}
    for passphrase, refused in ((PASSPHRASE, True), (NEW_PASSPHRASE, False)):
        store = EncryptedBlockStore(str(ws), passphrase=passphrase)
        with get_gate(str(ws)).admit_block(action="WRITE", block_id=block["_id"], content="hello", tier=IngestTier.AGENT_MESSAGE):
            if refused:
                with pytest.raises(WorkspaceKeyError):
                    store.write_block(block)
                assert not messages.exists()  # nothing was written
            else:
                store.write_block(block)
    assert _sealed(messages) and b"hellosecretword" not in messages.read_bytes()


def test_no_rotation_runs_while_the_block_store_holds_a_file_unsealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore, encrypt_workspace
    from mind_mem.governance_gate import get_gate

    ws = indexed_workspace(tmp_path, monkeypatch)
    assert encrypt_workspace(str(ws))["encrypted"] == 2
    corpus = [str((ws / rel).resolve()) for rel in (DECISIONS, SEALED_REL)]
    store = EncryptedBlockStore(str(ws), passphrase=PASSPHRASE)
    real, children = store._inner.write_block, []

    def write_while_a_rotation_starts(block):  # type: ignore[no-untyped-def]
        children.append(rotate_in_background(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, "none", 0, tmp_path / "unused"))
        time.sleep(2)  # the file is plain on disk now: the rotation waits for the re-seal
        return real(block)

    monkeypatch.setattr(store._inner, "write_block", write_while_a_rotation_starts)
    with get_gate(str(ws)).admit_proposal(proposal_id="P-TEST", content="[]", actor="pytest"):
        store.write_block({"_id": "D-20260601-002", "Date": "2026-06-01", "Status": "active", "Rationale": "lanternwindowtoken"})
    out, err = children[0].communicate(timeout=120)
    assert children[0].returncode == 0, out + err
    opened = open_all(ws, NEW_PASSPHRASE, corpus)
    assert None not in opened.values() and "lanternwindowtoken" in str(opened[corpus[0]])
