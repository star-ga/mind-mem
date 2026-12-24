"""The key check value: a manager seals only under the workspace's own key.

``salt.check`` beside the salt holds a check value of the workspace key. A new
salt gets one when it is made, and a rotation writes the incoming one just
before the incoming salt. Before a file is sealed or a sealed line appended,
the manager's salt must be the salt on disk and its key must give the stored
check value: a manager made before a rotation, a manager made after it with
the outgoing passphrase, and a manager with another passphrase are refused and
nothing is sealed. A rotation that stops at any point, or that runs while a
stale manager waits, leaves no line or file under a key that no passphrase
opens, and a failed staging write reports its own cause and leaves no file.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from _rotation_helpers import (
    NEW_PASSPHRASE,
    THIRD_PASSPHRASE,
    data_tree,
    leftovers,
    open_all,
    open_record,
    rotate,
    rotate_in_background,
)
from _sealed_graph_helpers import graph_tables, graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.key_check import WorkspaceKeyError
from mind_mem.sealed_graph_rows import RECORD_REL, SealedRecordError, _append

MOVED = {"edges": [(1, {"src": "D-20260601-001", "dst": "T-20260601-001", "rel": "supports"})]}
OTHER_PASSPHRASE = "another-passphrase-of-no-one"
DECISIONS = "decisions/DECISIONS.md"


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_graph: bool = True) -> tuple[Path, list[str]]:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=with_graph)
    encrypt_workspace(str(ws))
    return ws, sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, DECISIONS))


def _last(proc) -> dict:  # type: ignore[no-untyped-def]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _corpus(ws: Path) -> dict[str, bytes]:
    return {rel: (ws / rel).read_bytes() for rel in (SEALED_REL, DECISIONS)}


def test_a_stale_manager_is_refused_after_a_rotation_stopped_after_the_salt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="key-after:" + os.sep + "salt").returncode == 17
    assert {"salt", "salt.next", "salt.previous"} <= {p.name for p in (ws / ".mind-mem-keys").iterdir()}
    record = (ws / RECORD_REL).read_bytes()
    with pytest.raises(SealedRecordError, match="rotated"):
        _append(str(ws), RECORD_REL, DECISIONS, MOVED, stale)
    assert (ws / RECORD_REL).read_bytes() == record
    assert None not in open_record(ws, NEW_PASSPHRASE, RECORD_REL)
    assert rotate(ws, NEW_PASSPHRASE, THIRD_PASSPHRASE, corpus).returncode == 0  # the next rotation is not stopped
    assert None not in open_record(ws, THIRD_PASSPHRASE, RECORD_REL)


def test_a_stale_append_waits_for_a_rotation_of_a_workspace_with_no_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch, with_graph=False)
    (ws / "memory").mkdir(exist_ok=True)
    assert not (ws / RECORD_REL).exists()
    stale = EncryptionManager(str(ws), PASSPHRASE)
    ready = tmp_path / "ready"
    child = rotate_in_background(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, "key-pause:salt.next", 2, ready)
    try:
        deadline = time.monotonic() + 60
        while not ready.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(0.05)
        assert ready.exists(), child.communicate()
        started = time.monotonic()
        with pytest.raises(SealedRecordError, match="rotated"):
            _append(str(ws), RECORD_REL, DECISIONS, MOVED, stale)  # waits for the rotation, then sees the new key
        assert time.monotonic() - started > 0.5
    finally:
        out, err = child.communicate(timeout=120)
    assert child.returncode == 0, out + err
    assert not (ws / RECORD_REL).exists()


def test_an_interrupt_while_staging_leaves_no_staged_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="fsync-interrupt", after=1)
    assert proc.returncode != 0 and "KeyboardInterrupt" in proc.stderr, proc.stdout + proc.stderr
    assert leftovers(ws) == []
    assert data_tree(ws) == before


def test_a_staging_file_that_cannot_be_made_reports_its_own_cause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="deny-staging", after=3)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert _last(proc)["error"] == "PermissionError", proc.stdout
    assert leftovers(ws) == []
    assert data_tree(ws) == before


def test_a_manager_made_after_the_rotation_with_the_old_passphrase_cannot_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    late = EncryptionManager(str(ws), PASSPHRASE)
    record = (ws / RECORD_REL).read_bytes()
    with pytest.raises(SealedRecordError, match="not the workspace's passphrase"):
        _append(str(ws), RECORD_REL, DECISIONS, MOVED, late)
    assert (ws / RECORD_REL).read_bytes() == record
    assert rotate(ws, NEW_PASSPHRASE, THIRD_PASSPHRASE, corpus).returncode == 0
    assert None not in open_record(ws, THIRD_PASSPHRASE, RECORD_REL)


def test_sealing_with_the_old_passphrase_after_a_rotation_seals_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, []).returncode == 0
    plain, rows = _corpus(ws), graph_tables(ws)
    report = encrypt_workspace(str(ws))  # the passphrase in the environment is still the outgoing one
    assert report["encrypted"] == 0 and report["failed"] >= 1, report
    assert _corpus(ws) == plain and graph_tables(ws) == rows and not (ws / RECORD_REL).exists()
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEW_PASSPHRASE)
    assert encrypt_workspace(str(ws))["failed"] == 0
    corpus = sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, DECISIONS))
    assert rotate(ws, NEW_PASSPHRASE, THIRD_PASSPHRASE, corpus).returncode == 0
    assert None not in open_record(ws, THIRD_PASSPHRASE, RECORD_REL)


def test_sealing_with_a_manager_made_before_the_rotation_seals_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_purge import seal_workspace

    ws = graph_workspace(tmp_path, monkeypatch)
    stale = EncryptionManager(str(ws), PASSPHRASE)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, []).returncode == 0
    plain, rows = _corpus(ws), graph_tables(ws)
    report = seal_workspace(str(ws), stale)
    assert report["encrypted"] == 0 and report["failed"] >= 2, report
    assert _corpus(ws) == plain  # the file with no graph rows stays plain too
    assert graph_tables(ws) == rows and not (ws / RECORD_REL).exists()


def test_a_manager_with_another_passphrase_cannot_seal_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.key_check import WorkspaceKeyError

    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    EncryptionManager(str(ws), PASSPHRASE)
    assert (ws / ".mind-mem-keys" / "salt.check").is_file()  # a new salt gets its check value
    plain = (ws / DECISIONS).read_bytes()
    with pytest.raises(WorkspaceKeyError, match="not the workspace's passphrase"):
        EncryptionManager(str(ws), OTHER_PASSPHRASE).encrypt_file(str(ws / DECISIONS))
    assert (ws / DECISIONS).read_bytes() == plain
    EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(ws / DECISIONS))
    assert (ws / DECISIONS).read_bytes() != plain


def test_a_rotation_writes_the_check_value_of_the_incoming_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.encryption import _derive_pair
    from mind_mem.key_check import value

    ws, corpus = _sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    keys = ws / ".mind-mem-keys"
    salt = (keys / "salt").read_bytes()
    assert (keys / "salt.check").read_bytes() == value(salt, _derive_pair(NEW_PASSPHRASE, salt)[0])


def test_a_rotation_stopped_between_its_two_key_writes_finishes_with_a_matching_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, corpus = _sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="key-after:salt.check").returncode == 17
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    _append(str(ws), RECORD_REL, DECISIONS, MOVED, EncryptionManager(str(ws), NEW_PASSPHRASE))
    with pytest.raises(SealedRecordError, match="not the workspace's passphrase"):
        _append(str(ws), RECORD_REL, DECISIONS, MOVED, EncryptionManager(str(ws), PASSPHRASE))
    assert None not in open_record(ws, NEW_PASSPHRASE, RECORD_REL)


def test_with_no_check_value_and_no_sealed_file_the_first_seal_makes_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    EncryptionManager(str(ws), PASSPHRASE)
    (ws / ".mind-mem-keys" / "salt.check").unlink()  # the keys of a workspace made before the check value existed
    first = EncryptionManager(str(ws), OTHER_PASSPHRASE)
    first.encrypt_file(str(ws / DECISIONS))  # no sealed file: the first seal names the key
    assert (ws / ".mind-mem-keys" / "salt.check").exists()
    with pytest.raises(WorkspaceKeyError):
        EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(ws / SEALED_REL))


def test_with_no_check_value_a_seal_needs_a_sealed_file_that_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(ws / DECISIONS))
    (ws / ".mind-mem-keys" / "salt.check").unlink()
    plain = (ws / SEALED_REL).read_bytes()
    with pytest.raises(WorkspaceKeyError, match="does not open"):  # the outgoing or a mistyped passphrase seals nothing
        EncryptionManager(str(ws), OTHER_PASSPHRASE).encrypt_file(str(ws / SEALED_REL))
    assert (ws / SEALED_REL).read_bytes() == plain and not (ws / ".mind-mem-keys" / "salt.check").exists()
    EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(ws / SEALED_REL))  # it opens the sealed file: the value is made
    assert (ws / ".mind-mem-keys" / "salt.check").exists()


@pytest.mark.parametrize("size", [0, 10, 63])
def test_a_check_value_of_the_wrong_length_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    em = EncryptionManager(str(ws), PASSPHRASE)
    (ws / ".mind-mem-keys" / "salt.check").write_bytes(b"x" * size)
    with pytest.raises(WorkspaceKeyError, match="damaged"):
        em.encrypt_file(str(ws / DECISIONS))


def test_a_check_value_of_another_salt_refuses_also_while_a_rotation_is_pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    em = EncryptionManager(str(ws), PASSPHRASE)
    check = ws / ".mind-mem-keys" / "salt.check"
    check.write_bytes(bytes(32) + check.read_bytes()[32:])
    with pytest.raises(WorkspaceKeyError, match="another salt"):
        em.encrypt_file(str(ws / DECISIONS))
    (ws / ".mind-mem-keys" / "salt.next").write_bytes(bytes(64))
    with pytest.raises(WorkspaceKeyError, match="run it again with the same new passphrase"):
        em.encrypt_file(str(ws / DECISIONS))


@pytest.mark.parametrize("passphrase", [PASSPHRASE, NEW_PASSPHRASE, "a-mistyped-passphrase"], ids=["old", "new", "mistyped"])
def test_nothing_is_sealed_between_the_two_key_writes_and_the_rotation_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passphrase: str
) -> None:
    """A mistyped passphrase could seal a file there. No passphrase opened it, and the rotation could not end any more."""
    ws, corpus = _sealed(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="key-after:salt.check").returncode == 17
    note = ws / "decisions" / "NEW.md"
    note.write_text("[D-20260101-009]\nStatement: a new one\n", encoding="utf-8")
    with pytest.raises(WorkspaceKeyError, match="nothing was sealed"):
        EncryptionManager(str(ws), passphrase).encrypt_file(str(note))
    assert note.read_text(encoding="utf-8").startswith("[D-20260101-009]")
    assert rotate(ws, NEW_PASSPHRASE if passphrase != PASSPHRASE else PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    EncryptionManager(str(ws), NEW_PASSPHRASE).encrypt_file(str(note))
    assert None not in open_all(ws, NEW_PASSPHRASE, [*corpus, str(note)]).values()


def test_the_check_value_is_an_hmac_of_the_label_and_the_salt() -> None:
    import hashlib
    import hmac

    from mind_mem.key_check import value

    salt, mac_key = bytes(range(32)), b"k" * 32
    expected = salt + hmac.new(mac_key, b"mind-mem workspace key check" + salt, hashlib.sha256).digest()
    assert value(salt, mac_key) == expected  # stored check values of earlier runs stay valid
