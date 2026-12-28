"""A missing salt file over sealed content refuses; it is never made again.

A fresh salt gives another key. Over a workspace that already holds
ciphertext, every block would become unreadable and each read would report
tampering. So the start refuses, names the salt file and says to restore it
from a backup, and changes nothing. With nothing sealed, a salt is made as
before. The mode of a key folder that exists is never changed.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from mind_mem import encryption, sealed_presence
from mind_mem.encryption import _MAGIC, _MAGIC_KMS, EncryptionManager
from mind_mem.sealed_presence import SaltMissing, WorkspaceUnreadable

GOOD = "correct horse battery"


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "decisions").mkdir(parents=True)
    (ws / "decisions" / "DECISIONS.md").write_text("[D-1]\nStatement: plain.\n---\n", encoding="utf-8")
    return ws


def _sealed_corpus(ws: Path, em: EncryptionManager) -> Path:
    em.encrypt_file(str(ws / "decisions" / "DECISIONS.md"))
    return ws / "decisions" / "DECISIONS.md"


def _snapshot(ws: Path, em: EncryptionManager) -> Path:
    sealed = _sealed_corpus(ws, em)
    copy = ws / "intelligence" / "applied" / "20260101-000000" / "decisions" / "DECISIONS.md"
    copy.parent.mkdir(parents=True)
    shutil.copy2(sealed, copy)
    (ws / "decisions" / "DECISIONS.md").write_text("[D-1]\nStatement: plain again.\n---\n", encoding="utf-8")
    return copy


def _kms_record(ws: Path, em: EncryptionManager) -> Path:
    path = ws / "decisions" / "KMS.md"
    path.write_bytes(_MAGIC_KMS + os.urandom(64))
    return path


def _encrypt_file_output(ws: Path, em: EncryptionManager) -> Path:
    path = ws / "notes" / "deep" / "secret.txt"
    path.parent.mkdir(parents=True)
    path.write_text("a note outside the corpus", encoding="utf-8")
    em.encrypt_file(str(path))
    return path


def _rotation_record(ws: Path, em: EncryptionManager) -> Path:
    path = ws / ".mind-mem-keys" / "salt.previous"
    path.write_bytes(os.urandom(32))
    return path


def _undo_mark(ws: Path, em: EncryptionManager) -> Path:
    path = ws / ".mind-mem-wal" / "unsealed" / ("0" * 32)
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    return path.parent


KINDS: dict[str, Callable[[Path, EncryptionManager], Path]] = {
    "corpus-file": _sealed_corpus,
    "snapshot-copy": _snapshot,
    "kms-record": _kms_record,
    "encrypt-file-output": _encrypt_file_output,
    "rotation-salt": _rotation_record,
    "undo-window-mark": _undo_mark,
}


def _tree(root: Path) -> dict[str, bytes | None]:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None) for p in sorted(root.rglob("*"))}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_missing_salt_over_sealed_content_refuses_and_changes_nothing(tmp_path, kind) -> None:
    ws = _workspace(tmp_path)
    found = KINDS[kind](ws, EncryptionManager(str(ws), GOOD))
    salt = ws / ".mind-mem-keys" / "salt"
    salt.unlink()
    before = _tree(ws)
    with pytest.raises(SaltMissing) as caught:
        EncryptionManager(str(ws), GOOD)
    message = str(caught.value)
    assert repr(str(salt)) in message and "restore it from a backup" in message.lower()
    assert str(found) in message or repr(str(found)) in message, "the refusal names what it found"
    assert _tree(ws) == before, "nothing was made or changed"
    assert isinstance(caught.value, ValueError) and caught.value.cause == "salt_missing"


def test_a_key_folder_gone_entirely_refuses_the_same_and_makes_nothing(tmp_path) -> None:
    ws = _workspace(tmp_path)
    _sealed_corpus(ws, EncryptionManager(str(ws), GOOD))
    shutil.rmtree(ws / ".mind-mem-keys")
    before = _tree(ws)
    with pytest.raises(SaltMissing, match="Restore it from a backup"):
        EncryptionManager(str(ws), GOOD)
    assert _tree(ws) == before and not (ws / ".mind-mem-keys").exists()


@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_file_or_folder_the_walk_cannot_read_refuses_and_is_named(tmp_path, monkeypatch: pytest.MonkeyPatch, what) -> None:
    ws = _workspace(tmp_path)
    EncryptionManager(str(ws), GOOD)
    (ws / ".mind-mem-keys" / "salt").unlink()
    target = ws / "decisions" / "DECISIONS.md" if what == "file" else ws / "decisions"
    (ws / "decisions" / "DECISIONS.md").write_text("[D-1]\nStatement: long enough to be a sealed record.\n---\n", encoding="utf-8")
    real_open, real_scandir = os.open, os.scandir

    def refused_open(path, *a, **k):  # type: ignore[no-untyped-def]
        if os.fspath(path) == str(target):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, *a, **k)

    def refused_scandir(path="."):  # type: ignore[no-untyped-def]
        if str(path) == str(target):
            raise PermissionError(13, "Permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "open", refused_open)
    monkeypatch.setattr(os, "scandir", refused_scandir)
    with pytest.raises(WorkspaceUnreadable) as caught:
        EncryptionManager(str(ws), GOOD)
    message = str(caught.value)
    assert repr(str(target)) in message
    message = message.replace(str(tmp_path), "")
    assert "cannot be read (PermissionError: Permission denied)" in message
    assert "salt" not in message and "backup" not in message, "it is no lost key"
    assert not (ws / ".mind-mem-keys" / "salt").exists(), "an unreadable file is not proof that nothing is sealed"


def test_a_start_walks_once_reads_six_bytes_and_stops_at_the_first_sealed_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    em = EncryptionManager(str(ws), GOOD)
    for name in ("A", "B", "C"):
        (ws / "decisions" / f"{name}.md").write_text("plain " * 20, encoding="utf-8")
        em.encrypt_file(str(ws / "decisions" / f"{name}.md"))
    (ws / ".mind-mem-keys" / "salt").unlink()
    reads: list[int] = []
    walks: list[str] = []
    real_read, real_find = sealed_presence._read, sealed_presence.find_sealed
    monkeypatch.setattr(sealed_presence, "_read", lambda fd, n: reads.append(n) or real_read(fd, n))
    monkeypatch.setattr(sealed_presence, "find_sealed", lambda *a, **k: walks.append("walk") or real_find(*a, **k))
    for _ in range(2):
        reads.clear(), walks.clear()
        with pytest.raises(SaltMissing):
            EncryptionManager(str(ws), GOOD)
        assert walks == ["walk"] and reads == [6], "one walk per start, one 6-byte read, stop at the first sealed file"
    shutil.rmtree(ws / ".mind-mem-keys")
    reads.clear(), walks.clear()
    with pytest.raises(SaltMissing):
        EncryptionManager(str(ws), GOOD)
    assert walks == ["walk"], "a folder gone entirely walks once too"


def test_a_key_folder_gone_over_nothing_sealed_walks_once_and_makes_a_salt(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    walks: list[str] = []
    real_find = sealed_presence.find_sealed
    monkeypatch.setattr(sealed_presence, "find_sealed", lambda *a, **k: walks.append("walk") or real_find(*a, **k))
    EncryptionManager(str(ws), GOOD)
    assert walks == ["walk"] and len((ws / ".mind-mem-keys" / "salt").read_bytes()) == 32


def test_with_nothing_sealed_a_salt_is_made_as_before(tmp_path) -> None:
    ws = _workspace(tmp_path)
    em = EncryptionManager(str(ws), GOOD)
    salt = (ws / ".mind-mem-keys" / "salt").read_bytes()
    assert len(salt) == 32 and em.decrypt(em.encrypt(b"x")) == b"x"
    (ws / ".mind-mem-keys" / "salt").unlink()
    assert len(EncryptionManager(str(ws), GOOD)._salt) == 32


def test_a_present_salt_runs_no_walk(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    EncryptionManager(str(ws), GOOD)
    monkeypatch.setattr(sealed_presence, "find_sealed", lambda *a, **k: pytest.fail("walked with the salt present"))
    EncryptionManager(str(ws), GOOD)


def test_the_walk_is_bounded_and_refuses_past_its_bound(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    for i in range(30):
        (ws / "decisions" / f"F{i}.md").write_text("plain", encoding="utf-8")
    assert sealed_presence.find_sealed(str(ws), str(ws / ".mind-mem-keys"), limit=1000) is None
    with pytest.raises(SaltMissing, match="too many to prove") as refused:
        sealed_presence.find_sealed(str(ws), str(ws / ".mind-mem-keys"), limit=10)
    assert "or, if nothing was ever encrypted here, move the other files out of the workspace" in str(refused.value)


def test_the_walk_does_not_follow_a_link_out_of_the_workspace(tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.md").write_bytes(_MAGIC + os.urandom(64))
    ws = _workspace(tmp_path)
    (ws / "linked").symlink_to(outside, target_is_directory=True)
    (ws / "linked-file.md").symlink_to(outside / "x.md")
    assert sealed_presence.find_sealed(str(ws), str(ws / ".mind-mem-keys")) is None


@pytest.mark.skipif(os.name == "nt", reason="no owner, group and other modes there")
@pytest.mark.parametrize("mode", [0o500, 0o750])
def test_the_mode_of_a_key_folder_that_exists_is_not_changed(tmp_path, mode) -> None:
    ws = _workspace(tmp_path)
    EncryptionManager(str(ws), GOOD)
    keys = ws / ".mind-mem-keys"
    os.chmod(keys, mode)
    try:
        EncryptionManager(str(ws), GOOD)
        assert stat.S_IMODE(os.stat(keys).st_mode) == mode
    finally:
        os.chmod(keys, 0o700)


@pytest.mark.skipif(os.name == "nt", reason="no owner, group and other modes there")
def test_a_new_key_folder_is_owner_only(tmp_path) -> None:
    ws = _workspace(tmp_path)
    EncryptionManager(str(ws), GOOD)
    assert stat.S_IMODE(os.stat(ws / ".mind-mem-keys").st_mode) == 0o700


def test_a_key_folder_that_cannot_be_written_gives_its_own_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    keys = ws / ".mind-mem-keys"
    keys.mkdir(mode=0o500)

    def refused(*args: object, **kwargs: object) -> tuple[int, str]:
        raise PermissionError(13, "Permission denied", str(keys / ".salt-x"))

    monkeypatch.setattr(encryption.tempfile, "mkstemp", refused)
    try:
        with pytest.raises(OSError) as caught:
            EncryptionManager(str(ws), GOOD)
        assert repr(str(keys)) in str(caught.value) and "cannot be written" in str(caught.value)
        assert os.name == "nt" or stat.S_IMODE(os.stat(keys).st_mode) == 0o500
        assert not (keys / "salt").exists()
    finally:
        os.chmod(keys, 0o700)


def test_the_cost_of_the_first_start_walk(tmp_path, capsys) -> None:
    """Measured, not asserted against a machine: printed for the record, with a loose ceiling."""
    ws = _workspace(tmp_path)
    for d in range(20):
        folder = ws / "memory" / f"d{d}"
        folder.mkdir(parents=True)
        for i in range(100):
            (folder / f"{i}.md").write_text("plain text block " * 8, encoding="utf-8")
    start = time.perf_counter()
    assert sealed_presence.find_sealed(str(ws), str(ws / ".mind-mem-keys")) is None
    walked = time.perf_counter() - start
    print(f"first-start walk over 2001 files: {walked * 1000:.1f} ms")
    assert walked < 5.0
