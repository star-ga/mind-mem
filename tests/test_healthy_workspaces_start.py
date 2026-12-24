# Copyright 2026 STARGA, Inc.
"""A healthy workspace is never refused by the care that is taken of a lost salt.

The start took the lock of the salt also when the salt was there, so a key folder that the user cannot write refused each
read. The look for sealed files counted the files of another workspace inside this one, records that need the data key and
not the salt, and the ``lost+found`` of a mounted volume. Several first starts at once refused each other.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, NEXT, SEALED, fewer_rounds, make, read, text, tree

from mind_mem import key_check, salt_file, sealed_presence
from mind_mem.encryption import _KMS_DEK_FILE, _KMS_MASTER_ENV, EncryptionManager
from mind_mem.mind_filelock import LockTimeout
from mind_mem.sealed_presence import SaltMissing, WorkspaceUnreadable
from mind_mem.storage import get_block_store


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    fewer_rounds(monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)


def _cannot_write(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """*folder* is read-only for this process too when it runs as root."""
    real = os.open

    def opened(path, flags, *more, **named):  # type: ignore[no-untyped-def]
        if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR) and Path(os.fsdecode(path)).parent == folder:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, flags, *more, **named)

    monkeypatch.setattr(os, "open", opened)


def test_a_key_folder_that_cannot_be_written_opens_for_a_start_and_a_read(tmp_path: Path, monkeypatch) -> None:
    ws = make(tmp_path / "ws", "first")
    os.chmod(ws / KEYS, 0o500)
    _cannot_write(monkeypatch, ws / KEYS)
    try:
        assert read(ws, SEALED[0]) == text(SEALED[0], "first")
        assert get_block_store(str(ws)).get_all()
        assert (ws / KEYS).stat().st_mode & 0o777 == 0o500
    finally:
        os.chmod(ws / KEYS, 0o700)


def test_a_key_folder_that_cannot_be_written_takes_a_write(tmp_path: Path, monkeypatch) -> None:
    """The lock that keeps a rotation out stands in the key folder. Such a writer takes the one beside it."""
    ws = make(tmp_path / "ws", "first")
    manager = EncryptionManager(str(ws), GOOD)
    before = tree(ws / KEYS)
    with monkeypatch.context() as patched:
        _cannot_write(patched, ws / KEYS)
        (ws / "decisions" / "NEW.md").write_text("[D-9]\nStatement: new and long enough\n", encoding="utf-8")
        manager.encrypt_file(str(ws / "decisions" / "NEW.md"))
        assert manager.is_encrypted(str(ws / "decisions" / "NEW.md")) and tree(ws / KEYS) == before
        with key_check.sealing(manager):
            held = [p.name for p in ws.iterdir() if p.name.endswith(".lock")]
    assert held == [KEYS + ".rotation.lock"] and not (ws / held[0]).exists()


def test_a_rotation_waits_for_a_writer_that_may_not_write_the_key_folder(tmp_path: Path, monkeypatch) -> None:
    ws = make(tmp_path / "ws", "first")
    manager, salt = EncryptionManager(str(ws), GOOD), (ws / KEYS / "salt").read_bytes()
    Path(key_check.beside(str(ws / KEYS)) + ".lock").write_text(f"{os.getppid()}\n", encoding="utf-8")
    with pytest.raises(LockTimeout), key_check.change_lock(str(ws / KEYS), wait=0.2):
        pass
    real = key_check.change_lock
    monkeypatch.setattr(key_check, "change_lock", lambda folder: real(folder, wait=0.2))
    with pytest.raises(RuntimeError, match="is being sealed"):
        manager.rotate_key(NEXT, [str(ws / rel) for rel in SEALED])
    assert (ws / KEYS / "salt").read_bytes() == salt


def test_a_lost_key_folder_in_a_workspace_that_cannot_be_written_is_named_as_the_cause(tmp_path: Path, monkeypatch) -> None:
    ws = make(tmp_path / "ws", "first")
    shutil.rmtree(ws / KEYS)
    real = os.makedirs

    def refused(path, *more, **named):  # type: ignore[no-untyped-def]
        if Path(path) == ws / KEYS:
            raise PermissionError(13, "Permission denied", str(path))
        real(path, *more, **named)

    monkeypatch.setattr(os, "makedirs", refused)
    with pytest.raises(SaltMissing):
        EncryptionManager(str(ws), GOOD)


@pytest.mark.parametrize("place", ["tenants/a", "agents/coder/ws", ".old/ws"])
def test_a_sealed_workspace_inside_a_plain_one_is_no_reason_to_refuse(tmp_path: Path, place: str) -> None:
    ws = make(tmp_path / "ws", "own", sealed=False)
    shutil.rmtree(ws / KEYS, ignore_errors=True)
    (ws / place).parent.mkdir(parents=True, exist_ok=True)
    make(tmp_path / "inner", "inner")
    shutil.move(str(tmp_path / "inner"), str(ws / place))
    EncryptionManager(str(ws), NEXT)
    assert read(ws / place, SEALED[0]) == text(SEALED[0], "inner")


@pytest.mark.parametrize("folder", ["", KEYS], ids=["no key folder", "a key folder with no key"])
def test_a_sealed_file_in_a_folder_with_no_key_of_its_own_still_refuses(tmp_path: Path, folder: str) -> None:
    ws = make(tmp_path / "ws", "own")
    (ws / "tenants" / "a" / folder).mkdir(parents=True)
    shutil.move(str(ws / SEALED[0]), str(ws / "tenants" / "a" / "D.md"))
    for rel in SEALED[1:]:
        (ws / rel).unlink()
    (ws / KEYS / "salt").unlink()
    with pytest.raises(SaltMissing, match="D.md"):
        EncryptionManager(str(ws), GOOD)


def test_lost_and_found_in_the_root_is_passed_over_and_nowhere_else(tmp_path: Path, monkeypatch) -> None:
    ws = make(tmp_path / "ws", "own", sealed=False)
    shutil.rmtree(ws / KEYS, ignore_errors=True)
    real = os.scandir

    def scandir(path="."):  # type: ignore[no-untyped-def]
        if str(path).endswith("lost+found"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(sealed_presence.os, "scandir", scandir)
    (ws / "lost+found").mkdir()
    EncryptionManager(str(ws), GOOD)
    shutil.rmtree(ws / KEYS)
    (ws / "decisions" / "lost+found").mkdir()
    with pytest.raises(WorkspaceUnreadable):
        EncryptionManager(str(ws), GOOD)
    assert not (ws / KEYS).exists(), "a refusal leaves nothing behind"


class TestKeyService:
    @pytest.fixture
    def ws(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        pytest.importorskip("cryptography")
        monkeypatch.setenv(_KMS_MASTER_ENV, base64.b64encode(os.urandom(32)).decode())
        ws = make(tmp_path / "ws", "first", sealed=False)
        (ws / "mind-mem.json").write_text(json.dumps({"v4": {"tenant_kms": {"enabled": True}}}), encoding="utf-8")
        for rel in SEALED:
            EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))
        return ws

    def test_a_lost_salt_beside_the_data_key_starts(self, ws: Path) -> None:
        (ws / KEYS / "salt").unlink()
        assert [read(ws, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]
        (ws / "decisions" / "NEW.md").write_text("[D-9]\nStatement: new and long enough\n", encoding="utf-8")
        EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "decisions" / "NEW.md"))  # the check value of the old salt is gone
        assert read(ws, "decisions/NEW.md").startswith(b"[D-9]")

    def test_with_the_data_key_gone_too_it_refuses(self, ws: Path) -> None:
        for name in ("salt", _KMS_DEK_FILE):
            (ws / KEYS / name).unlink()
        before = tree(ws)
        with pytest.raises(SaltMissing):
            EncryptionManager(str(ws), GOOD)
        assert tree(ws) == before

    def test_a_file_that_needs_the_salt_refuses_beside_the_data_key(self, ws: Path, tmp_path: Path) -> None:
        other = make(tmp_path / "other", "other")
        shutil.copy(other / SEALED[0], ws / "decisions" / "OLD.md")
        (ws / KEYS / "salt").unlink()
        with pytest.raises(SaltMissing, match="OLD.md"):
            EncryptionManager(str(ws), GOOD)

    def test_a_key_folder_that_cannot_be_written_opens(self, ws: Path, monkeypatch) -> None:
        _cannot_write(monkeypatch, ws / KEYS)
        assert read(ws, SEALED[0]) == text(SEALED[0], "first")


_START = """
import sys, time
from pathlib import Path
from mind_mem.encryption import EncryptionManager
ws, number = Path(sys.argv[1]), sys.argv[2]
(ws.parent / f"ready{number}").touch()
while not (ws.parent / "go").exists():
    time.sleep(0.001)
manager = EncryptionManager(str(ws), "correct horse battery")
if number == "0":
    manager.encrypt_file(str(ws / "decisions" / "DECISIONS.md"))
print(manager._salt.hex())
"""


def test_six_first_starts_at_once_and_one_seals_all_succeed_with_one_salt(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "decisions").mkdir(parents=True)
    (ws / "decisions" / "DECISIONS.md").write_text("[D-1]\nStatement: long enough to be a sealed record.\n", encoding="utf-8")
    for number in range(300):  # the look takes a while
        (ws / f"n{number}.txt").write_text("x" * 90, encoding="utf-8")
    argv = [sys.executable, "-c", _START, str(ws)]
    runs = [subprocess.Popen([*argv, str(n)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8") for n in range(6)]
    while sum((tmp_path / f"ready{n}").exists() for n in range(6)) < 6 and all(run.poll() is None for run in runs):
        pass
    (tmp_path / "go").touch()
    said = [run.communicate(timeout=60) for run in runs]
    assert [run.returncode for run in runs] == [0] * 6, [err[-300:] for _out, err in said]
    assert {out.strip() for out, _err in said} == {(ws / KEYS / "salt").read_bytes().hex()}


def test_the_look_and_the_making_of_the_salt_stand_under_one_lock(tmp_path: Path, monkeypatch) -> None:
    """The second start comes while the first one looks: it waits, and then reads the salt that the first one made."""
    ws = tmp_path / "ws"
    ws.mkdir()
    looking, look_on, walks = threading.Event(), threading.Event(), []
    real = sealed_presence.find_sealed

    def slow(*args, **named):  # type: ignore[no-untyped-def]
        walks.append(threading.current_thread().name)
        looking.set()
        assert look_on.wait(20)
        return real(*args, **named)

    monkeypatch.setattr(sealed_presence, "find_sealed", slow)
    salts: list[bytes] = []
    starts = [threading.Thread(target=lambda: salts.append(salt_file.load_or_make(str(ws), str(ws / KEYS)))) for _ in range(2)]
    starts[0].start()
    assert looking.wait(20)
    starts[1].start()
    starts[1].join(0.3)
    assert starts[1].is_alive() and len(walks) == 1
    look_on.set()
    for start in starts:
        start.join(20)
    assert len(salts) == 2 and salts[0] == salts[1] and len(walks) == 1
