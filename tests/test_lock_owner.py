# Copyright 2026 STARGA, Inc.
"""A lock file names its process by number and start time, so a number that lives again does not hold a dead lock.

After a power failure the lock of a restore that died can name a number that another program has now. Each write, backup
and restore was refused for good, and no text named the file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, backup, fewer_rounds, make

from mind_mem import key_check, lock_owner
from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.key_guard import KeysBusy
from mind_mem.mind_filelock import FileLock, LockTimeout
from mind_mem.storage.refusal import StoreRefused

gives_a_start_time = pytest.mark.skipif(not lock_owner._started(os.getpid()), reason="the system gives no start time")


@pytest.fixture
def stranger() -> Iterator[int]:
    """The number of a living process that never took a lock."""
    process = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        yield process.pid
    finally:
        process.kill()
        process.communicate()


def _take(path: Path, seconds: float = 0.2) -> None:
    with FileLock(str(path), timeout=seconds):
        pass


@gives_a_start_time
def test_a_number_with_another_start_time_is_a_dead_owner(tmp_path: Path, stranger: int) -> None:
    lock = tmp_path / "f.lock"
    boot = lock_owner._boot()
    for started in (f"{boot}:1", "00000000:" + lock_owner._started(stranger).split(":")[1]):  # an earlier owner; an earlier run
        lock.write_text(f"{stranger} {started}\n", encoding="utf-8")
        _take(tmp_path / "f")
        assert not lock.exists()


@pytest.mark.parametrize("what", [pytest.param("its own start time", marks=gives_a_start_time), "no start time"])
def test_a_living_owner_keeps_its_lock_and_is_named(tmp_path: Path, stranger: int, what: str) -> None:
    lock = tmp_path / "f.lock"
    said = f"{stranger} {lock_owner._started(stranger)}\n" if what == "its own start time" else f"{stranger}\n"
    lock.write_text(said, encoding="utf-8")
    with pytest.raises(LockTimeout) as refused:
        _take(tmp_path / "f")
    assert str(lock) in str(refused.value) and f"process {stranger}" in str(refused.value)
    assert lock.read_text(encoding="utf-8") == said


def test_a_system_with_no_start_time_goes_by_the_number(tmp_path: Path, stranger: int, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "f.lock").write_text(f"{stranger} abc:1\n", encoding="utf-8")
    monkeypatch.setattr(lock_owner, "_started", lambda pid: "")
    assert lock_owner.claim() == f"{os.getpid()}\n".encode()
    with pytest.raises(LockTimeout):
        _take(tmp_path / "f")


@gives_a_start_time
def test_the_file_holds_the_start_time_of_the_owner_and_an_adopted_one_too(tmp_path: Path) -> None:
    lock = tmp_path / "f.lock"
    for before in (None, "4194303 x:1\n"):  # a new lock, and the one of a process that is gone
        if before:
            lock.write_text(before, encoding="utf-8")
        with FileLock(str(tmp_path / "f"), timeout=1):
            assert lock_owner.read_claim(lock.read_text(encoding="utf-8")) == (os.getpid(), lock_owner._started(os.getpid()))


@gives_a_start_time
def test_the_start_time_says_which_run_of_the_system_it_belongs_to() -> None:
    """The time counts from the start of the system, so after a power failure two processes can have the same one."""
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii")[:8]
    assert boot and lock_owner._started(os.getpid()).startswith(boot + ":")


def test_the_program_name_does_not_move_the_start_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stat = tmp_path / "stat"
    stat.write_bytes(b"7 (a ) S 9) S " + b" ".join(b"%d" % n for n in range(4, 53)))
    real = open
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: real(stat if path == "/proc/7/stat" else path, *a, **k))
    assert lock_owner._started(7).endswith(":22")


class TestTheKeysOfAWorkspace:
    @pytest.fixture
    def ws(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        fewer_rounds(monkeypatch)
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        real = key_check.rotation_lock
        monkeypatch.setattr(key_check, "rotation_lock", lambda folder, why=None, *, wait=0.2: real(folder, why, wait=min(wait, 0.2)))
        return make(tmp_path / "ws", "first")

    @gives_a_start_time
    def test_the_lock_of_a_dead_restore_stops_nobody(self, ws: Path, stranger: int) -> None:
        archive = backup(ws)
        for act in (lambda: _seal(ws), lambda: backup(ws, "c.tar.gz"), lambda: restore_workspace(str(ws), archive, force=True)):
            (ws / KEYS / "rotation.lock").write_text(f"{stranger} {lock_owner._boot()}:1\n", encoding="utf-8")
            act()

    def test_a_refusal_names_the_file_and_the_process(self, ws: Path, stranger: int) -> None:
        archive, lock = backup(ws), ws / KEYS / "rotation.lock"
        lock.write_text(f"{stranger}\n", encoding="utf-8")
        for act in (lambda: _seal(ws), lambda: restore_workspace(str(ws), archive, force=True)):
            with pytest.raises((StoreRefused, KeysBusy)) as refused:
                act()
            assert str(lock) in str(refused.value) and f"process {stranger}" in str(refused.value)


def _seal(ws: Path) -> None:
    (ws / "decisions" / "NEW.md").write_text("[D-9]\nStatement: new\n", encoding="utf-8")
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "decisions" / "NEW.md"))
