# Copyright 2026 STARGA, Inc.
"""A lock whose owner exited is free, even while somebody still holds a handle to that process.

On Windows ``OpenProcess`` opens an exited process for as long as any handle to
it is open (a parent that kept its ``Popen``, a monitor, a security agent). The
stale check read "it opens" as "it runs", so the lock of a crashed apply was
never broken and every waiter ran into its timeout.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mind_mem.mind_filelock import FileLock, LockTimeout


def _windows(monkeypatch: pytest.MonkeyPatch, kernel32: SimpleNamespace, error: int) -> None:
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error: kernel32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: error, raising=False)


@pytest.mark.parametrize("os_locks, taken", [(True, True), (False, False)])
def test_where_windows_does_not_say_the_os_lock_decides(tmp_path, monkeypatch, os_locks: bool, taken: bool) -> None:
    """After a restart the number of a dead owner can belong to a service that nobody may ask."""
    lock = FileLock(str(tmp_path / "DECISIONS.md"), timeout=0.3)
    with open(lock.lock_path, "w", encoding="utf-8") as handle:
        handle.write("4242\n")
    monkeypatch.setattr("mind_mem.mind_filelock.sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(FileLock, "_pid_exists_win", staticmethod(lambda pid: None))
    if not os_locks:
        monkeypatch.setattr(FileLock, "_try_os_lock", lambda self, fd: None)
    if taken:
        with lock:
            assert lock._lock_fd is not None
    else:
        with pytest.raises(LockTimeout):
            lock.acquire()
        assert os.path.exists(lock.lock_path)


def test_the_lock_of_an_exited_owner_is_taken_while_its_process_handle_is_open(tmp_path) -> None:
    target = str(tmp_path / "DECISIONS.md")
    owner = subprocess.Popen([sys.executable, "-c", "pass"])  # this object keeps the process handle to the end of the test
    owner.wait(timeout=60)
    lock = FileLock(target, timeout=2.0)
    with open(lock.lock_path, "w", encoding="utf-8") as handle:
        handle.write(f"{owner.pid}\n")
    with lock:
        assert os.path.exists(lock.lock_path)
    assert owner.returncode == 0


def test_the_lock_of_a_running_owner_is_not_taken(tmp_path) -> None:
    owner = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        lock = FileLock(str(tmp_path / "DECISIONS.md"), timeout=0.3)
        with open(lock.lock_path, "w", encoding="utf-8") as handle:
            handle.write(f"{owner.pid}\n")
        with pytest.raises(LockTimeout):
            lock.acquire()
    finally:
        owner.communicate(timeout=60)


@pytest.mark.parametrize(
    "handle,waited,alive",
    [(0, None, False), (44, 0, False), (44, 0x102, True), (44, 0xFFFFFFFF, True)],
    ids=["no such process", "exited, handle open elsewhere", "running", "the wait failed: not proven dead"],
)
def test_the_windows_probe_asks_whether_the_process_ended(handle, waited, alive, monkeypatch) -> None:
    calls: list[tuple] = []

    def wait(h, ms):
        calls.append(("wait", h, ms))
        return waited

    kernel32 = SimpleNamespace(
        OpenProcess=lambda access, inherit, pid: calls.append(("open", access, pid)) or handle,
        WaitForSingleObject=wait,
        CloseHandle=lambda h: calls.append(("close", h)),
    )
    _windows(monkeypatch, kernel32, 87)
    assert FileLock._pid_exists_win(4242) is alive
    assert calls == [("open", 0x100000, 4242)] + ([("wait", 44, 0), ("close", 44)] if handle else [])


@pytest.mark.parametrize("error", [5, 0, 123])
def test_an_inaccessible_process_is_not_proven_to_have_ended(monkeypatch, error):
    kernel = SimpleNamespace(OpenProcess=lambda *args: 0)
    _windows(monkeypatch, kernel, error)
    assert FileLock._pid_exists_win(4242) is None


def test_a_failed_wait_closes_the_handle_and_proves_nothing(monkeypatch):
    closed = []

    def fail(*args):
        raise OSError("cannot wait")

    kernel = SimpleNamespace(OpenProcess=lambda *args: 44, WaitForSingleObject=fail, CloseHandle=closed.append)
    _windows(monkeypatch, kernel, 0)
    assert FileLock._pid_exists_win(4242) is None
    assert closed == [44]


@pytest.mark.parametrize("api", ["flock", "locking", "seek"])
def test_stale_probe_propagates_io_errors(tmp_path, monkeypatch, api):
    import errno

    def fail(*args):
        raise OSError(errno.EIO, "cannot access lock")

    lock = FileLock(str(tmp_path / "target"))
    posix = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=fail)
    monkeypatch.setitem(sys.modules, "fcntl", posix if api == "flock" else None)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=1, locking=fail))
    monkeypatch.setattr("mind_mem.mind_filelock._seek_lock_region", fail if api == "seek" else lambda fd: None)
    with pytest.raises(OSError) as caught:
        lock._try_os_lock(123)
    assert caught.value.errno == errno.EIO
