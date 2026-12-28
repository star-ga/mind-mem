# Copyright 2026 STARGA, Inc.
"""Run a call in a child process that ends dead at its n-th change of the disk, or raise a full disk there."""

from __future__ import annotations

import errno
import os
from collections.abc import Callable

#: Each call that changes the disk or waits for it: a stop before and after each one covers every state that a stop leaves.
CHANGES = ("replace", "remove", "unlink", "rename", "mkdir", "rmdir", "open", "write", "fsync", "link")
STOPPED = 7


def counted(names: tuple[str, ...], act: Callable[[str, bool], None], put: Callable[[str, object], None]) -> None:
    """Put a wrapper around each function *names* of ``os``: ``act(name, done)`` is called before and after the real one."""

    def wrapped(name: str, real: Callable[..., object]) -> Callable[..., object]:
        def change(*args: object, **kwargs: object) -> object:
            if name == "open" and not (len(args) > 1 and isinstance(args[1], int) and args[1] & os.O_CREAT):
                return real(*args, **kwargs)
            act(name, False)
            got = real(*args, **kwargs)
            act(name, True)
            return got

        return change

    for name in names:
        put(name, wrapped(name, getattr(os, name)))


def stops_at(call: Callable[[], object], at: int) -> bool:
    """Run *call* in a child that ends dead at its moment number *at* (before a change, after it, and so on).

    Returns False when the call ended before that moment.
    """
    pid = os.fork()
    if pid:
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        assert code in (0, STOPPED), f"the call failed in the child ({code})"
        return code == STOPPED
    code = 1
    try:
        moment = [0]

        def act(_name: str, _done: bool) -> None:
            moment[0] += 1
            if moment[0] == at:
                os._exit(STOPPED)

        counted(CHANGES, act, lambda name, value: setattr(os, name, value))
        call()
        code = 0
    finally:
        os._exit(code)
    return False


def full_disk_at(monkeypatch, at: int, names: tuple[str, ...] = ("replace", "write", "fsync", "open")) -> list[int]:
    """The change number *at* and each later one raises "no space left"; the returned list counts the changes."""
    seen = [0]

    def act(_name: str, done: bool) -> None:
        if not done:
            seen[0] += 1
            if seen[0] >= at:
                raise OSError(errno.ENOSPC, "No space left on device")

    counted(names, act, lambda name, value: monkeypatch.setattr(os, name, value))
    return seen
