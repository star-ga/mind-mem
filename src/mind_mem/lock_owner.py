# Copyright 2026 STARGA, Inc.
"""Who holds a lock file: the number of a process and the time at which it started.

The system gives the number of a process that ended to another one. After a power failure the lock of a dead process can
name a number that a program has which knows nothing of the lock, and that lock was held for good. So the file holds the
start time too: a process with that number and another start time is not the owner. Linux gives the start time. Where the
system gives none, and for a lock file of 5.0.4 or older, a living process with the number counts as the owner, and
:func:`named` says in the refusal which file and which process it is.
"""

from __future__ import annotations

import functools
import os

__all__ = ["claim", "is_another", "named", "read_claim"]


@functools.lru_cache(maxsize=1)
def _boot() -> str:
    """A word for this run of the system: two runs can give the same number and the same time to two processes."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as handle:
            return handle.read(8)
    except (OSError, ValueError):
        return ""


def _started(pid: int) -> str:
    """The start time of the process *pid*, in the words of the system; empty when it gives none."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:  # the name of the program can hold anything, also ")"
            return f"{_boot()}:{int(handle.read().rpartition(b')')[2].split()[19])}"
    except (OSError, ValueError, IndexError):
        return ""


def claim() -> bytes:
    """What the owner writes into its lock file: its number and, where the system gives one, its start time."""
    pid = os.getpid()
    return f"{pid} {_started(pid)}".rstrip().encode() + b"\n"


def read_claim(text: str) -> tuple[int, str]:
    """The number and the start time (or an empty text) in the *text* of a lock file.

    Raises:
        ValueError: it holds no number.
    """
    number, _, started = text.partition(" ")
    return int(number), started.strip()


def is_another(pid: int, started: str) -> bool:
    """True when the living process *pid* is known not to be the one that started at *started*."""
    now = _started(pid) if started else ""
    return bool(now) and now != started


def named(lock_path: str) -> str:
    """The lock file and its owner in words, for a refusal: a person can then see whether that process is the right one."""
    try:
        with open(lock_path, encoding="utf-8", errors="replace") as handle:
            pid, _started_at = read_claim(handle.read(200))
    except (OSError, ValueError):
        return f"lock file {lock_path}"
    return f"lock file {lock_path}, held by process {pid}"
