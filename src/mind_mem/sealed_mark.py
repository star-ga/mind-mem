# Copyright 2026 STARGA, Inc.
"""What this user account knows of the list of a workspace, kept outside of the workspace.

Whoever can write into the workspace can delete its list, or put an older list back with the older files. Nothing in the
workspace can tell. So a small file in the home of the user, beside the list of the workspaces
(:mod:`mind_mem.workspace_registry`), says that the workspace has a list, and the highest counter that was seen in it.

It is one for each user account and machine. A first look from another one finds none: the workspace is taken as it is, one
time, with a warning. Every change of the list goes on from the highest counter that is known, so an account that comes back
later sees a higher counter and never a lower one.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar

from .file_share import open_bytes, replace_file
from .observability import get_logger

__all__ = ["a_restore_runs", "forget", "highest", "keep", "restoring", "was_last"]

_log = get_logger("sealed_list")
_RESTORES: ContextVar[bool] = ContextVar("mind_mem_sealed_restore", default=False)
#: The workspaces whose record could not be written: said once in a process.
_not_kept: set[str] = set()


def _file(root: str) -> str:
    from .workspace_registry import state_file

    return state_file(root, "sealed")


def was_last(root: str, raw: bytes) -> bool:
    """True when *raw* are the bytes of the last list that this account checked or wrote for *root*."""
    try:
        with open_bytes(_file(root)) as handle:
            return bool(json.loads(handle.read())["list"] == _digest(raw))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def highest(root: str) -> int | None:
    """The highest counter that this account saw in the list of *root*; ``None`` when it saw no list, or cannot know.

    A damaged record still says that there was a list: then it is 0. A home that this account cannot reach says nothing.
    """
    try:
        with open_bytes(_file(root)) as handle:
            counter = json.loads(handle.read())["counter"]
        return counter if type(counter) is int and counter > 0 else 0
    except FileNotFoundError:
        return None
    except (PermissionError, NotADirectoryError) as exc:
        _say_not_kept(root, exc)
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def keep(root: str, counter: int, raw: bytes) -> None:
    """Record *counter* and the digest of *raw*, the bytes of the list that has it, after that list is on the disk.

    A home that cannot be written is said, and no failure."""
    path, fresh = _file(root), ""
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        handle, fresh = tempfile.mkstemp(prefix=".sealed-", dir=os.path.dirname(path))  # 0600
        with os.fdopen(handle, "w", encoding="utf-8", errors="surrogateescape") as out:
            json.dump({"counter": counter, "list": _digest(raw), "workspace": root}, out, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())  # an empty record after a power loss would take an older list
        replace_file(fresh, path)
    except OSError as exc:
        with suppress(OSError):
            os.unlink(fresh)
        _say_not_kept(root, exc)


def forget(root: str) -> None:
    """Remove the record of *root*, a folder that its maker removes now: a copy that nobody opens again."""
    _not_kept.discard(root)
    with suppress(OSError):
        os.unlink(_file(root))


def _say_not_kept(root: str, exc: OSError) -> None:
    if root not in _not_kept:
        _not_kept.add(root)
        _log.warning(
            "sealed_list_record_not_kept",
            reason=f"{type(exc).__name__}: {exc}",
            not_checked="whether the list of the sealed files is deleted, or an older one is put back",
        )


@contextmanager
def restoring() -> Iterator[None]:
    """Around a restore of a backup: it puts files back before their list, so a list that is not there is no refusal."""
    token = _RESTORES.set(True)
    try:
        yield
    finally:
        _RESTORES.reset(token)


def a_restore_runs() -> bool:
    """True inside of :func:`restoring`."""
    return _RESTORES.get()
