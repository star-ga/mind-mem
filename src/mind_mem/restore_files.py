# Copyright 2026 STARGA, Inc.
"""The locks that a restore holds, and how it writes one file.

From its check to its last write a restore holds the apply lock and the keys (:mod:`mind_mem.key_guard`), so no apply, no
passphrase rotation and no write to a sealed file runs beside it. A plain file is moved and written under its own lock,
and one that a writer made after the present files moved aside moves aside too. Each file is written beside its place and
then takes it, so a stop or a full disk never leaves half a file.
"""

from __future__ import annotations

import os
import secrets
import shutil
import tarfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress

from .apply_state import ROLLBACK_LOCK_WAIT
from .archive_members import Members
from .file_share import replace_file
from .key_guard import FILE_WAIT, KeysBusy, exclusive
from .landed_text import note_whole_file
from .mind_filelock import FileLock, LockTimeout
from .restore_plan import RestorePlan, key_folders
from .sealed_set import KEYS_DIR

__all__ = ["RestoreStopped", "restoring", "write_file"]


class RestoreStopped(OSError):
    """A restore that began to write did not end. Its text names the folder that holds the files that were here."""


@contextmanager
def restoring(ws: str, members: Members) -> Iterator[None]:
    """Hold the locks of a restore into *ws* for the body.

    Raises:
        KeysBusy: an apply, a rotation, another restore or a writer did not end in time. Nothing was written.
    """
    folders = key_folders(ws)
    made = [path for path in (ws, os.path.join(ws, KEYS_DIR)) if members.sealed and not os.path.isdir(path)]
    if members.sealed and "" not in folders:
        os.makedirs(os.path.join(ws, KEYS_DIR), mode=0o700, exist_ok=True)  # the lock of the keys lies in their folder
        folders.append("")
    try:
        with ExitStack() as held:
            if os.path.isdir(ws):
                from .apply_engine import _get_workspace_lock_path

                try:
                    held.enter_context(FileLock(_get_workspace_lock_path(os.path.realpath(ws)), timeout=ROLLBACK_LOCK_WAIT))
                except LockTimeout:
                    raise KeysBusy("an apply or a rollback of this workspace is running; nothing was written") from None
            held.enter_context(exclusive(ws, [os.path.join(ws, folder, KEYS_DIR) for folder in folders]))
            yield
    finally:
        for path in reversed(made):
            with suppress(OSError):  # it holds something now: the restore wrote it
                os.rmdir(path)


def write_file(tar: tarfile.TarFile, member: tarfile.TarInfo, plan: RestorePlan) -> None:
    """Write the file *member* to its place in the workspace of *plan*, whole or not at all."""
    dest = os.path.realpath(os.path.join(plan.workspace, member.name))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    source = tar.extractfile(member)
    if source is None:
        return
    fresh = os.path.join(os.path.dirname(dest), f".restore-{secrets.token_hex(8)}.tmp")
    try:
        with source, open(fresh, "xb") as handle:
            shutil.copyfileobj(source, handle)
        with FileLock(dest, timeout=FILE_WAIT):
            if os.path.lexists(dest):
                with suppress(OSError):
                    shutil.copymode(dest, fresh)
                rel = os.path.relpath(dest, os.path.realpath(plan.workspace)).replace(os.sep, "/")
                if plan.is_kept(rel):
                    plan.move_aside(rel)
            replace_file(fresh, dest)
            note_whole_file(dest)
    except BaseException:
        with suppress(OSError):
            os.unlink(fresh)
        raise
