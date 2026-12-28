# Copyright 2026 STARGA, Inc.
"""Safe read / backup / atomic write for AI-client config files.

Client config files (``~/.cursor/mcp.json``, Zed's ``settings.json``,
``~/.claude/settings.json`` …) are the user's own files, often hand-edited
and often JSONC. The installer must never lose their content, so every
writer in :mod:`mind_mem.hook_installer` and :mod:`mind_mem.opencode_config`
goes through these helpers:

* :func:`read_json_object` distinguishes "absent or empty" (safe to create)
  from "present but not a strict-JSON object" (must be left untouched).
  Treating the second case as ``{}`` is what used to overwrite a commented
  or slightly malformed config with a file holding only the mind-mem entry.
* :func:`backup_file` writes a timestamped copy next to the file
  (``<file>.bak-mind-mem-YYYYmmdd-HHMMSS``) before it is changed.
* :func:`check_workspace_target` refuses a workspace file whose real path
  leaves the workspace (a link in a folder that someone else filled). A link
  that the user made in the home folder is followed.
* :func:`atomic_write_text` writes through a temp file and ``os.replace`` so
  a crash mid-write cannot leave a truncated config, and writes through a
  symlink (dotfile managers) instead of replacing the link.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import shutil
import tempfile
import time
from typing import Any

from mind_mem.client_registry_schema import UnsafeConfigError
from mind_mem.file_share import replace_file

BACKUP_INFIX = ".bak-mind-mem-"
#: In the name of a backup of an instruction file: this install kept the text of the user beside its own part.
BEFORE_MERGE = f"{BACKUP_INFIX}install-"


def check_workspace_target(template: str, path: str, workspace: str) -> None:
    """Raise when the file of a ``{ws}`` *template* leads out of the workspace, by itself or by a parent folder."""
    if "{ws}" not in template:
        return
    root, real = (os.path.normcase(os.path.realpath(p)) for p in (workspace, path))
    try:
        inside = os.path.commonpath([root, real]) == root
    except ValueError:  # another drive
        inside = False
    if not inside:
        raise UnsafeConfigError("a link leads this path outside the workspace; left untouched")


def backups_of(path: str) -> list[str]:
    """The backups beside the file that *path* names, the newest stamp first. A link is never a backup."""
    found = glob.glob(glob.escape(os.path.realpath(path)) + BACKUP_INFIX + "*")
    return [backup for backup in sorted(found, reverse=True) if os.path.isfile(backup) and not os.path.islink(backup)]


def read_text_file(path: str) -> str | None:
    """Return the file's text, or ``None`` when it does not exist.

    Raises :class:`UnsafeConfigError` when the file exists but cannot be
    read — an unreadable file must never be treated as empty and then
    overwritten.
    """
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise UnsafeConfigError(f"cannot read config: {exc}; left untouched") from exc


def read_json_object(path: str) -> dict[str, Any] | None:
    """Load *path* as a JSON object for merging.

    Returns ``None`` when the file is absent, ``{}`` when it is empty or
    whitespace-only (nothing to lose), and the parsed object otherwise.
    Raises :class:`UnsafeConfigError` when the file is JSONC (comments,
    trailing commas), not valid JSON, or not a JSON object at the root.
    """
    raw = read_text_file(path)
    if raw is None:
        return None
    if not raw.strip():
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UnsafeConfigError(
            "config is JSONC (comments or trailing commas) or not valid JSON; left untouched — add the snippet in `content` by hand"
        ) from exc
    if not isinstance(loaded, dict):
        raise UnsafeConfigError("config root is not a JSON object; left untouched")
    return loaded


def backup_file(path: str, step: str = "") -> str:
    """Copy *path* to a new timestamped sibling and return its path. *step* ("uninstall") goes into its name.

    The name can be guessed, so the file is created exclusively: a name that is taken, by a file or by a link, is passed
    over and never written to.
    """
    stamp = (f"{step}-" if step else "") + time.strftime("%Y%m%d-%H%M%S")
    dest = f"{path}{BACKUP_INFIX}{stamp}"
    n = 1
    while True:
        try:
            # 0600: closed to others until ``copystat`` gives it the mode of the source.
            with open(path, "rb") as source, open(dest, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as copy:
                shutil.copyfileobj(source, copy)
            break
        except FileExistsError:
            dest = f"{path}{BACKUP_INFIX}{stamp}-{n}"
            n += 1
    with contextlib.suppress(PermissionError):  # a file system that sets no mode: the copy stays for its owner only
        shutil.copystat(path, dest)  # mode and times, as ``copy2`` kept them
    return dest


def atomic_write_text(path: str, text: str) -> None:
    """Replace *path* with *text* atomically, keeping its file mode."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".mind-mem-", suffix=".tmp", dir=directory)
    try:
        # newline="": write the text as given; Windows text mode would turn every "\n" into "\r\n".
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        if os.path.isfile(path):
            with contextlib.suppress(PermissionError):
                shutil.copymode(path, tmp)
        replace_file(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_config(path: str, text: str, step: str = "") -> str | None:
    """Back up *path* if it exists, then write *text* atomically.

    Writes through a symlink to its target. Returns the backup path, or
    ``None`` when the file did not exist before.
    """
    target = os.path.realpath(path)
    backup = backup_file(target, step) if os.path.isfile(target) else None
    atomic_write_text(target, text)
    return backup


def printable_result(result: dict) -> dict:
    """*result* as a command prints it: ``content`` is mind-mem's own part (``entry``), never the file of the client.

    A client's file holds other servers and their tokens. A result without ``entry`` (an uninstall) prints no content.
    """
    shown = {key: value for key, value in result.items() if key not in ("content", "entry")}
    if "entry" in result:
        shown["content"] = result["entry"]
    if "hook" in shown:
        shown["hook"] = printable_result(shown["hook"])
    if "also" in shown:
        shown["also"] = [printable_result(other) for other in shown["also"]]
    return shown


__all__ = [
    "BACKUP_INFIX",
    "BEFORE_MERGE",
    "UnsafeConfigError",
    "atomic_write_text",
    "backup_file",
    "backups_of",
    "check_workspace_target",
    "printable_result",
    "read_json_object",
    "read_text_file",
    "write_config",
]


def write_result(agent: str, path: str, serialised: str, merged: bool, step: str = "") -> dict:
    """Back up an existing file, write atomically, and describe the write."""
    text = serialised if serialised.endswith("\n") else serialised + "\n"
    backup = write_config(path, text, step)
    result = {"agent": agent, "path": path, "written": True, "content": serialised, "merged": merged, "skipped": False}
    if backup is not None:
        result["backup"] = backup
    return result
