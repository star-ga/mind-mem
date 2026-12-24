# Copyright 2026 STARGA, Inc.
"""What the restore command says about its result: each file that is not there, or does not open, has its name in a line."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from typing import Any

from .backup_keys import names_of
from .path_redact import public_cause
from .storage.corpus_files import is_refusal, seal_kind, start_reader

__all__ = ["not_opening", "say"]


def not_opening(ws: str, names: Iterable[str]) -> dict[str, Any]:
    """The files of *names* that the restore wrote and that a reader of *ws* does not open, and why. Empty when all open.

    The restore opened each of them by what the file itself says. A reader goes by the settings of the workspace, and a
    restore keeps those: the key service mode can be off there. One file of each kind is read, since its kind decides.
    """
    kinds: dict[str, list[str]] = {}
    for name in names:
        if kind := seal_kind(os.path.join(ws, name)):
            kinds.setdefault(kind, []).append(name)
    files: list[str] = []
    why: list[str] = []
    for found in kinds.values():
        try:
            start_reader(ws)(os.path.join(ws, found[0]))
        except Exception as exc:  # noqa: BLE001 - the restore is done, and this only says what a reader would get
            if not is_refusal(exc):
                continue
            files += found
            why.append(public_cause(exc))
    return {"files": files, "why": "; ".join(why)} if files else {}


def say(result: dict[str, Any]) -> bool:
    """Print the result of a restore: the counts on stdout, each warning on stderr. False when the archive held no file for it."""
    print(f"Restored: {result['restored']} file(s)")
    if result["skipped"]:
        print(f"Skipped: {result['skipped']} (existing files)")
    if result["conflicts"]:
        print("Conflicts (use --force to overwrite):")
        for name in result["conflicts"][:10]:
            print(f"  {name}")
    if result["moved_aside"]:
        print(f"The files that were here and do not open with the keys of the archive are in {result['moved_aside']}")
    if result["left_out"]:
        print(f"Left out (never restored from an archive): {names_of(result['left_out'])}")
    if names := result["blocked_names"]:
        _warn(f"{len(names)} member(s) are a link, a device or a name outside of the workspace and stay in the archive: {names_of(names)}")
    if result["closed_here"]:
        _warn(f"no key at hand opens these files of the workspace: {names_of(result['closed_here'])}")
    if closed := result["not_opening"]:
        _warn(
            f"{len(closed['files'])} restored file(s) do not open with the settings of this workspace, which the restore kept: "
            f"{names_of(closed['files'])}. {closed['why']}"
        )
    if result["left_in_archive"]:
        _warn(f"{len(result['left_in_archive'])} sealed file(s) do not open and stay in the archive:")
        for name in result["left_in_archive"]:
            print(f"  {name}", file=sys.stderr)
    if result["blocked_names"] and not (result["restored"] or result["skipped"] or result["left_in_archive"]):
        print("Restore failed: the archive holds no file to write. Pack it again with names relative to the workspace", file=sys.stderr)
        return False
    return True


def _warn(text: str) -> None:
    print(f"WARNING: {text}", file=sys.stderr)
