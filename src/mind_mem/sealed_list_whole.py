# Copyright 2026 STARGA, Inc.
"""The list of the sealed files as a whole: how a workspace gets one, what does not fit it, and the word of the owner.

The list itself, and what a read and a write ask of it, are in :mod:`mind_mem.sealed_list`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

from .backup_keys import names_of
from .file_share import open_bytes
from .key_guard import is_mine
from .mind_filelock import FileLock
from .observability import get_logger
from .sealed_list import LIST_GONE, SealedList, digest, path_in
from .sealed_walk import Unreadable, not_reached, walked

__all__ = ["accept", "begin", "differences"]

_log = get_logger("sealed_list")


def _all_sealed(files_of: SealedList, listed: dict[str, str]) -> list[str]:
    """Every sealed file of the workspace.

    Raises:
        Unreadable: a path cannot be read, or a sealed file is there and the walk did not meet it (*listed*: name -> path).
    """
    walk = walked(files_of._root)
    if missed := not_reached(files_of._manager, walk, listed):
        raise Unreadable(f"these files were not read: {names_of(missed)}")
    return walk.sealed


def begin(files_of: SealedList, *, new_workspace: bool) -> None:
    """At a start: make the list of a workspace that has none, from the sealed files that are there.

    A workspace of 5.0.6 or older has none, and its files are taken as they are, this one time. A file that this version
    sealed says that there was a list: then the start refuses.
    """
    try:
        files = [] if new_workspace else _all_sealed(files_of, {})
        found, listed_before, closed = _opened(files_of, files)
    except (OSError, RuntimeError) as exc:
        _log.warning("sealed_list_not_made", reason=f"{type(exc).__name__}: {exc}")
        return
    if listed_before and is_mine(files_of._manager._keys_dir):
        return  # a restore puts the files back, and lists them at its end
    if listed_before:
        files_of._refuse(LIST_GONE.format(repr(listed_before[0])))
    if closed and not found:
        return  # another passphrase, or other keys: each read says so
    if closed:
        _log.warning("sealed_files_left_out_of_the_list", files=sorted(closed), reason="no key at hand opens them")
    try:
        os.makedirs(os.path.dirname(files_of._path), mode=0o700, exist_ok=True)
        with FileLock(files_of._path):
            if not files_of.exists():
                files_of._save({rel: {"is": [value], "open": False} for rel, value in found.items()}, 1)
    except OSError as exc:  # a workspace that this user cannot write: it is read as before
        _log.warning("sealed_list_not_made", reason=f"{type(exc).__name__}: {exc}")


def _opened(files_of: SealedList, files: Iterable[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Of the sealed *files*: the digest of each one that opens, those that name a path under their MAC, those that do not open."""
    found: dict[str, str] = {}
    bound: list[str] = []
    closed: list[str] = []
    for path in files:
        rel = path_in(files_of._root, path)
        if rel is None:
            continue
        with open_bytes(path) as handle:
            data = handle.read()
        form = files_of._manager.form_of(data)
        if form is None:
            closed.append(rel)
            continue
        found[rel] = digest(data)
        if form == "with its path":
            bound.append(rel)
    return found, bound, closed


def accept(files_of: SealedList) -> dict[str, list[str]]:
    """Take the workspace as it is now, on the word of its owner. The caller keeps every writer out.

    Returns the paths that are ``changed`` (other sealed bytes, or sealed under another name), ``new``, ``plain`` now,
    ``gone``, and ``closed`` (no key at hand opens them, and they stay refused). Each one of them was read.

    Raises:
        StoreRefused: a path cannot be read, a sealed file lies below a key folder that is not the one of this workspace, or no
            key at hand opens a sealed file. Nothing was written.
    """
    try:
        old = (files_of._load() or ({}, 0))[0]
        counter = (files_of._load() or ({}, 0))[1]
    except Exception as exc:  # damaged, or of another passphrase: the files that open are the list
        _log.warning("sealed_list_made_again", reason=type(exc).__name__)
        old, counter = {}, 0
    try:
        files = _all_sealed(files_of, {rel: os.path.join(files_of._root, rel) for rel in old})
        found, _bound, closed = _opened(files_of, files)
    except (OSError, Unreadable) as exc:
        files_of._stop(f"{exc}. Nothing was accepted: let this user read them, then run it again")
    if closed and not found:  # the word of somebody without the passphrase is no word of the owner
        files_of._refuse(f"no key at hand opens a sealed file ({closed[0]!r}), and nothing was accepted", cause="decrypt_failed")
    moved = [path for path in files if files_of._manager.rebind(path)]
    found, _bound, closed = _opened(files_of, files)
    files_of._save({rel: {"is": [value], "open": False} for rel, value in found.items()}, counter + 1)
    gone = [rel for rel in old if rel not in found and rel not in closed]
    there = {rel for rel in gone if os.path.lexists(os.path.join(files_of._root, rel))}
    renamed = {path_in(files_of._root, path) for path in moved}
    return {
        "changed": sorted(r for r, v in found.items() if r in old and (v not in old[r]["is"] or r in renamed)),
        "new": sorted(r for r in found if r not in old),
        "plain": sorted(there),
        "gone": sorted(set(gone) - there),
        "closed": sorted(closed),
    }


def differences(files_of: SealedList) -> list[str]:
    """What does not fit the list now, in words. Changes nothing."""
    from .encryption import has_magic

    entries = (files_of._load() or ({}, 0))[0]
    try:
        walk = walked(files_of._root)
        said = not_reached(files_of._manager, walk, {rel: os.path.join(files_of._root, rel) for rel in entries})
    except (OSError, Unreadable) as exc:
        files_of._stop(f"{exc}. Let this user read them, then run it again")
    paths = {path_in(files_of._root, path): path for path in walk.sealed}
    for rel in sorted({*entries, *(rel for rel in paths if rel is not None)}):
        path = os.path.join(files_of._root, rel)
        try:
            with open_bytes(paths.get(rel, path)) as handle:
                data = handle.read()
        except FileNotFoundError:
            said.append(f"{rel!r} is a sealed file, and it is gone")
            continue
        except OSError as exc:
            said.append(f"{rel!r} cannot be read ({type(exc).__name__})")
            continue
        if has_magic(data) and files_of._manager.form_of(data) is None:
            said.append(f"{rel!r} is sealed, and no key at hand opens it")
        elif why := files_of.problem(path, data, files_of._manager.bound_path(data) if has_magic(data) else None):
            said.append(why)
    return said
