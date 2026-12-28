# Copyright 2026 STARGA, Inc.
"""The list of the sealed files as a whole: how a workspace gets one, what does not fit it, and the word of the owner.

The list itself, and what a read and a write ask of it, are in :mod:`mind_mem.sealed_list`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from . import sealed_mark
from .backup_keys import names_of
from .file_share import open_bytes
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger
from .path_redact import public_cause
from .sealed_file import LIST, Entries
from .sealed_list import LIST_GONE, SealedList, digest, path_in
from .sealed_names import fold, is_linked, listable, on_disk
from .sealed_walk import Unreadable, Walk, not_reached, walked

__all__ = ["accept", "after_restore", "begin", "differences", "health_of"]

_log = get_logger("sealed_list")
#: Why the last start in this process made no list, by workspace.
_WHY_NOT: dict[str, str] = {}


def _all_sealed(files_of: SealedList, listed: dict[str, str]) -> list[str]:
    """Every sealed file of the workspace.

    Raises:
        Unreadable: a path cannot be read, or a sealed file is there and the walk did not meet it (*listed*: name -> path).
    """
    walk, missed = _walked(files_of, listed)
    if missed:
        raise Unreadable(f"these files were not read: {names_of(missed)}")
    return walk.sealed


def _walked(files_of: SealedList, listed: dict[str, str]) -> tuple[Walk, list[str]]:
    """The walk through the workspace, and what it did not meet (:func:`~mind_mem.sealed_walk.not_reached`)."""
    try:
        walk = walked(files_of._root)
        return walk, not_reached(files_of._manager, walk, listed)
    except OSError as exc:
        raise Unreadable(public_cause(exc)) from exc


def begin(files_of: SealedList, *, new_workspace: bool) -> None:
    """At a start: make the list of a workspace that has none, from the sealed files that are there.

    A workspace of 5.0.6 or older has none, and its files are taken as they are, this one time. When this account saw a list
    of this workspace before, or a file says that there was one and no checked list is there now, the start refuses. When a
    sealed file cannot be read or opened no list is made: it would lock that file, and the workspace goes on as it did
    (``not_made`` says why).
    """
    if sealed_mark.a_restore_runs():
        return  # it puts the files back, and lists them at its end
    if files_of._load() is not None:
        return  # another start made it in the meantime
    try:
        found, listed_before, closed = _opened(files_of, [] if new_workspace else _all_sealed(files_of, {}))
    except Unreadable as exc:
        return _not_made(files_of, f"{exc.why}. Let this user read them: the next start makes the list")
    if listed_before:
        if files_of._load() is not None:
            return  # another start made the list and sealed a file while this one looked; ``_load`` checked it
        files_of._refuse(LIST_GONE.format(repr(listed_before[0])))
    if closed:
        why = f"no key at hand opens {names_of(sorted(closed))}: with their key the next start makes the list, and mm seal accept"
        return _not_made(files_of, f"{why} makes one without them")
    try:
        files_of._make_folder()
        with FileLock(files_of._path):
            if not files_of.exists():
                files_of._save(_entries_of(found), 0)
    except (OSError, LockTimeout) as exc:  # a workspace that this user cannot write, or a lock that a stopped program left
        return _not_made(files_of, public_cause(exc))
    if found:
        _log.warning(
            "sealed_files_listed_for_the_first_time",
            files=len(found),
            not_checked="whether one of them was replaced before this first look: they are taken as they are",
        )


def _not_made(files_of: SealedList, why: str) -> None:
    files_of.not_made = _WHY_NOT[files_of._root] = why
    _log.warning("sealed_list_not_made", reason=why)


def health_of(workspace: str) -> str:
    """For a health report, after a start of the store: why *workspace* has no list of its sealed files, or an empty text."""
    root = os.path.realpath(workspace)
    if root not in _WHY_NOT or os.path.exists(os.path.join(root, LIST)):
        return ""
    return f"there is no list of the sealed files, so no change of one is noticed: {_WHY_NOT[root]}"


def _entries_of(found: dict[str, str]) -> Entries:
    return {rel: {"is": [value], "open": []} for rel, value in found.items()}


def after_restore(files_of: SealedList, written: list[str], same: list[str], kept: Mapping[str, str] = MappingProxyType({})) -> None:
    """At the end of a restore: list the files *written*, and those of *same* that no list names.

    *same* are sealed files that were there with the bytes of the archive: a restore that stopped before its end wrote them.
    *kept* are the sealed files of the archive that the restore did not write, because another file is in their place: name
    and digest. Where no list is there, or an older one, the files of the archive and those of the older list are the ones that
    are known, so a file of *kept* with other bytes goes on refusing. Each other sealed file joins them only when this account
    never saw a list here.
    """
    from .storage.corpus_files import has_seal
    from .storage.refusal import StoreRefused

    try:
        held = files_of._load()
    except StoreRefused:  # damaged, or changed: it says nothing
        held = None
    if held is not None:
        files_of.take([*written, *(path for path in same if files_of.name(path) not in held[0])])
        return
    entries = _opened(files_of, [path for path in (*written, *same) if has_seal(path)])[0]
    try:
        found, bound, closed = _opened(files_of, _all_sealed(files_of, {}))
        why = f"no key at hand opens {names_of(closed)}" if closed else ""
    except Unreadable as exc:
        found, bound, why = {}, [], exc.why
    never = sealed_mark.highest(files_of._root) is None and not files_of.exists()
    known: Entries = {}
    if not never:
        known = {rel: entry for rel, entry in _older(files_of).items() if os.path.lexists(on_disk(files_of._root, rel))}
        known |= _entries_of({rel: value for rel, value in kept.items() if listable(rel) is not None})
    if never:
        entries = {**{rel: value for rel, value in found.items() if rel not in bound}, **entries}
    if why and never and not set(bound) & set(entries):
        return _not_made(files_of, why)  # a part of the files is no list
    files_of._make_folder()
    with FileLock(files_of._path, timeout=30.0):
        files_of._save({**known, **_entries_of(entries)}, 0)
    if not never:
        _log.warning(
            "sealed_list_made_from_a_backup",
            files=len(known) + len(entries),
            not_checked="whether a file that neither the backup nor an older list names was changed",
        )


def _older(files_of: SealedList) -> Entries:
    """What the list says that is there, also when it is an older one. Nothing when it is gone, damaged or not ours."""
    from .storage.refusal import StoreRefused

    try:
        return (files_of._load(on_the_word_of_the_owner=True) or ({}, 0))[0]
    except StoreRefused:
        return {}


def _opened(files_of: SealedList, files: Iterable[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Of the sealed *files*: the digest of each one that opens, those that name a path under their MAC, those that do not open."""
    found: dict[str, str] = {}
    bound: list[str] = []
    closed: list[str] = []
    for path in files:
        rel = path_in(files_of._root, path)
        if rel is None:
            continue
        try:
            with open_bytes(path) as handle:
                data = handle.read()
        except OSError as exc:
            raise Unreadable(f"{rel} cannot be read ({type(exc).__name__})") from exc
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
    ``linked`` (a link stands there now), ``gone``, and ``closed`` (no key at hand opens them, and they stay refused). Each
    one that is there was read.

    Raises:
        StoreRefused: a path cannot be read, a sealed file lies below a key folder that is not the one of this workspace, or no
            key at hand opens a sealed file. Nothing was written.
    """
    try:
        old, counter = files_of._load(on_the_word_of_the_owner=True) or ({}, 0)
    except Exception as exc:  # damaged, or of another passphrase: the files that open are the list
        _log.warning("sealed_list_made_again", reason=type(exc).__name__)
        old, counter = {}, 0
    spelled = {rel: path_in(files_of._root, on_disk(files_of._root, rel)) or rel for rel in old}
    old = {spelled[rel] if fold(spelled[rel]) == fold(rel) else rel: entry for rel, entry in old.items()}  # as the disk does now
    try:
        there_now = {rel: on_disk(files_of._root, rel) for rel in old}  # a link has the word of the owner too
        files = _all_sealed(files_of, {rel: path for rel, path in there_now.items() if not is_linked(files_of._root, path)})
        found, _bound, closed = _opened(files_of, files)
    except Unreadable as exc:
        files_of._stop(f"{exc.why}. Nothing was accepted: let this user read them, then run it again")
    if closed and not found:  # the word of somebody without the passphrase is no word of the owner
        why = f"no key at hand opens a sealed file ({closed[0]!r}), and nothing was accepted: set the passphrase of these files"
        files_of._stop(why, cause="decrypt_failed")
    files_of._make_folder()
    files_of._save(_entries_of(found), counter)  # before the first new seal: it asks the list for the name
    if moved := [path for path in files if files_of._manager.rebind(path)]:
        found, _bound, closed = _opened(files_of, files)
        files_of._save(_entries_of(found), counter)
    gone = [rel for rel in old if rel not in found and rel not in closed]
    linked = {rel for rel in gone if is_linked(files_of._root, on_disk(files_of._root, rel))}
    there = {rel for rel in gone if rel not in linked and os.path.lexists(on_disk(files_of._root, rel))}
    renamed = {path_in(files_of._root, path) for path in moved}
    return {
        "changed": sorted(r for r, v in found.items() if r in old and (v not in old[r]["is"] or r in renamed)),
        "new": sorted(r for r in found if r not in old),
        "plain": sorted(there),
        "linked": sorted(linked),
        "gone": sorted(set(gone) - there - linked),
        "closed": sorted(closed),
    }


def differences(files_of: SealedList) -> list[str]:
    """What does not fit the list now, in words. Changes nothing."""
    from .encryption import has_magic

    if files_of._load() is None:
        return [f"there is no list of the sealed files yet, so no change is noticed: {files_of.not_made or 'the next start makes it'}"]
    paths = files_of.listed()
    try:
        walk, said = _walked(files_of, paths)
    except Unreadable as exc:
        files_of._stop(f"{exc.why}. Let this user read them, then run it again")
    paths.update({rel: path for path in walk.sealed if (rel := files_of.name(path)) is not None and rel not in paths})
    for rel, path in sorted(paths.items()):
        if is_linked(files_of._root, path):
            continue  # said above
        try:
            with open_bytes(path) as handle:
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
