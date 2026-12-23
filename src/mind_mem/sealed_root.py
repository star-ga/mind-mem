# Copyright 2026 STARGA, Inc.
"""The workspace whose keys seal a file: the one place that decides where the key folder of a file is.

With a ``mind-mem.json`` in the workspace or above it, five rules decide by the config. With none, the key folders
above the file decide: a sealed file goes to the one whose key opens it. No key folder and no second salt is ever made
in a folder of the corpus.
"""

from __future__ import annotations

import os

__all__ = ["key_root"]


def _keyed_or_configured(folder: str) -> bool:
    """A folder is a workspace here only by its ``mind-mem.json`` or its key folder, never by the names of its folders."""
    return os.path.isfile(os.path.join(folder, "mind-mem.json")) or os.path.isdir(os.path.join(folder, ".mind-mem-keys"))


def _out_of_a_snapshot(where: str) -> str:
    """*where*, or for a folder in ``intelligence/applied/<snapshot>/`` of a workspace that ``applied`` folder.

    A snapshot holds copies of the corpus folders and of the config, so it looks like a workspace. It never is one: what is
    sealed in it was sealed with the keys of the workspace around it.
    """
    child, folder = where, os.path.dirname(where)
    while folder != child:
        middle = os.path.dirname(folder)
        names = (os.path.basename(middle), os.path.basename(folder))
        if names == ("intelligence", "applied") and _keyed_or_configured(os.path.dirname(middle)):
            return folder
        child, folder = folder, os.path.dirname(folder)
    return where


def key_root(path: str) -> str | None:
    """The workspace whose keys seal *path*: the one place that decides where the key folder of a file is.

    1. A workspace with its own ``mind-mem.json`` and its own key folder: it is the workspace.
    2. Its own ``mind-mem.json``, no key folder, and nothing above it with ``mind-mem.json`` or a key folder: the same.
    3. Its own ``mind-mem.json``, no key folder, inside a corpus folder of a workspace above it, and a key in question
       (a sealed file, or a store that seals): refused, and the text names both folders.
    4. As 3 with no key in question: a plain write, as before.
    With no ``mind-mem.json`` of its own or above, the keys decide (:func:`_by_the_keys`). A file in a snapshot is a file of
    the workspace that holds the snapshot (:func:`_out_of_a_snapshot`).
    """
    from .corpus_registry import CORPUS_DIRS
    from .sealed_text import _sealed
    from .storage.corpus_files import store_root
    from .storage.refusal import StoreRefused

    where = _out_of_a_snapshot(os.path.dirname(os.path.abspath(path)))
    root = store_root(where)
    folder = os.path.realpath(root or where)
    configured = os.path.isfile(os.path.join(folder, "mind-mem.json"))
    keys = os.path.isdir(os.path.join(folder, ".mind-mem-keys"))
    child, up = folder, os.path.dirname(folder)
    above, config_above, inside, outer = False, False, "", ""
    while up != child:
        above = above or _keyed_or_configured(up)
        config_above = config_above or os.path.isfile(os.path.join(up, "mind-mem.json"))
        if not inside and os.path.basename(child) in CORPUS_DIRS and _keyed_or_configured(up):
            inside, outer = os.path.basename(child), up
        child, up = up, os.path.dirname(up)
    if configured:
        if keys or not inside:
            return root  # rules 1 and 2: the file is not opened for them
        if not (_sealed(path) or os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()):
            return root  # rule 4: a plain write, no key is in question
        why = (
            f"{os.path.basename(folder)!r} is a workspace and also the {inside!r} folder of the corpus of the workspace "
            f"{os.path.basename(outer)!r} above it"
        )
    elif config_above:
        return root
    else:
        return _by_the_keys(path, where, root)
    raise StoreRefused(
        f"the keys of {os.path.basename(path)!r} are not known: {why}; nothing was written", cause="start_failed", workspace=where
    )


def _by_the_keys(path: str, where: str, root: str | None) -> str | None:
    """No ``mind-mem.json`` of its own or above: the key folders above *path*, the nearest first, decide.

    A sealed file goes to the first folder whose key opens it (the MAC decides, not the place); with one key folder
    nothing is opened to decide. A new or plain file goes to the one key folder above it. Each folder tried is one key
    derivation, only when there is more than one.

    Raises:
        StoreRefused: no key folder above a sealed file opens it, or a new file has more than one key folder above it.
    """
    from .sealed_text import _sealed
    from .storage.refusal import StoreRefused

    holders, here = [], os.path.realpath(where)
    while True:
        if os.path.isfile(os.path.join(here, ".mind-mem-keys", "salt")):  # a holder has a salt; an empty folder has no key
            holders.append(here)
        if os.path.dirname(here) == here:
            break
        here = os.path.dirname(here)
    name = os.path.basename(path)
    passphrase = os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()
    if _sealed(path):
        if len(holders) == 1 or (holders and not passphrase):  # one key, or no passphrase: the start answers for it
            return holders[0]
        from .file_share import open_bytes
        from .salt_place import SaltUnusable, try_key

        with open_bytes(path) as handle:
            data = handle.read()
        unusable = []
        for holder in holders:
            try:
                manager = try_key(holder, passphrase)  # writes nothing in the folder it tries
            except SaltUnusable as exc:
                unusable.append(str(exc))
                continue
            try:
                manager.decrypt(data)  # type: ignore[attr-defined]
            except ValueError:  # the MAC of another key: not this folder
                continue
            return holder
        why = "; ".join([f"no key folder above it opens the file ({len(holders)} tried)", *unusable])
    elif len(holders) <= 1:
        return holders[0] if holders else root
    else:
        named = ", ".join(os.path.basename(h) for h in holders)
        why = f"more than one key folder is above it ({named}): add a mind-mem.json to the workspace"
    raise StoreRefused(f"the keys of {name!r} are not known: {why}; nothing was written", cause="start_failed", workspace=where)
