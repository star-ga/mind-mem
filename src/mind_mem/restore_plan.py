# Copyright 2026 STARGA, Inc.
"""What a restore does about the keys and about the files that are there. Made before the first write.

Each sealed file of the archive is opened in memory with the keys that will be there after the restore. One that does not
open is never written over a file of the workspace. The keys of the archive go in place in one of two cases:

* they are the keys of this workspace: its key folder is lost or damaged, and they open its sealed files. They are put
  back before a store starts, and no file moves. The salt goes back also when another key record is still there;
* they are other keys: the restore refuses, and with *force* it first moves the present files and their keys aside.
"""

from __future__ import annotations

import os
import shutil
import tarfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .archive_members import ArchiveRefused, Keys, Members, fold, ignores_case
from .aside import ASIDE_DIR
from .backup_keys import Opener, closed_members, key_files, names_of, passphrase, why_closed
from .corpus_registry import BACKUP_DIRS, is_ledger_target
from .file_share import open_bytes, replace_file
from .key_check import CHECK_NAME
from .key_guard import FILE_WAIT
from .mind_filelock import FileLock
from .observability import get_logger
from .restore_watch import running
from .sealed_set import KEYS_DIR
from .storage.corpus_files import has_seal

__all__ = ["RestorePlan", "key_folders", "plan_restore"]

_log = get_logger("restore_plan")


@dataclass
class RestorePlan:
    """The decision of :func:`plan_restore`. :meth:`put_keys_back` and :meth:`put_keys` carry it out."""

    workspace: str
    members: Members
    #: The key folders of the archive that go in place, each one of them opened a file. None when the keys here stay.
    keys: Keys = field(default_factory=dict)
    #: The members that do not open: never written, they stay in the archive.
    left: list[str] = field(default_factory=list)
    #: The key folders of the workspace that the archive's replace.
    replaced: Keys = field(default_factory=dict)
    #: The keys of the archive open the sealed files that are here: its key folder was lost.
    same_keys: bool = False
    #: No store can start here before the keys of the archive are in place: the salt is missing or damaged over sealed files.
    no_start: bool = False
    #: The sealed files of the workspace that no key at hand opens. They are never written over: they move aside.
    closed_here: list[str] = field(default_factory=list)
    #: The folder that holds the present files, when they were moved aside.
    aside: str | None = None
    #: The sealed files that the keys here do not open now: the record of the restore cannot name their blocks.
    unread_here: list[str] = field(default_factory=list)
    #: Gives the plain bytes of a member by its name; ``None`` when it does not open.
    opened: Callable[[str, bytes], bytes | None] = lambda _name, data: data
    _as_here: Callable[[str], str] = str

    _done: bool = False

    def __post_init__(self) -> None:
        self._as_here = fold if ignores_case(self.workspace) else str
        self._closed = {self._as_here(name) for name in self.closed_here}

    def skips(self, name: str) -> bool:
        """True for a member that the restore does not write since it does not open."""
        return name in self.left

    def put_keys_first(self, force: bool) -> None:
        """Before a store starts: put the keys of this workspace back (no file moves), or any keys where no store could start."""
        if self.same_keys:
            if self.replaced:
                self._save_present_keys()
            self._install()
        elif self.no_start:
            self.put_keys(force)
        self._done = self.same_keys or self.no_start

    def put_keys(self, force: bool) -> None:
        """Move aside what the archive's keys would close, then put these keys in place.

        The present key folder is copied aside first and the new one is written last, so at each moment a sealed file has
        its keys above it.
        """
        if self._done:
            return
        if self.replaced:
            self._save_present_keys()
            written = {self._as_here(m.name) for m in self.members.write if m.isfile() and not self.skips(m.name)}
            self._move_files(written if force else set())
        self._install()

    def _save_present_keys(self) -> None:
        from .encryption import _write_key_material

        for folder, files in self.replaced.items():
            where = os.path.join(self.aside_folder(), folder, KEYS_DIR)
            if files:
                os.makedirs(where, mode=0o700, exist_ok=True)
            for name, data in files.items():
                _write_key_material(os.path.join(where, name), data)

    def _install(self) -> None:
        from .encryption import _write_key_material

        for folder, files in self.keys.items():
            where = os.path.join(self.workspace, folder, KEYS_DIR)
            os.makedirs(where, mode=0o700, exist_ok=True)
            for name in key_files(os.path.join(self.workspace, folder)).keys() - files.keys():
                os.remove(os.path.join(where, name))  # an old previous salt: it is aside, and opens nothing here
            for name in sorted(files, key=lambda name: name == "salt"):  # the salt last: with it the folder counts
                _write_key_material(os.path.join(where, name), files[name])

    def aside_folder(self) -> str:
        """The folder of this restore below ``.mind-mem-aside/``, made at its first use."""
        if self.aside is None:
            running(self.workspace)
        stamp = time.strftime("restore-%Y%m%d-%H%M%S", time.gmtime())
        for number in range(1000) if self.aside is None else ():
            where = os.path.join(self.workspace, ASIDE_DIR, stamp + (f"-{number}" if number else ""))
            try:
                os.makedirs(where, mode=0o700)
            except FileExistsError:
                continue
            self.aside = where
            _log.warning("restore_moves_present_files_aside", aside=where)
            break
        if self.aside is None:
            raise OSError(f"no free folder name for the present files under {ASIDE_DIR}")
        return self.aside

    def move_aside(self, rel: str) -> None:
        """Move the file *rel* into the folder of this restore, beside an earlier one of that name. The caller holds its lock."""
        there = os.path.join(self.aside_folder(), rel)
        os.makedirs(os.path.dirname(there), exist_ok=True)
        free, number, (stem, ending) = there, 0, os.path.splitext(there)
        while os.path.lexists(free):  # a writer made the file again after the first one moved
            number += 1
            free = f"{stem}.{number}{ending}"
        replace_file(os.path.join(self.workspace, rel), free)

    def is_kept(self, rel: str) -> bool:
        """True when the file *rel*, which is here now, goes aside before a member is written over it."""
        return bool(self.replaced and not self.same_keys) or self._as_here(rel) in self._closed

    def _move_files(self, members: set[str]) -> None:
        for rel in _present(self.workspace):
            path = os.path.join(self.workspace, rel)
            with FileLock(path, timeout=FILE_WAIT):
                if os.path.isfile(path) and (self._as_here(rel) in members or has_seal(path) or _holds_sealed_part(path)):
                    self.move_aside(rel)
        acl = os.path.join(self.workspace, "mind-mem-acl.json")
        if "mind-mem-acl.json" in members and os.path.isfile(acl):  # copied: no moment without an access list
            shutil.copy2(acl, self.aside_folder())


def _holds_sealed_part(path: str) -> bool:
    """True for a plain file with a sealed value or a sealed line in it: the journal of an apply, the graph record."""
    from .sealed_graph_rows import sealed_entry
    from .sealed_values import holds_value

    if not path.endswith((".json", ".jsonl")):
        return False
    with open_bytes(path) as handle:
        data = handle.read()
    return holds_value(data) or any(sealed_entry(line) is not None for line in data.splitlines())


def _present(ws: str) -> list[str]:
    """The files of the backed-up folders of *ws* and each other sealed file, relative, with no ledger, lock, link or state."""
    out = []
    for root, dirs, names in os.walk(ws):
        above = os.path.relpath(root, ws).replace(os.sep, "/")
        dirs[:] = [d for d in dirs if d != KEYS_DIR and not (above == "." and d.startswith("."))]
        backed_up = above.split("/")[0] in BACKUP_DIRS
        for name in names:
            path = os.path.join(root, name)
            rel = name if above == "." else f"{above}/{name}"
            if name.endswith(".lock") or os.path.islink(path) or is_ledger_target(ws, rel):
                continue
            if backed_up or has_seal(path):
                out.append(rel)
    return out


def key_folders(ws: str) -> list[str]:
    """Each folder of *ws* that holds a key folder, relative; the root is ``""``."""
    out = [""] if os.path.isdir(os.path.join(ws, KEYS_DIR)) else []
    for top in BACKUP_DIRS:
        for root, dirs, _names in os.walk(os.path.join(ws, top)):
            if KEYS_DIR in dirs:
                dirs.remove(KEYS_DIR)
                out.append(os.path.relpath(root, ws).replace(os.sep, "/"))
    return out


def _closed_files(ws: str, names: list[str], opener: Opener) -> set[str]:
    out = set()
    for rel in names:
        try:
            with open_bytes(os.path.join(ws, rel)) as handle:
                data = handle.read()
        except OSError:
            data = b""
        if not opener.opens(rel, data):
            out.add(rel)
    return out


def _with_salt_of(files: dict[str, bytes], archived: dict[str, bytes]) -> dict[str, bytes]:
    """The key folder *files* with the salt of the *archived* one and its check value, and with what else is only there."""
    salt = archived["salt"]
    check = next((f[CHECK_NAME] for f in (files, archived) if f.get(CHECK_NAME, b"").startswith(salt)), None)
    out = {**archived, **files, "salt": salt, CHECK_NAME: check}
    return {name: data for name, data in out.items() if data is not None}


def _put_its_salt_back(
    ws: str, tar: tarfile.TarFile, members: Members, live: Keys, here: list[str], by_live: list[str], force: bool
) -> RestorePlan | None:
    """The plan for a workspace whose key folder holds a key record and no good salt; ``None`` when that is not the case.

    Each record counts by itself. A retained salt or a data key can open every file, and still no store starts while the salt
    is gone. The salt of the archive goes back when the archive is one of this workspace: the records that are here open all
    of its files, or its keys open a file that is here. What is here stays, and the archive fills the other gaps.
    """
    from .encryption import _SALT_SIZE

    def good(files: dict[str, bytes]) -> bool:
        return len(files.get("salt", b"")) == _SALT_SIZE

    lacks = [f for f, files in live.items() if files and not good(files) and good(members.keys.get(f, {}))]
    if not lacks:
        return None
    theirs = Opener(members.keys, passphrase())
    closed_members(tar, members.sealed, theirs)
    if by_live and len(_closed_files(ws, here, theirs)) == len(here):
        return None
    keys = {f: _with_salt_of(live[f], members.keys[f]) for f in lacks if f in theirs.used}
    after = Opener({**live, **keys}, passphrase())
    left = closed_members(tar, members.sealed, after)
    if not keys or (left and not force):
        return None
    for folder in keys:
        if os.path.islink(os.path.join(ws, folder, KEYS_DIR)):
            raise ArchiveRefused(
                f"the salt of this workspace is missing, and its key folder {KEYS_DIR} is a link to another folder, through which a "
                f"restore never writes: copy {KEYS_DIR}/salt from the archive into that folder"
            )
    members.left_out += [f"{folder}/{KEYS_DIR}/" for folder in members.keys if folder and folder not in keys]
    damaged = {folder: live[folder] for folder in keys if "salt" in live[folder]}
    return RestorePlan(ws, members, keys, left, damaged, same_keys=True, closed_here=sorted(_closed_files(ws, here, after)))


def plan_restore(ws: str, tar: tarfile.TarFile, members: Members, force: bool) -> RestorePlan:
    """Open each sealed file of the archive in memory, and say what the restore does about the keys. Writes nothing in *ws*.

    Raises:
        ArchiveRefused: a sealed file does not open (with *force*: none does), or the archive has other keys than the
            sealed files of the workspace and *force* is off.
    """
    from .encryption import _SALT_SIZE

    here = [rel for rel in _present(ws) if has_seal(os.path.join(ws, rel))]
    live = {folder: key_files(os.path.join(ws, folder)) for folder in key_folders(ws)}
    if not members.sealed:
        members.left_out += [f"{folder}/{KEYS_DIR}/".lstrip("/") for folder in members.keys]
        closed = _closed_files(ws, here, Opener(live, word)) if (word := passphrase()) else set()
        return RestorePlan(ws, members, closed_here=sorted(closed))
    count = f"{len(members.sealed)} sealed file(s)"
    if not (word := passphrase()):
        raise ArchiveRefused(f"the archive holds {count} and MIND_MEM_ENCRYPTION_PASSPHRASE is not set, so they cannot be checked")
    ours, theirs = Opener(live, word), Opener(members.keys, word)
    by_live = closed_members(tar, members.sealed, ours)
    if (mended := _put_its_salt_back(ws, tar, members, live, here, by_live, force)) is not None:
        return mended
    if not by_live:  # the keys that are there open every file: they stay
        members.left_out += [f"{folder}/{KEYS_DIR}/".lstrip("/") for folder in members.keys if folder]
        return RestorePlan(ws, members, closed_here=sorted(_closed_files(ws, here, ours)), opened=ours.opened)
    bad = closed_members(tar, members.sealed, theirs) if members.keys else by_live
    if bad and (not force or len(bad) == len(members.sealed)):
        why = "; ".join((theirs if members.keys else ours).unusable)
        none = "the archive holds no key material (a backup of 5.0.4 or older), and the keys here"
        has = "the keys in the archive" if members.keys else none
        raise ArchiveRefused(f"{has} do not open {len(bad)} of its {count} with {why_closed(why)}: {names_of(bad)}")
    if not members.keys:
        return RestorePlan(ws, members, left=bad, closed_here=sorted(_closed_files(ws, here, ours)), opened=ours.opened)
    keys = {folder: members.keys[folder] for folder in sorted(theirs.used)}
    members.left_out += [f"{folder}/{KEYS_DIR}/".lstrip("/") for folder in members.keys if folder not in keys]
    for folder in keys:
        if os.path.islink(os.path.join(ws, folder, KEYS_DIR)):
            raise ArchiveRefused(
                f"the archive has other keys than this workspace, whose key folder {KEYS_DIR} is a link to another folder, and a "
                "restore never writes through it: restore into an empty folder, or put a folder in the place of the link first"
            )
    replaced = {folder: live[folder] for folder in keys if live.get(folder) and live[folder] != keys[folder]}
    closed = _closed_files(ws, here, Opener({**live, **keys}, word))  # the keys that are there after the restore
    lost = not any("salt" in files for files in live.values())
    same = bool(here) and (not closed or (not replaced and (not lost or len(closed) < len(here))))
    if here and not same and not force:
        raise ArchiveRefused(
            f"the archive has other keys than this workspace, whose sealed files would not open any more: restore into an empty "
            f"folder, or use --force, which moves the present files to {ASIDE_DIR}/ first"
        )
    if same or not (here or replaced):
        return RestorePlan(ws, members, keys, bad, replaced, same_keys=True, closed_here=sorted(closed), opened=theirs.opened)
    unread = sorted(_closed_files(ws, here, ours))
    no_start = len(live.get("", {}).get("salt", b"")) != _SALT_SIZE
    # With no keys to replace, its keys are gone and these are others: its files move aside too.
    return RestorePlan(ws, members, keys, bad, replaced or {"": {}}, no_start=no_start, unread_here=unread, opened=theirs.opened)
