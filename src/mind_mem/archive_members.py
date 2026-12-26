# Copyright 2026 STARGA, Inc.
"""The one list of what a backup archive holds: each member once, under its normal name, with what a restore does with it.

An archive names a file as its packer wrote it. ``./decisions/X.md``, ``decisions//X.md`` and ``decisions/X.md`` are one
file, and so is ``.MIND-MEM-KEYS/salt`` where the file system ignores case. :func:`read_members` reads those names one
time. Every step of a restore takes its list, and none reads a name of the archive again, so no step can take for two
files what another step writes to one.
"""

from __future__ import annotations

import copy
import os
import sys
import tarfile
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from .backup_members import LEDGER_ARCHIVE_PREFIX, is_safe_tar_member
from .corpus_registry import BACKUP_DIRS, BACKUP_FILES, is_ledger_path, is_ledger_target
from .sealed_set import KEYS_DIR

__all__ = ["DIGESTS", "MANIFEST", "ArchiveRefused", "Keys", "Members", "fold", "ignores_case", "normal_name", "read_members"]

#: The member that says what a backup of a sealed workspace holds. A restore reads it and never writes it.
MANIFEST = "backup-manifest.json"
#: The list of file digests, under the prefix of the ledger copies: a release that does not know it skips it.
DIGESTS = f"{LEDGER_ARCHIVE_PREFIX}/backup-digests.json"
#: The start of the name of each folder and file that a workspace keeps about itself in its root: its index, its undo
#: journals, the files that a restore moved aside. A backup of ours holds none of them.
_STATE = ".mind-mem"
#: Those that are never written at any depth: a journal in them runs at the next start of the folder that holds it.
_STATE_BELOW = (KEYS_DIR, ".mind-mem-wal", ".mind-mem-aside")
_MAX_KEY_FILE = 64 * 1024

#: The key folders: the folder that each is in, then its files.
Keys = dict[str, dict[str, bytes]]


class ArchiveRefused(ValueError):
    """The restore would lose a file, or leave sealed files that nothing opens: refused before the first write."""


@dataclass
class Members:
    """What the archive holds. Each name in it is a normal one."""

    #: The files and folders that a restore writes, in the order of the archive.
    write: list[tarfile.TarInfo] = field(default_factory=list)
    #: Those of :attr:`write` that are sealed.
    sealed: list[tarfile.TarInfo] = field(default_factory=list)
    #: The key folders, by the folder they are in.
    keys: Keys = field(default_factory=dict)
    #: What a restore never writes: state of another workspace, and key material under a name that is not ours.
    left_out: list[str] = field(default_factory=list)
    #: Members that name a ledger of record.
    refused_ledgers: list[str] = field(default_factory=list)
    #: Members that point outside of the workspace or at a name that no backup holds (:func:`_in_a_backup`), links and devices.
    blocked: list[str] = field(default_factory=list)
    #: How many members ride under the ledger prefix.
    ledger_archive: int = 0
    #: The list of the digests of the archive (:mod:`mind_mem.backup_digests`); ``None`` when an older release wrote it.
    digest_list: tarfile.TarInfo | None = None
    #: The files of the archive that a restore does not write (blocked or left out), under their normal name.
    not_written: list[tarfile.TarInfo] = field(default_factory=list)


def normal_name(name: str) -> str | None:
    """*name* with ``/`` between its parts and no ``.`` or empty part; ``None`` when it is absolute or goes up."""
    text = name.replace(os.sep, "/")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if text.startswith("/") or os.path.isabs(name) or os.path.splitdrive(name)[0] or ".." in parts:
        return None
    if os.name == "nt" and any(":" in part or part != part.rstrip(". ") for part in parts):
        return None  # Windows drops the dot and the space, and a colon names a stream of another file
    return "/".join(parts)


def fold(name: str) -> str:
    """The spelling under which two names are compared where a file system takes them for one: no case, one form of an
    accent, no sign that is not shown, no dot or space at the end of a part."""
    shown = "".join(sign for sign in unicodedata.normalize("NFC", name) if unicodedata.category(sign) != "Cf")
    return "/".join(part.rstrip(". ") for part in shown.replace("\\", "/").casefold().split("/"))


def ignores_case(folder: str) -> bool:
    """True when the file system of *folder* takes ``A`` and ``a`` for one name. Nothing is written to find out."""
    where = os.path.realpath(folder)
    while not os.path.exists(where) and os.path.dirname(where) != where:
        where = os.path.dirname(where)
    while os.path.dirname(where) != where:
        other = os.path.join(os.path.dirname(where), os.path.basename(where).swapcase())
        if other != where:
            try:
                return os.path.samefile(where, other)
            except OSError:
                return False
        where = os.path.dirname(where)
    return sys.platform in ("win32", "darwin")


def _kept_out(name: str, ws: str | None, is_file: bool) -> str | None:
    """The folder or file of *name* that is key material or state of a workspace, also where a link leads there."""
    names = [name]
    if ws is not None:
        real = os.path.relpath(os.path.realpath(os.path.join(ws, name)), os.path.realpath(ws)).replace(os.sep, "/")
        names.append(real)
    for spelled in names:
        parts = spelled.split("/")
        for at, part in enumerate(fold(spelled).split("/")):
            if part in _STATE_BELOW or (at == 0 and part.startswith(_STATE)):
                return "/".join(parts[: at + 1]) + ("" if is_file and at + 1 == len(parts) else "/")
    return name if fold(name).endswith(".lock") else None


def _in_a_backup(name: str, one_case: bool) -> bool:
    """True when a backup of ours can hold *name*: in a folder of ``BACKUP_DIRS``, a file of ``BACKUP_FILES`` in this
    spelling (a restore knows the live config and access list by it), or a key folder in the root."""
    top = name.split("/")[0]
    return name in BACKUP_FILES or (fold(top) if one_case else top) in (*BACKUP_DIRS, KEYS_DIR)


def _key_file(name: str) -> tuple[str, str] | None:
    """``(the folder that holds the key folder, the file)`` when *name* is a file right in a key folder of ours."""
    folder, file = os.path.split(name)
    above, last = os.path.split(folder)
    return (above, file) if last == KEYS_DIR and KEYS_DIR not in above.split("/") else None


def _once(seen: dict[str, tuple[str, bool]], raw: str, key: str, is_file: bool) -> None:
    if key in seen and (is_file or seen[key][1]):
        raise ArchiveRefused(f"the archive holds {seen[key][0]!r} and {raw!r}, which are one file here: pack it again with one of them")
    seen[key] = (raw, is_file)


def _in_the_way(seen: dict[str, tuple[str, bool]], ws: str | None, write: Iterable[tarfile.TarInfo]) -> None:
    """Refuse a file that stands where a folder has to be, in the archive or in the workspace."""
    for key, (raw, _file) in seen.items():
        while "/" in key:
            key = key.rpartition("/")[0]
            if key in seen and seen[key][1]:
                raise ArchiveRefused(f"the archive holds the file {seen[key][0]!r} and, below it, {raw!r}")
    for member in write if ws is not None else ():
        there = os.path.join(str(ws), member.name)
        above = os.path.dirname(member.name)
        while above and not os.path.lexists(os.path.join(str(ws), above)):
            above = os.path.dirname(above)
        if (os.path.isdir(there) if member.isfile() else os.path.isfile(there)) or (
            above and not os.path.isdir(os.path.join(str(ws), above))
        ):
            raise ArchiveRefused(f"{member.name!r} is a file on one side and a folder on the other: move it away first")


def read_members(tar: tarfile.TarFile, ws: str | None) -> Members:
    """The members of *tar* for a restore into *ws* (``None``: the archive on its own). Reads only, and only here.

    Raises:
        ArchiveRefused: two members are one file, or a file stands where a folder has to be.
    """
    from .encryption import has_magic

    out = Members()
    one_case = ws is not None and ignores_case(ws)
    seen: dict[str, tuple[str, bool]] = {}
    for info in tar.getmembers():
        name = normal_name(info.name)
        if name == "" or (name is not None and fold(name) == MANIFEST):
            continue
        if name is not None and name.split("/")[0] == LEDGER_ARCHIVE_PREFIX:
            if name == DIGESTS:
                out.digest_list = info  # no ledger
            else:
                out.ledger_archive += 1
            continue
        if is_ledger_path(info.name) or (ws is not None and is_ledger_target(ws, name or info.name)):
            out.refused_ledgers.append(info.name)
            continue
        key = _key_file(name) if name is not None and info.isfile() else None
        member = copy.copy(info)
        member.name = name or info.name
        if name is None or not (info.isfile() or info.isdir()) or (key is None and ws is not None and not is_safe_tar_member(member, ws)):
            out.blocked.append(info.name)
            if name is not None and info.isfile():
                out.not_written.append(member)
            continue
        _once(seen, info.name, fold(name) if one_case else name, info.isfile())
        if info.isdir() and os.path.basename(name) == KEYS_DIR:
            continue  # its files say what is in it
        if key is None and (left := _kept_out(name, ws, info.isfile())) is not None:
            if left not in out.left_out:
                out.left_out.append(left)
            if info.isfile():
                out.not_written.append(member)
            continue
        if not _in_a_backup(name, one_case):
            out.blocked.append(info.name)
            continue
        handle = tar.extractfile(info) if info.isfile() else None
        if key is not None:
            if handle is not None and info.size <= _MAX_KEY_FILE:
                out.keys.setdefault(key[0], {})[key[1]] = handle.read()
            else:
                out.left_out.append(name)
            continue
        out.write.append(member)
        if handle is not None and has_magic(handle.read(6)):
            out.sealed.append(member)
    _in_the_way(seen, ws, out.write)
    return out
