# Copyright 2026 STARGA, Inc.
"""The keys of a backup of a sealed workspace, and the check a restore makes before it writes.

A sealed file opens with a passphrase and the salt it was sealed under. Up to 5.0.4 a backup left the key folder out and
did not say so: restored into a new folder no sealed file opened, and a forced restore after a rotation wrote files that
no passphrase opened over files that did.

Now a backup that holds a sealed file holds the key folder as it stands (it opens nothing without the passphrase) and a
manifest that says so. A restore first opens each sealed file of the archive in memory with the keys that will be there
after it. One that does not open is never written over a file of the workspace.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .aside import ASIDE_DIR
from .backup_members import LEDGER_ARCHIVE_PREFIX, block_ids_in_archive, is_safe_tar_member
from .corpus_registry import BACKUP_DIRS, is_ledger_target
from .file_share import open_bytes, replace_file
from .observability import get_logger
from .path_redact import public_cause
from .sealed_set import KEYS_DIR
from .storage.corpus_files import has_seal

__all__ = [
    "ASIDE_DIR",
    "MANIFEST",
    "ArchiveRefused",
    "KeyRecorder",
    "RestorePlan",
    "holds_keys",
    "manifest_of",
    "plan_restore",
    "unopened",
    "what_it_holds",
]

_log = get_logger("backup_keys")

#: The member that says what a backup of a sealed workspace holds. A restore reads it and never writes it.
MANIFEST = "backup-manifest.json"
_NOTE = "The key folder opens nothing without the passphrase, and the passphrase is not in this archive: keep it somewhere else."
_MAX_KEY_FILE = 64 * 1024

Keys = dict[str, dict[str, bytes]]


class ArchiveRefused(ValueError):
    """The restore would leave sealed files that nothing opens: refused before the first write."""


def holds_keys(name: str) -> bool:
    """True when the member *name* is the key folder or a file in it."""
    return KEYS_DIR in name.replace("\\", "/").split("/")


def _key_files(folder: str) -> dict[str, bytes]:
    """The files of the key folder of *folder* as they stand: no lock and no temp file. Empty when it has none."""
    where, out = os.path.join(folder, KEYS_DIR), {}
    for name in sorted(os.listdir(where)) if os.path.isdir(where) else []:
        path = os.path.join(where, name)
        if os.path.isfile(path) and not os.path.islink(path) and not name.endswith(".lock") and not name.startswith("."):
            with open_bytes(path) as handle:
                out[name] = handle.read()
    return out


class KeyRecorder:
    """Counts the sealed files that go into an archive, and adds the key folder and the manifest at its end."""

    def __init__(self, workspace: str) -> None:
        self._workspace = workspace
        self._keys = _key_files(workspace)
        self.sealed = 0

    def saw(self, info: tarfile.TarInfo) -> tarfile.TarInfo:
        """Count the member *info* when its file is sealed."""
        self.sealed += info.isfile() and not holds_keys(info.name) and has_seal(os.path.join(self._workspace, info.name))
        return info

    def finish(self, tar: tarfile.TarFile) -> None:
        """Add the key folder and the manifest when a sealed file is in the archive.

        Raises:
            ValueError: the key folder changed while the files were read (a passphrase rotation): the archive mixes two keys.
        """
        if not self.sealed:
            return
        if _key_files(self._workspace) != self._keys:
            raise ValueError("the keys changed while the backup read the files (a passphrase rotation): run the backup again")
        for name, data in self._keys.items():
            self._add(tar, f"{KEYS_DIR}/{name}", data)
        said = {"format": 1, "sealed_files": self.sealed, "key_material": [f"{KEYS_DIR}/{name}" for name in self._keys], "note": _NOTE}
        self._add(tar, MANIFEST, (json.dumps(said, indent=2) + "\n").encode())

    @staticmethod
    def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size, info.mode, info.mtime = len(data), 0o600, int(time.time())
        tar.addfile(info, io.BytesIO(data))


def manifest_of(path: str) -> dict[str, Any]:
    """The manifest of the archive *path*; empty when it has none (no sealed file in it, or a backup of 5.0.4 or older)."""
    with tarfile.open(path, "r:gz") as tar:
        try:
            handle = tar.extractfile(MANIFEST)
        except KeyError:
            return {}
        said = json.loads(handle.read(_MAX_KEY_FILE)) if handle is not None else {}
    return said if isinstance(said, dict) else {}


def what_it_holds(path: str) -> list[str]:
    """The lines that a backup prints about sealed files: how many, that the keys are in it, and what does not open."""
    said = manifest_of(path)
    if not said:
        return []
    count = f"{said['sealed_files']} sealed file(s)"
    if not said["key_material"]:
        return [f"WARNING: it holds {count} and the workspace has no key folder: nothing opens them"]
    lines = [f"It holds {count} and the key folder. {_NOTE}"]
    if closed := unopened(path):
        lines.append(f"WARNING: {len(closed)} of them do not open with the passphrase at hand: {_names(closed)}")
    return lines


def _opened(manager: Any, previous: list[Any], data: bytes) -> bool:
    """True when *data* opens with the key of *manager*: the MAC decides, and no text is made for the common record."""
    from .encryption import _MAC_SIZE, _MAGIC, _NONCE_SIZE

    if data[: len(_MAGIC)] != _MAGIC:
        try:
            manager.decrypt(data)
        except ValueError:
            return False
        return True
    if len(data) < len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE:
        return False
    if not previous:
        previous.append(manager._previous_keys() or ())  # one derivation for the whole archive
    body, mac = memoryview(data)[len(_MAGIC) : -_MAC_SIZE], data[-_MAC_SIZE:]
    return any(hmac.compare_digest(mac, hmac.new(key, body, hashlib.sha256).digest()) for key in (manager._mac_key, *previous[0][:1]))


class _Opener:
    """Opens sealed bytes with given key folders. It works on a copy of each folder, so trying a key writes nothing beside it."""

    def __init__(self, keys: Keys, passphrase: str, scratch: str) -> None:
        self._keys, self._passphrase, self._scratch = keys, passphrase, scratch
        self._made: dict[str, tuple[Any, list[Any]] | None] = {}
        self.unusable: list[str] = []

    def _manager(self, folder: str) -> tuple[Any, list[Any]] | None:
        from .encryption import EncryptionManager

        if folder not in self._made:
            root = tempfile.mkdtemp(dir=self._scratch)
            os.makedirs(os.path.join(root, KEYS_DIR), mode=0o700)
            for name, data in self._keys[folder].items():
                with open(os.path.join(root, KEYS_DIR, name), "wb") as handle:
                    handle.write(data)
            try:
                self._made[folder] = (EncryptionManager(root, self._passphrase), [])
            except ValueError as exc:  # a damaged salt, or a passphrase that is too short
                self.unusable.append(public_cause(exc))
                self._made[folder] = None
        return self._made[folder]

    def key_of(self, name: str, data: bytes) -> Any:
        """The key that opens *data*: of a key folder in the member's own folder or in one above it. ``None`` when none does."""
        folder = os.path.dirname(name)
        while True:
            if "salt" in self._keys.get(folder, {}) and (made := self._manager(folder)) is not None and _opened(*made, data):
                return made[0]
            if not folder:
                return None
            folder = os.path.dirname(folder)

    def opened(self, name: str, data: bytes) -> bytes | None:
        """The plain bytes of the member *name*: *data* itself when it is not sealed, ``None`` when no key opens it."""
        from .encryption import has_magic

        if not has_magic(data[:6]):
            return data
        key = self.key_of(name, data)
        return None if key is None else bytes(key.decrypt(data))


@contextmanager
def _scratch() -> Iterator[str]:
    where = tempfile.mkdtemp(prefix="mm-keys-")  # owner only
    try:
        yield where
    finally:
        shutil.rmtree(where, ignore_errors=True)


def _read_archive(tar: tarfile.TarFile, ws: str) -> tuple[Keys, list[tarfile.TarInfo]]:
    """The key folders of the archive, by the folder they are in, and its sealed members that a restore would write."""
    from .encryption import has_magic

    keys: Keys = {}
    sealed: list[tarfile.TarInfo] = []
    for member in tar.getmembers():
        if not member.isfile() or not is_safe_tar_member(member, ws) or member.name.startswith(LEDGER_ARCHIVE_PREFIX + "/"):
            continue
        handle = tar.extractfile(member)
        if handle is None:
            continue
        head = handle.read(6)
        folder, name = os.path.split(member.name)
        if holds_keys(member.name):
            if os.path.basename(folder) == KEYS_DIR and member.size <= _MAX_KEY_FILE:
                keys.setdefault(os.path.dirname(folder), {})[name] = head + handle.read()
        elif has_magic(head) and not is_ledger_target(ws, member.name):
            sealed.append(member)
    return keys, sealed


def _passphrase() -> str:
    from .block_store_encrypted import _passphrase as at_hand

    return at_hand() or ""


def _names(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


@dataclass
class RestorePlan:
    """What a restore does about the keys. Made before the first write; :meth:`put_keys` does it inside the recorded scope."""

    workspace: str
    #: The key folders of the archive that go in place: none when the keys of the workspace open its files.
    keys: Keys = field(default_factory=dict)
    #: The members that do not open: never written, they stay in the archive.
    left: list[str] = field(default_factory=list)
    #: The key folders of the workspace that the archive's replace.
    replaced: Keys = field(default_factory=dict)
    #: The ids of the blocks that the restore brings back, sealed files included.
    block_ids: list[str] = field(default_factory=list)
    #: The folder that holds the present files, when they were moved aside.
    aside: str | None = None

    def skips(self, name: str) -> bool:
        """True for a member that the restore loop does not write: the manifest, key material, a file that does not open."""
        return name == MANIFEST or holds_keys(name) or name in self.left

    def put_keys(self, members: set[str]) -> None:
        """Move aside what the archive's keys would close, then put these keys in place.

        The present key folder is copied aside first and the new one is written last, so at each moment a sealed file has
        its keys above it. *members* are the files that the restore writes next.
        """
        from .encryption import _write_key_material

        if self.replaced:
            self.aside = self._new_aside()
            for folder, files in self.replaced.items():
                os.makedirs(os.path.join(self.aside, folder, KEYS_DIR), mode=0o700, exist_ok=True)
                for name, data in files.items():
                    _write_key_material(os.path.join(self.aside, folder, KEYS_DIR, name), data)
            self._move_files(members)
            _log.warning("restore_moved_present_files_aside", aside=self.aside)
        for folder, files in self.keys.items():
            where = os.path.join(self.workspace, folder, KEYS_DIR)
            os.makedirs(where, mode=0o700, exist_ok=True)
            for name in _key_files(os.path.join(self.workspace, folder)).keys() - files.keys():
                os.remove(os.path.join(where, name))  # an old previous salt: it is aside, and opens nothing here
            for name, data in files.items():
                _write_key_material(os.path.join(where, name), data)

    def _new_aside(self) -> str:
        stamp = time.strftime("restore-%Y%m%d-%H%M%S", time.gmtime())
        for number in range(1000):
            where = os.path.join(self.workspace, ASIDE_DIR, stamp + (f"-{number}" if number else ""))
            try:
                os.makedirs(where, mode=0o700)
            except FileExistsError:
                continue
            return where
        raise OSError(f"no free folder name for the present files under {ASIDE_DIR}")

    def _move_files(self, members: set[str]) -> None:
        assert self.aside is not None  # nosec B101 — put_keys sets it right before
        for rel in _present(self.workspace):
            path = os.path.join(self.workspace, rel)
            if rel in members or has_seal(path):
                os.makedirs(os.path.dirname(os.path.join(self.aside, rel)), exist_ok=True)
                replace_file(path, os.path.join(self.aside, rel))
        acl = os.path.join(self.workspace, "mind-mem-acl.json")
        if "mind-mem-acl.json" in members and os.path.isfile(acl):  # copied: no moment without an access list
            shutil.copy2(acl, self.aside)


def _present(ws: str) -> list[str]:
    """The files of the backed-up folders of *ws*, relative, with no ledger, lock, link or key material."""
    out = []
    for top in BACKUP_DIRS:
        for root, dirs, names in os.walk(os.path.join(ws, top)):
            dirs[:] = [d for d in dirs if d != KEYS_DIR]
            for name in names:
                path = os.path.join(root, name)
                rel = os.path.relpath(path, ws).replace(os.sep, "/")
                if not name.endswith(".lock") and not os.path.islink(path) and not is_ledger_target(ws, rel):
                    out.append(rel)
    return out


def _check(tar: tarfile.TarFile, sealed: list[tarfile.TarInfo], opener: _Opener) -> list[str]:
    """The names of *sealed* that *opener* does not open. One member is in memory at a time."""
    from .encryption import _ENVELOPE_SIZE, _MAX_PAYLOAD_BYTES

    bad = []
    for member in sealed:
        handle = tar.extractfile(member) if member.size <= _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE else None
        if handle is None or opener.key_of(member.name, handle.read()) is None:
            bad.append(member.name)
    return bad


def unopened(path: str) -> list[str]:
    """The sealed files of the archive *path* that its own keys and the passphrase at hand do not open. Empty with no passphrase."""
    if not (passphrase := _passphrase()):
        return []
    with _scratch() as scratch, tarfile.open(path, "r:gz") as tar:
        keys, sealed = _read_archive(tar, os.path.dirname(path))
        return _check(tar, sealed, _Opener(keys, passphrase, scratch))


def plan_restore(ws: str, backup_path: str, force: bool) -> RestorePlan:
    """Open each sealed file of the archive in memory, and say what the restore does about the keys. Writes nothing in *ws*.

    Raises:
        ArchiveRefused: a sealed file does not open (with *force*: none does), or the archive has other keys than the
            sealed files of the workspace and *force* is off.
    """
    with _scratch() as scratch, tarfile.open(backup_path, "r:gz") as tar:
        plan, opener = _planned(tar, ws, force, scratch)
        plan.block_ids = block_ids_in_archive(tar, ws, opener.opened)
    return plan


def _planned(tar: tarfile.TarFile, ws: str, force: bool, scratch: str) -> tuple[RestorePlan, _Opener]:
    """The plan of :func:`plan_restore`, and what opens the members that it writes."""
    plan = RestorePlan(ws)
    keys, sealed = _read_archive(tar, ws)
    if not sealed:
        return plan, _Opener({}, "", scratch)
    count = f"{len(sealed)} sealed file(s)"
    if not (passphrase := _passphrase()):
        raise ArchiveRefused(f"the archive holds {count} and MIND_MEM_ENCRYPTION_PASSPHRASE is not set, so they cannot be checked")
    folders = {""} | {folder for m in sealed for folder in _above(m.name)}
    live = {folder: files for folder in folders if (files := _key_files(os.path.join(ws, folder)))}
    here = _Opener(live, passphrase, scratch)
    by_live = _check(tar, sealed, here) if live else [m.name for m in sealed]
    if not by_live:
        return plan, here  # the keys that are there open every file: they stay
    opener = _Opener(keys, passphrase, scratch)
    bad = _check(tar, sealed, opener) if keys else by_live
    if bad and (not force or len(bad) == len(sealed)):
        why = "; ".join(opener.unusable)
        has = "the keys in the archive" if keys else "the archive holds no key material (a backup of 5.0.4 or older), and the keys here"
        raise ArchiveRefused(
            f"{has} do not open {len(bad)} of its {count} with the passphrase at hand: {_names(bad)}{f' ({why})' if why else ''}"
        )
    plan.left = bad
    if not keys:
        return plan, here
    plan.keys = keys
    plan.replaced = {folder: files for folder, files in live.items() if folder in keys and files != keys[folder]}
    if plan.replaced and not force and any(has_seal(os.path.join(ws, rel)) for rel in _present(ws)):
        raise ArchiveRefused(
            f"the archive has other keys than this workspace, whose sealed files would not open any more: restore into an empty "
            f"folder, or use --force, which moves the present files to {ASIDE_DIR}/ first"
        )
    return plan, opener


def _above(name: str) -> Iterator[str]:
    folder = os.path.dirname(name)
    while folder:
        yield folder
        folder = os.path.dirname(folder)
