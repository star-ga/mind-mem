# Copyright 2026 STARGA, Inc.
"""The keys of a backup of a sealed workspace: what an archive holds of them, and which sealed files they open.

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
import tarfile
import time
from typing import Any

from .archive_members import MANIFEST, Keys, read_members
from .corpus_registry import BACKUP_DIRS
from .file_share import open_bytes
from .key_service import KeyServiceProblem, cipher_of
from .sealed_set import KEYS_DIR
from .storage.corpus_files import has_seal, seal_kind

__all__ = [
    "KeyRecorder",
    "Opener",
    "closed_members",
    "holds_keys",
    "key_files",
    "list_restored",
    "manifest_of",
    "names_of",
    "not_held",
    "passphrase",
    "unopened",
    "what_it_holds",
    "why_closed",
]

_NOTE = "The key folder opens nothing without the passphrase, and the passphrase is not in this archive: keep it somewhere else."
_SERVICE_NOTE = (
    "The key folder opens nothing without the passphrase and the master key of the key service, and neither is in this archive: "
    "keep them somewhere else."
)
_MAX_MANIFEST = 64 * 1024


def holds_keys(name: str) -> bool:
    """True when the member *name* is the key folder or a file in it."""
    return KEYS_DIR in name.replace("\\", "/").split("/")


def key_files(folder: str) -> dict[str, bytes]:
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
        self._keys = key_files(workspace)
        self.sealed = 0
        self._modes: set[str] = set()

    def saw(self, info: tarfile.TarInfo) -> tarfile.TarInfo:
        """Count the member *info* when its file is sealed."""
        kind = seal_kind(os.path.join(self._workspace, info.name)) if info.isfile() and not holds_keys(info.name) else ""
        self.sealed += bool(kind)
        self._modes |= {kind} - {""}
        return info

    def finish(self, tar: tarfile.TarFile) -> None:
        """Add the key folder and the manifest when a sealed file is in the archive.

        Raises:
            ValueError: the key folder changed while the files were read (a passphrase rotation): the archive mixes two keys.
        """
        if not self.sealed:
            return
        if key_files(self._workspace) != self._keys:
            raise ValueError("the keys changed while the backup read the files (a passphrase rotation): run the backup again")
        for name, data in self._keys.items():
            self._add(tar, f"{KEYS_DIR}/{name}", data)
        held = [f"{KEYS_DIR}/{name}" for name in self._keys]
        said = {
            "format": 1,
            "sealed_files": self.sealed,
            "sealed_with": sorted(self._modes),
            "key_material": held,
            "note": _SERVICE_NOTE if "key service" in self._modes else _NOTE,
        }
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
        said = json.loads(handle.read(_MAX_MANIFEST)) if handle is not None else {}
    return said if isinstance(said, dict) else {}


def what_it_holds(path: str) -> list[str]:
    """The lines that a backup prints about sealed files: how many, that the keys are in it, and what does not open."""
    said = manifest_of(path)
    if not said:
        return []
    count = f"{said['sealed_files']} sealed file(s)"
    if not said["key_material"]:
        return [f"WARNING: it holds {count} and the workspace has no key folder: nothing opens them"]
    lines = [f"It holds {count} and the key folder. {said.get('note', _NOTE)}"]
    closed, why = unopened(path)
    if closed:
        lines.append(f"WARNING: {len(closed)} of them do not open with {why_closed(why)}: {names_of(closed)}")
    return lines


class Opener:
    """Opens sealed bytes with given key folders, in memory: trying a key writes nothing and makes no key."""

    def __init__(self, keys: Keys, passphrase: str) -> None:
        self._keys, self._passphrase = keys, passphrase
        self._macs: dict[tuple[str, str], bytes | None] = {}
        self._stopped: dict[str, tuple[bytes, ...]] = {}
        self._ciphers: dict[str, Any] = {}
        #: The folders whose keys opened something.
        self.used: set[str] = set()
        #: Why a key folder opens nothing, in words.
        self.unusable: list[str] = []

    def _mac_key(self, folder: str, name: str) -> bytes | None:
        """The MAC key of the passphrase and the salt file *name* of *folder*: one derivation for the whole archive."""
        from . import encryption

        if (folder, name) not in self._macs:
            salt, key = self._keys[folder].get(name), None
            if salt is not None and len(salt) != encryption._SALT_SIZE:
                self._cannot(f"the {name} file is {len(salt)} bytes, not {encryption._SALT_SIZE}: it is damaged")
            elif salt is not None and len(self._passphrase) < 8:
                self._cannot("the passphrase must have at least 8 characters")
            elif salt is not None:
                key = hmac.new(encryption._pbkdf2(self._passphrase, salt), b"authenticate", hashlib.sha256).digest()
            self._macs[folder, name] = key
        return self._macs[folder, name]

    def _cannot(self, why: str) -> None:
        if why not in self.unusable:
            self.unusable.append(why)

    def _opens_in(self, folder: str, data: bytes) -> bool:
        from .encryption import _MAC_SIZE, _MAGIC, _MAGIC_KMS, _NONCE_SIZE, _form_with

        if data[: len(_MAGIC_KMS)] == _MAGIC_KMS:
            return self._service_opens(folder, data)
        if len(data) < len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE:
            return False
        for name in ("salt", "salt.previous"):  # the second one while a rotation stands between two files
            key = self._mac_key(folder, name)
            if key is not None and _form_with(key, data) is not None:
                return True
        return any(_form_with(key, data) is not None for key in self._rotation_keys(folder))

    def _rotation_keys(self, folder: str) -> tuple[bytes, ...]:
        """The MAC keys of both sides of a rotation that stopped in *folder*, when the passphrase is its new one."""
        from .key_rotation import PENDING, read_pending

        if folder not in self._stopped:
            data = self._keys[folder].get(PENDING)
            pending = read_pending(data, self._passphrase) if data and len(self._passphrase) >= 8 else None
            self._stopped[folder] = () if pending is None else (pending.new[0], pending.old[0])
        return self._stopped[folder]

    def _service_opens(self, folder: str, data: bytes) -> bool:
        """A record of the key service mode: its own header says so, never the configuration of this process."""
        if folder not in self._ciphers:
            try:
                self._ciphers[folder] = cipher_of(self._keys[folder])
            except KeyServiceProblem as exc:
                self._cannot(str(exc))
                self._ciphers[folder] = None
        try:
            return self._ciphers[folder] is not None and self._ciphers[folder].open(data) is not None
        except ValueError:
            return False

    def opens(self, name: str, data: bytes) -> bool:
        """True when a key folder above the file *name* opens *data*, the outermost first: that one is the workspace's."""
        folders, folder = [""], ""
        for part in name.split("/")[:-1]:
            folder = f"{folder}/{part}".lstrip("/")
            folders.append(folder)
        for folder in folders:
            if folder in self._keys and self._opens_in(folder, data):
                self.used.add(folder)
                return True
        return False


def passphrase() -> str:
    from .block_store_encrypted import _passphrase as at_hand

    return at_hand() or ""


def list_restored(ws: str, written: list[str], same: list[str], kept: dict[str, str]) -> None:
    """At the end of a restore into *ws*: the list of its sealed files takes the files *written*, and those of *same* that it
    does not name: they were there with the bytes of the archive (:func:`mind_mem.sealed_list_whole.after_restore`)."""
    from .encryption import EncryptionManager
    from .sealed_list_whole import after_restore

    if (word := passphrase()) and os.path.isfile(os.path.join(ws, KEYS_DIR, "salt")):
        after_restore(EncryptionManager(ws, word)._files, written, same, kept)


def why_closed(why: str) -> str:
    """What did not open the files, in words: the passphrase, unless *why* names another cause."""
    return f"what is at hand ({why})" if why else "the passphrase at hand"


def names_of(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def closed_members(tar: tarfile.TarFile, sealed: list[tarfile.TarInfo], opener: Opener) -> list[str]:
    """The names of *sealed* that *opener* does not open. One member is in memory at a time."""
    from .encryption import _ENVELOPE_SIZE, _MAX_PAYLOAD_BYTES

    bad = []
    for member in sealed:
        handle = tar.extractfile(member) if member.size <= _MAX_PAYLOAD_BYTES + _ENVELOPE_SIZE else None
        if handle is None or not opener.opens(member.name, handle.read()):
            bad.append(member.name)
    return bad


def unopened(path: str) -> tuple[list[str], str]:
    """The sealed files of the archive *path* that its own keys and what is at hand do not open, and why. Empty with no passphrase."""
    if not (word := passphrase()):
        return [], ""
    with tarfile.open(path, "r:gz") as tar:
        members = read_members(tar, None)
        opener = Opener(members.keys, word)
        return closed_members(tar, members.sealed, opener), "; ".join(opener.unusable)


def not_held(workspace: str) -> list[str]:
    """The sealed files of *workspace* that no backup holds, since they are outside of its folders. State folders count as one."""
    out: list[str] = []
    for root, dirs, files in os.walk(workspace):
        above = os.path.relpath(root, workspace).replace(os.sep, "/")
        if above == ".":
            above = ""
            dirs[:] = [name for name in dirs if name not in (*BACKUP_DIRS, KEYS_DIR, ".git")]
        for name in sorted(files):
            rel = f"{above}/{name}".lstrip("/")
            shown = rel.split("/")[0] + "/" if rel.startswith(".mind-mem") and "/" in rel else rel
            if shown not in out and KEYS_DIR not in rel.split("/") and has_seal(os.path.join(root, name)):
                out.append(shown)
    return sorted(out)
