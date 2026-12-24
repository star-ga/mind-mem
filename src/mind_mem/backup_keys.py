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

from .archive_members import MANIFEST, ArchiveRefused, Keys, read_members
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
        if name == "salt" and os.path.isdir(path):
            raise ArchiveRefused(f"{KEYS_DIR}/salt of {folder!r} is a folder, and the salt is a file: move that folder away and try again")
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
        self._derived: dict[tuple[str, str], bytes | None] = {}
        self._ciphers: dict[str, Any] = {}
        #: The folders whose keys opened something.
        self.used: set[str] = set()
        #: Why a key folder opens nothing, in words.
        self.unusable: list[str] = []

    def _key(self, folder: str, name: str) -> bytes | None:
        """The key of the passphrase and the salt file *name* of *folder*: one derivation for the whole archive."""
        from . import encryption

        if (folder, name) not in self._derived:
            salt, key = self._keys[folder].get(name), None
            if salt is not None and len(salt) != encryption._SALT_SIZE:
                self._cannot(f"the {name} file is {len(salt)} bytes, not {encryption._SALT_SIZE}: it is damaged")
            elif salt is not None and len(self._passphrase) < 8:
                self._cannot("the passphrase must have at least 8 characters")
            elif salt is not None:
                key = encryption._pbkdf2(self._passphrase, salt)
            self._derived[folder, name] = key
        return self._derived[folder, name]

    def _cannot(self, why: str) -> None:
        if why not in self.unusable:
            self.unusable.append(why)

    def _key_in(self, folder: str, data: bytes) -> bytes | None:
        """The key of *folder* that opens the record *data* of the passphrase mode: its MAC decides, and no text is made."""
        from .encryption import _MAC_SIZE, _MAGIC, _NONCE_SIZE

        if len(data) < len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE:
            return None
        body, mac = memoryview(data)[len(_MAGIC) : -_MAC_SIZE], data[-_MAC_SIZE:]
        for name in ("salt", "salt.previous", "salt.next"):  # the others while a rotation stands between two files
            key = self._key(folder, name)
            mac_key = None if key is None else hmac.new(key, b"authenticate", hashlib.sha256).digest()
            if mac_key is not None and hmac.compare_digest(mac, hmac.new(mac_key, body, hashlib.sha256).digest()):
                return key
        return None

    def _text_in(self, folder: str, data: bytes) -> bytes | None:
        """What *data* holds, opened with the keys of *folder*; ``None`` when they do not open it."""
        from .encryption import _MAC_SIZE, _MAGIC, _MAGIC_KMS, _NONCE_SIZE, _keystream, _xor_bytes

        if data[: len(_MAGIC_KMS)] == _MAGIC_KMS:
            return self._service_text(folder, data)
        if (key := self._key_in(folder, data)) is None:
            return None
        start = len(_MAGIC) + _NONCE_SIZE
        body = data[start:-_MAC_SIZE]
        return _xor_bytes(body, _keystream(hmac.new(key, b"encrypt", hashlib.sha256).digest(), data[len(_MAGIC) : start], len(body)))

    def _opens_in(self, folder: str, data: bytes) -> bool:
        from .encryption import _MAGIC_KMS

        if data[: len(_MAGIC_KMS)] == _MAGIC_KMS:
            return self._service_text(folder, data) is not None
        return self._key_in(folder, data) is not None

    def _service_text(self, folder: str, data: bytes) -> bytes | None:
        """A record of the key service mode: its own header says so, never the configuration of this process."""
        if folder not in self._ciphers:
            try:
                self._ciphers[folder] = cipher_of(self._keys[folder])
            except KeyServiceProblem as exc:
                self._cannot(str(exc))
                self._ciphers[folder] = None
        try:
            return None if self._ciphers[folder] is None else bytes(self._ciphers[folder].open(data))
        except ValueError:
            return None

    def _folder_of(self, name: str, data: bytes) -> str | None:
        """The folder above the file *name* whose keys open *data*, the outermost first: that one is the workspace's."""
        folders, folder = [""], ""
        for part in name.split("/")[:-1]:
            folder = f"{folder}/{part}".lstrip("/")
            folders.append(folder)
        for folder in folders:
            if folder in self._keys and self._opens_in(folder, data):
                self.used.add(folder)
                return folder
        return None

    def opens(self, name: str, data: bytes) -> bool:
        """True when a key folder above the file *name* opens *data*."""
        return self._folder_of(name, data) is not None

    def opened(self, name: str, data: bytes) -> bytes | None:
        """The plain bytes of the member *name*: *data* itself when it is not sealed, ``None`` when no key opens it."""
        from .encryption import has_magic

        if not has_magic(data[:6]):
            return data
        folder = self._folder_of(name, data)
        return None if folder is None else self._text_in(folder, data)


def passphrase() -> str:
    from .block_store_encrypted import _passphrase as at_hand

    return at_hand() or ""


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
