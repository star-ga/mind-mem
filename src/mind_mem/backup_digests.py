# Copyright 2026 STARGA, Inc.
"""The digest of each file of a backup archive, written with the archive and checked before a restore writes anything.

:class:`DigestingTar` hashes the same bytes that it stores, so a file that is
written during the backup cannot differ from its digest. The list is the last
member, :data:`DIGESTS`, under the prefix of the ledger copies: an older
release skips it. :func:`check_digests` refuses an archive with a corpus file
that differs, is not listed, or is gone.

The list is inside the archive, so it finds damage and an edit of a file. It
does not find an archive that was built again with a new list: compare the
sha256 of the archive with one that you keep in another place for that.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
from collections.abc import Collection
from typing import Any

from .archive_members import DIGESTS, ArchiveRefused, Members, normal_name
from .corpus_registry import BACKUP_DIRS

VERIFIED, ABSENT = "verified", "absent"
_MAX_LIST = 64 * 1024 * 1024
_CHUNK = 1024 * 1024
_MAX_NAMED = 5


class _HashedRead:
    def __init__(self, source: Any) -> None:
        self._source, self.sha256 = source, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = bytes(self._source.read(size))
        self.sha256.update(data)
        return data


class DigestingTar(tarfile.TarFile):
    """A tar file for writing that keeps the sha256 of each regular member."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.digests: dict[str, str] = {}
        super().__init__(*args, **kwargs)

    def addfile(self, tarinfo: tarfile.TarInfo, fileobj: Any = None) -> None:
        if not tarinfo.isreg():
            super().addfile(tarinfo, fileobj)
            return
        hashed = _HashedRead(fileobj if fileobj is not None else io.BytesIO())
        super().addfile(tarinfo, hashed)
        self.digests[tarinfo.name] = hashed.sha256.hexdigest()

    def write_digests(self) -> None:
        """The last member: the digest of every member before it. An archive with no file gets none."""
        if not self.digests:
            return
        data = (json.dumps({"format": 1, "sha256": self.digests}, sort_keys=True, indent=1) + "\n").encode("ascii")
        info = tarfile.TarInfo(DIGESTS)
        info.size, info.mode, info.mtime = len(data), 0o600, int(time.time())
        super().addfile(info, io.BytesIO(data))


def check_digests(tar: tarfile.TarFile, members: Members, closed: Collection[str]) -> str:
    """:data:`VERIFIED`, or :data:`ABSENT` for an archive with no list (an older release wrote it). Reads only.

    It checks what a restore writes: the files of *members* but those in *closed*, which stay in the archive because
    nothing opens them. A corpus file that is on the list and no longer in the archive is refused too.

    Raises:
        ArchiveRefused: a file of the archive is not the one that the backup wrote.
    """
    if members.digest_list is None:
        return ABSENT
    listed = _listed(tar, members.digest_list)
    files = {normal_name(name) or name: digest for name, digest in listed.items()}
    written = [info for info in members.write if info.isfile() and info.name not in closed]
    wrong = {info.name for info in written if files.get(info.name) != _sha256(tar, info)}
    there = {info.name for info in members.write}
    corpus = {name for name in files if name.endswith(".md") and name.split("/")[0] in BACKUP_DIRS}
    # A file that the restore reports and does not write counts as there, with the text that the backup wrote.
    there |= {info.name for info in members.not_written if info.name in corpus and files[info.name] == _sha256(tar, info)}
    wrong |= corpus - there
    if wrong:
        names = sorted(wrong)
        named = ", ".join(names[:_MAX_NAMED]) + (f" and {len(names) - _MAX_NAMED} more" if len(names) > _MAX_NAMED else "")
        raise ArchiveRefused(f"{len(names)} file(s) of the archive are not what the backup wrote: {named}. Nothing was written")
    return VERIFIED


def _listed(tar: tarfile.TarFile, info: tarfile.TarInfo) -> dict[str, str]:
    said: Any = None
    if info.isfile() and info.size <= _MAX_LIST and (handle := tar.extractfile(info)) is not None:
        try:
            said = json.loads(handle.read())
        except ValueError:
            said = None
    digests = said.get("sha256") if isinstance(said, dict) else None
    if not isinstance(digests, dict):
        raise ArchiveRefused(f"the archive has a list of digests ({DIGESTS}) that cannot be read. Nothing was written")
    return {str(name): str(digest) for name, digest in digests.items()}


def _sha256(tar: tarfile.TarFile, info: tarfile.TarInfo) -> str:
    digest, handle = hashlib.sha256(), tar.extractfile(info)
    while handle is not None and (chunk := handle.read(_CHUNK)):
        digest.update(chunk)
    return digest.hexdigest()
