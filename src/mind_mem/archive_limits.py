# Copyright 2026 STARGA, Inc.
"""How large an archive may be before a restore reads on: each length in it is checked before it drives memory or disk use.

The limits grow with the size of the file, so an archive that holds real text passes at any size, and a small file never
expands into a full disk. The free space of the disk is the last limit.
"""

from __future__ import annotations

import os
import shutil
import tarfile
from collections.abc import Iterable
from typing import BinaryIO

from .archive_members import ArchiveRefused

__all__ = ["BoundedMember", "check_free_space", "open_archive"]

#: What each archive may hold: bytes and members.
_BYTES, _MEMBERS = 1 << 30, 200_000
#: What it may hold more for each byte of the file. Text and database pages pack to a tenth, and a member takes some 100 bytes.
_RATIO, _PACKED_MEMBER = 100, 32
#: A long name or a set of extended attributes. ``tarfile`` reads one into memory as a whole.
_HEADER = 1 << 20
_HEADER_TYPES = (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK)


class BoundedMember(tarfile.TarInfo):
    """A member whose header is read only up to a limit. A sparse one is refused: its header has no limit, and a backup writes none."""

    def _proc_member(self, archive: tarfile.TarFile) -> tarfile.TarInfo:
        if self.type in _HEADER_TYPES and self.size > _HEADER:
            raise ArchiveRefused(f"the archive holds a header of {self.size} bytes")
        return super()._proc_member(archive)  # type: ignore[misc,no-any-return]

    def _refuse_sparse(self, *_read: object) -> tarfile.TarInfo:
        raise ArchiveRefused("the archive holds a sparse file, which no backup writes: pack it again without that option")

    _proc_sparse = _proc_gnusparse_00 = _proc_gnusparse_01 = _proc_gnusparse_10 = _refuse_sparse


def open_archive(handle: BinaryIO) -> tarfile.TarFile:
    """Open the gzip archive *handle* and read its list of members. Each size counts before the bytes behind it are read.

    Raises:
        ArchiveRefused: it holds more than its size allows.
        tarfile.TarError: it is no such archive.
    """
    packed = os.fstat(handle.fileno()).st_size
    most_bytes, most_members = _BYTES + _RATIO * packed, _MEMBERS + packed // _PACKED_MEMBER
    archive = tarfile.open(fileobj=handle, mode="r:gz", tarinfo=BoundedMember)
    try:
        total = 0
        for count, member in enumerate(archive, 1):
            total += max(member.size, 0)
            if total > most_bytes:
                raise ArchiveRefused(f"the archive is {packed} bytes and expands to more than {most_bytes}")
            if count > most_members:
                raise ArchiveRefused(f"the archive is {packed} bytes and holds more than {most_members} members")
    except BaseException:
        archive.close()
        raise
    return archive


def check_free_space(ws: str, members: Iterable[tarfile.TarInfo], force: bool) -> None:
    """Refuse when the files that a restore into *ws* writes do not fit on its disk."""
    where = ws
    while not os.path.isdir(where) and os.path.dirname(where) != where:
        where = os.path.dirname(where)
    needed = sum(m.size for m in members if m.isfile() and (force or not os.path.exists(os.path.join(ws, m.name))))
    if needed > (free := shutil.disk_usage(where).free):
        raise ArchiveRefused(f"the restore writes {needed} bytes and the disk of the workspace has {free} free")
