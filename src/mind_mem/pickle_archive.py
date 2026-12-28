# Copyright 2026 STARGA, Inc.
"""The form of a file that holds pickle streams, before one of its streams is read (:mod:`mind_mem.pickle_scan`).

A zip archive is found from its end: the end record names the directory, and the directory names the members. Python reads the
directory that stands right before the end record, whatever offset the record gives. Another reader takes the offset. So the
check asks that both are one: the directory starts at the offset of the end record and ends where the end records start, and
nothing stands behind them.
"""

from __future__ import annotations

import struct
import tarfile
from pathlib import Path

__all__ = ["UnreadablePickle", "check_directory", "refuse_tar"]

_END, _END64, _LOCATOR = struct.Struct("<4s4H2LH"), struct.Struct("<4sQ2H2L4Q"), struct.Struct("<4sLQL")
_TWO = "its directory is not where its end record says, so two readers can find two archives in it"


class UnreadablePickle(ValueError):
    """The stream, or the file around it, does not parse to its end in one way only."""


def refuse_tar(path: Path) -> None:
    """Refuse a file that opens as a tar archive: the oldest form of a torch file, which a loader tries before the stream.

    Raises:
        UnreadablePickle: it is one.
    """
    try:
        with tarfile.open(path, "r:"):
            pass
    except (tarfile.TarError, EOFError):
        return
    raise UnreadablePickle("it is a tar archive, and its streams are not read")


def check_directory(path: Path) -> None:
    """Look at the end records of the zip archive *path*.

    Raises:
        UnreadablePickle: the directory is not at the offset of the end record, or something stands behind that record.
    """
    size = path.stat().st_size
    if size < _END.size:
        raise UnreadablePickle("the archive has no end record")
    with open(path, "rb") as handle:
        at = size - _END.size
        handle.seek(at)
        mark, disk, first, here, count, length, offset, comment = _END.unpack(handle.read(_END.size))
        if mark != b"PK\x05\x06" or comment or disk or first or here != count:
            raise UnreadablePickle("the archive does not end with one plain end record")
        if at >= _LOCATOR.size + _END64.size:
            handle.seek(at - _LOCATOR.size)
            sign, _disk, where, _disks = _LOCATOR.unpack(handle.read(_LOCATOR.size))
            if sign == b"PK\x06\x07":
                at -= _LOCATOR.size + _END64.size
                handle.seek(at)
                large = _END64.unpack(handle.read(_END64.size))
                if large[0] != b"PK\x06\x06" or where != at:
                    raise UnreadablePickle(_TWO)
                short, (count, length, offset) = (count, length, offset), large[7:10]
                if any(small not in (whole, full) for small, whole, full in zip(short, large[7:10], (0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF))):
                    raise UnreadablePickle(_TWO)
        if offset + length != at:
            raise UnreadablePickle(_TWO)
