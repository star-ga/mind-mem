# Copyright 2026 STARGA, Inc.
"""A read hook on the transcript reader: it records the bytes of the one read and changes the file.

The hook replaces ``open`` where ``mind_mem.transcript_capture`` looks it up.
An open of the transcript returns a raw file whose reads go through the hook,
whichever interface the caller uses. The hook keeps every byte that passes,
and at one point of the read (the open, the first chunk, or the end of the
file) it renames a new file over the path, rewrites the file in place, appends
to it, truncates it or unlinks it. A correct reader returns what the reference
gives for the recorded bytes, whatever the file holds after the hook ran.
"""

from __future__ import annotations

import builtins
import errno
import io
import os
import sys
from typing import Any

import pytest

from mind_mem import transcript_capture

_POSIX_MODES = (
    "rename@open",
    "rename@first",
    "rename@eof",
    "rewrite@open",
    "rewrite@first",
    "rewrite@eof",
    "append@first",
    "append@eof",
    "unlink@open",
    "truncate@first",
)
#: A rename or an unlink over an open file fails on Windows, and an in-place
#: rewrite there is not proved: those hosts run the append mode only.
MODES: tuple[str | None, ...] = (None, None) + (("append@first", "append@eof") if sys.platform == "win32" else _POSIX_MODES)


class ReadHook:
    """Records the bytes of every read of *path* and changes the file once, at *mode*."""

    def __init__(self, path: str, mode: str | None, replacement: bytes, fail_after: int | None = None) -> None:
        self.path = os.path.abspath(path)
        self.mode = mode
        self.replacement = replacement
        self.fail_after = fail_after  # a read raises EIO once this many bytes have passed
        self.opens = 0
        self.passed = 0
        self.chunks: list[bytes] = []
        self.changed = False

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(transcript_capture, "open", self._open, raising=False)

    @property
    def recorded(self) -> bytes:
        return b"".join(self.chunks)

    def _open(self, file: Any, mode: str = "r", buffering: int = -1, encoding: Any = None, errors: Any = None, newline: Any = None) -> Any:
        if isinstance(file, int) or os.path.abspath(os.fsdecode(file)) != self.path:
            return builtins.open(file, mode, buffering, encoding, errors, newline)
        self.opens += 1
        raw = _Recording(file, self)
        self.at("open")
        if "b" not in mode:
            return io.TextIOWrapper(io.BufferedReader(raw), encoding=encoding, errors=errors, newline=newline)
        return raw if buffering == 0 else io.BufferedReader(raw)

    def whole_read(self, original: bytes) -> bytes:
        """The bytes a whole forward read of the one open returns, when the file held *original* at the open.

        It follows from the mode and the size of the first chunk alone, so a read
        that stops early, or reads other bytes, differs from it.
        """
        if self.mode is None or not self.changed:
            return original
        kind, point = self.mode.split("@")
        first = len(self.chunks[0]) if self.chunks else 0
        if kind == "rewrite" and point == "open":
            return self.replacement
        if kind == "rewrite" and point == "first":
            return original[:first] + self.replacement[first:]
        if kind == "append" and point == "first":
            return original + self.replacement
        if kind == "truncate":
            return original[:first]
        return original  # a rename, an unlink or a change at the end: the open file keeps its bytes

    def at(self, when: str) -> None:
        """Change the file if *when* is the point the mode names; once per hook."""
        if self.mode is None or self.changed:
            return
        kind, point = self.mode.split("@")
        if point != when:
            return
        self.changed = True
        if kind == "rename":
            swap = self.path + ".swap"
            with builtins.open(swap, "wb") as handle:
                handle.write(self.replacement)
            os.replace(swap, self.path)
        elif kind == "rewrite":
            with builtins.open(self.path, "r+b") as handle:
                handle.truncate(0)
                handle.write(self.replacement)
        elif kind == "append":
            with builtins.open(self.path, "ab") as handle:
                handle.write(self.replacement)
        elif kind == "unlink":
            os.unlink(self.path)
        else:
            os.truncate(self.path, 0)


class _Recording(io.FileIO):
    """A raw file whose every read passes through the hook."""

    def __init__(self, path: Any, hook: ReadHook) -> None:
        super().__init__(path, "rb")
        self._hook = hook

    def readinto(self, buffer: Any) -> int:
        hook = self._hook
        if hook.fail_after is not None and hook.passed >= hook.fail_after:
            raise OSError(errno.EIO, "Input/output error")
        n = super().readinto(buffer) or 0
        hook.passed += n
        hook.chunks.append(bytes(memoryview(buffer)[:n]))
        hook.at("first" if n else "eof")
        return n

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            return self.readall()
        buffer = bytearray(size)
        return bytes(buffer[: self.readinto(buffer)])

    def readall(self) -> bytes:
        out = bytearray()
        while chunk := self.read(io.DEFAULT_BUFFER_SIZE):
            out += chunk
        return bytes(out)
