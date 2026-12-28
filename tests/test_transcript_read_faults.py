# Copyright 2026 STARGA, Inc.
"""The streamed transcript read under the faults a real file system gives it.

A transcript read must decode as ``open(path, "r", encoding="utf-8")`` does,
also when the file starts with a byte order mark. A read error in the middle
of the stream must reach the caller: never a partial message list, never a
silent skip in a corpus bootstrap or a CLI scan. The dedup digest must cover
exactly the first 65,536 bytes when the bytes arrive in short reads that cross
that edge at odd offsets, as a pipe or a file that grows during a scan gives.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
import random
import re
import struct
import sys
import threading
import time
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, session_summarizer, transcript_capture
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import _parse_lines, parse_transcript, read_transcript, scan_transcript

_BOM = b"\xef\xbb\xbf"
_LIMIT = 65536


def _line(text: str) -> bytes:
    return json.dumps({"role": "user", "content": text}).encode() + b"\n"


def _big_transcript() -> bytes:
    """About 90 KB: five lines before byte 65,536, three after, and a line that crosses it."""
    data = b"".join(_line(f"We decided to ship part {k}. " + "w" * 12_000) for k in range(8))
    assert len(data) > _LIMIT + 20_000
    return data


def _digest(data: bytes) -> str:
    return hashlib.sha256(data[:_LIMIT]).hexdigest()[:16]


def _main_decoding(path: str) -> list[dict]:
    """The decoding of main: a text-mode open in UTF-8."""
    with open(path, "r", encoding="utf-8") as handle:
        return _parse_lines(handle, path)


class _ScriptedRaw(io.RawIOBase):
    """A raw file whose reads return the sizes of *prefix*, then of *cycle* in turn, and raise at read *fail_at*."""

    def __init__(self, data: bytes, prefix: list[int], cycle: list[int], fail_at: int = 0) -> None:
        super().__init__()
        self._data, self._sizes, self._cycle, self._fail_at = data, prefix, cycle, fail_at
        self._pos = self.calls = 0
        self.ends: list[int] = []

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self.calls += 1
        if self.calls == self._fail_at:
            raise OSError(errno.EIO, "injected read error")
        k = self.calls - 1
        want = self._sizes[k] if k < len(self._sizes) else self._cycle[(k - len(self._sizes)) % len(self._cycle)]
        size = min(len(buffer), want, len(self._data) - self._pos)
        memoryview(buffer)[:size] = self._data[self._pos : self._pos + size]
        self._pos += size
        self.ends.append(self._pos)
        return size


@pytest.fixture
def scripted(monkeypatch):
    """Make the next transcript reads use a ``_ScriptedRaw``; returns the list of raw files made."""
    made: list[_ScriptedRaw] = []
    plan: dict[str, Any] = {}

    def fake_open(path: Any, mode: str = "r", buffering: int = -1, **kwargs: Any) -> Any:
        assert mode == "rb" and buffering == 0, (mode, buffering)
        with open(path, "rb") as handle:  # the test's own read, outside the module
            raw = _ScriptedRaw(handle.read(), plan["prefix"], plan["cycle"], plan["fail_at"])
        made.append(raw)
        return raw

    def arm(prefix: list[int], cycle: list[int], fail_at: int = 0) -> list[_ScriptedRaw]:
        plan.update(prefix=prefix, cycle=cycle, fail_at=fail_at)
        monkeypatch.setattr(transcript_capture, "open", fake_open, raising=False)
        return made

    return arm


def _write(folder: Any, name: str, data: bytes) -> str:
    path = str(folder / name)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


# -- decoding: the byte order mark --------------------------------------------------------------


@pytest.mark.parametrize("tail", [_line("second") + _line("third"), b"\r\n".join([_line("a").strip(), _line("b").strip()])])
def test_a_byte_order_mark_decodes_as_main_does(tail, tmp_path) -> None:
    """Main keeps U+FEFF in the first line, so that line is not JSON: one message fewer, never more."""
    path = _write(tmp_path, "bom.jsonl", _BOM + _line("first") + tail)
    want = _main_decoding(path)
    assert len(want) == len(tail.splitlines()), "the positive control: main drops the first line"
    assert read_transcript(path)[0] == parse_transcript(path) == want
    assert len(read_transcript(path)[0]) == len(want)


def test_a_byte_order_mark_inside_a_line_is_text(tmp_path) -> None:
    path = _write(tmp_path, "mid.jsonl", _line("first") + _line("x ﻿ y"))
    assert read_transcript(path)[0] == _main_decoding(path)
    assert read_transcript(path)[0][1]["content"] == "x ﻿ y"


# -- read errors propagate ---------------------------------------------------------------------


@pytest.mark.parametrize("fail_at", [1, 2, 5, 9, 12])
def test_a_read_error_in_the_stream_reaches_the_caller(fail_at, scripted, tmp_path) -> None:
    """Read 2 is inside the first 64 KB, read 9 crosses it and read 12 is after it."""
    path = _write(tmp_path, "t.jsonl", _big_transcript())
    made = scripted([], [8192], fail_at)
    with pytest.raises(OSError) as caught:
        read_transcript(path)
    assert caught.value.errno == errno.EIO
    assert made[-1].calls == fail_at, "the positive control: the error came from the injected read"
    with pytest.raises(OSError):
        parse_transcript(path)
    with pytest.raises(OSError):
        scan_transcript(path)
    with pytest.raises(OSError):
        session_summarizer.file_hash(path)


@pytest.mark.parametrize("at", [10, _LIMIT - 1, _LIMIT, 200_000])
def test_the_fallback_digest_checks_utf8_like_the_one_read(at, tmp_path) -> None:
    """``file_hash`` decodes the whole file as ``read_transcript`` does: invalid UTF-8 anywhere raises."""
    data = bytearray(_big_transcript() + _big_transcript() + _big_transcript())
    assert len(data) > 200_000
    data[at] = 0xFF
    path = _write(tmp_path, "t.jsonl", bytes(data))
    for read in (lambda: read_transcript(path), lambda: session_summarizer.file_hash(path)):
        with pytest.raises(UnicodeDecodeError):
            read()
    data[at] = ord("w")
    path = _write(tmp_path, "t.jsonl", bytes(data))
    assert session_summarizer.file_hash(path) == _digest(bytes(data)), "the positive control: valid bytes hash"


def test_a_read_error_after_a_short_read_reaches_the_caller(scripted, tmp_path) -> None:
    path = _write(tmp_path, "t.jsonl", _big_transcript())
    scripted([8192] * 7 + [7656], [8192], fail_at=10)
    with pytest.raises(OSError):
        read_transcript(path)


# -- short reads across byte 65,536 ------------------------------------------------------------

#: (first read sizes, then the sizes cycled). A read never returns more than the 8 KB buffer it fills.
_SCHEDULES: dict[str, tuple[list[int], list[int]]] = {
    "pause-at-65000": ([8192] * 7 + [7656], [8192]),
    "one-short-of-the-edge": ([8192] * 7 + [8191], [8192]),
    "one-past-the-edge": ([1], [8192]),
    "odd-sizes": ([], [7, 13, 8191, 4099, 1]),
    "two-bytes-from-an-odd-offset": ([1], [2]),
    "random": ([], random.Random(20261213).choices(range(1, 8193), k=97)),
}


#: The readers that give a digest: the one read, and the summary fallback when no digest is given.
_DIGESTS: dict[str, Any] = {
    "read_transcript": lambda ws, path: read_transcript(path)[1],
    "file_hash": lambda ws, path: session_summarizer.file_hash(path),
    "write_summary-no-hash": lambda ws, path: _no_hash_summary(ws, path),
}


def _no_hash_summary(workspace: str, path: str) -> str:
    """The TranscriptHash that ``write_summary`` with no digest prints in a dry run."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert session_summarizer.write_summary(workspace, path, [{"role": "user", "content": "We decided it."}] * 3, dry_run=True)
    found = re.search(r"^TranscriptHash: (\w+)$", out.getvalue(), re.M)
    assert found is not None, out.getvalue()
    return found.group(1)


@pytest.mark.parametrize("reader", sorted(_DIGESTS))
@pytest.mark.parametrize("name", sorted(_SCHEDULES))
def test_short_reads_across_the_edge_hash_exactly_the_first_64_kb(name, reader, scripted, tmp_path) -> None:
    data = _big_transcript()
    path = _write(tmp_path, "t.jsonl", data)
    made = scripted(*_SCHEDULES[name])
    digest = _DIGESTS[reader](str(tmp_path / "ws"), path)
    assert len(made) == 1, "the positive control: the reader took its bytes from the scripted open"
    ends = [0, *made[-1].ends]
    assert any(a < _LIMIT < b for a, b in zip(ends, ends[1:])), "the positive control: one read crosses byte 65,536"
    assert digest == _digest(data)
    assert read_transcript(path)[0] == _main_decoding(path) and len(_main_decoding(path)) == 8


def _drain(fd: int, deadline: float, fcntl: Any, termios: Any) -> None:
    """Wait until the reader has taken every byte in the pipe, so that the next write starts a new read."""
    while time.monotonic() < deadline:
        left = struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\0\0\0\0"))[0]
        if left == 0:
            return
        time.sleep(0.005)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
@pytest.mark.parametrize("reader", sorted(_DIGESTS))
def test_a_pipe_that_pauses_before_byte_65536_gives_the_64_kb_digest(reader, tmp_path) -> None:
    fcntl, termios = pytest.importorskip("fcntl"), pytest.importorskip("termios")  # POSIX only: Windows has neither
    data = _big_transcript()
    fifo = str(tmp_path / "live.jsonl")
    os.mkfifo(fifo)
    pieces = [data[:65_000], data[65_000:65_001], data[65_001:]]

    def writer() -> None:
        fd = os.open(fifo, os.O_WRONLY)
        try:
            for piece in pieces:
                os.write(fd, piece)
                _drain(fd, time.monotonic() + 5, fcntl, termios)
        finally:
            os.close(fd)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        digest = _DIGESTS[reader](str(tmp_path / "ws"), fifo)
    finally:
        thread.join(10)
    assert not thread.is_alive(), "the positive control: the reader took every byte of the pipe"
    assert digest == _digest(data)


# -- callers never skip a transcript they cannot read -------------------------------------------


def _bootstrap(tmp_path, monkeypatch, transcripts: list[str], out: io.StringIO | None = None) -> tuple[int, int, int, int]:
    workspace = str(tmp_path / "ws")
    init(workspace)
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: list(transcripts))
    return bootstrap_corpus._phase_transcripts(
        workspace, dry_run=False, max_transcripts=0, today="2026-01-01", entity_text=[], out=out or io.StringIO()
    )


def test_the_bootstrap_counts_a_good_transcript(tmp_path, monkeypatch) -> None:
    """The positive control for the two tests below: the same corpus without the fault is mined."""
    good = _write(tmp_path, "good.jsonl", _big_transcript())
    assert _bootstrap(tmp_path, monkeypatch, [good])[0] == 1


@pytest.mark.parametrize("bad", [b"\xff\n", _line("ok") + b'{"content":"bad \xfe"}\n', _big_transcript() + b"\xc3\n"])
def test_the_bootstrap_raises_on_invalid_utf8(bad, tmp_path, monkeypatch) -> None:
    good = _write(tmp_path, "good.jsonl", _big_transcript())
    path = _write(tmp_path, "bad.jsonl", bad)
    with pytest.raises(UnicodeDecodeError):
        _bootstrap(tmp_path, monkeypatch, [good, path])


@pytest.mark.parametrize("fail_at", [1, 3, 10])
def test_the_bootstrap_raises_on_a_read_error(fail_at, scripted, tmp_path, monkeypatch) -> None:
    path = _write(tmp_path, "t.jsonl", _big_transcript())
    scripted([], [8192], fail_at)
    with pytest.raises(OSError) as caught:
        _bootstrap(tmp_path, monkeypatch, [path])
    assert caught.value.errno == errno.EIO


def test_the_bootstrap_names_a_transcript_that_is_gone_since_the_listing(tmp_path, monkeypatch) -> None:
    gone, good, out = str(tmp_path / "gone.jsonl"), _write(tmp_path, "good.jsonl", _big_transcript()), io.StringIO()
    alone = _bootstrap(tmp_path / "a", monkeypatch, [good])
    assert _bootstrap(tmp_path / "b", monkeypatch, [gone, good], out)[1:] == alone[1:]
    assert f"Gone since it was listed: {gone}" in out.getvalue()


@pytest.mark.parametrize("module", [session_summarizer, transcript_capture])
def test_a_cli_scan_raises_on_invalid_utf8(module, tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    path = _write(tmp_path, "bad.jsonl", _line("We decided to ship it.") + b"\xff\n")
    monkeypatch.setattr(sys, "argv", ["prog", workspace, "--transcript", path])
    with pytest.raises(UnicodeDecodeError):
        module.main()


def test_a_summary_rejects_a_hash_that_is_not_a_digest(tmp_path) -> None:
    """An empty or malformed transcript hash is an error, never a silent second read of the file."""
    workspace = str(tmp_path / "ws")
    init(workspace)
    path = _write(tmp_path, "t.jsonl", b"".join(_line(f"We decided to ship V{k}.") for k in range(4)))
    messages, digest = read_transcript(path)
    for bad in ("", "abc", digest.upper(), digest + "0"):
        with pytest.raises(ValueError):
            session_summarizer.write_summary(workspace, path, messages, transcript_hash=bad)
    assert session_summarizer.write_summary(workspace, path, messages, transcript_hash=digest)
