# Copyright 2026 STARGA, Inc.
"""A summary worker that rewrites a shared transcript never shows other content.

``test_one_transcript_summarised_by_two_processes_is_written_once`` runs two
workers on ONE transcript path. Dedup in ``write_summary`` compares content
hashes, so the test only means "one transcript" while every state of the file
that a concurrent summariser can hash is the same content. A rewrite that
truncates, appends, writes other bytes first or replaces the file breaks that.

This test does not depend on which calls the worker makes. It probes the
transcript after EVERY write-side operation on it (an open for writing,
``os.open``, a write, a flush, a seek, a truncation, a close, a rename or a
replace onto it) and hashes it as a concurrent summary would. Every hash must
be the hash of the content the first worker left. The rewrite must also keep
the file itself: on Windows a replace fails while another process holds the
target open, as a concurrent summariser does when it hashes it. The first
worker runs in another process, so bytes that depend on the writer differ.
"""

from __future__ import annotations

import builtins
import io
import multiprocessing
import os
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest
from _write_workers import summary_worker

from mind_mem.init_workspace import init
from mind_mem.session_summarizer import file_hash

_FILE_WRITE_SIDE = frozenset({"write", "writelines", "flush", "seek", "truncate", "close"})
_FD_WRITE_SIDE = ("write", "pwrite", "writev", "ftruncate", "close")
_PATH_WRITE_SIDE = ("truncate",)
_ONTO_TARGET = ("replace", "rename")


class _Probed:
    """A file object open for writing on the transcript; probes after each write-side call."""

    def __init__(self, inner: Any, probe: Callable[[], None]) -> None:
        self._inner, self._probe = inner, probe

    def __enter__(self) -> _Probed:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Any:
        return iter(self._inner)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name not in _FILE_WRITE_SIDE:
            return attr

        def probed(*args: Any, **kwargs: Any) -> Any:
            result = attr(*args, **kwargs)
            self._probe()
            return result

        return probed


def _probe_write_side(monkeypatch: pytest.MonkeyPatch, target: str, probe: Callable[[], None]) -> None:
    """Call *probe* after every write-side operation on *target*, by path or by descriptor."""
    fds: set[int] = set()

    def ours(path: Any) -> bool:
        if isinstance(path, int):
            return path in fds
        return os.path.abspath(os.fsdecode(path)) == target

    def wrap(module: Any, name: str, hit: Callable[..., bool]) -> None:
        real = getattr(module, name, None)
        if real is None:
            return

        def spy(*args: Any, **kwargs: Any) -> Any:
            result = real(*args, **kwargs)
            if hit(*args, result=result):
                probe()
            return result

        monkeypatch.setattr(module, name, spy)

    def open_spy(real: Callable[..., Any]) -> Callable[..., Any]:
        def spy(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            handle = real(file, mode, *args, **kwargs)
            if not ours(file) or not any(c in mode for c in "wax+"):
                return handle
            probe()
            return _Probed(handle, probe)

        return spy

    def os_open_hit(path: Any, *_: Any, result: int) -> bool:
        if ours(path):
            fds.add(result)
        return ours(path)

    wrap(os, "open", os_open_hit)
    for name in _FD_WRITE_SIDE:
        wrap(os, name, lambda fd, *_, result: ours(fd))
    for name in _PATH_WRITE_SIDE:
        wrap(os, name, lambda path, *_, result: ours(path))
    for name in _ONTO_TARGET:
        wrap(os, name, lambda src, dst, *_, result: ours(dst))
    monkeypatch.setattr(builtins, "open", open_spy(builtins.open))
    monkeypatch.setattr(io, "open", open_spy(io.open))
    monkeypatch.setattr(os, "fdopen", open_spy(os.fdopen))


def _blocks(workspace: str) -> list[str]:
    folder = os.path.join(workspace, "summaries", "daily")
    text = "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in sorted(os.listdir(folder)))
    return re.findall(r"^\[SESS-\d{8}-\d{3}\]", text, re.M)


def test_every_state_of_a_rewritten_transcript_is_the_same_content(tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "ws")
    os.makedirs(os.path.join(workspace, "transcripts"))
    init(workspace)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        first = pool.submit(summary_worker, (workspace, "same", 1)).result()
    transcript = os.path.abspath(os.path.join(workspace, "transcripts", "t-same-0.jsonl"))
    before, identity = file_hash(transcript), (os.stat(transcript).st_dev, os.stat(transcript).st_ino)
    seen: list[str] = []
    with monkeypatch.context() as patch:
        _probe_write_side(patch, transcript, lambda: seen.append(file_hash(transcript)))
        second = summary_worker((workspace, "same", 1))
    assert seen, "the worker rewrote the transcript with no write-side operation this test can see"
    assert [h for h in seen if h != before] == [], ("a concurrent summary could hash other content", before, seen)
    assert (os.stat(transcript).st_dev, os.stat(transcript).st_ino) == identity, "the rewrite replaced the file"
    assert first[0] is not None and second == [None], (first, second)
    assert len(_blocks(workspace)) == 1
