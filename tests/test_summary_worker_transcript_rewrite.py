# Copyright 2026 STARGA, Inc.
"""A summary worker that rewrites a shared transcript never hides its content.

``test_one_transcript_summarised_by_two_processes_is_written_once`` runs two
workers on ONE transcript path. Dedup in ``write_summary`` compares content
hashes, so the test only means "one transcript" while a process that hashes
the file sees the same bytes as the other. A worker that truncates the file
when it rewrites it breaks that: a process that hashes in the window between
the truncation and the write hashes zero bytes, misses the dedup and writes a
second block. This test puts the other process's summary in that window on
purpose, so the interleaving does not depend on scheduler luck.
"""

from __future__ import annotations

import builtins
import os
import re
from collections.abc import Callable
from typing import Any

import pytest
from _write_workers import summary_worker

from mind_mem.init_workspace import init
from mind_mem.session_summarizer import write_summary

_MESSAGES = [
    {"role": "user", "content": "We decided to ship build same-0 on friday."},
    {"role": "assistant", "content": "OK, build same-0 ships friday; task: write notes same-0."},
    {"role": "user", "content": "Also decide the same-0 rollout plan."},
]


def _blocks(workspace: str) -> list[str]:
    folder = os.path.join(workspace, "summaries", "daily")
    text = "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in sorted(os.listdir(folder)))
    return re.findall(r"^\[SESS-\d{8}-\d{3}\]", text, re.M)


def _after_write_open(monkeypatch: pytest.MonkeyPatch, target: str, act: Callable[[], None]) -> list[int]:
    """Run *act* once, right after the first open of *target* for writing returns."""
    fired: list[int] = []

    def fire(path: Any, writing: bool) -> None:
        if writing and not fired and os.path.abspath(os.fsdecode(path)) == target:
            fired.append(1)
            act()

    real_open, real_os_open = builtins.open, os.open

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_open(file, mode, *args, **kwargs)
        fire(file, any(c in mode for c in "wax+"))
        return handle

    def spy_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_os_open(path, flags, *args, **kwargs)
        fire(path, bool(flags & (os.O_WRONLY | os.O_RDWR)))
        return fd

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    return fired


def test_summary_in_the_rewrite_window_still_dedups(tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "ws")
    os.makedirs(os.path.join(workspace, "transcripts"))
    init(workspace)
    first = summary_worker((workspace, "same", 1))
    transcript = os.path.abspath(os.path.join(workspace, "transcripts", "t-same-0.jsonl"))
    late: list[str | None] = []
    fired = _after_write_open(monkeypatch, transcript, lambda: late.append(write_summary(workspace, transcript, _MESSAGES)))
    second = summary_worker((workspace, "same", 1))
    monkeypatch.undo()
    assert fired == [1], "the rewrite never opened the transcript, so the window was not tested"
    assert first[0] is not None and second == [None] and late == [None], (first, second, late)
    assert len(_blocks(workspace)) == 1, "a summary taken while the worker rewrote the transcript missed the dedup"
