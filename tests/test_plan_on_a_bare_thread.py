# Copyright 2026 STARGA, Inc.
"""An erase plan made on a bare thread, where the plan's own frame is the bottom of the stack, ends with no error.

The door walk then finds no frame outside the scope modules. Each error of such a thread goes to
``sys.unraisablehook`` before the thread ends, so the test reads the hook after it saw the thread start (its
covers are read) and end: no timing of the test runner's own report is involved. A thread that does fail is seen by the same hook.
"""

from __future__ import annotations

import _thread
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import plan_delete
from mind_mem.init_workspace import init


def _errors_of_a_bare_thread(monkeypatch: pytest.MonkeyPatch, workspace: str, fail: bool) -> list[type]:
    """The error types the thread of one plan reports; the thread is seen to start (its covers are read) and to end."""
    errors: list[type] = []

    def hook(unraisable: Any) -> None:
        if "thread started by" in str(unraisable.err_msg):  # this thread's own error, not another object's finalizer
            errors.append(unraisable.exc_type)

    monkeypatch.setattr(sys, "unraisablehook", hook)
    started = threading.Event()

    def covers() -> Iterator[str]:
        started.set()  # read inside plan_delete, after the thread counted itself
        if fail:
            raise TypeError("a covers source that fails")
        yield "D-20260101-911"

    before = _thread._count()
    _thread.start_new_thread(plan_delete, (workspace, covers()))  # plan_delete is the first and only frame of the new stack
    assert started.wait(60), "the thread did not start"
    deadline = time.monotonic() + 60
    while _thread._count() > before and time.monotonic() < deadline:  # the error hook runs before the count goes down
        time.sleep(0.001)
    assert _thread._count() == before, "the thread did not end"
    return errors


def test_a_plan_on_a_bare_thread_ends_with_no_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    assert _errors_of_a_bare_thread(monkeypatch, ws, fail=False) == []


def test_a_failing_plan_on_a_bare_thread_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    assert _errors_of_a_bare_thread(monkeypatch, ws, fail=True) == [TypeError]  # positive control of the hook
