# Copyright 2026 STARGA, Inc.
"""An erase plan made on a bare thread, where the plan's own frame is the bottom of the stack, ends with no error.

The door walk then finds no frame outside the scope modules. Each error of such a thread goes to
``sys.unraisablehook`` before the thread ends, so the test reads the hook after it saw the thread run and end:
no timing of the test runner's own report is involved. A thread that does fail is seen by the same hook.
"""

from __future__ import annotations

import _thread
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from mind_mem.derivation_closure import plan_delete
from mind_mem.init_workspace import init


def _errors_of_a_bare_thread(monkeypatch: pytest.MonkeyPatch, args: tuple[Any, ...]) -> list[type]:
    errors: list[type] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: errors.append(unraisable.exc_type))
    before = _thread._count()
    _thread.start_new_thread(plan_delete, args)  # plan_delete is the first and only frame of the new stack
    started, deadline = False, time.monotonic() + 60
    while not errors and time.monotonic() < deadline:  # the count rises only when the thread runs, so see it rise first
        count = _thread._count()
        started = started or count > before
        if started and count == before:
            break
        time.sleep(0.0005)
    assert errors or started, "the thread was not seen to run"
    return errors


def test_a_plan_on_a_bare_thread_ends_with_no_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    assert _errors_of_a_bare_thread(monkeypatch, (ws, ["D-20260101-911"])) == []


def test_a_failing_plan_on_a_bare_thread_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    assert _errors_of_a_bare_thread(monkeypatch, (ws, None)) == [TypeError]  # positive control of the hook
