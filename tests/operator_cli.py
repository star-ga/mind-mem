# Copyright 2026 STARGA, Inc.
"""Helpers of the operator-reply tests: run an ``mm`` verb or the apply-engine entry in process; hold the apply lock."""

from __future__ import annotations

import contextlib
import io
import os
import runpy
import sys
import warnings
from collections.abc import Iterator
from typing import NamedTuple

from mind_mem import apply_state, mm_cli
from mind_mem.apply_engine import _get_workspace_lock_path
from mind_mem.mind_filelock import FileLock


class Run(NamedTuple):
    code: int
    out: str
    err: str


def _capture(call) -> Run:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = call()
        except SystemExit as exc:
            code = exc.code
    return Run(0 if code is None else int(code), out.getvalue(), err.getvalue())


def mm(*argv: str) -> Run:
    """``mm <argv>``: the exit status, stdout and stderr."""
    return _capture(lambda: mm_cli.main(list(argv)))


def engine(ws: str, proposal: str, *options: str) -> Run:
    """``python -m mind_mem.apply_engine <proposal> <ws> <options>`` in process: the exit status, stdout and stderr."""
    here, saved = os.getcwd(), sys.argv

    def call() -> int:
        sys.argv = ["apply_engine", proposal, ws, *options]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # the module is already imported
            runpy.run_module("mind_mem.apply_engine", run_name="__main__")
        return 0

    try:
        return _capture(call)
    finally:
        sys.argv = saved
        os.chdir(here)


@contextlib.contextmanager
def apply_lock_held(ws: str, monkeypatch) -> Iterator[None]:
    """Another process holds the workspace apply lock; the doors wait a moment, then refuse."""
    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 0.3)
    with FileLock(_get_workspace_lock_path(os.path.realpath(ws))):
        yield
