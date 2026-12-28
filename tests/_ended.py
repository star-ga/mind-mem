# Copyright 2026 STARGA, Inc.
"""Run a step in a process of its own that ends dead at the call of one function: nothing after that point happens."""

from __future__ import annotations

import os
import subprocess
import sys

ENDED = 7

_PROGRAM = """
import importlib, os, sys
module, _, name = sys.argv.pop(1).partition(":")
owner = importlib.import_module(module)
*path, last = name.split(".")
for part in path:
    owner = getattr(owner, part)
if last:
    setattr(owner, last, lambda *_args, **_kwargs: os._exit({ended}))
"""


def run_until(end: str, step: str, *args: str) -> None:
    """Run *step* (Python text, *args* in ``sys.argv[1:]``) until it calls *end*, a ``module:name`` or ``module:class.name``."""
    done = subprocess.run(
        [sys.executable, "-c", _PROGRAM.format(ended=ENDED) + step, end, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=dict(os.environ),
        timeout=120,
    )
    assert done.returncode == ENDED, f"the step did not reach {end} (exit {done.returncode}): {done.stderr[-3000:]}"
