# Copyright 2026 STARGA, Inc.
"""The crash fault of the property suite (approval note N9): the apply dies at a fault point, a replay worker settles it.

The apply runs in a child process (``crash_child.py``) that ends with
``os._exit`` at the point the seed picks. Door workers then write in the
crash window, and ``mm wal-replay`` runs in a new process (the replay
worker). Its reply names each record the undo kept, and the history gets
the outcome: ``committed`` after the proposal's ``applied`` line, else ``undone``.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS = {
    "markdown": ("after_journal", "after_stamp", "after_replace", "between_ops", "post_checks", "after_status", "undo_file"),
    "postgres": ("after_row_write", "between_ops", "post_checks", "after_status", "undo_file"),
}
_KEPT = re.compile(r"kept, because another writer wrote them: ([^;]+)")


def _env() -> dict[str, str]:
    tests = os.path.dirname(HERE)
    return {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(os.path.dirname(tests), "src"), tests]), "MIND_MEM_SCOPE": "admin"}


def crash_apply(ws: str, pid: str, rng: random.Random, postgres: bool, doors: Callable[[str], None]) -> dict[str, Any]:
    """Crash the apply of *pid* at a seeded point, let *doors* write, replay; returns the apply's history event fields."""
    point = rng.choice(POINTS["postgres" if postgres else "markdown"])
    child = os.path.join(HERE, "crash_child.py")
    mode = "undo" if point == "undo_file" else "apply"
    run = {"env": _env(), "capture_output": True, "text": True, "encoding": "utf-8", "timeout": 120}
    crashed = subprocess.run([sys.executable, child, ws, point, pid, mode], **run)
    assert crashed.returncode == 17, f"the apply never reached {point}: rc={crashed.returncode} {crashed.stderr[-1500:]}"
    doors("after")  # door writes in the crash window, before the replay
    code = "import sys; from mind_mem import mm_cli; sys.exit(mm_cli.main(['wal-replay', sys.argv[1]]))"
    replay = subprocess.run([sys.executable, "-c", code, ws], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert replay.returncode == 0, f"the replay worker failed after {point}: {replay.stdout} {replay.stderr[-1500:]}"
    kept = sorted({bid.strip() for found in _KEPT.findall(replay.stdout) for bid in found.split(",") if bid.strip()})
    outcome = "committed" if point == "after_status" else "undone"
    return {"outcome": outcome, "kept": kept, "reply": replay.stdout.strip(), "point": point}
