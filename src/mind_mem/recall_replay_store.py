# Copyright 2026 STARGA, Inc.
"""Files of the recall replay (P7390): the sample log and the last report.

Both live under ``<workspace>/.mind-mem/``. That folder is in no backup list, no
export and no federation payload (``tests/test_recall_replay_files.py``). The files hold
query text, so they are created with mode 0600, opened without following a symlink, and
bounded: a fixed row cap and a fixed byte cap on the log, a byte cap on the report.
"""

from __future__ import annotations

import json
import os
import stat
from typing import Any

from .observability import get_logger

_log = get_logger("recall_replay")

SAMPLE_RELPATH = os.path.join(".mind-mem", "recall_replay.jsonl")
REPORT_RELPATH = os.path.join(".mind-mem", "recall_replay_report.json")
MAX_SAMPLE_ROWS = 1000
MAX_SAMPLE_BYTES = 4 * 1024 * 1024
MAX_REPORT_BYTES = 64 * 1024
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def sample_path(workspace: str) -> str:
    return os.path.join(workspace, SAMPLE_RELPATH)


def report_path(workspace: str) -> str:
    return os.path.join(workspace, REPORT_RELPATH)


def _read_bounded(path: str, limit: int) -> bytes | None:
    """Up to *limit* + 1 bytes of the regular file *path*, or None when absent, a symlink or not a plain file."""
    try:
        fd = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    with os.fdopen(fd, "rb") as handle:
        return handle.read(limit + 1)


def read_rows(workspace: str) -> tuple[list[dict], bool]:
    """``(rows, capped)``: the sample rows within the byte and row caps; *capped* when the log holds more."""
    data = _read_bounded(sample_path(workspace), MAX_SAMPLE_BYTES)
    if data is None:
        return [], False
    capped = len(data) > MAX_SAMPLE_BYTES
    rows: list[dict] = []
    for line in data[:MAX_SAMPLE_BYTES].splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and (isinstance(row.get("query"), str) or isinstance(row.get("dropped"), str)):
            rows.append(row)
    return rows[:MAX_SAMPLE_ROWS], capped or len(rows) >= MAX_SAMPLE_ROWS


def _owner_only(handle: Any, path: str) -> None:
    """Set mode 0600 on an open file: by its descriptor, or by its path where the system has no ``os.fchmod`` (Windows below 3.13)."""
    if hasattr(os, "fchmod"):
        os.fchmod(handle.fileno(), 0o600)
    else:
        os.chmod(path, 0o600)


def append_row(workspace: str, row: dict) -> bool:
    """Append *row* with mode 0600. False, with a warning, when a cap is reached: nothing is written."""
    path = sample_path(workspace)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    existing = _read_bounded(path, MAX_SAMPLE_BYTES)
    if existing is not None and (len(existing) > MAX_SAMPLE_BYTES or existing.count(b"\n") >= MAX_SAMPLE_ROWS):
        _log.warning("recall_replay_sample_cap_reached", rows=MAX_SAMPLE_ROWS, bytes=MAX_SAMPLE_BYTES)
        return False
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _NOFOLLOW, 0o600)
    with os.fdopen(fd, "ab") as handle:
        _owner_only(handle, path)
        handle.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    return True


def write_report(workspace: str, report: dict[str, Any]) -> None:
    """Store the last replay report (mode 0600), replacing the previous one."""
    path = report_path(workspace)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = f"{path}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        _owner_only(handle, tmp)
        handle.write(json.dumps(report, sort_keys=True).encode("utf-8"))
    os.replace(tmp, path)


def read_report(workspace: str) -> dict[str, Any] | None:
    """The stored replay report, or None when there is none or it is unreadable."""
    data = _read_bounded(report_path(workspace), MAX_REPORT_BYTES)
    if data is None or len(data) > MAX_REPORT_BYTES:
        return None
    try:
        report = json.loads(data)
    except ValueError:
        return None
    return report if isinstance(report, dict) else None


def diagnostics_with_replay(workspace: str, **kwargs: Any) -> dict:
    """Retrieval diagnostics, plus a ``replay`` key only when a replay report exists.

    Reported beside the diagnostics, never into a ranking. With no report the returned
    dict is the unchanged diagnostics, so the OFF bytes equal the ones before this existed.
    """
    from . import retrieval_graph

    return with_replay_report(workspace, retrieval_graph.retrieval_diagnostics(workspace, **kwargs))


def with_replay_report(workspace: str, diagnostics: dict) -> dict:
    """*diagnostics* with the stored replay report as ``replay``, or *diagnostics* itself when none."""
    report = read_report(workspace)
    return diagnostics if report is None else {**diagnostics, "replay": report}
