# Copyright 2026 STARGA, Inc.
"""Live follow mode of ``mm trace`` (moved out of ``mm_cli``)."""

from __future__ import annotations

import os
import sys
from typing import Optional

from .mm_cli import _parse_log_lines, _render_trace_rows


def follow_trace(last_n: int, tool_filter: Optional[str]) -> int:
    """Tail the log file, or stdin, and render each tool-call row as it arrives."""
    log_file = os.environ.get("MIND_MEM_LOG_FILE", "")
    if log_file and os.path.isfile(log_file):
        import subprocess  # nosec B404 — subprocess is used with a fixed argument list

        proc = subprocess.Popen(
            ["tail", "-f", "-n", str(last_n), log_file], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
        )  # nosec B603 B607 — fixed arg list; log_file is from MIND_MEM_LOG_FILE env var (operator-controlled), validated isfile above; shell=False (default)
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                rows = _parse_log_lines([line], tool_filter=tool_filter)
                if rows:
                    _render_trace_rows(rows)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            proc.terminate()
    else:
        import select

        while True:
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                if ready:
                    line = sys.stdin.readline()
                    if not line:
                        break
                    rows = _parse_log_lines([line], tool_filter=tool_filter)
                    if rows:
                        _render_trace_rows(rows)
                        sys.stdout.flush()
            except KeyboardInterrupt:
                break
    return 0
