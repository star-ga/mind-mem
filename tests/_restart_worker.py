# Copyright 2026 STARGA, Inc.
"""Run in a fresh interpreter: land signals into a workspace and print the ids.

usage: python _restart_worker.py <workspace> <tag> <count>
"""

from __future__ import annotations

import json
import sys

from _write_workers import signal_text

from mind_mem.capture import land_signals

if __name__ == "__main__":
    workspace, tag, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
    signals = [
        {"line": 1, "type": "decision", "text": signal_text(f"{tag}-{i}"), "pattern": ".*", "confidence": "high", "priority": "P1"}
        for i in range(count)
    ]
    print(json.dumps([str(b["_id"]) for b in land_signals(workspace, signals, "2026-12-04").landed]))
