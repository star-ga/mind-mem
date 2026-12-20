# Copyright 2026 STARGA, Inc.
"""Concurrent retry-safe proposals through the served MCP door (``v4.agent_ergonomics``).

FastMCP runs a sync tool in a worker thread and yields the event loop while it
runs, so several calls that carry an ``operation_id`` can be in flight at once.
They must all finish, and two concurrent calls with the same id and payload must
stage one proposal. The calls run in a child process with a time limit, because
a lock that blocks the event loop would hang this test process too.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

CHILD = r"""
import asyncio, json, os, sys
from pathlib import Path
from _ergonomics_ws import make_workspace, workspace_env
from mind_mem.mcp.server import mcp

ws = make_workspace(Path(sys.argv[1]))

def args(i, op):
    return {"block_type": "decision", "statement": f"Cache invoices for {i + 2} hours.",
            "rationale": "the billing service is slow this week", "operation_id": op}

async def call(i, op):
    result = await mcp.call_tool("propose_update", args(i, op))
    return json.loads(result.content[0].text)

async def main():
    distinct = await asyncio.gather(*(call(i, f"op-{i}") for i in range(3)))
    same = await asyncio.gather(call(9, "same"), call(9, "same"))
    return distinct, same

with workspace_env(ws):
    distinct, same = asyncio.run(main())
signals = Path(ws, "intelligence", "SIGNALS.md").read_text(encoding="utf-8")
print(json.dumps({"distinct": distinct, "same": same, "same_staged": signals.count("Cache invoices for 11 hours.")}))
"""


def _run(tmp_path: Path) -> dict:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MIND_MEM_SCOPE": "admin", "PYTHONPATH": os.pathsep.join([str(TESTS), str(ROOT / "src")])}
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=180
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_concurrent_calls_with_operation_ids_all_finish_and_stage_once_per_id(tmp_path: Path) -> None:
    out = _run(tmp_path)
    assert [answer["status"] for answer in out["distinct"]] == ["proposed"] * 3, out["distinct"]
    assert len({answer["block_id"] for answer in out["distinct"]}) == 3
    first, second = out["same"]
    assert first == second and first["status"] == "proposed", out["same"]
    assert out["same_staged"] == 1


HOLDER = r"""
import fcntl, sys, time
with open(sys.argv[1], "a", encoding="utf-8") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
"""

WAITER = r"""
import asyncio, json, subprocess, sys, time
from pathlib import Path
from _ergonomics_ws import make_workspace, workspace_env
from mind_mem.mcp.server import mcp

ws = make_workspace(Path(sys.argv[1]))
lock = Path(ws, "memory", "operation_ids.jsonl.lock")
holder = subprocess.Popen([sys.executable, "-c", sys.argv[2], str(lock), "6"], stdout=subprocess.PIPE, text=True)
assert holder.stdout.readline().strip() == "held"

async def main():
    args = {"block_type": "decision", "statement": "Cache invoices for a day.",
            "rationale": "the billing service is slow this week", "operation_id": "op-held"}
    started = time.monotonic()  # counted from the call's start: a blocked loop delays even the sleep
    call = asyncio.ensure_future(mcp.call_tool("propose_update", args))
    await asyncio.sleep(0.5)
    await mcp.list_tools()
    listed = time.monotonic() - started
    answer = json.loads((await call).content[0].text)
    return listed, answer["status"]

with workspace_env(ws):
    listed, status = asyncio.run(main())
holder.wait()
print(json.dumps({"listed_s": listed, "status": status}))
"""


def test_a_ledger_lock_held_by_another_process_does_not_stall_the_served_server(tmp_path: Path) -> None:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MIND_MEM_SCOPE": "admin", "PYTHONPATH": os.pathsep.join([str(TESTS), str(ROOT / "src")])}
    proc = subprocess.run(
        [sys.executable, "-c", WAITER, str(tmp_path), HOLDER], env=env, capture_output=True, text=True, encoding="utf-8", timeout=180
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["listed_s"] < 3.0, out  # the call waits for the other process; tools/list does not
    assert out["status"] == "proposed", out
