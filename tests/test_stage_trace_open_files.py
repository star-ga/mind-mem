# Copyright 2026 STARGA, Inc.
"""A trace run, and a recall, leave no file open on the workspace they read.

``mm trace-run`` removes each workspace copy after its query. A connection
still open on that copy makes the removal fail where open files cannot be
removed, and on every system a long-lived server would hold one more file for
each recall. These cells read the open descriptors of this process on Linux.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
from _stage_trace_fixture import make

from mind_mem import stage_trace_run

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="reads /proc/self/fd")


def _open_paths() -> list[str]:
    paths = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            paths.append(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            continue  # the descriptor that listed the folder is closed by now
    return paths


@pytest.fixture
def no_collector():
    """The collector is off, so only an explicit close frees a file, as on Windows before the folder is removed."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@pytest.mark.parametrize("lexical", ["fts5", "scan"])
def test_a_trace_run_leaves_no_file_open_below_a_removed_copy(lexical: str, tmp_path: Path, no_collector: None) -> None:
    ws, queries = make(tmp_path / "fixture", lexical)
    doc = stage_trace_run.run_trace(ws, queries)
    assert [q["status"] for q in doc["queries"]] and all(q["status"] != "crashed" for q in doc["queries"]), doc["queries"]
    held = [p for p in _open_paths() if "mm-stage-trace-" in p]
    assert held == [], held


@pytest.mark.parametrize("lexical", ["fts5", "scan"])
def test_twenty_hybrid_recalls_do_not_grow_the_open_files(lexical: str, tmp_path: Path, no_collector: None) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as recall_tool

    ws, queries = make(tmp_path / "fixture", lexical)
    text = json.loads(Path(queries).read_text(encoding="utf-8"))["queries"][0]["text"]
    with use_workspace(ws):
        for _ in range(2):  # the first recalls open what later ones reuse: the cached managers and one reader per worker thread
            recall_tool.recall(text, limit=10, backend="hybrid")
        before = len(_open_paths())
        for _ in range(20):
            assert isinstance(json.loads(recall_tool.recall(text, limit=10, backend="hybrid")).get("results"), list)
        after = len(_open_paths())
    assert after <= before, (before, after, [p for p in _open_paths() if ws in p])
