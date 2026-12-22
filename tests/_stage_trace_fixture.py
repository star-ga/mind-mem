# Copyright 2026 STARGA, Inc.
"""Shared helpers for the recall stage trace tests: build the fixture, run a trace, diff two."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any

from mind_mem import stage_trace_diff, stage_trace_run

ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = ROOT / "scripts" / "build_stage_trace_fixture.py"
GOLDEN_DIR = ROOT / "tests" / "fixtures" / "stage_trace"

_spec = importlib.util.spec_from_file_location("_stage_trace_builder", BUILDER_PATH)
assert _spec is not None and _spec.loader is not None
BUILDER = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BUILDER)


def make(root: Path, lexical: str = "fts5", *, stale: bool = False, expansion: bool = False) -> tuple[str, str]:
    """Build the fixture under *root*. ``stale`` indexes D-09 as active, then withholds it in the markdown."""
    ws, queries = BUILDER.build(str(root), lexical)
    if stale:
        md = Path(ws) / "decisions" / "DECISIONS.md"
        text = md.read_text(encoding="utf-8")
        live = text.replace("permit draft\nStatus: quarantined", "permit draft\nStatus: active")
        assert live != text
        md.write_text(live, encoding="utf-8")
        from mind_mem.sqlite_index import build_index

        build_index(ws, incremental=False)
        md.write_text(text, encoding="utf-8")
        _edit_config(ws, lambda r: r.__setitem__("auto_build_index", False))
    if expansion:
        _edit_config(ws, lambda r: r.__setitem__("query_expansion", {"enabled": True, "auto_enable": False}))
    return ws, queries


def _edit_config(ws: str, change: Any) -> None:
    path = Path(ws) / "mind-mem.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    change(cfg["recall"])
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def trace(ws: str, queries: str, out: Path) -> dict[str, Any]:
    """Run the trace in this process (so monkeypatches apply) and write it to *out*."""
    doc = stage_trace_run.run_trace(ws, queries)
    stage_trace_run.write_trace(doc, str(out))
    return doc


def stages(doc: dict[str, Any], qid: str) -> dict[str, dict[str, Any]]:
    (record,) = [q for q in doc["queries"] if q["qid"] == qid]
    return {e["stage"]: e for e in record["stages"]}


def diff(a: Path, b: Path, expect_arch: tuple[str, str] | None = None) -> tuple[int, list[str]]:
    return stage_trace_diff.compare(str(a), str(b), expect_arch=expect_arch)


def first_stages(lines: list[str]) -> set[str]:
    """The stage named first for each query that differs."""
    found = set()
    for line in lines:
        m = re.match(r"\s+q\d+ stage ([a-z0-9_.]+)", line)
        if m:
            found.add(m.group(1))
    return found


def keep_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env
