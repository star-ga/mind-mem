# Copyright 2026 STARGA, Inc.
"""Subprocess worker for the stage trace hook tests; imports mind_mem from whatever PYTHONPATH names.

Usage: _stage_trace_worker.py MODE LEXICAL EXPANSION OUT_DIR
MODE ``trace`` prints {qid: [status, reason, [stages]]}; ``serve`` prints
{qid: results} for each query served with no recorder bound.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    mode, lexical, expansion, out = sys.argv[1], sys.argv[2], sys.argv[3] == "1", Path(sys.argv[4])
    builder_path = Path(__file__).resolve().parents[1] / "scripts" / "build_stage_trace_fixture.py"
    spec = importlib.util.spec_from_file_location("_builder", builder_path)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    ws, queries = builder.build(str(out / "fx"), lexical)
    if expansion:
        cfg_path = Path(ws) / "mind-mem.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["recall"]["query_expansion"] = {"enabled": True, "auto_enable": False}
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        from mind_mem import query_expansion

        query_expansion.expand_queries = lambda query, **kw: [query, f"{query} plan"]
    from mind_mem import stage_trace_run

    if mode == "trace":
        doc = stage_trace_run.run_trace(ws, queries)
        result = {q["qid"]: [q["status"], q["reason"], [e["stage"] for e in q["stages"]]] for q in doc["queries"]}
    else:
        from mind_mem.mcp.infra.workspace import use_workspace
        from mind_mem.mcp.tools import recall as recall_tool

        doc_q = json.loads(Path(queries).read_text(encoding="utf-8"))
        result = {}
        for q in doc_q["queries"]:
            copy = out / f"copy-{q['qid']}"
            shutil.copytree(ws, copy)
            with stage_trace_run._fresh_router(str(copy)), stage_trace_run._query_vector(q["vector"]), use_workspace(str(copy)):
                raw = recall_tool.recall(q["text"], limit=doc_q["limit"], backend="hybrid", scoring_instant=doc_q["scoring_instant"])
            result[q["qid"]] = json.loads(raw)["results"]
    sys.stdout.write("\n@@RESULT@@" + json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
