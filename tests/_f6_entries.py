# Copyright 2026 STARGA, Inc.
"""The entries of the entry sweep: each registered MCP tool, REST route, HTTP transport route, console script and ``python -m`` module.

Each list comes from its registry (the MCP server, the REST app, the
``http_transport.ROUTES`` table, ``[project.scripts]`` of ``pyproject.toml``,
and the modules with a ``__main__`` block). An entry the sweep cannot call
is in :data:`NOT_CALLED` with the reason; the sweep reports it as skipped,
never as a pass.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from pathlib import Path
from typing import Any

import tomllib

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
QUERY = "frost telemetry rollout architecture alpha service plan"

#: Values for a required MCP parameter that the read-surface sweep has no value for ($STAGED, $TS, $WS are filled per case).
EXTRA_ARGS: dict[str, Any] = {
    "src": "D-20261201-001",
    "dst": "D-20261201-002",
    "kind": "related_to",
    "proposal_id": "$STAGED",
    "repo": "$WS",
    "fixture": "$WS/.arch-mind/fixture.json",
    "before": "$WS/a.json",
    "after": "$WS/b.json",
    "metric": "coupling",
    "agent_id": "reviewer",
    "commit_sha": "0" * 40,
    "namespace": "shared",
    "version": "1",
    "query_id": "q-1",
    "observation": "an observation",
    "file_path": "decisions/DECISIONS.md",
    "fact": "a fact",
    "finding_id": "F-1",
    "filename": "core.mmcore",
    "spec": "{}",
    "slot": "s",
    "value": "v",
    "block_type": "decision",
    "statement": "The alpha service uses plan 3.",
    "reason": "a sufficiently long reason",
    "receipt_ts": "$TS",
    "path": "$WS",
    "phase": "propose",
    "vault_root": "$WS",
    "block_id": "D-20261201-001",
    "relative_path": "notes/a.md",
    "body": "a body",
}

#: argv of each ``python -m`` module, by module name ($WS is the workspace).
MODULE_ARGV: dict[str, list[str]] = {
    "mind_mem.accountability_dashboard": ["--workspace", "$WS"],
    "mind_mem.accountability_views": ["--workspace", "$WS"],
    "mind_mem.apply_engine": ["$WS"],
    "mind_mem.backup_restore": ["wal-status", "$WS"],
    "mind_mem.baseline_snapshot": ["--workspace", "$WS", "list"],
    "mind_mem.bench.ab_cli": ["selfcheck", "--repo", "$WS"],
    "mind_mem.bench.repo_task_cli": ["--repo", "$WS"],
    "mind_mem.bootstrap_corpus": ["--dry-run", "$WS"],
    "mind_mem.capture": ["$WS"],
    "mind_mem.category_distiller": ["$WS"],
    "mind_mem.check_version": [],
    "mind_mem.compaction": ["$WS"],
    "mind_mem.compiled_truth": ["scan", "$WS"],
    "mind_mem.conflict_resolver": ["$WS"],
    "mind_mem.contradiction_detector": ["$WS"],
    "mind_mem.cron_runner": ["$WS"],
    "mind_mem.dream_cycle": ["$WS"],
    "mind_mem.entity_ingest": ["$WS"],
    "mind_mem.federation_connect": ["--workspace", "$WS"],
    "mind_mem.init_workspace": ["$WS"],
    "mind_mem.intel_scan": ["$WS"],
    "mind_mem.maintenance_migrate": ["$WS"],
    "mind_mem.maturity_breadth_scan": ["--workspace", "$WS"],
    "mind_mem.mm_cli": ["recall", QUERY],
    "mind_mem.namespaces": ["$WS"],
    "mind_mem.online_trainer": ["$WS"],
    "mind_mem.recall": ["--query", QUERY, "--workspace", "$WS"],
    "mind_mem.recall_vector": ["--workspace", "$WS"],
    "mind_mem.replay_check": ["--workspace", "$WS"],
    "mind_mem.schema_version": ["$WS"],
    "mind_mem.session_summarizer": ["$WS"],
    "mind_mem.spec.export_asyncapi": ["--check"],
    "mind_mem.spec.export_openapi": ["--check"],
    "mind_mem.sqlite_index": ["status", "--workspace", "$WS"],
    "mind_mem.transcript_capture": ["$WS"],
    "mind_mem.validate_py": ["$WS"],
    "mind_mem.verify_cli": ["$WS"],
    "mind_mem._recall_core": ["--query", QUERY],
}

#: Entries the sweep does not call, by entry id, with the reason. Each is reported as skipped.
NOT_CALLED: dict[str, str] = {
    "module:mind_mem.mcp_server": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.mcp.server": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.mcp_entry": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "script:mind-mem-mcp": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.chat_cli": "an interactive chat that waits on stdin and calls a model provider",
    "script:mind-mem-chat": "an interactive chat that waits on stdin and calls a model provider",
    "module:mind_mem.self_update": "checks the release channel over the network and reads no workspace",
    "module:mind_mem.bench.longmemeval_suite": "a benchmark over a downloaded dataset in its own temporary workspace",
    "module:mind_mem.block_parser": "parses one file that the operator names, with no workspace: there is no workspace store to start",
}


def mcp_tools() -> dict[str, Any]:
    from mind_mem.mcp.server import mcp

    return {t.name: t.fn for t in asyncio.run(mcp.list_tools())}


def mcp_kwargs(name: str, fn: Any) -> dict[str, Any]:
    """One valid argument set: the read-surface sweep's, else the defaults above. A KeyError names a missing value."""
    from test_read_surface_acl_enumeration import NAME_DEFAULTS, TOOL_ARGS

    if name in TOOL_ARGS:
        return dict(TOOL_ARGS[name][0])
    values = {**NAME_DEFAULTS, **EXTRA_ARGS}
    sig = inspect.signature(getattr(fn, "__wrapped__", fn))
    return {
        p.name: values[p.name]
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }


def rest_routes() -> list[tuple[str, str]]:
    from fastapi.routing import APIRoute

    from mind_mem.api.rest import create_app

    app = create_app(os.getcwd())
    return sorted((m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods)


#: A valid body for each REST route that takes one ($STAGED, $TS filled per case).
REST_BODY: dict[str, dict[str, Any]] = {
    "/v1/recall": {"query": QUERY},
    "/v1/propose_update": {"block_type": "decision", "statement": "The alpha service uses plan 3."},
    "/v1/approve_apply": {"proposal_id": "$STAGED"},
    "/v1/rollback_proposal": {"receipt_ts": "$TS", "reason": "operator rollback in a sweep"},
    "/v1/admin/api_keys": {"agent_id": "reviewer"},
}

#: A valid body or tail for each HTTP transport route handler.
HTTP_ARG: dict[str, Any] = {
    "_handle_query": {"query": QUERY},
    "_handle_consolidate": {},
    "_handle_walkthrough": {"entity_id": "alice"},
    "_handle_clear": {"confirm": "yes-i-really-want-to-clear", "rationale": "a sweep of every door"},
    "_handle_fed_write": {"block": {"_id": "D-20261217-950", "Statement": "x"}},
    "_handle_fed_resolve": {"block_id": "D-20261201-001"},
    "_handle_delete_memory": "D-20261201-002",
    "_handle_fed_vclock": "D-20261201-001",
}


def console_scripts() -> dict[str, str]:
    with open(SRC.parents[1] / "pyproject.toml", "rb") as fh:
        return dict(tomllib.load(fh)["project"]["scripts"])


def main_modules() -> list[str]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if '__name__ == "__main__"' in path.read_text(encoding="utf-8"):
            found.append(".".join(("mind_mem", *path.relative_to(SRC).with_suffix("").parts)))
    return found


def script_argv(target: str) -> list[str]:
    """The argv of a console script: the argv of its module."""
    module = target.split(":", 1)[0]
    return MODULE_ARGV[module]
