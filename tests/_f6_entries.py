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
import sys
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
    "mind_mem.apply_engine": ["$STAGED", "$WS", "--dry-run"],
    "mind_mem.backup_restore": ["wal-status", "$WS"],
    "mind_mem.baseline_snapshot": ["--workspace", "$WS", "list"],
    "mind_mem.bench.ab_cli": ["selfcheck", "--repo", "$WS"],
    "mind_mem.bench.repo_task_cli": ["--repo", "$WS"],
    "mind_mem.bootstrap_corpus": ["--dry-run", "$WS"],
    "mind_mem.capture": ["$WS"],
    "mind_mem.category_distiller": ["$WS"],
    "mind_mem.chat_cli": [QUERY, "--workspace", "$WS"],
    "mind_mem.check_version": [],
    "mind_mem.compaction": ["$WS"],
    "mind_mem.compiled_truth": ["scan", "$WS"],
    "mind_mem.conflict_resolver": ["$WS"],
    "mind_mem.contradiction_detector": ["$STAGED", "$WS"],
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
    "mind_mem._recall_core": ["--query", QUERY, "--workspace", "$WS"],
}

#: Entries the sweep does not call, by entry id, with the reason. Each is reported as skipped.
NOT_CALLED: dict[str, str] = {
    "module:mind_mem.mcp_server": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.mcp.server": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.mcp_entry": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "script:mind-mem-mcp": "starts the MCP server and waits on stdio; each of its tools is an mcp: entry of this sweep",
    "module:mind_mem.self_update": "checks the release channel over the network and reads no workspace",
    "module:mind_mem.bench.longmemeval_suite": "a benchmark over a downloaded dataset in its own temporary workspace",
    "module:mind_mem.api.issue_key": "writes one key into the key store that the operator names and reads no workspace",
    "module:mind_mem.block_parser": "parses one file that the operator names, with no workspace: there is no workspace store to start",
}


def mcp_tools() -> dict[str, Any]:
    from mind_mem.mcp.server import mcp

    return {t.name: t.fn for t in asyncio.run(mcp.list_tools())}


def mcp_resources() -> dict[str, Any]:
    """Each MCP resource and resource template of the server object: URI (or URI template) -> its registered function."""
    from mind_mem.mcp.server import mcp

    found = {r.uri: r.fn for r in asyncio.run(mcp.list_resources())}
    found.update({t.uri_template: t.fn for t in asyncio.run(mcp.list_resource_templates())})
    return {str(uri): fn for uri, fn in found.items()}


#: The argument of each resource template.
RESOURCE_ARG: dict[str, dict[str, str]] = {
    "mind-mem://entities/{entity_type}": {"entity_type": "people"},
    "mind-mem://recall/{query}": {"query": QUERY},
}
#: Each gRPC handler: entry id -> (handler, request arguments). The governance handler runs each of its operations.
GRPC_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "grpc:recall": ("handle_recall", {"query": QUERY}),
    "grpc:health": ("handle_health", {}),
    "grpc:governance propose": (
        "handle_governance",
        {"operation": "propose", "args": {"block_type": "decision", "statement": "The alpha service uses plan 3."}},
    ),
    "grpc:governance approve": ("handle_governance", {"operation": "approve", "args": {"proposal_id": "$STAGED", "dry_run": False}}),
    "grpc:governance rollback": (
        "handle_governance",
        {"operation": "rollback", "args": {"receipt_ts": "$TS", "reason": "operator rollback in a sweep"}},
    ),
    "grpc:governance scan": ("handle_governance", {"operation": "scan", "args": {}}),
}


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


# -- argument sets and subcommands of the entry sweep ------------------------

REASON = "a sufficiently long written reason"
DSN = "postgresql://none@127.0.0.1:1/none"
#: More argument sets of an MCP tool: each one reaches a reader that a flag, a config value or an argument guards.
MCP_ARG_SETS: dict[str, list[dict[str, Any]]] = {
    "propose_update": [
        {"block_type": "decision", "statement": "The charlie service uses plan 9.", "rationale": "a sufficiently long written reason"}
    ],
    "staged_change": [
        {
            "phase": "propose",
            "block_type": "decision",
            "statement": "The delta service uses plan 4.",
            "rationale": "a sufficiently long written reason",
        }
    ],
    "rollback_proposal": [{"receipt_ts": "$TS", "reason": "operator rollback in a sweep"}],
    "approve_apply": [{"proposal_id": "$STAGED", "dry_run": False}],
    "memory_verify": [{"mode": "chain"}],
    "check_guardrails": [{"tool": "Bash", "command": "rm -rf build"}],  # an empty context returns before the guardrail read
}
#: A REST body with the guarded argument (the rationale runs the quality gate's recent window).
REST_ARG_SETS: dict[str, list[dict[str, Any]]] = {
    "/v1/propose_update": [
        {"block_type": "decision", "statement": "The charlie service uses plan 9.", "rationale": "a sufficiently long written reason"}
    ],
}

#: argparse programs with subcommands: entry id -> (child kind, target, the way to its parser object).
PROGRAMS: dict[str, tuple[str, str, str]] = {
    "mm": ("script", "mind_mem.mm_cli:main", "mind_mem.mm_cli:build_parser"),
    "sqlite_index": ("module", "mind_mem.sqlite_index", "mind_mem.sqlite_index:build_parser"),
    "backup_restore": ("module", "mind_mem.backup_restore", "mind_mem.backup_restore:main"),
    "bench.ab_cli": ("module", "mind_mem.bench.ab_cli", "mind_mem.bench.ab_cli:main"),
    "baseline_snapshot": ("module", "mind_mem.baseline_snapshot", "mind_mem.baseline_snapshot:_cli"),
    "compiled_truth": ("module", "mind_mem.compiled_truth", "mind_mem.compiled_truth:main"),
}
#: Options of a program that come before its subcommand (the root argument of every leaf).
PROGRAM_PREFIX: dict[str, list[str]] = {"baseline_snapshot": ["--workspace", "$WS"]}
#: argv of a subcommand where the value of a required argument cannot come from its name.
SUB_ARGV: dict[str, list[str]] = {
    "mm recall": ["recall", QUERY],
    "mm migrate-store": [
        "migrate-store",
        "--from",
        "markdown",
        "--to",
        "postgres",
        "--dsn",
        "postgresql://none@127.0.0.1:1/none",
        "--dry-run",
    ],
    "mm inspect": ["inspect", "D-20261201-001", "--format", "json"],
    "mm vault scan": ["vault", "scan", "$WS"],
    "sqlite_index build --full": ["build", "--workspace", "$WS", "--full"],
    # the one-shot form of a command that else waits; tests/test_encrypted_start_watch_commands.py runs both forms with work to do
    "mm inbox-watch": ["inbox-watch", "$WS/f6-inbox", "--once"],
    "mm daemon": ["daemon", "--once"],
    "mm ingest-serve": ["ingest-serve", "--replay-only"],
    # a dry run: the operator's own client config stays as it is when the store starts
    "mm install": ["install", "codex", "--dry-run"],
    "mm install-all": ["install-all", "--agent", "codex", "--dry-run"],
    "mm skill install": ["skill", "install", "--dry-run"],
    "mm receipt verify": ["receipt", "verify", "--input", "$WS/f6-arg.json"],
    "mm compliance scan": ["compliance", "scan", "--text", "a text"],
    "mm compliance redact": ["compliance", "redact", "--text", "a text"],
    "mm compliance screen": ["compliance", "screen", "--text", "a text"],
    # the viewer serves until it is stopped: a port out of range ends its body after the door, before it binds
    "mm view": ["view", "--port", "-1"],
    # one block: each block asks the local model server, and a refused connection takes seconds on Windows
    "mm graph-backfill": ["graph-backfill", "--limit", "1"],
}
#: Subcommands the sweep does not call, with the reason (each is reported as skipped).
#: ``tests/test_encrypted_start_no_store_verbs.py`` runs each one on a failed start and proves its reason.
SUB_NOT_CALLED: dict[str, str] = {
    **{f"mm {v}": "a server that waits; each request that needs the store starts it at its own door" for v in ("serve", "http-serve")},
    "mm uninstall-all": "removes entries from client configs under the operator's home folder; reads no corpus file",
    "mm install-model": "downloads a model over the network, outside any workspace",
    "mm self-update": "checks the release channel over the network; reads only the auto_update section of the config",
    "mm trust": "adds a folder to the list of workspaces under the operator's home folder; reads no corpus file",
}


class _Captured(Exception):
    def __init__(self, parser: Any) -> None:
        self.parser = parser


def parser_of(way: str) -> Any:
    """The parser object of a program: its builder, or its main stopped at ``parse_args``."""
    import argparse
    import importlib
    from unittest.mock import patch

    module, func = way.split(":")
    fn = getattr(importlib.import_module(module), func)
    if func == "build_parser":
        return fn()

    def stop(self, *a, **kw):
        raise _Captured(self)

    with patch.object(argparse.ArgumentParser, "parse_args", stop), patch.object(sys, "argv", [module]):
        try:
            fn()
        except _Captured as got:
            return got.parser
    raise AssertionError(f"{way} built no parser")


def subcommands(prefix: str, parser: Any) -> list[tuple[str, Any]]:
    """Every subcommand path of *parser*, nested ones too, with its sub-parser."""
    import argparse

    out = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                out.append((f"{prefix} {name}", sub))
                out.extend(subcommands(f"{prefix} {name}", sub))
    return out


def _value(action: Any) -> str:
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type in (int, float):
        return "1"
    dest = action.dest.lower()
    for keys, value in (
        (("workspace", "repo", "root", "vault", "folder", "dir"), "$WS"),
        (("proposal",), "$STAGED"),
        (("receipt", "ts", "timestamp"), "$TS"),
        (("query", "text", "statement", "question", "signals", "topic"), QUERY),
        (("dsn",), "postgresql://none@127.0.0.1:1/none"),
        (("file", "path", "output", "out", "archive", "dest", "input", "src", "transcript"), "$WS/f6-arg.json"),
        (("id", "block", "entity", "target"), "D-20261201-001"),
    ):
        if any(k in dest for k in keys):
            return value
    return "x"


#: The dest names of an argument that names the workspace of its entry (the names that the ``mm`` door reads).
ROOT_DESTS = ("workspace", "vault_root")


def optional_root(sub: Any) -> list[str]:
    """The argv that gives the workspace to an OPTIONAL root argument of the parser object *sub*; empty when it has none."""
    for action in sub._actions:
        if action.dest in ROOT_DESTS and not action.required:
            return [*action.option_strings[:1], "$WS"]
    return []


def sub_argv(path: str, sub: Any) -> list[str]:
    """argv of a subcommand: its :data:`SUB_ARGV` row or a value for each required argument, then its optional root argument."""
    return [*(SUB_ARGV[path] if path in SUB_ARGV else _required_argv(path, sub)), *optional_root(sub)]


def _required_argv(path: str, sub: Any) -> list[str]:
    import argparse

    argv = [*PROGRAM_PREFIX.get(path.split(" ")[0], []), *path.split(" ")[1:]]
    for action in sub._actions:
        if isinstance(action, (argparse._SubParsersAction, argparse._HelpAction)):
            continue
        if action.option_strings and action.required:
            argv += [action.option_strings[0]] + ([] if action.nargs == 0 else [_value(action)])
        elif not action.option_strings and action.nargs not in ("?", "*"):
            argv += [_value(action)] * (action.nargs if isinstance(action.nargs, int) else 1)
    return argv
