# Copyright 2026 STARGA, Inc.
"""Every reader of ``mind-mem.json`` waits for a replace of the file.

``mm config set`` and an apply replace the config while other processes read
it with no lock. On Windows such a read is refused, and most readers turn a
refusal into "no config": a policy, a cap or a flag reads as its default. The
rows refuse the open three times and check that the reader waited and gave the
answer that it gives with no refusal. The scan at the end finds a reader with
a plain open, by where its path comes from and not by a name.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from test_file_share import _refuse_open, clock  # noqa: F401 - a fixture

import mind_mem
from mind_mem import (
    _recall_core,
    alerting,
    anchoring,
    apply_engine,
    audit_pinned,
    baseline_snapshot,
    boundary_witness,
    closed_slots,
    codepoint_sanitize,
    compaction,
    conflict_resolver,
    contradiction_detector,
    cron_runner,
    daemon,
    event_fanout,
    federation_connect,
    governance_gate,
    ingestion_pipeline,
    init_workspace,
    intel_scan,
    lifecycle_evidence,
    lint,
    llm_extractor,
    maintenance_migrate,
    mm_cli,
    multi_modal,
    observability,
    pipeline_hash,
    schema_version,
    served_ledger,
    storage,
    usage_meter,
    world_staleness_config,
)
from mind_mem.mcp.infra import config as mcp_config
from mind_mem.mcp.tools import consolidation
from mind_mem.skill_opt import config as skill_config
from mind_mem.v4 import feature_flags, health, vocabulary

CONFIG: dict[str, Any] = {
    "schema_version": "2.0.0",
    "governance_mode": "enforce",
    "alerts": {"probe": 1},
    "block_store": {"backend": "markdown"},
    "compaction": {"archive_days": 7},
    "contradiction": {"threshold": 0.4},
    "extraction": {"model": "probe"},
    "lifecycle_evidence": {"enabled": True},
    "proposal_budget": {"backlog_limit": 2},
    "recall": {"model": "probe"},
    "served_ledger": {"enabled": False},
    "usage": {"daily_token_cap": 5},
    "v4": {"lint": {"enabled": True}, "logging_context": {"enabled": True}, "redaction": {"enabled": True}},
}


def _path(ws: str) -> str:
    return os.path.join(ws, "mind-mem.json")


READERS: dict[str, Callable[[str], Any]] = {
    "alerting": alerting._load_alerts_config,
    "audit_pinned": lambda ws: audit_pinned.load_pinned_models(_path(ws)),
    "anchoring": anchoring.configured_backend,
    "apply_engine": apply_engine.check_backlog_limit,
    "baseline_snapshot": baseline_snapshot._config_fingerprint,
    "boundary_witness": lambda ws: boundary_witness.governed_witness_pin(ws, "a"),
    "closed_slots": closed_slots.load_slot_declarations,
    "codepoint_sanitize": codepoint_sanitize.sanitize_enabled_for_workspace,
    "compaction": compaction._load_config,
    "conflict_resolver": conflict_resolver._load_workspace_config,
    "contradiction_detector": contradiction_detector._get_config_threshold,
    "cron_runner.load": cron_runner.load_config,
    "cron_runner.error": cron_runner.config_read_error,
    "daemon": daemon.load_daemon_config,
    "event_fanout": event_fanout._read_enabled_config,
    "federation_connect": lambda ws: federation_connect._read_config(_path(ws)),
    "governance_gate": lambda ws: governance_gate.read_governance_mode(_path(ws)),
    "ingestion_pipeline.ambient": lambda _ws: ingestion_pipeline._ambient_flag_enabled(),
    "ingestion_pipeline": ingestion_pipeline.flag_enabled,
    "init_workspace": init_workspace.load_config,
    "intel_scan": intel_scan._load_config,
    "lifecycle_evidence": lifecycle_evidence.lifecycle_evidence_enabled,
    "lint.ambient": lambda _ws: lint._ambient_flag_enabled(),
    "lint": lint.flag_enabled,
    "llm_extractor": llm_extractor.load_config,
    "maintenance_migrate": maintenance_migrate.flag_enabled,
    "mcp.config": mcp_config._load_config,
    "mcp.consolidation": consolidation._granularity_settings,
    "mm_cli.config_set": lambda ws: mm_cli.config_set(_path(ws), "recall.limit", 7),
    "multi_modal": multi_modal.flag_enabled,
    "observability": lambda _ws: observability._log_context_flag_enabled(),
    "pipeline_hash": pipeline_hash._load_workspace_config,
    "recall_core": _recall_core._get_config,
    "schema_version": schema_version.get_workspace_version,
    "served_ledger": served_ledger.ledger_enabled,
    "skill_opt": skill_config.load_config,
    "storage": storage._load_workspace_config,
    "usage_meter": usage_meter.load_daily_cap,
    "v4.flags": lambda _ws: feature_flags.is_enabled("redaction"),
    "v4.flags.workspace": lambda ws: feature_flags.is_enabled_for_workspace(ws, "redaction"),
    "v4.flags.section": lambda ws: feature_flags.flag_config_for_workspace(ws, "redaction"),
    "v4.vocabulary": lambda ws: vocabulary._read_json(Path(_path(ws)), strict=True),
    "v4.health": lambda ws: health._probe_feature_flags(Path(ws)),
    "world_staleness": world_staleness_config._read_flag_block,
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_config_read_waits_for_the_replace(reader: str, tmp_path: Path, clock, monkeypatch) -> None:  # noqa: F811
    answers = []
    for name, times in (("calm", 0), ("busy", 3)):
        folder = tmp_path / name
        for sub in ("intelligence", "memory", "decisions"):
            (folder / sub).mkdir(parents=True)
        Path(_path(str(folder))).write_text(json.dumps(CONFIG), encoding="utf-8")
        monkeypatch.setenv("MIND_MEM_WORKSPACE", str(folder))
        monkeypatch.setenv("MIND_MEM_CONFIG", _path(str(folder)))
        with monkeypatch.context() as patch:
            refused = _refuse_open(patch, _path(str(folder)), times)
            answers.append(repr(READERS[reader](str(folder))).replace(json.dumps(str(folder))[1:-1], "<ws>"))
        assert len(refused) == times
    assert clock.sleeps == 3
    assert answers[0] == answers[1]


def test_a_config_read_that_stays_refused_is_asked_again(tmp_path: Path, clock, monkeypatch) -> None:  # noqa: F811
    """The ranked recall keeps its config until the file changes; a refusal must not be kept as "no config"."""
    Path(_path(str(tmp_path))).write_text(json.dumps(CONFIG), encoding="utf-8")
    with monkeypatch.context() as patch:
        _refuse_open(patch, _path(str(tmp_path)), 10**6)
        assert _recall_core._get_config(str(tmp_path)) == {}
    assert _recall_core._get_config(str(tmp_path)) == CONFIG


def test_a_refusal_that_stays_is_one_log_line_until_the_file_opens_again(tmp_path: Path, clock, monkeypatch) -> None:  # noqa: F811
    from mind_mem import observability

    lines: list[str] = []
    logger = SimpleNamespace(warning=lambda event, **data: lines.append(f"{event} {data['path']}"))
    monkeypatch.setattr(observability, "get_logger", lambda _name: logger)
    ws, other = tmp_path / "a", tmp_path / "b"
    for folder in (ws, other):
        folder.mkdir()
        Path(_path(str(folder))).write_text(json.dumps(CONFIG), encoding="utf-8")
    for expected in (1, 2):
        with monkeypatch.context() as patch:
            _refuse_open(patch, _path(str(ws)), 10**6)
            assert [_recall_core._get_config(str(ws)) for _call in range(3)] == [{} if expected == 1 else CONFIG] * 3
        assert lines == [f"read_refused {_path(str(ws))}"] * expected
        os.utime(_path(str(ws)), (expected, expected))
        assert _recall_core._get_config(str(ws)) == CONFIG
        os.utime(_path(str(ws)), (expected + 10, expected + 10))  # changed: the next call reads again
    with monkeypatch.context() as patch:
        _refuse_open(patch, _path(str(other)), 10**6)
        _recall_core._get_config(str(other))
    assert lines[-1] == f"read_refused {_path(str(other))}" and len(lines) == 3


# --- the scan --------------------------------------------------------------------

#: Functions that open a config with a plain ``open`` on purpose, with the reason.
PLAIN: dict[str, str] = {}


def _names_config(node: ast.AST, known: set[str]) -> bool:
    """True when *node* is built from the literal file name, from ``_config_path()`` or from a name in *known*."""
    for part in ast.walk(node):
        if isinstance(part, ast.Constant) and part.value == "mind-mem.json":
            return True
        if isinstance(part, ast.Name) and part.id in known:
            return True
        if isinstance(part, ast.Call) and getattr(part.func, "id", getattr(part.func, "attr", "")) == "_config_path":
            return True
    return False


def _is_plain_read(call: ast.Call, known: set[str]) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in ("read_text", "read_bytes", "open") and not isinstance(func.value, ast.Constant):
        return _names_config(func.value, known)
    if not (isinstance(func, ast.Name) and func.id == "open" and call.args and _names_config(call.args[0], known)):
        return False
    modes = [*call.args[1:2], *(k.value for k in call.keywords if k.arg == "mode")]
    return not any(isinstance(mode, ast.Constant) and str(mode.value)[:1] in "wax" for mode in modes)


def plain_reads(source: str) -> set[str]:
    """The functions of *source* that read a path made from the config's file name with a plain open."""
    found = set()
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        known = {arg.arg for arg in function.args.args if arg.arg == "config_path"}
        for _round in range(3):  # a name made from a name
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Assign)
                    and isinstance(node.value, (ast.Call, ast.BinOp, ast.Name))
                    and _names_config(node.value, known)
                ):
                    path_call = getattr(getattr(node.value, "func", None), "attr", getattr(getattr(node.value, "func", None), "id", "join"))
                    if path_call in ("join", "Path", "abspath", "realpath", "expanduser", "_config_path", "str"):
                        known |= {target.id for target in node.targets if isinstance(target, ast.Name)}
        if any(isinstance(node, ast.Call) and _is_plain_read(node, known) for node in ast.walk(function)):
            found.add(function.name)
    return found


def test_no_reader_opens_the_config_with_a_plain_open() -> None:
    root = Path(mind_mem.__file__).parent
    found = {
        f"{path.relative_to(root).as_posix()}::{name}"
        for path in sorted(root.rglob("*.py"))
        for name in plain_reads(path.read_text(encoding="utf-8"))
    }
    assert found == set(PLAIN), "read mind-mem.json through file_share.read_text, or list the function with its reason"


def test_the_scan_sees_each_plain_form() -> None:
    head = 'def f(ws):\n    place = os.path.join(ws, "mind-mem.json")\n    '
    for form in (
        "return json.load(open(place))",
        'with open(place, "r", encoding="utf-8") as h:\n        pass',
        "return Path(place).read_text()",
    ):
        assert plain_reads(head + form) == {"f"}, form
    assert plain_reads("def f():\n    p = _config_path()\n    return p.read_text()") == {"f"}
    for form in ("return read_text(place)", 'return open(place, "w")', 'return open(ws, "r")'):
        assert plain_reads(head + form) == set(), form
