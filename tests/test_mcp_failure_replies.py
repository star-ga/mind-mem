# Copyright 2026 STARGA, Inc.
"""No tool answers a failure with a server path or with the text of an error it did not expect.

``test_delete_failure_reply.py`` holds the delete tool. This file holds the
other tools: the four graph doors that the governance gate can refuse, the
errors that leave a tool and reach the caller through the MCP library, the
broad handlers, and the two published reasons (``ledger_error`` and the errors
of a dream cycle).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from fastmcp.exceptions import ResourceError, ToolError
from test_delete_failure_reply import FAILURE_TEXT, SECRET, SERVER_PATH, _Records, records  # noqa: F401 - a fixture

from mind_mem import init_workspace
from mind_mem.governance_gate import evict_gate
from mind_mem.mcp.infra import raised_errors, replies
from mind_mem.mcp.infra.workspace import use_workspace

SOURCE = "D-20261221-001"


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A workspace that ``init`` made, so its config is bound."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "private-tenant" / "ws")
    init_workspace.init(path)
    try:
        yield path
    finally:
        evict_gate(path)


def _no_path(text: str, ws_path: str) -> None:
    assert ws_path not in text and "private-tenant" not in text and SECRET not in text, text


# --- the governance gate at the graph doors ---------------------------------


def _staged_edge(graph: Any) -> str:
    return json.loads(graph.propose_edge("alpha", "related_to", "beta", SOURCE))["proposal_id"]


def _staged_merge(graph: Any) -> str:
    graph.graph_add_edge("alpha", "related_to", "beta", SOURCE)
    from mind_mem.knowledge_graph import KnowledgeGraph
    from mind_mem.mcp.infra.workspace import _workspace
    from mind_mem.mcp.tools._helpers import _kg_path

    kg = KnowledgeGraph(_kg_path(_workspace()))
    try:
        winner, loser = kg.entities.lookup("alpha"), kg.entities.lookup("beta")
    finally:
        kg.close()
    return json.loads(graph.propose_entity_merge(winner, loser, "the same entity under two names"))["proposal_id"]


def _applied_merge(graph: Any) -> str:
    pid = _staged_merge(graph)
    reply = json.loads(graph.approve_entity_merge(pid))
    assert reply.get("approved") == pid, reply
    return pid


DOORS: dict[str, tuple[Callable[[Any], str], Callable[[Any, str], str]]] = {
    "graph_add_edge": (lambda graph: "", lambda graph, _pid: graph.graph_add_edge("alpha", "related_to", "beta", SOURCE)),
    "approve_edge": (_staged_edge, lambda graph, pid: graph.approve_edge(pid)),
    "approve_entity_merge": (_staged_merge, lambda graph, pid: graph.approve_entity_merge(pid)),
    "reverse_entity_merge": (_applied_merge, lambda graph, pid: graph.reverse_entity_merge(pid)),
}


@pytest.mark.parametrize("damage", ["removed", "corrupted"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_refused_graph_door_shows_no_server_path(ws: str, records: _Records, monkeypatch, door: str, damage: str) -> None:  # noqa: F811
    monkeypatch.setattr("mind_mem.mcp.tools.graph.graph_approval_refusal", lambda *_args: "")
    monkeypatch.setattr("mind_mem.knowledge_graph.require_approval", lambda *_args, **_kwargs: None)
    from mind_mem.mcp.tools import graph

    prepare, call = DOORS[door]
    binding = Path(ws, ".spec_binding.json")
    with use_workspace(ws):
        pid = prepare(graph)
        kept = binding.read_bytes()
        binding.unlink() if damage == "removed" else binding.write_text("{not json", encoding="utf-8")
        evict_gate(ws)
        reply = json.loads(call(graph, pid))
        assert reply["error"] == replies.GOVERNANCE_REFUSED and "mm bind" in reply["message"], reply
        _no_path(json.dumps(reply), ws)
        assert "private-tenant" in " ".join(records.rows), "the local log lost the cause"
        binding.write_bytes(kept)
        evict_gate(ws)
        control = json.loads(call(graph, pid))
        assert "error" not in control, control


# --- errors that leave a tool: the MCP library writes the reply --------------


def _over_mcp(ws_path: str, tool: str, args: dict[str, Any]) -> str:
    """The text the caller gets for a *tool* call that fails, through the real server."""
    from mind_mem.mcp.server import mcp

    with use_workspace(ws_path), pytest.raises(ToolError) as caught:
        asyncio.run(mcp.call_tool(tool, args))
    return str(caught.value)


PROPOSAL = {"block_type": "decision", "statement": "The probe store keeps one copy", "rationale": "a probe of the refusal"}


def test_a_gate_refusal_that_leaves_a_tool_shows_no_server_path(ws: str) -> None:
    Path(ws, ".spec_binding.json").unlink()
    text = _over_mcp(ws, "propose_update", PROPOSAL)
    assert text.startswith(replies.GOVERNANCE_REFUSED) and "mm bind" in text, text
    _no_path(text, ws)


def test_an_os_error_that_leaves_a_tool_shows_no_server_path(ws: str) -> None:
    signals = Path(ws, "intelligence", "SIGNALS.md")
    signals.unlink()
    signals.mkdir()
    text = _over_mcp(ws, "propose_update", PROPOSAL)
    assert "propose_update" in text and "the server log holds the cause" in text, text
    _no_path(text, ws)


def test_an_error_written_for_the_caller_still_reaches_the_caller(ws: str) -> None:
    text = _over_mcp(ws, "arch_history", {"repo": "", "days": 1})
    assert "empty path is not allowed" in text, text


def test_a_resource_that_raises_shows_no_server_path(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _refused(_context: Any) -> None:
        raise ResourceError(f"Error reading resource 'mind-mem://health': {FAILURE_TEXT}")

    class _Context:
        class message:  # noqa: N801 - the attribute name of the library
            uri = "mind-mem://health"

    with pytest.raises(ResourceError) as caught:
        asyncio.run(raised_errors.RaisedErrorText().on_read_resource(_Context, _refused))
    assert SERVER_PATH not in str(caught.value) and SECRET not in str(caught.value)
    assert "mind-mem://health" in str(caught.value)


# --- the broad handlers ------------------------------------------------------


def _raise(*_args: Any, **_kwargs: Any) -> Any:
    raise OSError(FAILURE_TEXT)


HANDLERS: dict[str, tuple[str, dict[str, Any]]] = {
    "audit.verify_chain": ("mind_mem.verify_cli.verify_workspace", {}),
    "audit.list_evidence": ("mind_mem.governance_gate.get_gate", {}),
    "audit.anchor_root": ("mind_mem.ledger_anchor.anchor_root", {}),
    "audit.anchor_history": ("mind_mem.ledger_anchor.AnchorHistory", {}),
    "benchmark.governance_health_bench": ("mind_mem.governance_bench.GovernanceBench", {}),
    "calibration.calibration_feedback": ("mind_mem.calibration.CalibrationManager", {"query_id": "q", "block_ids_useful": [SOURCE]}),
    "calibration.calibration_stats": ("mind_mem.calibration.CalibrationManager", {}),
    "calibration.outcome_stats": ("mind_mem.calibration.CalibrationManager", {}),
    "calibration.report_outcome": ("mind_mem.outcome_attribution.report_outcome", {"block_ids": SOURCE, "outcome": "success"}),
    "chat.chat_with_memory": ("mind_mem.chat_memory.chat_with_memory", {"question": "what?"}),
    "consolidation.dream_cycle": ("mind_mem.dream_cycle.run_dream_cycle", {}),
    "core.load_core": ("mind_mem.context_core.load_core", {"filename": "x.mmcore"}),
    "core.export_core": ("mind_mem.core_export.export_to_markdown", {"name": "ns-1.mmcore", "format": "markdown"}),
    "encryption.encrypt_file": ("mind_mem.encryption.EncryptionManager", {"file_path": "@ws/decisions/DECISIONS.md"}),
    "encryption.decrypt_file": ("mind_mem.encryption.EncryptionManager", {"file_path": "@ws/decisions/DECISIONS.md"}),
    "graph.traverse_graph": ("mind_mem.causal_graph.CausalGraph", {"block_id": SOURCE}),
    "kernels.compiled_truth_load": ("mind_mem.compiled_truth.load_truth_page", {"entity_id": "ent"}),
    "kernels.compiled_truth_add_evidence": ("mind_mem.compiled_truth.load_truth_page", {"entity_id": "ent", "observation": "seen"}),
    "kernels.compiled_truth_contradictions": ("mind_mem.compiled_truth.load_truth_page", {"entity_id": "ent"}),
    "memory_ops.compact": ("mind_mem.compaction.archive_completed_blocks", {"dry_run": True}),
    "memory_ops.compact:snapshots": ("mind_mem.compaction.cleanup_snapshots", {"dry_run": True}),
    "memory_ops.compact:signals": ("mind_mem.compaction.compact_signals", {"dry_run": True}),
    "memory_ops.compact:logs": ("mind_mem.compaction.cleanup_daily_logs", {"dry_run": True}),
    "memory_ops.index_stats:hnsw": ("mind_mem.v4.hnsw_kind_index.backend_status", {}),
    "memory_ops.index_stats:pq": ("mind_mem.v4.pq.load_codebook", {}),
    "memory_ops.memory_health": ("mind_mem.compaction.archive_completed_blocks", {}),
    "memory_ops.stale_blocks": ("mind_mem.causal_graph.CausalGraph", {}),
    "model.sign_model_tool": ("mind_mem.mcp.tools.model._write_private_key", {"path": "@ws", "generate_key_prefix": "@ws/key"}),
    "trajectory.similar_trajectories": ("mind_mem.trajectory.similar_trajectories", {"task": "probe"}),
}


def _prepare(tool: str, ws_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The state that lets the call reach the handler."""
    if tool == "audit.anchor_root":
        monkeypatch.setattr("mind_mem.sqlite_index.merkle_leaves", lambda _ws: [(SOURCE, "ab")])
    if tool == "core.export_core":
        from mind_mem.mcp.tools import core

        monkeypatch.setattr(core, "_core_export_enabled", lambda: True)
        with use_workspace(ws_path):
            assert "error" not in json.loads(core.build_core("ns", "1"))
    if tool.startswith("memory_ops.index_stats"):
        config = Path(ws_path, "flags.json")
        flags = {"pq" if tool.endswith("pq") else "hnsw_kind_index": {"enabled": True}}
        config.write_text(json.dumps({"v4": flags}), encoding="utf-8")
        monkeypatch.setenv("MIND_MEM_CONFIG", str(config))
        Path(ws_path, "index.db").touch()


@pytest.mark.parametrize("tool", sorted(HANDLERS))
def test_a_broad_handler_answers_with_a_fixed_text(ws: str, records: _Records, monkeypatch, tool: str) -> None:  # noqa: F811
    import importlib

    target, kwargs = HANDLERS[tool]
    module, name = tool.split(":")[0].split(".")
    _prepare(tool, ws, monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "probe-pass-phrase")
    monkeypatch.setattr(target, _raise)
    if tool == "chat.chat_with_memory":
        from mind_mem.chat_generators import GeneratorError

        monkeypatch.setattr(target, lambda *_a, **_k: (_ for _ in ()).throw(GeneratorError(FAILURE_TEXT)))
    if tool == "trajectory.similar_trajectories":
        monkeypatch.setattr("mind_mem.mcp.tools.trajectory._trajectory_enabled", lambda: True)
    fn = getattr(importlib.import_module(f"mind_mem.mcp.tools.{module}"), name)
    with use_workspace(ws):
        reply = fn(**{key: value.replace("@ws", ws) if isinstance(value, str) else value for key, value in kwargs.items()})
    assert SERVER_PATH not in reply, reply
    _no_path(reply, ws)
    assert "the server log holds the cause" in reply, reply
    assert SECRET in " ".join(records.rows), "the local log lost the cause"


def test_a_corpus_file_that_does_not_parse_is_named_without_the_parser_text(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import lint

    def _parse(_path: str) -> None:
        raise ValueError("bad line: the stored words")

    monkeypatch.setattr("mind_mem.lint.flag_enabled", lambda _ws: True)
    monkeypatch.setattr("mind_mem.lint.start_reader", lambda _ws: _parse)
    with use_workspace(ws):
        reply = json.loads(lint.lint())
    assert reply["error"].startswith("failed to parse ") and reply["error"].endswith(".md (ValueError)"), reply


def test_a_detector_plugin_that_does_not_load_is_named_without_its_own_text(
    ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.mcp.tools.governance import propose_update
    from mind_mem.spec_binding import SpecBindingManager

    (tmp_path / "broken_plugin_probe.py").write_text("raise RuntimeError('the provider words')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    config = Path(ws, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data.setdefault("v4", {})["redaction"] = {"enabled": True, "plugins": ["broken_plugin_probe:Detector"]}
    config.write_text(json.dumps(data), encoding="utf-8")
    SpecBindingManager(str(config)).rebind(str(config))
    with use_workspace(ws):
        reply = propose_update(**PROPOSAL)
    assert "v4.redaction.plugins: could not load external detector '<value not shown>' (RuntimeError)" in reply, reply
    assert "provider words" not in reply and "broken_plugin_probe" not in reply, reply


def test_an_error_text_that_wraps_an_os_error_is_withheld(ws: str, records: _Records, monkeypatch) -> None:  # noqa: F811
    """The type is a refusal written for the caller; the text of an unreadable config got into it."""
    from mind_mem import closed_slots
    from mind_mem.mcp.tools.governance import propose_slot_update

    def _stage(*_args: Any, **_kwargs: Any) -> None:
        raise closed_slots.SlotConfigError(cause)

    monkeypatch.setattr(closed_slots, "stage_slot_update", _stage)
    with use_workspace(ws):
        cause = f"cannot read workspace config: {FAILURE_TEXT}"
        reply = propose_slot_update("ns", "slot", "value", "a probe rationale")
        assert SERVER_PATH not in reply and SECRET not in reply, reply
        assert SECRET in " ".join(records.rows)
        cause = "slot 'x' is not a member of namespace 'ns'"
        assert json.loads(propose_slot_update("ns", "slot", "value", "a probe rationale"))["error"] == cause


def test_a_missing_core_is_named_by_its_file_name(ws: str) -> None:
    from mind_mem.mcp.tools.core import load_core

    with use_workspace(ws):
        reply = json.loads(load_core("x.mmcore"))
    assert reply == {"error": "core file not found: x.mmcore"}


def _linked(link: Path, target: str) -> bool:
    """Make *link*; False on a host that gives this account no symlink."""
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        return False
    return True


def test_a_note_already_in_the_vault_is_named_as_the_caller_wrote_it(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import agent

    monkeypatch.setattr(agent, "_vault_root_allowed", lambda _root: (True, ""))
    real = tmp_path / "private-tenant" / "vault"
    real.mkdir()
    link = tmp_path / "v" if _linked(tmp_path / "v", str(real)) else real
    (real / "n.md").write_text("kept", encoding="utf-8")
    with use_workspace(ws):
        reply = json.loads(agent.vault_sync(str(link), SOURCE, "n.md", "body"))
    assert "'n.md'" in reply["error"] and "overwrite" in reply["error"], reply
    _no_path(json.dumps(reply), ws)
    assert (real / "n.md").read_text(encoding="utf-8") == "kept"


def test_a_rejected_path_names_only_the_spelling_of_the_caller(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools.encryption import decrypt_file, encrypt_file

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "probe-pass-phrase")
    monkeypatch.chdir(ws)
    refused = ["decisions/ABSENT.md", "../outside.md"] + ["link/DECISIONS.md"] * _linked(Path(ws, "link"), "decisions")
    with use_workspace(ws):
        for tool in (encrypt_file, decrypt_file):
            for path in refused:
                reply = json.loads(tool(path))
                assert reply["error"].startswith("path rejected: ") and path in reply["error"], reply
                _no_path(json.dumps(reply), ws)


# --- reasons that a record publishes -----------------------------------------


def test_the_ledger_error_of_a_recall_names_no_server_path(ws: str) -> None:
    from mind_mem.mcp.tools.recall import recall
    from mind_mem.served_ledger import ledger_path

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{SOURCE}]\nStatement: the probe store keeps one copy\nDate: 2026-12-21\nStatus: active\n\n---\n")
    Path(ledger_path(ws)).mkdir(parents=True)
    with use_workspace(ws):
        reply = json.loads(recall("probe store copy"))
    attestation = reply["attestation"]
    assert attestation["served_proof"] == "unproven" and attestation["ledger_error"], attestation
    _no_path(json.dumps(attestation), ws)


def test_the_errors_of_a_dream_cycle_name_no_server_path(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import dream_cycle

    monkeypatch.setattr(dream_cycle, "pass_citation_repair", _raise)
    report = dream_cycle.run_dream_cycle(ws, dry_run=True)
    assert report.errors == ("Pass 2 (citation repair) failed: OSError",)
