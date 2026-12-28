# Copyright 2026 STARGA, Inc.
"""Every place where the value of a caught exception can reach a reply is listed here with its reason.

A handler that binds an exception may log it, ask for its type, or hand it to
one of the reply helpers (``_exception_text_scan.HELPERS``), which decide what the caller sees (``_page_failure``
names a refused entity id, every other error gets the fixed text).
Any other use of the bound name (``str(exc)``, ``f"{exc}"``, ``exc.args``) is
counted per function. Under ``mind_mem/mcp`` it must match :data:`KEPT`. In every other module that the MCP package
reaches it must match :data:`KEPT_BELOW`: a benchmark or a check deep below a tool returns its error in the reply too.
A new use fails here, so its author picks a helper or writes down why the text is safe.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from _exception_text_scan import reply_modules, uses_of

import mind_mem.mcp

ROOT = Path(mind_mem.mcp.__file__).parent

ARGUMENT = "the try body reads the caller's own arguments only, and the text repeats them"
POLICY = "the text names config keys, detector names and counts, never a stored value"
SIGNING = "names a file or an entry of the checkpoint or the key file in the caller's own spelling, never what a key file holds"
GRAPH = "graph messages name the caller's arguments and graph ids; no OS error is a ValueError"

#: ``file::function`` -> (uses, reason).
KEPT: dict[str, tuple[int, str]] = {
    "infra/observability.py::_screened_call": (1, POLICY),
    "infra/raised_errors.py::_guarded": (4, "read by _public_text, its text compared and rewritten, and chained as the cause"),
    "tools/agent.py::agent_inject": (1, ARGUMENT),
    "tools/agent.py::vault_scan": (1, "rewritten to the caller's own spelling of the vault root"),
    "tools/agent.py::vault_sync": (1, "rewritten to the caller's own spelling of the vault root"),
    "tools/chat.py::chat_with_memory": (2, "the generator name of the caller; the citation report is the documented reply"),
    "tools/consolidation.py::plan_consolidation": (2, ARGUMENT),
    "tools/core.py::build_core": (1, "namespace and version of the caller; the file write raises no ValueError"),
    "tools/encryption.py::_safe_vault_path": (1, "chained as the cause; the text names the caller's own spelling"),
    "tools/encryption.py::encrypt_file": (1, "the path check names the caller's own spelling"),
    "tools/encryption.py::decrypt_file": (1, "the path check names the caller's own spelling"),
    "tools/frames.py::resume_brief": (1, "names the frame id of the caller"),
    "tools/frames.py::check_dead_ends": (1, ARGUMENT),
    "tools/governance.py::propose_update": (6, f"{ARGUMENT}; {POLICY}"),
    "tools/governance.py::_stage_supersede": (1, "names decision ids and a status word"),
    "tools/governance.py::propose_slot_update": (2, POLICY),
    "tools/governance.py::_approve_and_report": (1, POLICY),
    "tools/graph.py::graph_add_edge": (2, ARGUMENT),
    "tools/graph.py::propose_edge": (2, GRAPH),
    "tools/graph.py::approve_edge": (1, GRAPH),
    "tools/graph.py::reject_edge": (2, GRAPH),
    "tools/graph.py::propose_entity_merge": (1, GRAPH),
    "tools/graph.py::entity_add_observation": (
        2,
        f"{GRAPH}; a feature that is off names the flag and the file name of the config",
    ),
    "tools/graph.py::entity_observations": (
        2,
        "a feature that is off: names the flag, and a config that does not parse by its file name only",
    ),
    "tools/graph.py::graph_query": (2, GRAPH),
    "tools/guardrails.py::check_guardrails": (1, ARGUMENT),
    "tools/guardrails.py::recall_with_guardrails": (1, ARGUMENT),
    "tools/mic_map.py::_decode_input": (1, ARGUMENT),
    "tools/mic_map.py::mic_convert_tool": (1, ARGUMENT),
    "tools/mic_map.py::mic_inspect_tool": (1, ARGUMENT),
    "tools/model.py::sign_model_tool": (5, SIGNING),
    "tools/model.py::verify_model_tool": (4, SIGNING),
    "tools/ontology.py::ontology_load": (2, ARGUMENT),
    "tools/ontology.py::ontology_validate": (1, ARGUMENT),
    "tools/recall.py::_recall_impl_ranked": (3, ARGUMENT),
    "tools/recall.py::pack_recall_budget": (1, ARGUMENT),
    "tools/recall.py::recall_with_axis": (2, ARGUMENT),
    "tools/trajectory.py::similar_trajectories": (1, ARGUMENT),
    "tools/walkthrough_persona.py::recall_with_persona": (1, ARGUMENT),
}


COMMAND_LINE = "read by a command line of the operator only, no tool calls it"
OWN_WORDS = "the text of UndoWindowBusy is written by record_undo.py from fixed words, a block id and a public cause"
LOCAL_FILE = "names the config or the binding file and a parser position; the reply holds it below messages, where the edge acts"

NOTE = "a note with fixed words and block ids is added to the error; its own text is not read"
DATABASE = "written to the log, or raised as SchemaBusyError with fixed words, the schema name and the limits"

UNREAD = (
    "Unreadable.why names a path below the workspace and the kind of the error, for the log and a command line; a door answers with a code"
)

#: The same for each module below the tools: ``file::function`` -> (uses, reason).
FIELD = "FieldTypeError.words: the id of the block, the name of the field and its type, no value"
KEPT_BELOW: dict[str, tuple[int, str]] = {
    "category_distiller.py::_readable": (1, FIELD),
    "compaction_select.py::old_blocks": (1, FIELD),
    "sealed_list_whole.py::accept": (1, UNREAD),
    "sealed_list_whole.py::after_restore": (1, UNREAD),
    "sealed_list_whole.py::begin": (1, UNREAD),
    "sealed_list_whole.py::differences": (1, UNREAD),
    "sealed_mark.py::highest": (1, "written to the log only: why the record in the home folder cannot be reached"),
    "sealed_mark.py::keep": (1, "written to the log only: why the record in the home folder cannot be written"),
    "pickle_scan.py::problems_of": (1, "UnreadablePickle holds fixed words, the name of an opcode and a number"),
    "_recall_core.py::_hybrid_blocks": (1, "VectorIndexStale.leg_reason is a fixed word"),
    "_recall_core.py::recall": (1, "VectorIndexStale.leg_reason is a fixed word"),
    "_recall_workspace.py::probe_block_count": (3, f"{COMMAND_LINE} (the note of an empty recall on stderr)"),
    "acl_file.py::_entry_signature": (1, "the error number is part of a cache key"),
    "agent_bridge.py::scan": (1, "EntryRefused.reason is a fixed word"),
    "apply_engine.py::_apply_proposal_locked": (1, "ApplyAborted carries the message that the apply itself wrote"),
    "apply_rollback.py::rollback_applied": (1, OWN_WORDS),
    "apply_undo.py::_replay_one": (1, OWN_WORDS),
    "apply_undo.py::retry_undo": (1, OWN_WORDS),
    "apply_undo.py::undo_failed_apply": (2, OWN_WORDS),
    "backup_keys.py::_service_opens": (1, f"{COMMAND_LINE}; KeyServiceProblem is written from fixed words and the name of a variable"),
    "backup_restore.py::main": (1, COMMAND_LINE),
    "block_store_encrypted.py::start_encrypted_store": (
        1,
        "the message of StoreRefused; a door answers with refusal_body",
    ),
    "block_cas.py::delete_unchanged": (2, NOTE),
    "block_store_postgres.py::_apply_schema": (1, DATABASE),
    "block_store_postgres.py::_try_create_extension_vector": (1, DATABASE),
    "block_store_postgres.py::delete_block": (1, NOTE),
    "block_store_postgres.py::ping": (4, "the MCP workspace check logs the status text and answers with a fixed one; mm doctor prints it"),
    "compliance/reason_screen.py::screen_reason": (6, f"the result object, and {POLICY}"),
    "compliance/text_screen.py::each": (1, "the result object, for its entry in the ledger"),
    "compliance/text_screen.py::texts": (1, "the result object, for its entry in the ledger"),
    "core_export.py::import_okf_bundle": (1, "EntryRefused.reason is a fixed word"),
    "cross_ledger.py::_archive_matches": (1, "the name of the error type"),
    "evidence_objects.py::_read_disk_tail_hash": (2, "raised as the frozen-store error, judged where it is caught"),
    "evidence_objects.py::_refresh_from_store": (2, "raised as the frozen-store error, judged where it is caught"),
    "extraction_feedback.py::_load": (2, "the reason of a moved file, written to the log only"),
    "hybrid_recall.py::_search": (1, "VectorLegError.reason is a fixed word"),
    "ingest_webhook.py::do_POST": (4, f"the status of the refusal that the door made itself, and its reason: {POLICY}"),
    "init_workspace.py::_ensure_postgres_schema": (2, COMMAND_LINE),
    "ledger_anchor.py::_scan": (1, "JSONDecodeError.msg, the fixed words of the parser"),
    "rollback_window.py::restore_window": (1, OWN_WORDS),
    "schema_state_pg.py::run_schema_step": (1, DATABASE),
    "served_ledger_tail.py::tail_state": (1, f"{COMMAND_LINE} (the report of mm doctor)"),
    "spec_binding.py::verify": (2, LOCAL_FILE),
    "storage/corpus_files.py::corpus_blocks": (1, "handed to the skip function of the caller; each one writes a log line"),
    "telemetry.py::wrapper": (2, "goes to the trace exporter that the operator set up"),
    "v4/feature_flags.py::_read_v4_block": (1, "kept to write one log line per text"),
    "v4/federation_client.py::_request": (2, "no tool builds a federation client"),
    "model_gate.py::gate_check": (2, SIGNING),
    "model_signing.py::_verify": (4, SIGNING),
    "model_signing.py::verify_model": (1, "the words of the system for an error number, no path"),
    "vector_postgres_generation.py::backfill_vectors": (2, f"{COMMAND_LINE} (the receipt of mm migrate-store)"),
    "verify_cli.py::check_spec_binding": (1, LOCAL_FILE),
    "wal_resolve.py::_mm_run": (1, COMMAND_LINE),
    "workspace_registry.py::late_refusal": (2, "the cause is a fixed word, and of the folder only the base name is given"),
    "world_symbol_probe.py::probe_symbol": (2, "OSError.strerror, the fixed words of the system"),
}


def test_every_exception_text_that_can_reach_a_reply_is_listed() -> None:
    found: Counter[str] = Counter()
    for path in sorted(ROOT.rglob("*.py")):
        found += uses_of(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())
    assert dict(found) == {key: count for key, (count, _reason) in KEPT.items()}, (
        "an exception's text reaches a reply outside the list: use failed(), caller_text(), governance_refusal() "
        "or public_cause(), or add the function here with the reason"
    )


def test_every_exception_text_below_a_tool_is_listed() -> None:
    found: Counter[str] = Counter()
    for name, path in sorted(reply_modules(ROOT.parent).items()):
        found += uses_of(path.read_text(encoding="utf-8"), name, library=True)
    assert dict(found) == {key: count for key, (count, _reason) in KEPT_BELOW.items()}, (
        "an exception's text can reach a reply from below a tool: use path_redact.public_cause(), or add the function here with the reason"
    )


def test_the_modules_below_the_tools_are_found(tmp_path: Path) -> None:
    """The control: a module that a tool reaches through another one, from inside a function, and one started as a program."""
    below = set(reply_modules(ROOT.parent))
    assert {"governance_bench.py", "verify_cli.py", "apply_engine.py", "validate_py.py", "intel_scan.py", "v4/health.py"} <= below
    assert "mm_cli.py" not in below and len(below) > 250
    planted = "def bench():\n    try:\n        work()\n    except OSError as exc:\n        return {'error': str(exc)}\n"
    files = {
        "mcp/__init__.py": "",
        "mcp/tools.py": "def tool():\n    from ..middle import run\n    return run()\n",
        "middle.py": "def run():\n    from . import deep\n    return deep.bench(), module_command('mind_mem.program')\n",
        "deep.py": planted,
        "program.py": planted,
        "unrelated.py": planted,
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    found = reply_modules(tmp_path)
    assert set(found) == {"middle.py", "deep.py", "program.py"}
    assert uses_of(found["deep.py"].read_text(encoding="utf-8"), "deep.py", library=True) == Counter({"deep.py::bench": 1})


def test_each_kept_use_has_a_reason() -> None:
    assert all(reason.strip() for _count, reason in (*KEPT.values(), *KEPT_BELOW.values()))


def test_the_scan_sees_each_form_and_passes_the_helpers() -> None:
    body = "def tool():\n    try:\n        work()\n    except Exception as exc:\n        "
    for form in ("return str(exc)", 'return f"failed: {exc}"', "return repr(exc)", "return exc.args", 'return json.dumps({"e": str(exc)})'):
        assert uses_of(body + form, "t.py") == Counter({"t.py::tool": 1}), form
    for form in ('return failed("event", "what", exc)', '_log.warning("event", error=str(exc))', "return type(exc).__name__"):
        assert uses_of(body + form, "t.py") == Counter(), form


@pytest.mark.parametrize(
    ("form", "count"),
    [
        ("return str(exc)", 1),
        ('return {"deep": [{"error": f"no: {exc}"}]}', 1),
        ("rows.append(repr(exc))", 1),
        ("self.error = exc", 1),
        ('print(f"no: {exc}")', 1),
        ('print(f"no: {exc}", file=sys.stderr)', 0),
        ("return public_cause(exc)", 0),
        ('raise ValueError(f"no: {exc}") from exc', 0),
        ('if "locked" in str(exc):\n            return "busy"', 0),
    ],
)
def test_the_scan_below_a_tool_sees_a_returned_and_a_printed_text(form: str, count: int) -> None:
    body = f"def check():\n    try:\n        work()\n    except Exception as exc:\n        {form}"
    assert sum(uses_of(body, "x.py", library=True).values()) == count
