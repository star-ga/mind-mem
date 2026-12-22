# Copyright 2026 STARGA, Inc.
"""Every place under ``mind_mem/mcp`` where an exception's own value can reach a reply is listed here with its reason.

A handler that binds an exception may log it, ask for its type, or hand it to
one of the reply helpers (:data:`HELPERS`), which decide what the caller sees (``_page_failure``
names a refused entity id, every other error gets the fixed text).
Any other use of the bound name (``str(exc)``, ``f"{exc}"``, ``exc.args``) is
counted per function and must match :data:`KEPT`. A new use fails here, so its
author picks a helper or writes down why the text is safe.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import mind_mem.mcp

ROOT = Path(mind_mem.mcp.__file__).parent

#: Calls that may take the exception: the log, a type check, and the helpers that never return an unexpected text.
LOG_METHODS = {"debug", "info", "warning", "error", "exception"}
HELPERS = {
    "type",
    "isinstance",
    "failed",
    "governance_refusal",
    "caller_text",
    "public_cause",
    "_delete_failed",
    "_page_failure",
    "_store_failure",
    "_record_auth_failure",
    "_is_db_locked",
    "_is_db_error",
}

ARGUMENT = "the try body reads the caller's own arguments only, and the text repeats them"
POLICY = "the text names config keys, detector names and counts, never a stored value"
GRAPH = "graph messages name the caller's arguments and graph ids; no OS error is a ValueError"

#: ``file::function`` -> (uses, reason).
KEPT: dict[str, tuple[int, str]] = {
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
    "tools/governance.py::approve_apply": (1, POLICY),
    "tools/graph.py::graph_add_edge": (2, ARGUMENT),
    "tools/graph.py::propose_edge": (2, GRAPH),
    "tools/graph.py::approve_edge": (1, GRAPH),
    "tools/graph.py::reject_edge": (2, GRAPH),
    "tools/graph.py::propose_entity_merge": (1, GRAPH),
    "tools/graph.py::entity_add_observation": (2, f"{GRAPH}; a feature that is off names the flag and the file name of the config"),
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
    "tools/model.py::_write_private_key": (2, "raised, not returned; sign_model_tool answers with a fixed text"),
    "tools/model.py::sign_model_tool": (1, "rewritten to the caller's own spelling of the model path"),
    "tools/ontology.py::ontology_load": (2, ARGUMENT),
    "tools/ontology.py::ontology_validate": (1, ARGUMENT),
    "tools/recall.py::_recall_impl_ranked": (2, ARGUMENT),
    "tools/recall.py::pack_recall_budget": (1, ARGUMENT),
    "tools/recall.py::recall_with_axis": (2, ARGUMENT),
    "tools/trajectory.py::similar_trajectories": (1, ARGUMENT),
    "tools/walkthrough_persona.py::recall_with_persona": (1, ARGUMENT),
}


def _allowed(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr in LOG_METHODS
    return isinstance(func, ast.Name) and func.id in HELPERS


def _function_uses(function: ast.AST) -> int:
    """How often a bound exception of *function* (nested functions excluded) is used outside an allowed call."""
    uses = 0

    def walk(node: ast.AST, names: frozenset[str], safe: bool) -> None:
        nonlocal uses
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            inner = names | {child.name} if isinstance(child, ast.ExceptHandler) and child.name else names
            if isinstance(child, ast.Name) and child.id in names and not safe:
                uses += 1
            walk(child, inner, safe or (isinstance(child, ast.Call) and _allowed(child)))

    walk(function, frozenset(), False)
    return uses


def uses_of(source: str, name: str) -> Counter[str]:
    found: Counter[str] = Counter()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (count := _function_uses(node)):
            found[f"{name}::{node.name}"] += count
    return found


def test_every_exception_text_that_can_reach_a_reply_is_listed() -> None:
    found: Counter[str] = Counter()
    for path in sorted(ROOT.rglob("*.py")):
        found += uses_of(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())
    assert dict(found) == {key: count for key, (count, _reason) in KEPT.items()}, (
        "an exception's text reaches a reply outside the list: use failed(), caller_text(), governance_refusal() "
        "or public_cause(), or add the function here with the reason"
    )


def test_each_kept_use_has_a_reason() -> None:
    assert all(reason.strip() for _count, reason in KEPT.values())


def test_the_scan_sees_each_form_and_passes_the_helpers() -> None:
    body = "def tool():\n    try:\n        work()\n    except Exception as exc:\n        "
    for form in ("return str(exc)", 'return f"failed: {exc}"', "return repr(exc)", "return exc.args", 'return json.dumps({"e": str(exc)})'):
        assert uses_of(body + form, "t.py") == Counter({"t.py::tool": 1}), form
    for form in ('return failed("event", "what", exc)', '_log.warning("event", error=str(exc))', "return type(exc).__name__"):
        assert uses_of(body + form, "t.py") == Counter(), form
