# Copyright 2026 STARGA, Inc.
"""Each reader row and each raw-open row refuses a failed start when it is called with no door above it.

A row takes the start for its own root in its own call chain: a door start
above it is no proof (a raw open after the start of its entry read 18 files of
``mm vault scan`` from another folder). Each row is called directly (a method
through its public constructor) with the short passphrase on the ``encrypted``
backend and with that backend and no passphrase, on the sealed and on the
unsealed corpus. It refuses with its cause, opens no file of the set, and
leaves every byte of the workspace as it was.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from collections.abc import Callable
from typing import Any

import pytest
from _f6_lists import RAW_OPEN_ROWS, READER_ROWS
from _f6_sites import NS_CONFIG, RECALL_CONFIG, build
from _f6_sweep import copy, pinned, snapshot
from test_encrypted_start_refuses_doors import GOOD, TARGET, _as_admin

from mind_mem.block_store import BlockStoreError

QUERY = "What does Alice say about the alpha service plan"
DECISIONS = os.path.join("decisions", "DECISIONS.md")
#: A real snapshot (its MANIFEST.json and its .md copies are in the watched set), made with the good passphrase.
SNAPSHOT = os.path.join("intelligence", "applied", "20261219-000001")
_CASES = {"backend:short-passphrase": "passphrase_too_short", "backend:no-passphrase": "passphrase_missing"}


def _mod(name: str) -> Any:
    import importlib

    return importlib.import_module(f"mind_mem.{name}")


def _f(path: str) -> Callable[..., Any]:
    file, fn = path.split(":")
    return getattr(_mod(file[:-3].replace("/", ".")), fn)


def _body(answer: Any) -> Any:
    """An MCP function answers a refusal with its body: raise it as the refusal it carries."""
    from mind_mem.storage.refusal import REFUSAL_CODE, StoreRefused

    try:
        body = json.loads(answer) if isinstance(answer, str) else None
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("code") == REFUSAL_CODE:
        raise StoreRefused("refused", cause=body["cause"], workspace=body.get("workspace", ""))
    return answer


def _mcp(path: str) -> Callable[[str], Any]:
    def call(ws: str) -> Any:
        import inspect

        with _as_admin(ws):  # the body under the tool's decorators: no MCP door above the row
            return _body(inspect.unwrap(_f(path))())

    return call


def _ws_only(path: str) -> Callable[[str], Any]:
    return lambda ws: _f(path)(ws)


_HIT = [{"_id": TARGET, "Statement": "The alpha service uses plan 1.", "score": 1.0}]
_PROPOSAL = {"ProposalId": "P-20261201-001", "Fingerprint": "f", "TargetBlock": TARGET, "Status": "staged"}

#: row -> a direct call on the workspace (no door above it). Each value starts at the row's public face.
DIRECT: dict[str, Callable[[str], Any]] = {
    "_recall_core.py:recall": lambda ws: _f("_recall_core.py:recall")(ws, QUERY),
    "apply_engine.py:_op_supersede_decision": lambda ws: _f("apply_engine.py:_op_supersede_decision")(
        os.path.join(ws, DECISIONS), {"target": TARGET, "new_block": "[D-20261217-001]\nStatement: x\nStatus: active\n"}, ws=ws
    ),
    "apply_engine.py:_staged_supersede_of": lambda ws: _f("apply_engine.py:_staged_supersede_of")(ws, TARGET),
    "apply_engine.py:check_deferred_cooldown": lambda ws: _f("apply_engine.py:check_deferred_cooldown")(ws, _PROPOSAL),
    "apply_engine.py:check_fingerprint_dedup": lambda ws: _f("apply_engine.py:check_fingerprint_dedup")(ws, _PROPOSAL),
    "apply_engine.py:find_proposal": lambda ws: _f("apply_engine.py:find_proposal")(ws, "P-20261201-001"),
    "apply_engine.py:rewind_snapshot": lambda ws: _f("apply_engine.py:rewind_snapshot")(ws, os.path.join(ws, SNAPSHOT)),
    "apply_engine.py:stage_supersede_decision": lambda ws: _f("apply_engine.py:stage_supersede_decision")(
        ws, target=TARGET, statement="The alpha service uses plan 7.", rationale="a sufficiently long written reason"
    ),
    "apply_undo.py:_commit_point": lambda ws: _f("apply_undo.py:_commit_point")(
        {"source_file": os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "proposal_id": "P-1"}, ws
    ),
    "backup_restore.py:backup_workspace": lambda ws: _f("backup_restore.py:backup_workspace")(ws, os.path.join(ws, "..", "b.tar.gz")),
    "backup_restore.py:export_jsonl": lambda ws: _f("backup_restore.py:export_jsonl")(ws, os.path.join(ws, "..", "e.jsonl")),
    "category_distiller.py:_scan_blocks": lambda ws: _mod("category_distiller").CategoryDistiller()._scan_blocks(ws),
    "content_lifecycle.py:_identity_blocks": lambda ws: _f("content_lifecycle.py:_identity_blocks")([], ws),
    "drift_detector.py:_load_blocks": lambda ws: _mod("drift_detector").DriftDetector(ws)._load_blocks(),
    "entity_prefetch.py:prefetch_entity_blocks": lambda ws: _f("entity_prefetch.py:prefetch_entity_blocks")(QUERY, ws),
    "frame_fields.py:load_blocks": lambda ws: _f("frame_fields.py:load_blocks")(ws, ["decisions/DECISIONS.md"], "D-"),
    "governance_bench.py:bench_scalability": lambda ws: _mod("governance_bench").GovernanceBench(ws).bench_scalability(),
    "hybrid_recall.py:_load_corpus_if_needed": lambda ws: (
        _mod("hybrid_recall").HybridBackend(RECALL_CONFIG)._load_corpus_if_needed(QUERY, ws)
    ),
    "hybrid_recall.py:_maybe_graph_expand": lambda ws: (
        _mod("hybrid_recall").HybridBackend(RECALL_CONFIG)._maybe_graph_expand(QUERY, ws, _HIT)
    ),
    "hybrid_recall.py:_maybe_kg_expand": lambda ws: _hybrid()._maybe_kg_expand(QUERY, ws, _HIT),
    "importers/quarantine.py:quarantined_import_ids": lambda ws: _f("importers/quarantine.py:quarantined_import_ids")(ws, DECISIONS),
    "intel_scan.py:_generate_proposals": lambda ws: _f("intel_scan.py:_generate_proposals")(
        [], [], ws, {}, _mod("intel_scan").IntelReport()
    ),
    "mcp/resources.py:_admitted_corpus": lambda ws: _with_ws(
        ws, lambda: _body(_f("mcp/resources.py:_admitted_corpus")(DECISIONS, surface="f6"))
    ),
    "mcp/resources.py:get_health": _mcp("mcp/resources.py:get_health"),
    "mcp/tools/governance.py:scan": _mcp("mcp/tools/governance.py:scan"),
    "mcp/tools/memory_ops.py:_read_direct_source": lambda ws: _f("mcp/tools/memory_ops.py:_read_direct_source")(
        ws, os.path.join(ws, DECISIONS)
    ),
    "mcp/tools/memory_ops.py:index_stats": _mcp("mcp/tools/memory_ops.py:index_stats"),
    "mcp/tools/memory_ops.py:memory_health": _mcp("mcp/tools/memory_ops.py:memory_health"),
    "namespace_retrieval.py:admitted_namespace_blocks": lambda ws: _f("namespace_retrieval.py:admitted_namespace_blocks")(ws, "reviewer"),
    "namespace_retrieval.py:always_injected_hits": lambda ws: _f("namespace_retrieval.py:always_injected_hits")(ws, NS_CONFIG),
    "namespaces.py:get_facts": lambda ws: _mod("namespaces").SharedLedger(ws).get_facts(),
    "recall_vector.py:index": lambda ws: _mod("recall_vector").VectorBackend({}).index(ws),
    "session_summarizer.py:write_summary": lambda ws: _f("session_summarizer.py:write_summary")(ws, _transcript(ws), []),
    "validate_py.py:__init__": lambda ws: _mod("validate_py").Validator(ws),
    "dream_cycle.py:pass_stale_detection": _ws_only("dream_cycle.py:pass_stale_detection"),
    "intel_scan.py:_seal_for": _ws_only("intel_scan.py:_seal_for"),
    "intel_scan.py:read_derived": lambda ws: _f("intel_scan.py:read_derived")(ws, "BRIEFINGS.md"),
    "validate_py.py:_check_cross_refs": lambda ws: _mod("validate_py").Validator(ws)._check_cross_refs(),
    "validate_py.py:_check_file_structure": lambda ws: _mod("validate_py").Validator(ws)._check_file_structure(),
    "validate_py.py:_check_proposed_fingerprints": lambda ws: _mod("validate_py").Validator(ws)._check_proposed_fingerprints(),
    "agent_bridge.py:scan": lambda ws: _mod("agent_bridge").VaultBridge(vault_root=ws).scan(),
}
#: Rows with no direct call of their own: a helper of a store, a door, or a nested function whose starter is named.
HELPERS: dict[str, str] = {
    "apply_writes.py:note_file_write": "a helper of a store: the write receipt hashes the bytes the store just wrote",
    "block_lookup.py:_content": "a helper of a store: the block lookup of MarkdownBlockStore.get_by_id",
    "block_lookup.py:_of_sealed": "a helper of a store: a block read of a sealed file in MarkdownBlockStore",
    "entity_ingest.py:main": "a door: it answers a refusal with exit 1, which the entry sweep runs for each failed start",
    "sqlite_index.py:_file_hash": "a helper of build_index: it hashes one path that the started build gives it",
    "capture.py:plan": "a nested function of land_signals: it reads with the store that land_signals starts, or that the open call holds",
    "admissibility.py:_parse_statuses": "a helper of live_statuses: it reads the paths with the reader that live_statuses started",
    "sqlite_index.py:_index_file": "a helper of build_index: it reads one path with the reader that the started build gives it",
    "derivation_corpora.py:_files": "a helper of an erase plan: it reads with the reader of the store that the plan's corpus started",
    "proposal_sink.py:write_proposal_status": "a helper of the status doors: it rewrites one file under the lock, after their find started",
    **{
        f"validate_py.py:{m}": "a method of the Validator: the constructor starts the root (its own direct call)"
        for m in ("_check_blocks", "_check_provenance", "_check_signatures_v11")
    },
}


def _hybrid() -> Any:
    return _mod("hybrid_recall").HybridBackend(RECALL_CONFIG)


def _report() -> Any:
    return _mod("intel_scan").IntelReport()


def _transcript(ws: str) -> str:
    path = os.path.join(os.path.dirname(ws), "t.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('{"role": "user", "content": "alpha"}\n')
    return path


def _with_ws(ws: str, fn: Callable[[], Any]) -> Any:
    with _as_admin(ws):
        return fn()


def _rows() -> list[str]:
    return sorted(set(READER_ROWS) | set(RAW_OPEN_ROWS))


def _call(row: str) -> Callable[[str], Any]:
    return DIRECT.get(row) or _ws_only(row)


#: A file a row needs before it reads (made before the snapshot): the KG expansion reads the corpus only when its graph exists.
PREPARE: dict[str, Callable[[str], Any]] = {
    "apply_engine.py:rewind_snapshot": lambda ws: _good_snapshot(ws),
    "hybrid_recall.py:_maybe_kg_expand": lambda ws: (
        _mod("knowledge_graph").KnowledgeGraph(_mod("knowledge_graph").default_db_path(ws)).close()
    ),
}


def _good_snapshot(ws: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        made = _mod("apply_engine").create_snapshot(ws, os.path.basename(SNAPSHOT))
    assert os.path.isfile(os.path.join(made, "MANIFEST.json")) and os.path.samefile(made, os.path.join(ws, SNAPSHOT)), made


def test_every_row_has_a_direct_call_or_a_named_helper_reason() -> None:
    for row in _rows():
        if row in HELPERS:
            continue
        assert callable(_call(row)), row
    assert set(DIRECT) <= set(_rows()) and set(HELPERS) <= set(_rows())


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-rows")), "backend")


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("row", [r for r in _rows() if r not in HELPERS])
def test_each_row_called_directly_refuses_with_its_cause_and_touches_nothing(template, tmp_path, monkeypatch, row, case, state) -> None:
    ws = copy(template, state, tmp_path, monkeypatch, case)
    PREPARE.get(row, lambda _ws: None)(ws)
    before = snapshot(ws)
    with pinned(ws) as seen, contextlib.redirect_stdout(io.StringIO()), pytest.raises(BlockStoreError) as raised:
        _call(row)(ws)
    assert getattr(raised.value, "cause", None) == _CASES[case], f"{row}: {raised.value!r}"
    assert [f for _p, f in seen["opens"] if f != "<index>"] == [], f"{row} opened {seen['opens'][:3]}"
    assert snapshot(ws) == before, f"{row} changed a file under the workspace"
